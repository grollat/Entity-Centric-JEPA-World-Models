"""
GENERALIZATION rung — LEARNED FOCAL ATTENTION: can the "focus" EMERGE instead of being specified?

ONE thing changes vs v2.1: the READ mechanism. v2.1 used a hardcoded 3x3 position-indexed occupancy
read at the ball (`BrickField.local_read`), masked to `in_brick_region`, hardwired to `BALL_SLOT`.
Here a SINGLE shared learned attention over the 6x8 occupancy field is applied to EVERY slot
symmetrically (no slot naming, no region mask, zero-init), queried by each slot's state+velocity.
The model must learn BOTH which slot uses bricks AND where/when they matter. Everything else — frozen
predictor, occ head (field dynamics), decorrelated sparse data, the gate suite — is identical, so a
result localizes.

  python -m jepa.g2b_focus --train
  python -m jepa.g2b_focus --eval
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.train import get_device
from jepa.phaseb import BALL_SLOT, PADDLE_SLOT            # used ONLY in loss/eval, never in the read mechanism
from jepa.data import load_records
from jepa.g2b_brickfield import BrickField, _load_frozen, in_brick_region, BL, BW, BTOP, BH, ROWS, COLS, STACK
from jepa.g2b_v21 import load_replays, build_cases
from jepa.g2b_v21_full import V21, fit_y_readout            # fixed-window baseline + y-readout
from jepa.g2b_precheck0 import geom_balance, materialize
from jepa.phaseb_rollout import fit_ball_readout

W, H = 200.0, 240.0
MARGIN = 2.0
LAM_GATE = 0.5
CELLS = ROWS * COLS
SAVE = "jepa/g2b_focus.pt"
EFF = PADDLE_SLOT          # the FROZEN predictor's pre-existing action-routing arg (not new specialization)


class FocalAttention(nn.Module):
    """Undifferentiated: ONE module, same weights for every slot. query=MLP(slot state, velocity);
    keys = learned per-cell positional embeddings; values = [occupancy, pos-emb]; softmax over the
    48 cells -> focus read -> zero-init injection into that slot's own predictor input. No naming,
    no region mask, no ball position fed in (the slot state must supply 'where I am')."""
    def __init__(self, d, da=32, locality=False, sharp=False):
        super().__init__()
        self.pos = nn.Parameter(0.1 * torch.randn(CELLS, da))     # per-cell positional embedding
        self.q = nn.Sequential(nn.Linear(2 * d, 64), nn.ReLU(), nn.Linear(64, da))
        self.k = nn.Linear(da, da)
        self.v = nn.Linear(da + 1, da)
        self.inj = nn.Linear(da, d)
        self.sharp = sharp
        if sharp:
            locality = True
            nn.init.normal_(self.inj.weight, std=0.01)            # break the zero-init gradient bottleneck
            nn.init.zeros_(self.inj.bias)
        else:
            nn.init.zeros_(self.inj.weight); nn.init.zeros_(self.inj.bias)   # start at the frozen-core no-op
        self.scale = da ** 0.5
        # soft spatial-locality PRIOR (precheck variant): a learned per-slot CENTER (slot-state -> cell,
        # so WHERE is still learned, not given the ball position) + a Gaussian bias over real cell
        # coords. Forces the focus to be local -> can't take the averaging shortcut; must find the cell.
        self.locality = locality
        if locality:
            self.center = nn.Sequential(nn.Linear(2 * d, 64), nn.ReLU(), nn.Linear(64, 2))
            self.log_sigma = nn.Parameter(torch.tensor(-1.0))     # exp~0.37 ~ 1.5 cells; learnable extent
            if sharp:
                self.register_buffer("fixed_sigma", torch.tensor(0.22))   # ~<1 cell, FIXED -> can't broaden
            rr = torch.linspace(-1, 1, ROWS); cc = torch.linspace(-1, 1, COLS)
            gc = torch.stack(torch.meshgrid(rr, cc, indexing="ij"), -1).reshape(CELLS, 2)
            self.register_buffer("grid_coords", gc)

    def forward(self, z0, z1, O):
        B, K, d = z1.shape
        qin = torch.cat([z1, z1 - z0], -1)                       # velocity-aware
        q = self.q(qin)                                          # (B,K,da)
        keys = self.k(self.pos)                                   # (CELLS,da)
        occ = O.reshape(B, CELLS, 1)
        vals = self.v(torch.cat([occ, self.pos[None].expand(B, -1, -1)], -1))   # (B,CELLS,da)
        logits = torch.einsum("bkd,cd->bkc", q, keys) / self.scale             # (B,K,CELLS)
        if self.locality:
            ctr = torch.tanh(self.center(qin))                   # (B,K,2) learned grid center in [-1,1]
            d2 = ((ctr[:, :, None, :] - self.grid_coords[None, None]) ** 2).sum(-1)   # (B,K,CELLS)
            sigma = self.fixed_sigma if self.sharp else self.log_sigma.exp().clamp(0.05, 1.0)
            logits = logits - d2 / (2 * sigma ** 2)
        att = F.softmax(logits, -1)
        focus = torch.einsum("bkc,bcd->bkd", att, vals)          # (B,K,da)
        return self.inj(focus), att                              # inj (B,K,d) zero-init


class FocusModel(nn.Module):
    def __init__(self, d, locality=False, sharp=False):
        super().__init__()
        self.fa = FocalAttention(d, locality=locality, sharp=sharp)
        self.bf = BrickField(d)        # reuse ONLY the dense occ head (field dynamics) — identical to v2.1

    def inject(self, z0, z1, O):
        inj, att = self.fa(z0, z1, O)
        return z1 + inj, att           # applied to ALL slots, no mask, no naming

    def pred_full(self, m, z0, z1, O, bx, by, act):
        z1m, att = self.inject(z0, z1, O)
        return z1 + m.predictor(torch.stack([z0, z1m], 1), act, effector_slot=EFF), att

    def pred_ball(self, m, z0, z1, O, bx, by, act):
        full, _ = self.pred_full(m, z0, z1, O, bx, by, act)
        return full[:, BALL_SLOT]      # BALL_SLOT: loss target only (identity verified post-hoc)


def train(records_dir="data/records_sparse", stride=3, steps=2500, locality=False, sharp=False):
    save = "jepa/g2b_focus_sharp.pt" if sharp else ("jepa/g2b_focus_loc.pt" if locality else SAVE)
    print(f"=== focal-attention training | locality-prior={locality} sharp={sharp} -> {save} ===")
    dev = get_device()
    m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    yread = fit_y_readout(m, dev, stride)
    reps = load_replays(records_dir, sparse=True, limit=260)
    ntr = 200
    tr_c = build_cases(reps[:ntr], stride); hd_c = build_cases(reps[ntr:], stride)
    bal = geom_balance(tr_c)
    print(f"train {len(bal)} balanced cases | held-out {len(hd_c)} cases")
    TR = materialize(tr_c[bal], reps[:ntr], m, dev, stride)
    def next_occ(cases, reps):
        out = []
        for c in cases:
            f, s, g = reps[int(c["ep"])]; g = g.reshape(g.shape[0], ROWS, COLS)
            out.append(g[min(int(c["t"]) + stride, g.shape[0] - 1)])
        return torch.from_numpy(np.stack(out)).float()
    TR["On"] = next_occ(tr_c[bal], reps[:ntr]).to(dev)
    for k in TR: TR[k] = TR[k].to(dev)
    v = FocusModel(cfg["d_slot"], locality=locality, sharp=sharp).to(dev)
    opt = torch.optim.Adam(list(v.fa.parameters()) + list(v.bf.parameters()), lr=1e-3)   # predictor FROZEN
    sig = (TR["z2"] - TR["z1"]).std().clamp_min(1e-3)               # global slot-change scale
    n = TR["z1"].shape[0]
    for step in range(steps):
        bi = torch.randint(0, n, (256,), device=dev)
        act = torch.zeros(256, dtype=torch.long, device=dev)
        full, att = v.pred_full(m, TR["z0"][bi], TR["z1"][bi], TR["O"][bi], TR["bx"][bi], TR["by"][bi], act)
        # L_pred over ALL slots -> the LOCALIZATION pressure: garbage injected into a slot whose next
        # state doesn't depend on bricks raises that slot's error, so attention must null it there.
        L_pred = (((full - TR["z2"][bi]) / sig) ** 2).mean()
        pred = full[:, BALL_SLOT]
        dy = yread(pred) - yread(TR["z1"][bi][:, BALL_SLOT]); rev = -dy * torch.sign(TR["vy"][bi])
        pres = TR["present"][bi]
        L_gate = (pres * F.relu(MARGIN - rev) + (1 - pres) * F.relu(MARGIN + rev)).mean()
        occ_logit = v.bf.next_occ(TR["O"][bi], TR["bx"][bi], TR["by"][bi])
        flip = ((TR["O"][bi] > 0.5) & (TR["On"][bi] < 0.5)).float()
        L_occ = (F.binary_cross_entropy_with_logits(occ_logit, TR["On"][bi], reduction="none") * (1 + 30 * flip)).mean()
        loss = L_pred + LAM_GATE * L_gate + L_occ
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 300 == 0:
            ent = -(att * (att + 1e-9).log()).sum(-1).mean().item()
            print(f"  step {step:4d} | pred {L_pred.item():.3f} | gate {L_gate.item():.3f} | occ {L_occ.item():.3f} | att-entropy {ent:.2f}/{np.log(CELLS):.2f}")
    torch.save({"v": v.state_dict(), "config": cfg, "n_held_eps": 260 - ntr, "locality": locality, "sharp": sharp}, save)
    print(f"saved {save}")
    evaluate(stride=stride, _m=m, _hd=hd_c, _reps=reps[ntr:], _yread=yread, _v=v, _cfg=cfg)


@torch.no_grad()
def evaluate(records_dir="data/records_sparse", stride=3, _m=None, _hd=None, _reps=None, _yread=None, _v=None, _cfg=None, locality=False):
    dev = get_device()
    if _m is None:
        _m, _cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
        reps = load_replays(records_dir, sparse=True, limit=260); _reps = reps[200:]
        _hd = build_cases(_reps, stride)
        path = "jepa/g2b_focus_loc.pt" if locality else SAVE
        sd = torch.load(path, map_location=dev); locality = sd.get("locality", locality)
        _v = FocusModel(_cfg["d_slot"], locality=locality).to(dev); _v.load_state_dict(sd["v"])
    _v.eval()
    Rball = fit_ball_readout(_m, load_records("data/records,data/records_rand", 20), dev, stride)
    HD = materialize(_hd, _reps, _m, dev, stride)
    for k in HD: HD[k] = HD[k].to(dev)
    nidx = torch.arange(HD["z1"].shape[0], device=dev)
    act = torch.zeros(HD["z1"].shape[0], dtype=torch.long, device=dev)
    Op = HD["O"].clone(); Og = HD["O"].clone()
    for rr in (HD["row"], (HD["row"] + 1).clamp(0, ROWS - 1)):
        Op[nidx, rr, HD["col"]] = 1.0; Og[nidx, rr, HD["col"]] = 0.0

    def gates(model, fixed):
        if fixed:
            pp = model.pred_ball(_m, HD["z0"], HD["z1"], Op, HD["bx"], HD["by"], act)
            pg = model.pred_ball(_m, HD["z0"], HD["z1"], Og, HD["bx"], HD["by"], act)
        else:
            pp = model.pred_ball(_m, HD["z0"], HD["z1"], Op, HD["bx"], HD["by"], act)
            pg = model.pred_ball(_m, HD["z0"], HD["z1"], Og, HD["bx"], HD["by"], act)
        y0 = Rball(HD["z1"][:, BALL_SLOT].cpu().numpy())[:, 1]
        vp = Rball(pp.cpu().numpy())[:, 1] - y0; vg = Rball(pg.cpu().numpy())[:, 1] - y0
        vy = HD["vy"].cpu().numpy()
        return np.sign(vp) != np.sign(vy), np.sign(vg) != np.sign(vy)

    # fixed-window reference (v2.1) on the SAME held-out cases
    v21 = V21(_cfg["d_slot"]).to(dev); v21.load_state_dict(torch.load("jepa/g2b_v2.1.pt", map_location=dev)["v2"]); v21.eval()
    rp_fx, rg_fx = gates(v21, True)
    rp_lr, rg_lr = gates(_v, False)
    pres = HD["present"].cpu().numpy() > 0.5
    speed = np.abs(HD["vy"].cpu().numpy()); fast = speed >= np.median(speed)

    # --- attention diagnostics (learned model) ---
    inj, att = _v.fa(HD["z0"], HD["z1"], HD["O"])        # inj (N,K,d), att (N,K,CELLS)
    att_b = att[:, BALL_SLOT]                             # ball-slot attention over cells
    ent = -(att_b * (att_b + 1e-9).log()).sum(-1).cpu().numpy()
    true_cell = (HD["row"] * COLS + HD["col"]).long()
    mass_true = att_b[nidx, true_cell].cpu().numpy()      # focus mass on the TRUE collision cell
    innorm = inj.norm(dim=-1).cpu().numpy()               # (N,K) injection magnitude per slot
    bx = HD["bx"]; by = HD["by"]
    inreg = in_brick_region(bx, by).cpu().numpy()
    # gate-1 localization (MEASURED): ball-slot inj in-region vs non-ball slots & ball out-of-region
    nonball = [k for k in range(att.shape[1]) if k != BALL_SLOT]
    loc_irrelevant = np.concatenate([innorm[:, nonball].ravel(), innorm[~inreg, BALL_SLOT]])
    loc_relevant = innorm[inreg, BALL_SLOT]
    leak = loc_irrelevant.mean() / (loc_relevant.mean() + 1e-9)
    # specialization-emerges: which slot's focus is most informative for brick events (present cases)?
    spec = innorm[pres].mean(0)                           # per-slot mean inj at present-bounce frames

    print("=" * 70)
    print(f"FOCAL ATTENTION — learned vs fixed-window v2.1 ({len(pres)} held-out cases)")
    print("=" * 70)
    def pb(r, msk): return np.mean(r[msk]) if msk.sum() else float("nan")
    print(f"  {'gate':<22}{'learned':>10}{'fixed v2.1':>12}")
    print(f"  {'present-bounce':<22}{pb(rp_lr,pres):>10.2f}{pb(rp_fx,pres):>12.2f}")
    print(f"  {'ghost (empty rev)':<22}{pb(rg_lr,~pres):>10.3f}{pb(rg_fx,~pres):>12.3f}")
    print(f"  {'present  SLOW':<22}{pb(rp_lr,pres&~fast):>10.2f}{pb(rp_fx,pres&~fast):>12.2f}")
    print(f"  {'present  FAST':<22}{pb(rp_lr,pres&fast):>10.2f}{pb(rp_fx,pres&fast):>12.2f}   <- upside probe (relevant cell >1 ahead)")
    print("-" * 70)
    print(f"  PRECHECK concentration: ball-slot attention entropy {ent.mean():.2f} / uniform {np.log(CELLS):.2f}  ({'CONCENTRATED' if ent.mean()<0.5*np.log(CELLS) else 'DIFFUSE'})")
    print(f"  FOCUS correctness: mass on TRUE collision cell {mass_true.mean():.2f} (base 1/48={1/CELLS:.3f})  -> {mass_true.mean()*CELLS:.0f}× base")
    print(f"  GATE-1 localization (MEASURED): irrelevant-inj / relevant-inj = {leak:.2f}  ({'LEARNED the region' if leak<0.3 else 'LEAKS (region prior was load-bearing)'})")
    print(f"  SPECIALIZATION (per-slot inj at present-bounce): " + " ".join(f"s{k}={spec[k]:.2f}" for k in range(len(spec))) + f"  -> argmax slot {int(np.argmax(spec))} (ball={BALL_SLOT})")
    print("=" * 70)
    os.makedirs("results", exist_ok=True)
    np.savez("results/focus_attention.npz", rp_lr=rp_lr, rg_lr=rg_lr, rp_fx=rp_fx, rg_fx=rg_fx,
             present=pres, fast=fast, entropy=ent, mass_true=mass_true, innorm=innorm,
             inreg=inreg, leak=leak, spec=spec, att_ball=att_b.cpu().numpy(),
             row=HD["row"].cpu().numpy(), col=HD["col"].cpu().numpy())
    print("-> results/focus_attention.npz")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true"); ap.add_argument("--eval", action="store_true")
    ap.add_argument("--steps", type=int, default=2500); ap.add_argument("--locality", action="store_true")
    ap.add_argument("--sharp", action="store_true")
    a = ap.parse_args()
    if a.train:
        train(steps=a.steps, locality=a.locality, sharp=a.sharp)
    elif a.eval:
        evaluate(locality=a.locality or a.sharp)
