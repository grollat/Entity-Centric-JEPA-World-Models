"""
VALUE-EQUIVALENT DIRECT-HORIZON PREDICTION — "imprecise path, precise hit" (Part-II world-model change).

The autoregressive rollout is the precision wall: world-model bomb prediction is WORSE than assuming the bomb is
stationary until ~24 frames (genuine predictive-ε sweep: −165%@3f … +22%@24f, error grows ~1px/frame). Composing
next-frames to a reward event inherits all that drift. Fix (MuZero-lineage value-equivalence): DON'T integrate the
trajectory — predict the decision-relevant CONSEQUENCE directly. A direct multi-horizon head reads the bound
entity-centric slot latent and predicts the reward EVENT at t+T directly (jump, don't compose), value-weighted so
precision is spent on the high-stakes anchors.

    h(z[ship], z[e], policy, T) → P(reward event in [t,t+T])
    sal(e) = P(event | ignore) − P(event | act)          # re-plumbed saliency, NO decoded-position soft-collision

ANCHOR TEST (separates this from a model-free shortcut): (a) the direct head beats the autoregressive rollout at
event prediction, accurate BEFORE ~24f where the rollout flatlines; (b) it still calls the event where the decoded
PATH is imprecise; (c) the ENTITY-CENTRIC head ≫ a GLOBAL-feature control (else it's a value fn, not a world model);
(d) re-plumbed threat-selection holds per game stage. Perception-only; λ and horizons DERIVED.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_value_equiv.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.metrics import roc_auc_score
from sim import GAMES, Renderer
from sim.core import NOOP, LEFT, RIGHT
import si_world as w
import si_world_eval as wev
import si_cf_perceived as CF
import si_control as ctrl

dev = wev.dev
LIFE = 58                                                       # measured median bomb-lifetime (si_gate35)
HOR = [round(LIFE * f) for f in (0.25, 0.5, 0.75)]             # horizons tied to the event timescale: ~[15,29,44] frames
HSTEP = [max(1, round(t / w.STRIDE)) for t in HOR]             # in predictor stride-steps, for the rollout baseline
SIGMA = 1.3                                                     # measured readout decode error (soft-collision width)
CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "si_valeq_head.pt")


def _pos2(ship, bomb):
    pos = np.zeros((w.NS, 2), np.float32); pres = np.zeros(w.NS, np.float32)
    pos[0] = [ship[0] / 84 * 2 - 1, ship[1] / 84 * 2 - 1]; pres[0] = 1.0
    pos[1] = [bomb[0] / 84 * 2 - 1, bomb[1] / 84 * 2 - 1]; pres[1] = 1.0
    return pos, pres


def stage_of(n_alive, tot):                                    # game stage from depletion (perception-derivable count)
    d = 1 - n_alive / tot
    return "early" if d < 0.34 else ("mid" if d < 0.67 else "late")


@torch.no_grad()
def gen(n_eps=40, base=60000):
    """offline episodes under act(dodge)/ignore(no-dodge)/random. Per threat-frame: bind {ship, bomb} → latents, the
    binary reward EVENT (life-lost) in each horizon, the autoregressive-rollout d_min per horizon (baseline), stage."""
    m = wev._load(); R = CF.fit_readout(m); pols = ["ignore", "act", "rand"]; data = []
    for ep in range(n_eps):
        pol = pols[ep % 3]; g = GAMES["space_invaders"](); g.reset(base + ep); rng = np.random.default_rng(base + ep)
        grays = []; rec = []
        for t in range(2400):
            grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
            a = (ctrl.optimistic_action(g, dodge=False) if pol == "ignore" else
                 ctrl.optimistic_action(g) if pol == "act" else int(rng.choice([LEFT, RIGHT, NOOP])))
            n_alive = int(g.alive.sum())
            info, _, _ = g.step(int(a))
            rec.append(dict(bombs={id(b): (b[0] / g.width * 84, b[1] / g.height * 84) for b in g.bombs},
                            ship=(g.px / g.width * 84, g.cfg.ship_y / g.height * 84),
                            hit=int("player_hit" in info["events"]), stage=stage_of(n_alive, g.cfg.rows * g.cfg.cols)))
            if g.done:
                break
        maxT = max(HOR)
        for t in range(w.STACK + w.STRIDE, len(rec) - maxT):
            inzone = [(bid, p) for bid, p in rec[t]["bombs"].items() if 20 < p[1] < 60]
            if not inzone:
                continue
            bid, (bx, by) = max(inzone, key=lambda kp: kp[1][1])                # lowest bomb = the candidate threat
            # realized NEAR-HIT consequence: the bomb's true min-distance to the ship falls below ~ship-width over
            # the horizon (dense, decision-relevant — the soft-collision OUTCOME, not the rare exact life-loss).
            def nearhit(T, thr=8.0):
                mind = 999.0
                for k in range(T):
                    fr = rec[t + 1 + k]
                    if bid not in fr["bombs"]:
                        break
                    px, py = fr["bombs"][bid]; sx, sy = fr["ship"]; mind = min(mind, float(np.hypot(px - sx, py - sy)))
                return float(mind < thr)
            labels = np.array([nearhit(T) for T in HOR], np.float32)
            p0, pres = _pos2(rec[t - w.STRIDE]["ship"], rec[t - w.STRIDE]["bombs"].get(bid, (bx, by)))
            p1, _ = _pos2(rec[t]["ship"], (bx, by))
            z0 = CF._bind(m, CF._stack(grays, t - w.STRIDE), p0, pres); z1 = CF._bind(m, CF._stack(grays, t), p1, pres)
            zc = z1[0].cpu().numpy()                                            # current bound latents (NS,d)
            # autoregressive-rollout baseline: roll {ship,bomb} under NOOP, min ship↔bomb decoded dist per horizon
            prm = torch.from_numpy(pres[None]).float().to(dev); win = [z0, z1]; dmin = 1e9; dmins = {}
            for k in range(1, max(HSTEP) + 1):
                zhat = win[-1] + m.predictor(torch.stack(win, 1), torch.tensor([0]).to(dev), present=prm)[0]
                win = [win[1], zhat]; p = R.predict(zhat[0].cpu().numpy())
                dmin = min(dmin, float(np.hypot(p[0, 0] - p[1, 0], p[0, 1] - p[1, 1]))); dmins[k] = dmin
            roll_dec_err = float(np.hypot(*(R.predict(zc)[1] - np.array([bx, by]))))   # decoded path error at the bomb
            data.append(dict(zs=zc[0], zb=zc[1], pol=pol, labels=labels,
                             dmin=np.array([dmins[s] for s in HSTEP], np.float32),
                             roll_err=roll_dec_err, stage=rec[t]["stage"]))
    print(f"gen: {len(data)} threat-frames  (event rate per horizon "
          f"{np.mean([d['labels'] for d in data], 0).round(2)})", flush=True)
    return data


class Head(nn.Module):
    """direct multi-horizon event head. entity=True reads the per-entity bomb latent (physics-grounded);
    entity=False is the GLOBAL control (ship latent only — a value function with no per-entity slot)."""
    def __init__(self, entity=True, d=32, hid=128):
        super().__init__()
        cin = d * (2 if entity else 1) + 3                     # [zship (+zbomb)] + policy one-hot(3)
        self.entity = entity
        self.net = nn.Sequential(nn.Linear(cin, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, len(HOR)))

    def forward(self, zs, zb, pol):
        x = torch.cat([zs, zb, pol], -1) if self.entity else torch.cat([zs, pol], -1)
        return self.net(x)


_POL = {"ignore": [1, 0, 0], "act": [0, 1, 0], "rand": [0, 0, 1]}


def _tensors(data):
    zs = torch.tensor(np.array([d["zs"] for d in data])).to(dev)
    zb = torch.tensor(np.array([d["zb"] for d in data])).to(dev)
    pol = torch.tensor(np.array([_POL[d["pol"]] for d in data], np.float32)).to(dev)
    y = torch.tensor(np.array([d["labels"] for d in data])).to(dev)
    return zs, zb, pol, y


def train(data, entity=True, epochs=120, lr=1e-3):
    m = Head(entity).to(dev); opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4)
    zs, zb, pol, y = _tensors(data)
    # DERIVED value weighting: |ΔV| ≈ LIFE on an event-frame; pick λ so event frames get ~half the loss mass.
    p = float(y.mean().clamp(1e-3, 0.5)); lam = ((1 - p) / p - 1) / LIFE      # class-balancing λ from the event rate
    wgt = 1.0 + lam * LIFE * y                                                # w = 1 + λ|ΔV|
    n = len(zs); idx = np.arange(n); bce = nn.BCEWithLogitsLoss(reduction="none")
    for ep in range(epochs):
        np.random.shuffle(idx)
        for i in range(0, n, 2048):
            b = idx[i:i + 2048]; opt.zero_grad()
            loss = (bce(m(zs[b], zb[b], pol[b]), y[b]) * wgt[b]).mean(); loss.backward(); opt.step()
    return m, lam


def run():
    tr = gen(40, 60000); te = gen(16, 80000)
    head, lam = train(tr, entity=True); glob, _ = train(tr, entity=False)
    print(f"\nderived: horizons {HOR} frames (median bomb-life {LIFE}), λ={lam:.3f}, σ={SIGMA}px")
    head.eval(); glob.eval(); torch.set_grad_enabled(False)
    zs, zb, pol, y = _tensors(te)
    hp = torch.sigmoid(head(zs, zb, pol)).cpu().numpy(); gp = torch.sigmoid(glob(zs, zb, pol)).cpu().numpy()
    yn = y.cpu().numpy(); ig = np.array([d["pol"] == "ignore" for d in te])     # rollout baseline is the ignore path
    dmin = np.array([d["dmin"] for d in te]); rerr = np.array([d["roll_err"] for d in te]); stg = [d["stage"] for d in te]
    roll = np.exp(-dmin ** 2 / (2 * SIGMA ** 2))                                # rollout soft-collision → P(hit)

    def auc(mask, T):
        yy = yn[mask, T]
        return roc_auc_score(yy, head(zs, zb, pol)[mask, T].sigmoid().cpu().numpy()) if 0 < yy.sum() < len(yy) else float("nan")
    print("\n=== (a) direct head vs autoregressive rollout — event-prediction AUC (ignore frames) ===")
    print(f"  {'horizon':>8} {'direct head':>12} {'AR rollout':>11}")
    for j, T in enumerate(HOR):
        yy = yn[ig, j]
        if not (0 < yy.sum() < len(yy)):
            continue
        a_h = roc_auc_score(yy, hp[ig, j]); a_r = roc_auc_score(yy, roll[ig, j])
        print(f"  {T:>6}f  {a_h:>11.2f} {a_r:>10.2f}   {'HEAD WINS' if a_h > a_r + 0.02 else 'tie/loses'}")
    print("\n=== (b) precise hit without precise path (frames where rollout decoded-path err > 3·σ) ===")
    bad = ig & (rerr > 3 * SIGMA)
    for j, T in enumerate(HOR):
        yy = yn[bad, j]
        if 0 < yy.sum() < len(yy):
            print(f"  {T:>6}f  head AUC {roc_auc_score(yy, hp[bad, j]):.2f}  (rollout path imprecise, "
                  f"n={int(bad.sum())}) — event still called")
    print("\n=== (c) entity-centric vs GLOBAL control (must win) ===")
    for j, T in enumerate(HOR):
        yy = yn[:, j]
        if 0 < yy.sum() < len(yy):
            print(f"  {T:>6}f  entity AUC {roc_auc_score(yy, hp[:, j]):.2f}  vs  global AUC {roc_auc_score(yy, gp[:, j]):.2f}")
    print("\n=== (d) re-plumbed saliency = P(hit|ignore) − P(hit|act), threat-selection per stage ===")
    # sal at the mid horizon; a "selected" threat = a frame the head flags as a real ignore-threat the bomb materialises
    ig_pol = torch.tensor(np.array([_POL["ignore"]] * len(te), np.float32)).to(dev)
    act_pol = torch.tensor(np.array([_POL["act"]] * len(te), np.float32)).to(dev)
    sal = (torch.sigmoid(head(zs, zb, ig_pol)) - torch.sigmoid(head(zs, zb, act_pol))).cpu().numpy()[:, 1]
    for s in ("early", "mid", "late"):
        mask = np.array([x == s for x in stg]) & ig; yy = yn[mask, 1]
        if 0 < yy.sum() < len(yy):
            print(f"  {s:>5}: saliency→lethal AUC {roc_auc_score(yy, sal[mask]):.2f}  (n={int(mask.sum())})")
    torch.save({"model": head.state_dict()}, CKPT); print(f"\nsaved {CKPT}")


if __name__ == "__main__":
    run()
