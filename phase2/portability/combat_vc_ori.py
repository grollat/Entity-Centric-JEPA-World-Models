"""
UNIFIED shooting model (grollat: "put back the orientation head — critical component"). One EntityJEPA with BOTH
  • variable_count=True : the Gate-2 shell binder (7-slot budget + present mask + learned e_∅) — binds tanks AND
    the variable shell population.
  • ori_head=True       : the build-7 direct action→Δo head — rotation-onset anticipation (the heading the planner
    aims with), which the plain VC model dropped (BFO heading R²≈0).
The relational predictor / binder train as in combat_vc (masked VC binding); the orientation head adds the build-7
loss, with the proto-object pixel orientation read + soft player belief taken at the TWO TANK SLOTS (blob-MOT slots
0,1 — tanks are present from frame 0 so they take the lowest slots; shells get zero ori / zero route ⇒ no ori loss).
Both flags are default-off in EntityJEPA ⇒ phase-1 bit-identical (run combat_head_regression after).

    python -m portability.combat_vc_ori            # train + save
    python -m portability.combat_vc_ori eval       # quick onset/aggregate Δo cosine + VC binding R²
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.models import EntityJEPA
from sim import CombatCore, Renderer
from sim.combat import CombatConfig
import portability.combat_episodes as ce
import portability.combat_orientation_state as cos
from portability.combat_vc import mot_to_slots, NS
from portability.combat_blob_mot import BlobMOT
from portability.combat_agency_endtoend import belief_and_ori
from portability.combat_redundancy import RES
from portability.combat_core import STACK, STRIDE, NSTEPS, NUM_ACTIONS

HERE = os.path.dirname(os.path.abspath(__file__)); CKPT = os.path.join(HERE, "entity_jepa_combat_vc_ori.pt")
AIM = lambda: CombatConfig(opp_fire_every=18, opp_fire_cone=0.25)        # matches ce.episode(policy="aim")


def _model(dev):
    return EntityJEPA(num_slots=NS, d_slot=32, num_actions=NUM_ACTIONS, in_frames=STACK, use_decoder=True,
                      pred_window=2, conditional=True, n_dynamic=NS, motion_content=True,
                      variable_count=True, ori_head=True).to(dev)


def _render2x_aim(seed, acts):
    """2× render of the SAME aim-policy episode (config-matched so the high-res frames align with the recorded
    actions — _render2x uses the canonical config and would desync the opponent)."""
    g = CombatCore(AIM()); g.reset(int(seed)); r = Renderer(g, RES, RES, grayscale=True); out = []
    for a in acts:
        out.append(r.render().copy()); g.step(int(a))
    return np.array(out, np.uint8)


class VCOriDataset(Dataset):
    def __init__(self, n_eps=60, base=70000):
        self.frames, self.pos, self.pres, self.acts, self.route, self.ori, self.index = [], [], [], [], [], [], []
        mot = BlobMOT(max_tracks=NS)
        for ep in range(n_eps):
            f, tanks, head, a, _ = ce.episode(base + ep, policy="aim")
            if len(f) < STACK + NSTEPS * STRIDE + 2:
                continue
            pos, pres = mot_to_slots(mot.track(f), ns=NS)
            g2 = _render2x_aim(base + ep, a)
            _, ori2, P = belief_and_ori(pos[:, :2], g2, a)              # proto ori + belief at the 2 tank slots
            T = len(f); ori7 = np.zeros((T, NS, 2), np.float32); route7 = np.zeros((T, NS), np.float32)
            n = min(T, len(ori2)); ori7[:n, :2] = ori2[:n]; route7[:n, :2] = P[:n]
            ei = len(self.frames)
            self.frames.append(f); self.pos.append(pos); self.pres.append(pres); self.acts.append(a)
            self.ori.append(ori7); self.route.append(route7)
            for t in range(STACK, len(f) - 1 - NSTEPS * STRIDE):
                self.index.append((ei, t))
        av = np.mean([p.mean() * NS for p in self.pres])
        print(f"VC-ori dataset: {len(self.index)} windows over {len(self.frames)} eps | mean movers {av:.1f}/{NS}", flush=True)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        ep, t = self.index[i]; f = self.frames[ep]; fr = f.astype(np.float32) / 255.0
        obs = np.stack([np.stack([fr[max(0, t + j * STRIDE - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
                        for j in range(NSTEPS + 1)])
        idx = [min(t + j * STRIDE, len(f) - 1) for j in range(NSTEPS + 1)]
        a = self.acts[ep]; act = np.array([a[min(t + j * STRIDE, len(a) - 1)] for j in range(NSTEPS)], np.int64)
        return (torch.from_numpy(obs).float(), torch.from_numpy(self.pos[ep][idx]).float(),
                torch.from_numpy(self.pres[ep][idx]).float(), torch.from_numpy(act),
                torch.from_numpy(self.route[ep][idx]).float(), torch.from_numpy(self.ori[ep][idx]).float())


def _step(m, opt, obs, pos, pres, act, route, ori, lk, beta_o=20.0):
    Lp1 = obs.shape[1]
    # NOTE: do NOT inject ori into the slot (build-4 pose-state) — it perturbs the tank slots and degrades their
    # position binding (verify: tank R² −0.23). The build-7 head reads PIXEL ori directly in predict_ori, so the
    # slot stays clean for position; the head is unaffected (its gradient never flows through the slot).
    z = [m.bind_cond(obs[:, i], pos[:, i], present=pres[:, i]) for i in range(Lp1)]
    d = z[0].shape[-1]; pm = pres[:, 0] > 0.5
    allz = torch.stack(z, 1).detach(); sig = (allz[:, 1:] - allz[:, :-1]).reshape(-1, d).std(0).clamp_min(1e-3)
    # --- VC scene binding (masked predictor, present-weighted) ---
    align = obs.new_zeros(()); wsum = obs.new_zeros(()); win = [z[0], z[1]]
    for i in range(2, Lp1):
        out = m.predictor(torch.stack(win, 1), act[:, i - 1], present=pres[:, i - 1]); zhat = win[-1] + out
        a_i = (((zhat - z[i].detach()) / sig) ** 2).mean(-1)
        align = align + (a_i * pres[:, i]).sum(); wsum = wsum + pres[:, i].sum(); win = [win[1], zhat]
    align = align / wsum.clamp_min(1.0)
    # --- build-7 orientation head (route-gated, onset-weighted), at the tank slots ---
    sig_o = torch.stack([ori[:, i, :2] - ori[:, i - 1, :2] for i in range(1, Lp1)], 1).reshape(-1, 2).std(0).clamp_min(1e-3)
    oloss = obs.new_zeros(()); own = obs.new_zeros(())
    for i in range(1, Lp1):
        do_prev = (ori[:, i - 1] - ori[:, i - 2]).detach() if i >= 2 else None
        pred_do = m.predict_ori(ori[:, i - 1], act[:, i - 1], route=route[:, i - 1], do_prev=do_prev)
        tgt = (ori[:, i] - ori[:, i - 1]).detach()
        accel = (tgt - (ori[:, i - 1] - ori[:, i - 2])).norm(dim=-1) if i >= 2 else tgt.new_zeros(tgt.shape[:-1])
        w = route[:, i - 1].clamp(0., 1.) * (1.0 + beta_o * accel)
        se = (((pred_do - tgt) / sig_o) ** 2).sum(-1)
        oloss = oloss + (w * se).sum(); own = own + w.sum()
    oloss = oloss / own.clamp_min(1.0)
    recon = cos.motion_weighted_recon_loss(m.decoder(z[0])[0], obs[:, 0], lk["motion_weight"])
    pool = z[0][pm]
    var = F.relu(lk["gamma"] - pool.std(0)).mean() if pool.shape[0] > 1 else obs.new_zeros(())
    cov = cos.covariance_loss(pool) if pool.shape[0] > 1 else obs.new_zeros(())
    total = (lk["lam_inv"] * align + lk["lam_recon"] * recon + lk["lam_var"] * var + lk["lam_cov"] * cov
             + lk["lam_ori"] * oloss)
    opt.zero_grad(); total.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0); opt.step()
    return {"loss": total.item(), "align": align.item(), "ori": oloss.item()}


def train(steps=1500):
    dev = cos.get_device(); ds = VCOriDataset(); dl = DataLoader(ds, batch_size=32, shuffle=True, drop_last=True)
    m = _model(dev); opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    lk = dict(lam_inv=25., lam_recon=50., lam_var=25., lam_cov=1., gamma=1., motion_weight=500., lam_ori=25.)
    m.train(); it = 0; t0 = time.time()
    while it < steps:
        for o, p, pr, a, rt, oi in dl:
            log = _step(m, opt, o.to(dev), p.to(dev), pr.to(dev), a.to(dev), rt.to(dev), oi.to(dev), lk)
            if it % 200 == 0:
                print(f"  step {it} loss {log['loss']:.1f} align {log['align']:.2f} ori {log['ori']:.3f} ({time.time()-t0:.0f}s)", flush=True)
            it += 1
            if it >= steps:
                break
    torch.save({"model": m.state_dict()}, CKPT); print(f"saved {CKPT} ({time.time()-t0:.0f}s)", flush=True)
    return m


if __name__ == "__main__":
    dev = cos.get_device()
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        m = _model(dev); m.load_state_dict(torch.load(CKPT, map_location=dev)["model"]); m.eval()
    else:
        m = train()
    print("done")
