"""
Combat build-10 GATE 2 — variable-count binding. The blob-MOT (combat_blob_mot) gives per-frame tracks with
STABLE ids; assign id→slot (a track holds its slot for life; a dead track frees it; a new track takes a free
slot) → per-frame positions + a PRESENT mask over a fixed slot budget. Train a variable_count EntityJEPA: absent
slots = learned e_∅, masked in attention + losses. UNTYPED — a slot holds whatever mover (tank or shell) the MOT
put there. Gate: does the model BIND the variable movers (tanks+shells decode above base) with empty slots inert?

    python -m portability.combat_vc            # train + gate
    python -m portability.combat_vc gate       # gate existing ckpt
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
import portability.combat_orientation_state as cos
import portability.combat_episodes as ce
from portability.combat_shells import AIM_CFG
from portability.combat_blob_mot import BlobMOT
from portability.combat_core import STACK, STRIDE, NSTEPS, NUM_ACTIONS

HERE = os.path.dirname(os.path.abspath(__file__)); CKPT = os.path.join(HERE, "entity_jepa_combat_vc.pt")
NS = 7   # slot budget: 2 tanks + up to ~5 shells (max concurrent was 5)


def _model_vc(dev):
    return EntityJEPA(num_slots=NS, d_slot=32, num_actions=NUM_ACTIONS, in_frames=STACK, use_decoder=True,
                      pred_window=2, conditional=True, n_dynamic=NS, motion_content=True, variable_count=True).to(dev)


def mot_to_slots(per_frame, ns=NS):
    """stable id→slot assignment over a fixed budget → positions (T,ns,2) in [-1,1], present (T,ns)."""
    T = len(per_frame); pos = np.zeros((T, ns, 2), np.float32); pres = np.zeros((T, ns), np.float32)
    slot_of = {}
    for t in range(T):
        active = {tid: p for (tid, p, _r) in per_frame[t]}
        for tid in list(slot_of):                                       # release dead tracks
            if tid not in active:
                del slot_of[tid]
        used = set(slot_of.values()); free = [s for s in range(ns) if s not in used]
        for tid, p in active.items():
            if tid not in slot_of:
                if not free:
                    continue                                            # overflow (budget full) — drop
                slot_of[tid] = free.pop(0)
            s = slot_of[tid]; pos[t, s] = [p[0] / 84 * 2 - 1, p[1] / 84 * 2 - 1]; pres[t, s] = 1.0
        if t > 0:                                                       # carry last pos for absent slots
            for s in range(ns):
                if pres[t, s] == 0:
                    pos[t, s] = pos[t - 1, s]
    return pos, pres


class VCDataset(Dataset):
    def __init__(self, n_eps=60, base=70000):
        self.frames, self.pos, self.pres, self.acts, self.index = [], [], [], [], []
        mot = BlobMOT(max_tracks=NS)
        for ep in range(n_eps):
            f, tanks, head, a, _ = ce.episode(base + ep, decorrelate=False, policy="aim")
            if len(f) < STACK + NSTEPS * STRIDE + 2:
                continue
            pos, pres = mot_to_slots(mot.track(f))
            ei = len(self.frames); self.frames.append(f); self.pos.append(pos); self.pres.append(pres); self.acts.append(a)
            for t in range(STACK, len(f) - 1 - NSTEPS * STRIDE):
                self.index.append((ei, t))
        av = np.mean([p.mean() * NS for p in self.pres])
        print(f"VC dataset: {len(self.index)} windows over {len(self.frames)} eps | mean movers/frame {av:.1f}/{NS}", flush=True)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        ep, t = self.index[i]; f = self.frames[ep]; fr = f.astype(np.float32) / 255.0
        obs = np.stack([np.stack([fr[max(0, t + j * STRIDE - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
                        for j in range(NSTEPS + 1)])                    # (L+1, STACK, 84,84)
        idx = [min(t + j * STRIDE, len(f) - 1) for j in range(NSTEPS + 1)]
        pos = self.pos[ep][idx]; pres = self.pres[ep][idx]; a = self.acts[ep]
        act = np.array([a[min(t + j * STRIDE, len(a) - 1)] for j in range(NSTEPS)], np.int64)
        return (torch.from_numpy(obs).float(), torch.from_numpy(pos).float(),
                torch.from_numpy(pres).float(), torch.from_numpy(act))


def _step_vc(m, opt, obs, pos, pres, act, lk):
    Lp1 = obs.shape[1]
    z = [m.bind_cond(obs[:, i], pos[:, i], present=pres[:, i]) for i in range(Lp1)]; d = z[0].shape[-1]
    pm = pres[:, 0] > 0.5                                               # present mask at t0 (B,K)
    allz = torch.stack(z, 1).detach()
    sig = (allz[:, 1:] - allz[:, :-1]).reshape(-1, d).std(0).clamp_min(1e-3)
    align = obs.new_zeros(()); wsum = obs.new_zeros(()); win = [z[0], z[1]]
    for i in range(2, Lp1):
        out = m.predictor(torch.stack(win, 1), act[:, i - 1], present=pres[:, i - 1]); zhat = win[-1] + out
        a_i = (((zhat - z[i].detach()) / sig) ** 2).mean(-1)           # (B,K)
        align = align + (a_i * pres[:, i]).sum(); wsum = wsum + pres[:, i].sum(); win = [win[1], zhat]
    align = align / wsum.clamp_min(1.0)
    recon = cos.motion_weighted_recon_loss(m.decoder(z[0])[0], obs[:, 0], lk["motion_weight"])
    pool = z[0][pm]                                                     # present slot-vectors only
    var = F.relu(lk["gamma"] - pool.std(0)).mean() if pool.shape[0] > 1 else obs.new_zeros(())
    cov = cos.covariance_loss(pool) if pool.shape[0] > 1 else obs.new_zeros(())
    total = lk["lam_inv"] * align + lk["lam_recon"] * recon + lk["lam_var"] * var + lk["lam_cov"] * cov
    opt.zero_grad(); total.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0); opt.step()
    return {"loss": total.item(), "align": align.item(), "ss": z[0].detach()[pm].std(0).mean().item()}


def train(steps=1200):
    dev = cos.get_device(); ds = VCDataset(); dl = DataLoader(ds, batch_size=32, shuffle=True, drop_last=True)
    m = _model_vc(dev); opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    lk = dict(lam_inv=25., lam_recon=50., lam_var=25., lam_cov=1., gamma=1., motion_weight=500.)
    m.train(); it = 0; t0 = time.time()
    while it < steps:
        for o, p, pr, a in dl:
            log = _step_vc(m, opt, o.to(dev), p.to(dev), pr.to(dev), a.to(dev), lk)
            if it % 200 == 0:
                print(f"  step {it} loss {log['loss']:.1f} align {log['align']:.2f} ss(present) {log['ss']:.3f} ({time.time()-t0:.0f}s)", flush=True)
            it += 1
            if it >= steps:
                break
    torch.save({"model": m.state_dict()}, CKPT); print(f"saved {CKPT} ({time.time()-t0:.0f}s)", flush=True)
    return m


def _ridge(X, Y, lam=10.0):
    A = np.hstack([X, np.ones((len(X), 1))]); return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Y)


@torch.no_grad()
def gate(n_eps=12, base=80000):
    dev = cos.get_device(); W, H = 200.0, 240.0
    m = _model_vc(dev); m.load_state_dict(torch.load(CKPT, map_location=dev)["model"]); m.eval()
    mot = BlobMOT(max_tracks=NS)
    Zp, PosP, Za = [], [], []
    for ep in range(n_eps):
        f, tanks, head, a, _ = ce.episode(base + ep, decorrelate=False, policy="aim")
        if len(f) < STACK + 3:
            continue
        fr = f.astype(np.float32) / 255.0; pos, pres = mot_to_slots(mot.track(f))
        for t in range(STACK, len(f) - 1):
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            Z = m.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(pos[t]).float()[None].to(dev),
                            present=torch.from_numpy(pres[t]).float()[None].to(dev))[0].cpu().numpy()
            for s in range(NS):
                if pres[t, s] > 0.5:
                    Zp.append(Z[s]); PosP.append([(pos[t, s, 0] + 1) / 2 * W, (pos[t, s, 1] + 1) / 2 * H])
                else:
                    Za.append(Z[s])
    Zp = np.array(Zp); PosP = np.array(PosP); Za = np.array(Za)
    n = len(Zp); cut = int(0.7 * n)
    ro = _ridge(Zp[:cut], PosP[:cut]); pred = np.hstack([Zp[cut:], np.ones((n - cut, 1))]) @ ro
    ss = ((PosP[cut:] - pred) ** 2).sum(); tot = ((PosP[cut:] - PosP[cut:].mean(0)) ** 2).sum()
    r2 = 1 - ss / tot
    err = np.median(np.hypot(pred[:, 0] - PosP[cut:, 0], pred[:, 1] - PosP[cut:, 1]))
    var_p = float(Zp.std(0).mean()); var_a = float(Za.std(0).mean()) if len(Za) else 0.0
    print("=" * 80)
    print(f"GATE 2 — variable-count binding ({len(Zp)} present / {len(Za)} empty slot-reads)")
    print("-" * 80)
    print(f"  mover POSITION decodable from the bound slot: R² {r2:+.2f}   median err {err:.1f}px  (base R²=0)")
    print(f"  present-slot variance {var_p:.3f}  vs  EMPTY-slot variance {var_a:.3f}  (empties should be ~constant)")
    print("-" * 80)
    ok = r2 > 0.3 and var_a < 0.3 * var_p
    print(f"  movers BOUND (R²>0.3) AND empties INERT (var≪present)? {'YES → Gate 3 (rollout/disappearance)' if ok else 'NO — tune'}")
    print("=" * 80)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "gate":
        gate()
    else:
        train(); gate()
