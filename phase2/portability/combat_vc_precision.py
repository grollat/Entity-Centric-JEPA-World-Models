"""
VC-model precision diagnostic — localize the 1.8px(pose) → 24.7px(VC Gate-2) gap, and split SHELL vs TANK.
  ORACLE-VC : bind the VC model at TRUE mover positions → decode. ~2px ⇒ VC representation clean (24px is just
              MOT-seed noise → fix the DETECTOR); ~24px ⇒ the variable-count machinery degrades position.
  MOT-VC    : bind at the blob-MOT positions → decode vs matched true (the deployed pipeline).
  DETECTOR  : blob-MOT match distance to true, split tank/shell.
Split by type because a HIT is shell-vs-tank and the blob-MOT gets shells to ~6px — the hit-relevant entity may
already be precise even though the aggregate is 24px (tank-inflated).

    python -m portability.combat_vc_precision
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from sim import CombatCore
import portability.combat_orientation_state as cos
import portability.combat_episodes as ce
from portability.combat_shells import AIM_CFG
from portability.combat_blob_mot import BlobMOT
from portability.combat_vc import _model_vc, mot_to_slots, NS, CKPT
from portability.combat_core import STACK, STRIDE

W, H = 200.0, 240.0


def _ridge(X, Y, lam=10.0):
    A = np.hstack([X, np.ones((len(X), 1))]); return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Y)


def _err(Z, T, ty, lab):
    Z, T, ty = np.array(Z), np.array(T), np.array(ty)
    n = len(Z); cut = int(0.7 * n); ro = _ridge(Z[:cut], T[:cut])
    P = np.hstack([Z[cut:], np.ones((n - cut, 1))]) @ ro; tt = ty[cut:]; d = np.hypot(P[:, 0] - T[cut:, 0], P[:, 1] - T[cut:, 1])
    mt = np.median(d[tt == "t"]) if (tt == "t").any() else np.nan
    ms = np.median(d[tt == "s"]) if (tt == "s").any() else np.nan
    print(f"  {lab:11s} decode err:  ALL {np.median(d):5.1f}px   TANK {mt:5.1f}px   SHELL {ms:5.1f}px   (n={n})")


@torch.no_grad()
def run(n_eps=18, base=92000):
    dev = cos.get_device()
    m = _model_vc(dev); m.load_state_dict(torch.load(CKPT, map_location=dev)["model"]); m.eval()
    mot = BlobMOT(max_tracks=NS)
    OZ, OT, Oty, MZ, MT, Mty, SEt, SEs = [], [], [], [], [], [], [], []
    for ep in range(n_eps):
        f, tanks, head, a, _ = ce.episode(base + ep, decorrelate=False, policy="aim")
        if len(f) < STACK + 3:
            continue
        fr = f.astype(np.float32) / 255.0
        g = CombatCore(AIM_CFG()); g.reset(base + ep); shells_t = []
        for t in range(len(a)):
            shells_t.append([(q["x"], q["y"]) for q in g.shells]); g.step(int(a[t]))
        posM, presM = mot_to_slots(mot.track(f))
        for t in range(STACK, len(f) - 1):
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            obs = torch.from_numpy(stk).float()[None].to(dev)
            true = [(np.array(tanks[t, 0, :2]), "t"), (np.array(tanks[t, 1, :2]), "t")] + \
                   [(np.array(p), "s") for p in (shells_t[t] if t < len(shells_t) else [])]
            # ---- ORACLE: seed VC at true mover positions ----
            mv = true[:NS]; po = np.zeros((NS, 2), np.float32); pr = np.zeros(NS, np.float32)
            for i, (p, _ty) in enumerate(mv):
                po[i] = [p[0] / W * 2 - 1, p[1] / H * 2 - 1]; pr[i] = 1.0
            Zo = m.bind_cond(obs, torch.from_numpy(po).float()[None].to(dev), present=torch.from_numpy(pr).float()[None].to(dev))[0].cpu().numpy()
            for i, (p, ty) in enumerate(mv):
                OZ.append(Zo[i]); OT.append(p); Oty.append(ty)
            # ---- MOT: seed VC at blob-MOT positions, match to nearest true ----
            Zm = m.bind_cond(obs, torch.from_numpy(posM[t]).float()[None].to(dev), present=torch.from_numpy(presM[t]).float()[None].to(dev))[0].cpu().numpy()
            for s in range(NS):
                if presM[t, s] < 0.5:
                    continue
                sx, sy = (posM[t, s, 0] + 1) / 2 * W, (posM[t, s, 1] + 1) / 2 * H
                dd = [(np.hypot(sx - p[0], sy - p[1]), p, ty) for p, ty in true]
                d0, p0, ty0 = min(dd, key=lambda x: x[0])
                if d0 < 20:
                    MZ.append(Zm[s]); MT.append(p0); Mty.append(ty0)
                    (SEt if ty0 == "t" else SEs).append(d0)
    print("=" * 84)
    print(f"VC PRECISION DIAGNOSTIC — pose model readout was 1.8px (oracle); is the VC pipeline lossy?")
    print("-" * 84)
    print(f"  DETECTOR (blob-MOT match-to-true):   TANK {np.median(SEt):5.1f}px   SHELL {np.median(SEs):5.1f}px")
    _err(OZ, OT, Oty, "ORACLE-VC")
    _err(MZ, MT, Mty, "MOT-VC")
    print("-" * 84)
    oz = _ridge(np.array(OZ)[:int(0.7 * len(OZ))], np.array(OT)[:int(0.7 * len(OT))])
    Po = np.hstack([np.array(OZ)[int(0.7 * len(OZ)):], np.ones((len(OZ) - int(0.7 * len(OZ)), 1))]) @ oz
    e_or = np.median(np.hypot(Po[:, 0] - np.array(OT)[int(0.7 * len(OT)):, 0], Po[:, 1] - np.array(OT)[int(0.7 * len(OT)):, 1]))
    print("  → " + ("VC representation is CLEAN — 24px = MOT-seed noise → fix the DETECTOR" if e_or < 8 else
                    "VC representation DEGRADES position even from a perfect seed → fix the VC binding/training"))
    print("=" * 84)


if __name__ == "__main__":
    run()
