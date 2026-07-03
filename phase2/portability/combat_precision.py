"""
Precision-ceiling DECOMPOSITION — localize WHERE the slot→position precision is lost (the project's oldest
blocker: 12–31px since phase 1). Bind the combat model at ORACLE (true) seed positions and decode position:

  (1) DETECTOR     median |MOT/detector seed − true|                  — perception error
  (2) READOUT      median |linear-decode(oracle-seeded slot) − true|  — can a PERFECT seed be decoded precisely?
  (3) READOUT-MLP  median |MLP-decode(oracle-seeded slot) − true|     — is the loss linearity (→ nonlinear fixes)?
  (4) END-TO-END   median |linear-decode(MOT-seeded slot) − true|     — the deployed number

Reading: if (2) ≈ (1) → readout is fine, precision = DETECTOR (attack perception). If (2) ≫ (1) → the binding/
readout LOSES position even from a perfect seed (attack the slot representation / readout). (3)<(2) ⇒ nonlinearity.

    python -m portability.combat_precision
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
import portability.combat_orientation_state as cos
import portability.combat_episodes as ce
from scipy.optimize import linear_sum_assignment
from portability.combat_core import STACK, STRIDE, N_DYNAMIC

POSE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "entity_jepa_combat_pose.pt")
W, H = 200.0, 240.0


def _ridge(X, Y, lam=10.0):
    A = np.hstack([X, np.ones((len(X), 1))]); return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Y)


def _mlp_fit(X, Y, Xte, dev, epochs=300):
    net = nn.Sequential(nn.Linear(X.shape[1], 128), nn.ReLU(), nn.Linear(128, 2)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt = torch.from_numpy(X).float().to(dev); Yt = torch.from_numpy(Y).float().to(dev)
    with torch.enable_grad():
        for _ in range(epochs):
            opt.zero_grad(); loss = ((net(Xt) - Yt) ** 2).mean(); loss.backward(); opt.step()
    with torch.no_grad():
        return net(torch.from_numpy(Xte).float().to(dev)).cpu().numpy()


@torch.no_grad()
def run(n_eps=20, base=90000):
    dev = cos.get_device(); seed = cos.cc._seed(dev)
    m = cos._model(dev); m.load_state_dict(torch.load(POSE, map_location=dev)["model"]); m.eval()
    Zo, Zm, TRUE, SEEDERR = [], [], [], []
    for ep in range(n_eps):
        f, tanks, head, a, _ = ce.episode(base + ep, decorrelate=True)            # roam, decorrelated (clean tanks)
        if len(f) < STACK + 3:
            continue
        fr = f.astype(np.float32) / 255.0
        sp = seed.seed_positions(fr, a, N_DYNAMIC)                                 # detector seed [-1,1]
        for t in range(STACK, len(f) - 1):
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            obs = torch.from_numpy(stk).float()[None].to(dev)
            ora = np.stack([tanks[t, e, :2] / np.array([W, H]) * 2 - 1 for e in range(N_DYNAMIC)])  # TRUE → [-1,1]
            zo = m.bind_cond(obs, torch.from_numpy(ora).float()[None].to(dev))[0].cpu().numpy()
            zm = m.bind_cond(obs, torch.from_numpy(sp[t]).float()[None].to(dev))[0].cpu().numpy()
            spx = np.stack([(sp[t, :, 0] + 1) / 2 * W, (sp[t, :, 1] + 1) / 2 * H], 1)        # (nd,2) seeds in px
            D = np.array([[np.hypot(spx[c, 0] - tanks[t, e, 0], spx[c, 1] - tanks[t, e, 1]) for e in range(N_DYNAMIC)]
                          for c in range(N_DYNAMIC)])
            ri, ci = linear_sum_assignment(D)                                                # best seed→tank match
            for e in range(N_DYNAMIC):
                Zo.append(zo[e]); Zm.append(zm[e]); TRUE.append(tanks[t, e, :2])
            for c, e in zip(ri, ci):
                SEEDERR.append(D[c, e])
    Zo, Zm, TRUE = np.array(Zo), np.array(Zm), np.array(TRUE); SEEDERR = np.array(SEEDERR)
    n = len(Zo); cut = int(0.7 * n)
    err = lambda P: float(np.median(np.hypot(P[:, 0] - TRUE[cut:, 0], P[:, 1] - TRUE[cut:, 1])))
    ro = _ridge(Zo[:cut], TRUE[:cut]); e_read = err(np.hstack([Zo[cut:], np.ones((n - cut, 1))]) @ ro)
    rm = _ridge(Zm[:cut], TRUE[:cut]); e_e2e = err(np.hstack([Zm[cut:], np.ones((n - cut, 1))]) @ rm)
    e_mlp = err(_mlp_fit(Zo[:cut], TRUE[:cut], Zo[cut:], dev))
    print("=" * 78)
    print(f"PRECISION DECOMPOSITION — combat tank position ({n} reads, field {int(W)}×{int(H)}px)")
    print("-" * 78)
    print(f"  (1) DETECTOR     seed vs true:                 {np.median(SEEDERR):5.1f}px")
    print(f"  (2) READOUT      linear-decode(ORACLE seed):   {e_read:5.1f}px   ← perfect seed, can we decode it?")
    print(f"  (3) READOUT-MLP  nonlinear-decode(oracle):     {e_mlp:5.1f}px   ← linearity gain")
    print(f"  (4) END-TO-END   linear-decode(detector seed): {e_e2e:5.1f}px   ← deployed")
    print("-" * 78)
    if e_read > 2 * np.median(SEEDERR):
        print("  → BINDING/READOUT loses position even from a perfect seed — the ceiling is the SLOT REPRESENTATION.")
    else:
        print("  → readout recovers a perfect seed — the ceiling is the DETECTOR (perception).")
    if e_mlp < 0.7 * e_read:
        print("  → a NONLINEAR readout helps materially (position is encoded nonlinearly).")
    print("=" * 78)


if __name__ == "__main__":
    run()
