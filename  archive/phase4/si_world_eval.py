"""
PHASE 4 Stage 2 — Part C eval: ROLLOUT-vs-CV per slot type (Gate 2 dynamics).

Bind the foveated slots, fit a linear slot→position readout, roll the relational predictor forward ROLL stride-
steps, and compare its position error to a constant-velocity baseline — per slot TYPE (ship / bomb / bullet /
alien). The alien slots test the formation collective motion (lockstep translate + step-down); the bomb/bullet
test the projectile dynamics. A predictor that BEATS CV on the aliens (which step-down / reverse, where CV's
straight-line extrapolation breaks) is the dynamics result vs Breakout's static field.
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.linear_model import Ridge
import si_world as w
import portability.combat_orientation_state as cos

dev = cos.get_device()
ROLL = 4
W, H = 200.0, 240.0


def _load():
    m = w._model(dev); m.load_state_dict(torch.load(w.CKPT, map_location=dev)["model"]); m.eval(); return m


@torch.no_grad()
def _bind_episode(m, f, pos, pres):
    fr = f.astype(np.float32) / 255.0; T = len(f); Z = np.zeros((T, w.NS, 32), np.float32)
    for t in range(w.STACK, T):
        stk = np.stack([fr[max(0, t - (w.STACK - 1 - k) * w.STRIDE)] for k in range(w.STACK)])
        Z[t] = m.bind_cond(torch.from_numpy(stk).float()[None].to(dev),
                           torch.from_numpy(pos[t][None]).float().to(dev),
                           present=torch.from_numpy(pres[t][None]).float().to(dev))[0].cpu().numpy()
    return Z


def _px(posn):
    """slot positions [-1,1] → px (84-space, matching the readout target)."""
    return np.stack([(posn[..., 0] + 1) / 2 * 84, (posn[..., 1] + 1) / 2 * 84], -1)


@torch.no_grad()
def run(n_train=24, n_test=24, base=60000):
    m = _load()
    def gen(n, b):
        out = []
        for ep in range(n):
            f, pos, pres, a = w.episode(b + ep)
            if len(f) < w.STACK + (ROLL + 2) * w.STRIDE + 2:
                continue
            out.append(dict(f=f, pos=pos, pres=pres, a=a, Z=_bind_episode(m, f, pos, pres)))
        return out
    tr, te = gen(n_train, base), gen(n_test, base + 5000)
    # fit a linear slot→position readout on present slots (train split)
    Xs, Ys = [], []
    for e in tr:
        px = _px(e["pos"])
        for t in range(w.STACK, len(e["f"])):
            for s in range(w.NS):
                if e["pres"][t][s]:
                    Xs.append(e["Z"][t][s]); Ys.append(px[t][s])
    R = Ridge(10.0).fit(np.array(Xs), np.array(Ys))
    print(f"readout fit on {len(Xs)} slot-frames (train R² {R.score(np.array(Xs), np.array(Ys)):.2f})")

    err_m = {nm: [] for nm in ("ship", "bomb", "bullet", "alien")}
    err_cv = {nm: [] for nm in ("ship", "bomb", "bullet", "alien")}
    step_m, step_cv = [], []                                              # alien error specifically AT a step-down
    for e in te:
        Z, pos, pres, a = e["Z"], e["pos"], e["pres"], e["a"]; px = _px(pos); T = len(e["f"])
        # formation reversals: the lowest-alien slot's x-direction flips (CV extrapolates straight through → breaks)
        rev = np.zeros(T, bool)
        for t in range(w.STRIDE, T - w.STRIDE):
            if pres[t - w.STRIDE][3] and pres[t][3] and pres[t + w.STRIDE][3]:
                d0 = px[t][3, 0] - px[t - w.STRIDE][3, 0]; d1 = px[t + w.STRIDE][3, 0] - px[t][3, 0]
                if d0 * d1 < -1e-6:
                    rev[t] = True
        for t in range(w.STACK + w.STRIDE, T - ROLL * w.STRIDE, w.STRIDE):
            win = [torch.from_numpy(Z[t - w.STRIDE][None]).float().to(dev),
                   torch.from_numpy(Z[t][None]).float().to(dev)]
            prm = torch.from_numpy(pres[t][None]).float().to(dev)
            for i in range(ROLL):
                ai = torch.tensor([int(a[min(t + i * w.STRIDE, len(a) - 1)])]).to(dev)
                zhat = win[-1] + m.predictor(torch.stack(win, 1), ai, present=prm)[0]
                win = [win[1], zhat]
            pred = R.predict(win[-1][0].cpu().numpy())                   # (NS,2) px
            tf = t + ROLL * w.STRIDE
            cv = px[t] + (px[t] - px[t - w.STRIDE]) * ROLL               # constant-velocity extrapolation
            is_rev = rev[t:tf + 1].any()                                  # a formation step-down inside the horizon
            for s in range(w.NS):
                if pres[t][s] and pres[tf][s]:
                    nm = w.NAMES[s]; em = float(np.hypot(*(pred[s] - px[tf][s]))); ec = float(np.hypot(*(cv[s] - px[tf][s])))
                    err_m[nm].append(em); err_cv[nm].append(ec)
                    if nm == "alien" and is_rev:
                        step_m.append(em); step_cv.append(ec)
    print(f"\n=== ROLLOUT-vs-CV  (horizon {ROLL}×stride{w.STRIDE} = {ROLL*w.STRIDE} frames; median px in 84-space) ===")
    print(f"{'slot':>16} {'n':>6} {'model err':>11} {'CV err':>9} {'model/CV':>9}  verdict")

    def _row(label, em, ec):
        if not em:
            return
        me, cv = np.median(em), np.median(ec); ratio = me / max(cv, 1e-6)
        v = "BEATS CV" if ratio < 0.9 else ("ties CV" if ratio < 1.1 else "loses CV")
        print(f"{label:>16} {len(em):6d} {me:9.1f}px {cv:7.1f}px {ratio:8.2f}  {v}")
    for nm in ("ship", "bomb", "bullet", "alien"):
        _row(nm + " (all)", err_m[nm], err_cv[nm])
    _row("alien @STEP-DOWN", step_m, step_cv)                            # the formation-step test (where CV breaks)
    print("\nnote: bomb/alien (all) are CV-dominated because over 12 frames they're predominantly straight-line/"
          "constant-velocity; the formation-step row isolates the reversal events where CV extrapolates through "
          "the turn and the predictor's value shows.")


if __name__ == "__main__":
    run()
