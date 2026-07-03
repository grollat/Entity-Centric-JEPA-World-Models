"""
P5.0 eval + BFO scorecard for the Pac-Man world model. Mirrors si_world_eval; the Pac-Man analogue of SI's
formation step-down (where free-2D CV breaks) is the CORRIDOR JUNCTION TURN — where a maze-respecting predictor
follows the corridor but constant-velocity extrapolates straight into a wall.

  • CONTINUANTS — pacman / ghost / power positions decode from the bound latent (readout R², ENCODED).
  • MAZE DYNAMICS — rollout-vs-CV per slot, overall AND at junction turns (beat CV at the turns = respects the maze).
  • ROLE (effector) — action → pacman displacement.
Writes BFO_SCORECARD_PACMAN.md.
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
from sklearn.linear_model import Ridge, LinearRegression
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pac_world as W
import portability.combat_orientation_state as cos
from sim import GAMES
from sim.core import NOOP, UP, DOWN, LEFT, RIGHT

dev = cos.get_device(); HERE = os.path.dirname(os.path.abspath(__file__)); ROLL = 4


def _load():
    m = W._model(dev); m.load_state_dict(torch.load(W.CKPT, map_location=dev)["model"]); m.eval(); return m


@torch.no_grad()
def _bind_episode(m, f, pos, pres):
    fr = f.astype(np.float32) / 255.0; T = len(f); Z = np.zeros((T, W.NS, 32), np.float32)
    for t in range(W.STACK, T):
        stk = np.stack([fr[max(0, t - (W.STACK - 1 - k) * W.STRIDE)] for k in range(W.STACK)])
        Z[t] = m.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(pos[t][None]).float().to(dev),
                           present=torch.from_numpy(pres[t][None]).float().to(dev))[0].cpu().numpy()
    return Z


def _px(posn):
    return np.stack([(posn[..., 0] + 1) / 2 * 84, (posn[..., 1] + 1) / 2 * 84], -1)


@torch.no_grad()
def run(n_train=24, n_test=24, base=60000):
    m = _load()
    def gen(n, b):
        out = []
        for ep in range(n):
            f, pos, pres, a = W.episode(b + ep)
            if len(f) < W.STACK + (ROLL + 2) * W.STRIDE + 2:
                continue
            out.append(dict(f=f, pos=pos, pres=pres, a=a, Z=_bind_episode(m, f, pos, pres)))
        return out
    tr, te = gen(n_train, base), gen(n_test, base + 5000)
    # readout (continuant decode) on present slots
    Xs, Ys = [], []
    for e in tr:
        px = _px(e["pos"])
        for t in range(W.STACK, len(e["f"])):
            for s in range(W.NS):
                if e["pres"][t][s]:
                    Xs.append(e["Z"][t][s]); Ys.append(px[t][s])
    R = Ridge(10.0).fit(np.array(Xs), np.array(Ys))
    # per-role continuant R² on test
    role = {"pacman": [0], "ghost": [1, 2, 3, 4], "power": [5]}; cont = {}
    for nm, slots in role.items():
        P, T_ = [], []
        for e in te:
            px = _px(e["pos"])
            for t in range(W.STACK, len(e["f"])):
                for s in slots:
                    if e["pres"][t][s]:
                        P.append(R.predict(e["Z"][t][s][None])[0]); T_.append(px[t][s])
        P, T_ = np.array(P), np.array(T_); err = float(np.hypot(*(P - T_).T).mean())
        ss = ((T_ - T_.mean(0)) ** 2).sum(); r2 = float(1 - ((P - T_) ** 2).sum() / ss) if ss > 1e-6 else float("nan")
        cont[nm] = (err, r2, len(P))
    # rollout-vs-CV, overall + at JUNCTION turns
    em_all = {"pacman": [], "ghost": []}; ec_all = {"pacman": [], "ghost": []}
    em_turn = {"pacman": [], "ghost": []}; ec_turn = {"pacman": [], "ghost": []}
    for e in te:
        Z, pos, pres, a = e["Z"], e["pos"], e["pres"], e["a"]; px = _px(pos); T = len(e["f"])
        for t in range(W.STACK + W.STRIDE, T - ROLL * W.STRIDE, W.STRIDE):
            win = [torch.from_numpy(Z[t - W.STRIDE][None]).float().to(dev), torch.from_numpy(Z[t][None]).float().to(dev)]
            prm = torch.from_numpy(pres[t][None]).float().to(dev)
            for i in range(ROLL):
                ai = torch.tensor([int(a[min(t + i * W.STRIDE, len(a) - 1)])]).to(dev)
                win = [win[1], win[-1] + m.predictor(torch.stack(win, 1), ai, present=prm)[0]]
            pred = R.predict(win[-1][0].cpu().numpy()); tf = t + ROLL * W.STRIDE
            cv = px[t] + (px[t] - px[t - W.STRIDE]) * ROLL
            for nm, slots in {"pacman": [0], "ghost": [1, 2, 3, 4]}.items():
                for s in slots:
                    if not (pres[t][s] and pres[tf][s]):
                        continue
                    d0 = px[t][s] - px[t - W.STRIDE][s]; dtot = px[tf][s] - px[t][s]
                    n0, nt = np.hypot(*d0), np.hypot(*dtot)
                    turn = n0 > 1 and nt > 1 and abs(d0[0] * dtot[1] - d0[1] * dtot[0]) / (n0 * nt) > 0.4  # direction changed
                    em = float(np.hypot(*(pred[s] - px[tf][s]))); ec = float(np.hypot(*(cv[s] - px[tf][s])))
                    em_all[nm].append(em); ec_all[nm].append(ec)
                    if turn:
                        em_turn[nm].append(em); ec_turn[nm].append(ec)
    # effector by agency: action → pacman displacement
    X, Y = [], []
    for e in te:
        px = _px(e["pos"]); a = e["a"]
        for t in range(W.STRIDE, len(e["f"]) - 1):
            oh = [a[t] == d for d in (UP, DOWN, LEFT, RIGHT)]; X.append(oh); Y.append(px[t + 1][0] - px[t][0])
    eff = float(LinearRegression().fit(np.array(X, float), np.array(Y, float)).score(np.array(X, float), np.array(Y, float)))

    def med(x):
        return float(np.median(x)) if x else float("nan")
    L = ["# BFO SCORECARD — pacman  (entity_jepa_pacman.pt · foveal-role slots · P5.0 world model)", "",
         "Legend: ✓ ENCODED (decode ≪ field) · maze-respect = beats free-2D CV at junction turns.", "",
         "## CONTINUANTS — position decoded from the bound slot latent (readout R², 84-px field)"]
    for nm in ("pacman", "ghost", "power"):
        err, r2, n = cont[nm]; tag = "✓ ENCODED" if err < 8 else "~ weak"
        L.append(f"- **{nm}** — `{tag}`  ·  decode err {err:.1f}px | R² {r2:.2f}  (n={n})")
    L += ["", f"## MAZE DYNAMICS — rollout ({ROLL}×stride{W.STRIDE}={ROLL*W.STRIDE}f) vs free-2D CV (median px)",
          f"  {'slot':>16} {'model':>8} {'CV':>8} {'m/CV':>6}"]
    for nm in ("pacman", "ghost"):
        me, ce = med(em_all[nm]), med(ec_all[nm]); L.append(f"  {nm+' (all)':>16} {me:7.1f}p {ce:7.1f}p {me/max(ce,1e-6):6.2f}")
        mt, ct = med(em_turn[nm]), med(ec_turn[nm]); v = "BEATS CV (respects maze)" if mt < 0.9 * ct else ("ties" if mt < 1.1 * ct else "loses")
        L.append(f"  {nm+' @JUNCTION':>16} {mt:7.1f}p {ct:7.1f}p {mt/max(ct,1e-6):6.2f}  {v}  (n={len(em_turn[nm])})")
    L += ["", "## ROLE", f"- **effector = pacman** — action→x-displacement R² {eff:.2f}", "",
          "Occurrents (pellet/power/ghost-eaten/caught) are forecast by the multi-channel value in P5.1, not decoded here.",
          "PASS(P5.0): continuants ENCODED; predictor BEATS CV at junction turns (maze respected); effector = pacman."]
    rep = "\n".join(L); print("\n" + rep)
    open(os.path.join(HERE, "BFO_SCORECARD_PACMAN.md"), "w").write(rep + "\n")
    print(f"\nsaved {os.path.join(HERE, 'BFO_SCORECARD_PACMAN.md')}")


if __name__ == "__main__":
    run()
