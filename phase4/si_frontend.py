"""
Stage-1 front-end measurement for Space Invaders — PER-ENTITY-TYPE coverage (the overall number hides the bomb).

The decision from Stage-1-headline is settled (formation = FIELD), so the metrics are:
  - ship / bullet / bomb = CONTINUANTS → must be covered (these are the BFO continuants the model tracks).
  - alien = FIELD → only a salient handful covered is EXPECTED and correct (NOT a failure); we report it as the
    salient-promotion fraction, not a coverage target.
Also runs the other three games for the no-regression gate (the proposer is one shared backbone).

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_frontend.py [proposer_ckpt]
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
_P0 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase0")
sys.path.insert(0, _P0)
import torch
import gate1
from gate1 import _collect, dev, PRES_THR
from proposer import Proposer


def _use_ckpt(ckpt):
    """point gate1's shared proposer loader at a specific checkpoint (default 'proposer.pt')."""
    path = ckpt if os.path.isabs(ckpt) else os.path.join(_P0, ckpt)

    def _load():
        m = Proposer(K=8, C=128, in_ch=4).to(dev)
        m.load_state_dict(torch.load(path, map_location=dev)["model"]); m.eval(); return m
    gate1._load_proposer = _load


def coverage_by_type(eps, name, tol):
    """coverage split by entity NAME, plus overall spurious rate. Returns dict type→coverage%."""
    types = {}
    spur = sp_tot = 0
    for ep in eps:
        for t in range(len(ep["trues"])):
            dets = ep["det"][t][ep["pres"][t] > PRES_THR]
            for nm, tx, ty in ep["trues"][t]:
                d = types.setdefault(nm, [0, 0])                     # [hit, total]
                d[1] += 1
                if len(dets) and float(np.min(np.hypot(dets[:, 0] - tx, dets[:, 1] - ty))) < tol:
                    d[0] += 1
            for dx, dy in dets:
                sp_tot += 1
                if all(np.hypot(dx - tx, dy - ty) >= tol for _, tx, ty in ep["trues"][t]):
                    spur += 1
    print(f"  [{name} @{tol}px]  spurious {100*spur/max(sp_tot,1):.0f}%")
    out = {}
    for nm, (h, tt) in sorted(types.items()):
        out[nm] = 100 * h / max(tt, 1)
        tag = "FIELD (salient-promotion, low is OK)" if nm == "alien" else "continuant → must cover"
        print(f"    {nm:>7}: {out[nm]:3.0f}%  ({tt:5d} entity-frames)   {tag}")
    return out


@torch.no_grad()
def collect_play(ckpt, n_eps=12, base=5000):
    """coverage under ACTIVE PLAY (the dodging policy) — the ship moves like it does in real use, so motion makes it
    detectable. Random-action data leaves the ship static ~50% of frames (no motion, and at val 255 no chroma)."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
    from sim import GAMES, Renderer
    from softcolor import render_soft
    from train_proposer import _chan
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from field_precheck import dodge_policy
    _use_ckpt(ckpt); prop = gate1._load_proposer()
    from gate1 import _entities_true
    out = []
    for ep in range(n_eps):
        g = GAMES["space_invaders"](); g.reset(base + ep); soft, trues = [], []; Lprev = None
        for t in range(120):
            rgb = render_soft(g, Renderer); ch, L = _chan(rgb, Lprev); Lprev = L
            soft.append(ch); trues.append(_entities_true(g, g.info()))
            g.step(int(dodge_policy(g)))
            if g.done:
                g.reset(base + 9000 + ep * 50 + t)
        soft = np.array(soft, np.float32)
        kp, pres, _, _ = prop.detect(torch.from_numpy(soft).to(dev))
        out.append(dict(det=((kp.cpu().numpy() + 1) / 2 * 84), pres=pres.cpu().numpy(), trues=trues))
    return out


def run(ckpt="proposer.pt"):
    _use_ckpt(ckpt)                                              # point the shared loader at the requested checkpoint
    print("=" * 84)
    print(f"SPACE INVADERS front-end coverage  (proposer = {ckpt})")
    print("-" * 84)
    si = _collect("space_invaders", 12, 5000)
    cov = coverage_by_type(si, "space_invaders", 6)
    print("-" * 84)
    print("NO-REGRESSION (other games, same checkpoint):")
    for gm, base, n, tol in [("combat", 50000, 8, 8), ("pong", 200, 6, 6), ("breakout", 300, 6, 6)]:
        eps = _collect(gm, n, base)
        gate1.coverage(eps, gm, tol)
    print("=" * 84)
    return cov


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "proposer.pt")
