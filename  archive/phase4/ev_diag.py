"""
Diagnostic (no training): what is the proposer's COVERAGE EVIDENCE at each SI entity type? Two failed retrains
showed magnitude-weighting lets the alien field dominate, and equal-weighting drops the tiny fast movers. To pick
the right per-region transform, measure the actual motion / chroma / combined evidence at ship/bullet/bomb/alien
cells — so the weighting is chosen from data, not guessed.
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import torch.nn.functional as F
_P0 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase0")
_P2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2")
sys.path.insert(0, _P0); sys.path.insert(0, _P2)
from sim import GAMES, Renderer, NOOP, FIRE, LEFT, RIGHT
from softcolor import render_soft
from train_proposer import _chan, GAP


def ev_grid(ch_t, ch_s, lum_t, lum_s):
    """reproduce the proposer's per-cell evidence exactly (21×21): motion (R5 mover-weight) ∪ chroma."""
    mw = np.abs(lum_t - lum_s); mw = 1.0 + 30.0 * mw / (mw.max() + 1e-6)
    mwd = F.avg_pool2d(torch.from_numpy(mw)[None, None].float(), 4).flatten(2).squeeze().numpy()   # (441,)
    chroma = np.abs(ch_t[1] - 0.5) + np.abs(ch_t[2] - 0.5)
    chd = F.avg_pool2d(torch.from_numpy(chroma)[None, None].float(), 4).flatten(2).squeeze().numpy()
    motion = np.maximum(mwd - 1.5, 0); chr_ev = 8.0 * np.maximum(chd - 0.05, 0)
    return motion, chr_ev, motion + chr_ev


def run(n_eps=8):
    acc = {}                                    # type -> list of (motion, chroma, total) at its cell
    for ep in range(n_eps):
        g = GAMES["space_invaders"](); g.reset(5000 + ep); rng = np.random.default_rng(ep)
        hist = []
        for t in range(70):
            rgb = render_soft(g, Renderer); ch, L = _chan(rgb, None)
            hist.append((ch, L / 255.0, g.info()["entities"]))
            g.step(int(rng.choice([LEFT, RIGHT, FIRE, NOOP, FIRE])))
            if g.done:
                break
        for t in range(GAP, len(hist)):
            ch_t, lum_t, ents = hist[t]; ch_s, lum_s, _ = hist[t - GAP]
            mot, chr_ev, tot = ev_grid(ch_t, ch_s, lum_t, lum_s)
            mot, chr_ev, tot = mot.reshape(21, 21), chr_ev.reshape(21, 21), tot.reshape(21, 21)
            mx = tot.max() + 1e-6
            for e in ents:
                cx = min(20, int(e.x / g.width * 84 // 4)); cy = min(20, int(e.y / g.height * 84 // 4))
                acc.setdefault(e.name, []).append((mot[cy, cx], chr_ev[cy, cx], tot[cy, cx], tot[cy, cx] / mx))
    print(f"\n=== SI COVERAGE-EVIDENCE per entity type ({n_eps} eps) ===")
    print(f"{'type':>7} {'n':>6}  {'motion':>8} {'chroma':>8} {'total':>8} {'norm(ev/max)':>13}")
    for nm in ("ship", "bullet", "bomb", "alien"):
        if nm not in acc:
            continue
        a = np.array(acc[nm])
        print(f"{nm:>7} {len(a):6d}  {a[:,0].mean():8.2f} {a[:,1].mean():8.2f} {a[:,2].mean():8.2f} "
              f"{a[:,3].mean():13.3f}  (norm p10={np.percentile(a[:,3],10):.3f} p90={np.percentile(a[:,3],90):.3f})")
    print("\nread: which signal (motion vs chroma) makes each mover salient, and where the field sits vs the "
          "continuants on the normalized scale — picks the weighting transform.")


if __name__ == "__main__":
    run()
