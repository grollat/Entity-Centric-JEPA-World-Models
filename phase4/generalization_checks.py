"""
Two cheap "did SI-tuning cost generalization?" checks before Stage 2:

(a) ANTI-SCAFFOLD — does SI detection survive WITHOUT the hand-assigned distinct colours? Re-measure SI coverage
    under play with (i) all entities forced to ONE hue (colour no longer distinguishes them) and (ii) a chroma-free
    grayscale→M1 input (no colour at all). If the MOVERS hold, detection rides on motion, not the hand-picked hues.
(b) NO-REGRESSION — did the new motion-dominant coverage recipe (proposer_si.pt) genuinely hold Pong/Breakout/
    Combat vs the original proposer.pt? Side-by-side coverage.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/generalization_checks.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
_P0 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase0")
_P2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2")
sys.path.insert(0, _P0); sys.path.insert(0, _P2); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate1, softcolor
from sim import GAMES, Renderer
from softcolor import render_soft
from train_proposer import _chan
from field_precheck import dodge_policy
from si_frontend import _use_ckpt, coverage_by_type
from gate1 import _entities_true, dev


@torch.no_grad()
def _play_coverage(ckpt, render_fn, n_eps=12, base=5000, tol=6, tag=""):
    _use_ckpt(ckpt); prop = gate1._load_proposer(); out = []
    for ep in range(n_eps):
        g = GAMES["space_invaders"](); g.reset(base + ep); soft, trues = [], []; Lprev = None
        for t in range(120):
            ch, L = render_fn(g, Lprev); Lprev = L
            soft.append(ch); trues.append(_entities_true(g, g.info()))
            g.step(int(dodge_policy(g)))
            if g.done:
                g.reset(base + 9000 + ep * 50 + t)
        kp, pres, _, _ = prop.detect(torch.from_numpy(np.array(soft, np.float32)).to(dev))
        out.append(dict(det=((kp.cpu().numpy() + 1) / 2 * 84), pres=pres.cpu().numpy(), trues=trues))
    print(f"\n-- {tag} --")
    return coverage_by_type(out, f"SI play [{tag}]", tol)


def _render_colored(g, Lprev):
    return _chan(render_soft(g, Renderer), Lprev)


def _render_uniform(g, Lprev):
    return _chan(render_soft(g, Renderer), Lprev)        # GAME_HUES patched to one hue by caller


def _render_gray(g, Lprev):
    gray = Renderer(g, 84, 84, grayscale=True).render().astype(np.float32)   # native appearance (no soft colour)
    rgb = np.stack([gray, gray, gray], -1)               # chroma-free RGB → M1 RG=BY=0
    return _chan(rgb, Lprev)


def check_a(ckpt="proposer_si.pt"):
    print("=" * 84); print("(a) ANTI-SCAFFOLD — SI detection without the hand-assigned distinct colours")
    print("=" * 84)
    base = dict(softcolor.GAME_HUES)
    _play_coverage(ckpt, _render_colored, tag="distinct hues (reference)")
    for nm in ("ship", "alien", "bullet", "bomb"):       # collapse all SI entities to ONE hue
        softcolor.GAME_HUES[nm] = 0.33
    _play_coverage(ckpt, _render_uniform, tag="UNIFORM hue (colour can't distinguish entities)")
    softcolor.GAME_HUES.update(base)                      # restore
    _play_coverage(ckpt, _render_gray, tag="GRAYSCALE M1 (no chroma at all)")


def check_b():
    print("\n" + "=" * 84); print("(b) NO-REGRESSION — Pong/Breakout/Combat: original vs SI-tuned proposer")
    print("=" * 84)
    for ckpt in ("proposer.pt", "proposer_si.pt"):
        print(f"\n[{ckpt}]")
        _use_ckpt(ckpt)
        for gm, base, n, tol in [("combat", 50000, 8, 8), ("pong", 200, 8, 6), ("breakout", 300, 8, 6)]:
            gate1.coverage(gate1._collect(gm, n, base), gm, tol)


if __name__ == "__main__":
    check_a(); check_b()
