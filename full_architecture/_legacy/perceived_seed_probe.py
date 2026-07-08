"""
FA.2.5 STEP 1 (cheapest de-risk) — CAN the proposer's detections seed binding, per game?

Before building the associator + perceived controller, measure whether the PERCEIVED detections even localize
each game's role entities. Render → M1 → proposer.detect → discrete detections; score against an EVAL-ONLY
groundtruth (config.role_slots, which reads g.info) by Hungarian matching. The groundtruth is used ONLY to
SCORE — never to seed. If recall/precision are high, seeding is viable; if not, this is where the wall is.

⚠ CAVEAT (2026-07-03): strict 1-1 Hungarian over ALL role entities MIS-SCORES field-heavy games. Space Invaders'
aliens are a FIELD (foveal-attention-over-a-field), not slots — the authoritative SI scoring is per-ROLE with
aliens excluded from must-cover: see `phase4/si_frontend.py coverage_by_type` (bomb 88% / bullet 95% / alien 37%
FIELD / ship 34% passive). This probe is honest for the distinct-mover games (pong/breakout/combat); for SI, read
the front-end coverage, and fix `config.role_slots` so SI seeds ship+bomb+bullet as slots with aliens as occupancy.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python full_architecture/perceived_seed_probe.py [game ...]
"""
from __future__ import annotations
import os, sys
import numpy as np
from scipy.optimize import linear_sum_assignment
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "phase0"), os.path.join(_ROOT, "phase1"), os.path.join(_ROOT, "phase2"),
           os.path.join(_ROOT, "phase4"), os.path.dirname(os.path.abspath(__file__))):
    sys.path.insert(0, _p)
import config as C
import perception as P
import portability.combat_orientation_state as cos
from simulator import GAMES
from softcolor import render_soft
from train_proposer import _chan
from simulator import Renderer
import world_model as WM

dev = cos.get_device(); HERE = os.path.dirname(os.path.abspath(__file__))
GAMES_L = ["pong", "breakout", "combat", "space_invaders"]
MATCH_PX = 8.0                                                    # a detection matches a true entity within 8px


def groundtruth(info, ns, game):
    """EVAL-ONLY label scorer — the true role-entity positions (px) + present mask. NEVER feeds the model."""
    posn, pres = C.role_slots(info, ns, game)                    # [-1,1]
    px = np.stack([(posn[:, 0] + 1) / 2 * 84, (posn[:, 1] + 1) / 2 * 84], -1)
    return px, pres


def run_game(game, n_eps=12, tau=0.5):
    """Score the proposer's detection quality on `game`: play `n_eps` episodes, detect (presence>`tau`), Hungarian-match
    detections to the eval-only groundtruth within MATCH_PX, and tally recall/precision/median-error. Returns a dict."""
    ns = C.NS[game]; pol, acts, _ = WM._behaviour(game)
    tp = fp = fn = 0; errs = []; det_counts = []; true_counts = []
    for ep in range(n_eps):
        g = GAMES[game](); g.reset(70000 + ep); rng = np.random.default_rng(70000 + ep)
        info = g.info(); Lprev = None
        for t in range(120):
            m1, Lprev = _chan(render_soft(g, Renderer), Lprev)
            kp, pres, _ = P.detect(game, m1, dev)                # PERCEIVED detections (no oracle)
            det = kp[pres > tau]                                 # (D,2) [-1,1]
            det_px = np.stack([(det[:, 0] + 1) / 2 * 84, (det[:, 1] + 1) / 2 * 84], -1) if len(det) else np.zeros((0, 2))
            gt_px, gt_pres = groundtruth(info, ns, game)         # EVAL-ONLY
            gt = gt_px[gt_pres > 0.5]                            # (T,2) px
            det_counts.append(len(det_px)); true_counts.append(len(gt))
            if len(gt) and len(det_px):
                D = np.hypot(gt[:, None, 0] - det_px[None, :, 0], gt[:, None, 1] - det_px[None, :, 1])
                ri, ci = linear_sum_assignment(D)
                for r, c in zip(ri, ci):
                    if D[r, c] <= MATCH_PX:
                        tp += 1; errs.append(D[r, c])
                    else:
                        fn += 1
                fn += len(gt) - len(ri); fp += len(det_px) - sum(D[r, c] <= MATCH_PX for r, c in zip(ri, ci))
            else:
                fn += len(gt); fp += len(det_px)
            a = pol(g, info, rng, 0.4); info, _, done = g.step(int(a))
            if done:
                break
    recall = tp / max(tp + fn, 1); prec = tp / max(tp + fp, 1)
    return dict(game=game, recall=recall, prec=prec, med_err=float(np.median(errs)) if errs else float("nan"),
                mean_det=float(np.mean(det_counts)), mean_true=float(np.mean(true_counts)), n=tp + fn)


def main(games):
    """Run the detection-quality probe over `games` and write PERCEIVED_SEED_PROBE.md (recall/precision/err per game)."""
    rows = [run_game(g) for g in games]
    L = ["# FA.2.5 STEP 1 — perceived-seed detection quality (proposer vs eval-only groundtruth)", "",
         "Can the PROPOSER's detections (no oracle) localize each game's role entities? Hungarian-matched to the",
         f"eval-only groundtruth within {MATCH_PX:.0f}px. recall = true entities found; prec = detections that are real.", "",
         "| game | recall | precision | median match err (px) | mean #det / #true |",
         "|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['game']} | {r['recall']:.2f} | {r['prec']:.2f} | {r['med_err']:.1f} | "
                 f"{r['mean_det']:.1f} / {r['mean_true']:.1f} |")
    L += ["", "Interpretation: recall≥0.8 + median-err≤~4px ⇒ the perceived seed can drive binding (proceed to",
          "role→slot assignment + no-oracle binding). Low recall/precision ⇒ the wall is at perception, not the WM."]
    rep = "\n".join(L); print("\n" + rep)
    open(os.path.join(HERE, "PERCEIVED_SEED_PROBE.md"), "w").write(rep + "\n")
    print(f"\nsaved PERCEIVED_SEED_PROBE.md")


if __name__ == "__main__":
    main(sys.argv[1:] or GAMES_L)
