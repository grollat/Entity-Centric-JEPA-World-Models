"""
ISOLATION EXPERIMENT (grollat 2026-06-30): is the value-equivalent head's win LEARNED FORWARD DYNAMICS, or just a
richer current-state descriptor? The leading-shot win (head 0.875 vs CV-MLP 0.726) is mostly representation — it
wins +0.15 even on NO-REVERSAL frames where constant-velocity leading is perfectly valid; the one dynamics-specific
signal (reversal edge +0.07) is small, ~2 SE, and confounded (near-edge is a current-state cue).

Clean isolation: SAME head, SAME binder, SAME slots — vary ONLY the temporal content.
  • MOTION latent  = bind on the real 4-frame stride stack (encodes velocity/dynamics).
  • SINGLE latent  = bind on the current frame REPEATED ×STACK (zero motion → static current-state only).
Representation is held fixed (identical binder); the only difference is temporal content. Compare the same head
trained on each, on the leading-shot task, stratified by REVERSAL-during-flight, with a bootstrap CI on the
reversal motion-lift.
  • motion lift SURVIVES on reversal frames (CI excludes 0) ⇒ learned forward dynamics isolated; precision-wall stands.
  • motion ≈ single on reversal frames ⇒ the win was representation; the rollout-replacement story needs rethinking.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_motion_isolation.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.metrics import roc_auc_score
from sim import GAMES, Renderer
import si_world as w
import si_world_eval as wev
import si_cf_perceived as CF
import si_leadshot as L
import si_control as ctrl

dev = wev.dev


@torch.no_grad()
def gen(n_eps, base):
    m = wev._load(); data = []
    for ep in range(n_eps):
        g = GAMES["space_invaders"](); g.reset(base + ep); rng = np.random.default_rng(base + ep); grays = []
        for t in range(2400):
            grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
            al = [e for e in g.info()["entities"] if e.name == "alien"]
            if al and g.bullet is None and len(grays) > w.STACK:
                tgt = min(al, key=lambda e: abs(e.x - g.px)); ti = len(grays) - 1
                ax, ay = tgt.x / g.width * 84, tgt.y / g.height * 84; sx = g.px / g.width * 84; sy = g.cfg.ship_y / g.height * 84
                pos, pres = L._pos2((sx, sy), (ax, ay))
                zm = CF._bind(m, CF._stack(grays, ti), pos, pres)[0].cpu().numpy()           # MOTION: real stride stack
                zs = CF._bind(m, np.stack([grays[ti]] * w.STACK), pos, pres)[0].cpu().numpy()  # SINGLE: frame repeated
                data.append(dict(m=np.concatenate([zm[0], zm[3]]), s=np.concatenate([zs[0], zs[3]]),
                                 y=L.fire_hits(g), rev=L.reverses_during_flight(g)))
            g.step(int(ctrl.optimistic_action(g) if rng.random() > 0.3 else rng.integers(g.cfg.num_actions)))
            if g.done or len(data) >= 9000:
                break
        if len(data) >= 9000:
            break
    y = np.array([d["y"] for d in data]); print(f"gen: {len(data)} frames, hit {y.mean():.2f}, reversal {np.mean([d['rev'] for d in data]):.2f}", flush=True)
    return data


def head_preds(tr, te, key):
    Xtr = np.array([d[key] for d in tr], np.float32); ytr = np.array([d["y"] for d in tr])
    h = L._train(L.MLP(Xtr.shape[1]).to(dev), Xtr, ytr); h.eval()
    with torch.no_grad():
        return torch.sigmoid(h(torch.tensor(np.array([d[key] for d in te], np.float32)).to(dev))).cpu().numpy()


def run():
    tr = gen(70, 71000); te = gen(70, 91000)
    torch.set_grad_enabled(True)
    pm = head_preds(tr, te, "m"); ps = head_preds(tr, te, "s")
    yt = np.array([d["y"] for d in te]); rev = np.array([d["rev"] for d in te])

    def auc(p, mask):
        yy = yt[mask]; return roc_auc_score(yy, p[mask]) if 0 < yy.sum() < len(yy) else float("nan")
    print("\n=== MOTION-stack latent vs SINGLE-frame latent (same head/binder; only temporal content differs) ===")
    print(f"  {'frames':>18} {'motion':>7} {'single':>7} {'lift':>6}")
    for lbl, mask in [("ALL", np.ones(len(yt), bool)), ("REVERSAL-in-flight", rev > 0.5), ("no-reversal", rev < 0.5)]:
        am, as_ = auc(pm, mask), auc(ps, mask); print(f"  {lbl:>18} {am:>7.3f} {as_:>7.3f} {am-as_:>+6.3f}   (n={int(mask.sum())})")
    # bootstrap CI of the motion lift ON REVERSAL frames (the dynamics-specific signal)
    rmask = np.where(rev > 0.5)[0]; rng = np.random.default_rng(0); diffs = []
    for _ in range(2000):
        bs = rng.choice(rmask, len(rmask), replace=True); yy = yt[bs]
        if 0 < yy.sum() < len(yy):
            diffs.append(roc_auc_score(yy, pm[bs]) - roc_auc_score(yy, ps[bs]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"\nREVERSAL motion-lift = {np.mean(diffs):+.3f}  (95% bootstrap CI [{lo:+.3f}, {hi:+.3f}], n_rev={len(rmask)})")
    verdict = "SURVIVES → learned forward dynamics ISOLATED (precision-wall stands)" if lo > 0 else \
              "collapses → the win was REPRESENTATION (rollout-replacement story needs rethinking)"
    print(f"VERDICT: motion lift on reversal frames {verdict}")


if __name__ == "__main__":
    run()
