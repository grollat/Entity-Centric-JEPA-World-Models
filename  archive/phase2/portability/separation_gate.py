"""
SEPARATION GATE — the standard, game-general control against the *-tracks-ball confound (paddle-tracks-ball,
opponent-tracks-ball, escort/formation/shooter-and-bullet, …). A high DIAGONAL binding R² (slot k decodes
entity k) is confounded whenever two entities move together: a slot on entity A decodes B's position FOR FREE.
So the binding status is NOT the diagonal — it is the SPECIALIZATION GAP on DECORRELATED data:

    gap(entity) = diagonal R²  −  best OFF-diagonal R²     measured where inter-entity positions are uncorrelated

Positive gap ⇒ the slot decodes its OWN entity and not the others (genuine separation). This module is meant
to be called by every binding scorecard (G-bind here; BFO continuant probe) so no game can post a confounded
diagonal and have it slip through.

Each game declares HOW to decorrelate (move its entities independently) — an EVAL-only config, game-specific
but isolated here, not on the model path. Effector entities decorrelate under a random action policy; tracking
NPCs need a sim knob (Pong opponent → opp_policy='random').
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim import PongCore, PongConfig, Renderer, NOOP, FIRE, UP, DOWN
from sim.breakout import BreakoutCore_Adapter

# game -> factory for an instance whose entities move INDEPENDENTLY (eval-only decorrelation config).
# Add one line per future game. Effector decorrelates via the random policy below; trackers need a knob.
DECORRELATED_FACTORY = {
    "pong": lambda: PongCore(PongConfig(opp_policy="random")),   # opponent random-walks, not ball-tracking
    "breakout": lambda: BreakoutCore_Adapter(),                  # only the effector paddle; random actions suffice
}
GAP_THRESH = 0.30                                                # gap below this ⇒ ENTANGLED (binding unproven)


def decorrelated_episodes(game, n_eps, base, n=200):
    """random-policy episodes on the game's decorrelated instance. Returns (frames01, actions, true(T,E,2),
    entity_names)."""
    out = []
    for s in range(n_eps):
        g = DECORRELATED_FACTORY[game](); g.reset(base + s)
        r = Renderer(g, 84, 84, grayscale=True); fb, acts, tru = [], [], []
        names = [e.name for e in g.info()["entities"]]
        rng = np.random.default_rng(base + s)
        for t in range(n):
            fb.append(r.render().astype(np.float32) / 255.0)
            tru.append([(e.x, e.y) for e in g.info()["entities"]])
            a = int(rng.choice([NOOP, FIRE, UP, DOWN]))         # random actions decorrelate the effector from
            g.step(a); acts.append(a)                            # the ball AND give a clean effector signal
        out.append((np.array(fb), np.array(acts), np.array(tru, np.float32), names))
    return out


def _r2(z, y):
    A = np.hstack([z, np.ones((len(z), 1))]); c = np.linalg.lstsq(A, y, rcond=None)[0]
    return max(0.0, 1 - ((A @ c - y) ** 2).sum() / (((y - y.mean(0)) ** 2).sum() + 1e-9))


@torch.no_grad()
def separation(model, seed_fn, game, n_dynamic, W, H, n_eps=10, base=1300):
    """Full slot×entity R² on decorrelated data + per-entity specialization gap + verdict. seed_fn(frames01,
    actions) -> (T, n_dynamic, 2). Returns dict: {names, R(K×E), gap{name}, verdict{name}, max_entity_corr}."""
    from jepa.models import EntityJEPA  # noqa
    STACK, STRIDE = model.cnn.conv[0].in_channels, 3
    dev = next(model.parameters()).device
    eps = decorrelated_episodes(game, n_eps, base)
    names = eps[0][3]; E = len(names)
    Z, TR = [], []
    for fb, acts, tru, _nm in eps:
        sp = seed_fn(fb, acts)
        for t in range(STACK, len(fb) - 1):
            stk = np.stack([fb[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            Z.append(model.bind_cond(torch.from_numpy(stk).float()[None].to(dev),
                     torch.from_numpy(sp[t].astype(np.float32))[None].to(dev))[0].cpu().numpy())
            TR.append(tru[t])
    Z = np.array(Z); TR = np.array(TR)
    tn = np.stack([TR[:, :, 0] / W * 2 - 1, TR[:, :, 1] / H * 2 - 1], -1)
    R = np.array([[_r2(Z[:, s], tn[:, e]) for e in range(E)] for s in range(n_dynamic)])
    # sanity: did the decorrelation policy actually decorrelate? (max |corr| among entity y-positions)
    ys = TR[:, :, 1]; C = np.corrcoef(ys.T); mx = float(np.nanmax(np.abs(C - np.eye(E)))) if E > 1 else 0.0
    # assign slots->entities by diagonal, then gap = diag − best off-diagonal
    from scipy.optimize import linear_sum_assignment
    ri, ci = linear_sum_assignment(-R); slot_ent = {int(s): int(e) for s, e in zip(ri, ci)}
    gap, verdict, diag = {}, {}, {}
    for s, e in slot_ent.items():
        offs = [R[s, k] for k in range(E) if k != e]
        g = R[s, e] - (max(offs) if offs else 0.0)
        gap[names[e]] = float(g); diag[names[e]] = float(R[s, e])
        verdict[names[e]] = "SEPARATED" if g >= GAP_THRESH else "ENTANGLED"
    return dict(names=names, R=R, diag=diag, gap=gap, verdict=verdict, max_entity_corr=mx, slot_ent=slot_ent)


def format_report(res):
    L = [f"  decorrelation sanity: max |entity-position corr| = {res['max_entity_corr']:.2f} "
         f"({'OK (decorrelated)' if res['max_entity_corr'] < 0.5 else 'WARNING — not decorrelated'})"]
    for nm in res["names"]:
        if nm in res["gap"]:
            L.append(f"  {nm:>10}: diag {res['diag'][nm]:.3f}  gap {res['gap'][nm]:+.3f}  -> {res['verdict'][nm]}")
    worst = min(res["gap"].values()) if res["gap"] else 1.0
    L.append(f"  GATE: {'PASS (all entities separated)' if worst >= GAP_THRESH else 'FAIL (an entity is ENTANGLED — confounded diagonal)'}")
    return "\n".join(L)
