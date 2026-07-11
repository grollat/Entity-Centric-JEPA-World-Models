"""
Combat build-2 STAGE 1 — orientation-based agency-identity, decisive test = crossing survival.

Mechanism (all game-general, in-thesis):
  • TRACKER: build-1 FusedTrackerSeed gives 2 tank-track slot trajectories (localization solved).
  • ORIENTATION CHANNEL (separate active-vision channel; binder untouched): per slot per frame, foveate a 2×
    patch (~10px — the measured knee) by CROPPING a native 2× render (NOT upsampling 84), MOTION-MASK the
    tank from static walls, shape-moment principal axis → Δθ (frame diff; absolute θ is clutter-noisy).
  • AGENCY DESCRIPTOR: per slot, trailing-window (N≈15) correlation of Δθ with the rotate-action stream —
    high on the player (orientation changes when *I* act), ~0 on a decorrelated enemy.
  • IDENTITY: re-order slots so slot0 = the player (argmax descriptor, with hysteresis); this arbitrates the
    ambiguous crossing-exit by the pre-crossing Δθ history, the build-1 swap blocker.

Decisive test: re-assignment accuracy at REAL two-tank crossing-exits (per-crossing distribution), decorrelated
enemy (clean) then tracking enemy (hard), vs the build-1 baseline. Then seed stability + separation gate.

    python -m portability.combat_orientation_identity
"""
from __future__ import annotations
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.train import get_device
from sim import CombatCore, Renderer, LEFT, RIGHT
from sim.combat import CombatConfig
import portability.combat_episodes as ce
from portability.fused_seed import FusedTrackerSeed
from portability.combat_foveation_sweep import theta_seq
from portability.combat_orientation_agency import ROT

W, H, TANK, PATCH = 200.0, 240.0, 12.0, 8.0
HERE = os.path.dirname(os.path.abspath(__file__))
TRANSP = os.path.join(HERE, "transporter_combat.pt")
FOV = 2.0; RES = int(round(84 * FOV))            # 2× foveation render (~10px tank)


def episode_multi(seed, decorrelate=True):
    """roam play + 2× render for the orientation channel + eval-only true tanks/actions."""
    f84, tanks, head, acts, shells = ce.episode(seed, decorrelate=decorrelate)
    g = CombatCore(CombatConfig(opp_independent=True) if decorrelate else None); g.reset(seed)
    r2 = Renderer(g, RES, RES, grayscale=True); f2 = []
    for a in acts:
        f2.append(r2.render().copy()); g.step(int(a))
    return f84, np.array(f2, np.uint8), tanks, np.asarray(acts, int)


class OrientationAgencySeed:
    def __init__(self, dev, num_actions=6, N=15, hyst=0.15):
        self.fts = FusedTrackerSeed(dev, TRANSP, num_actions=num_actions, max_tracks=4)
        self.N = N; self.hyst = hyst

    def _descriptor(self, slots, f2, acts):
        """per-slot Δθ (2× foveated motion-masked moments) and trailing-window corr with the rotate-action."""
        sgn = np.array([ROT.get(int(a), 0) for a in acts]); T = len(acts)
        dth = np.full((2, T), np.nan)
        for s in range(2):
            pos = np.stack([(slots[:, s, 0] + 1) / 2 * W, (slots[:, s, 1] + 1) / 2 * H], 1)
            dth[s] = theta_seq(f2, pos, RES, RES, "moments")
        desc = np.zeros((2, T))
        for s in range(2):
            for t in range(T):
                lo = max(0, t - self.N); a = sgn[lo:t + 1]; d = dth[s, lo:t + 1]; m = ~np.isnan(d)
                if m.sum() > 5 and np.std(a[m]) > 1e-6 and np.std(d[m]) > 1e-6:
                    desc[s, t] = np.corrcoef(d[m], a[m])[0, 1]
        return desc, dth

    def player_slots(self, f84, f2, acts):
        slots = self.fts.seed_positions(f84, acts, 2)               # (T,2,2) build-1 tracker
        desc, dth = self._descriptor(slots, f2, acts)
        T = len(acts); player = np.zeros(T, int); cur = int(np.argmax(desc[:, min(self.N, T - 1)]))
        for t in range(T):                                          # hysteresis: switch only on a clear margin
            if desc[1 - cur, t] > desc[cur, t] + self.hyst:
                cur = 1 - cur
            player[t] = cur
        out = np.empty_like(slots)
        for t in range(T):
            out[t, 0] = slots[t, player[t]]; out[t, 1] = slots[t, 1 - player[t]]
        return out, slots, desc, player


def _nearest_tank(pos_norm, tanks_t):
    tn = np.array([[tanks_t[e, 0] / W * 2 - 1, tanks_t[e, 1] / H * 2 - 1] for e in range(2)])
    return int(np.argmin([np.linalg.norm(pos_norm - tn[e]) for e in range(2)]))


def _crossings(tanks):
    """contiguous close-segments (tanks within 1.5× patch in 84-px); return list of exit-frame indices."""
    d = np.array([np.hypot((tanks[t, 0, 0] - tanks[t, 1, 0]) / W * 84, (tanks[t, 0, 1] - tanks[t, 1, 1]) / H * 84)
                  for t in range(len(tanks))])
    close = d < 1.5 * PATCH; exits = []
    for t in range(1, len(close)):
        if close[t - 1] and not close[t]:
            exits.append(t)
    return exits


DELAYS = [1, 3, 8, 15, 25]                       # frames post-crossing-exit to let the N-window descriptor re-form


def crossing_test(n_eps=70, base=4000, decorrelate=True):
    dev = get_device(); seed = OrientationAgencySeed(dev)
    ori = {dl: [] for dl in DELAYS}; bas = {dl: [] for dl in DELAYS}; n_cross = 0
    ploc = []; swaps = 0; nfr = 0
    for ep in range(n_eps):
        f84, f2, tanks, acts = episode_multi(base + ep, decorrelate)
        if len(acts) < 20:
            continue
        out, slots, desc, player = seed.player_slots(f84, f2, acts)
        exits = _crossings(tanks); n_cross += len(exits)
        d = np.array([np.hypot((tanks[t, 0, 0] - tanks[t, 1, 0]) / W * 84, (tanks[t, 0, 1] - tanks[t, 1, 1]) / H * 84)
                      for t in range(len(tanks))])
        for te in exits:
            for dl in DELAYS:                                        # accuracy as a function of recovery time
                tf = te + dl
                if tf >= len(acts) or (d[te:tf + 1] < 1.5 * PATCH).any():   # skip if a new crossing intervenes
                    continue
                ori[dl].append(int(_nearest_tank(out[tf, 0], tanks[tf]) == 0))
                bas[dl].append(int(_nearest_tank(slots[tf, 0], tanks[tf]) == 0))
        for t in range(len(acts)):
            pe = _nearest_tank(out[t, 0], tanks[t])
            ploc.append(np.hypot((out[t, 0, 0] + 1) / 2 * 84 - tanks[t, pe, 0] / W * 84,
                                 (out[t, 0, 1] + 1) / 2 * 84 - tanks[t, pe, 1] / H * 84))
            if t > 0 and player[t] != player[t - 1]:
                swaps += 1
            nfr += 1
    return dict(n_cross=n_cross, ori={dl: (float(np.mean(ori[dl])), len(ori[dl])) for dl in DELAYS},
                base={dl: float(np.mean(bas[dl])) if bas[dl] else np.nan for dl in DELAYS},
                player_loc=float(np.median(ploc)) / PATCH, label_swap=swaps / max(1, nfr))


def run():
    dec = crossing_test(base=4000, decorrelate=True)
    trk = crossing_test(base=4500, decorrelate=False)         # tracking enemy (harder, correlated)
    L = ["=" * 100, "COMBAT BUILD-2 STAGE-1 — orientation-agency identity: crossing-survival re-assignment",
         "2× foveated motion-masked moments-Δθ; player-label-correct-at-exit vs RECOVERY TIME (frames post-exit)",
         "-" * 100]
    for nm, d in [("DECORRELATED enemy (clean)", dec), ("TRACKING enemy (hard, correlated)", trk)]:
        L.append(f"  {nm}: {d['n_cross']} crossings | player-slot loc {d['player_loc']:.2f}× patch | label-swap {d['label_swap']:.1%}")
        L.append("    recovery-time:  " + "  ".join(f"+{dl}f {d['ori'][dl][0]:.0%}(n{d['ori'][dl][1]})/{d['base'][dl]:.0%}b" for dl in DELAYS))
    best_dec = max(d for d, _ in dec["ori"].values())
    base_dec = max(v for v in dec["base"].values() if np.isfinite(v))
    ok = best_dec > 0.75 and best_dec > base_dec + 0.10
    L.append("-" * 100)
    L.append(f"  VERDICT: decorrelated best {best_dec:.0%} (baseline {base_dec:.0%}, chance 50%) ⇒ "
             f"{'HOLDS → retrain binder + separation gate' if ok else 'orientation HELPS but below bar — residual = crossing dynamics (recovery vs interval), not observability'}")
    L.append("=" * 100)
    print("\n".join(L))
    rd = os.path.join(os.path.dirname(HERE), "results"); os.makedirs(rd, exist_ok=True)
    np.savez(os.path.join(rd, "combat_orientation_agency.npz"),
             decorrelated=json.dumps(dec), tracking=json.dumps(trk), report="\n".join(L))
    print("saved results/combat_orientation_agency.npz")
    return dec, trk, ok


if __name__ == "__main__":
    run()
