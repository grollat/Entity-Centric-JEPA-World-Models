"""
FA.2.5 — the PERCEIVED controller state (NO ORACLE). Produces the SAME vector the controller consumes
([eff_x,eff_y,cosθ,sinθ] + 5×[dx,dy,vx,vy,presence,cosΔ,sinΔ]) but entirely from perception: the proposer's
detections on the M1 channels, with the effector found by agency (action→displacement R², the validated
`EntitySeed` rule) and movers by salience. Velocity = finite-diff of the proposer's per-channel keypoints (the
K heads are per-detector stable, so channel k tracks the same thing frame-to-frame). g.info() is NEVER read.

Two entry points: `states_from_episode` (offline, batched — for data-gen, where the action comes from the
behaviour policy, not the state) and the online `PerceivedState.step` (for deployed play, action ← the state).
"""
from __future__ import annotations
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perception as P

KG = 5                                                            # controller mover capacity (SDIM = 4 + 7*KG = 39)
# NOTE (2026-07-03): ported Phase-3's cumulative-motion field-reject as a CONSTANT-FREE motion-salience mover ranking
# (drop the presence gate; rank by net displacement over a window). It FAILED the standing non-reg — regressed pong
# (21→0%) and SI (62→37%) while not helping Combat — because the unified proposer's presence is INVERTED on Combat
# (static maze corners score ~1.0, real movers score 0.09–0.33): any presence gate drops Combat's movers, but
# dropping it fills the presence-informative games' spare slots with noise channels. So the naive port doesn't
# generalize; reverted. The real fix is a better Combat detector (movers should score high presence) or a data-driven
# active-slot selector — future work. Mover selection stays presence-gated + screen-y ordered (the validated version).


def _effector_channel(px, actions, na):
    """argmax R²(one-hot(action) → per-channel displacement) — EntitySeed's game-general agency rule (no oracle)."""
    disp = np.diff(px, axis=0)                                    # (T-1,Kc,2)
    a = np.asarray(actions[:disp.shape[0]], int); oh = np.eye(na, dtype=np.float32)[a]; oh = oh - oh.mean(0, keepdims=True)
    Kc = px.shape[1]; r2 = np.zeros(Kc)
    for k in range(Kc):
        y = disp[:, k, :] - disp[:, k, :].mean(0, keepdims=True); tot = (y ** 2).sum() + 1e-8
        coef, *_ = np.linalg.lstsq(oh, y, rcond=None); r2[k] = 1.0 - ((y - oh @ coef) ** 2).sum() / tot
    return int(np.argmax(r2))


def _heading(L, cx, cy, R=6):
    """M2 full-360 heading of the effector from the L channel (no oracle): principal axis (2nd moment) disambiguated
    to 360° by the 3rd moment (the barrel/protrusion end). ANISOTROPY-GATED — a round effector (paddle/ship) is
    isotropic ⇒ returns 0 (general: no game name; θ=0 exactly where the oracle gstate used 0). Elongated tank ⇒ heading."""
    cx, cy = int(round(cx)), int(round(cy)); y0, y1 = max(0, cy - R), min(84, cy + R + 1); x0, x1 = max(0, cx - R), min(84, cx + R + 1)
    p = L[y0:y1, x0:x1].astype(np.float64)
    if p.sum() < 1e-2:
        return 0.0
    ys, xs = np.mgrid[y0:y1, x0:x1]; s = p.sum(); mx = (p * xs).sum() / s; my = (p * ys).sum() / s
    dx = xs - mx; dy = ys - my; cxx = (p * dx * dx).sum() / s; cyy = (p * dy * dy).sum() / s; cxy = (p * dx * dy).sum() / s
    tr = cxx + cyy; disc = max(tr * tr / 4 - (cxx * cyy - cxy * cxy), 0) ** 0.5; l1, l2 = tr / 2 + disc, tr / 2 - disc
    if l1 < 1e-6 or l1 / (l2 + 1e-6) < 1.6:                      # near-isotropic → no meaningful heading
        return 0.0
    th = 0.5 * math.atan2(2 * cxy, cxx - cyy); proj = dx * math.cos(th) + dy * math.sin(th)
    if (p * proj ** 3).sum() < 0:                               # 3rd moment: point toward the protruding (barrel) end
        th += math.pi
    return th


def _build_one(px_row, vel_row, pres_row, ec, L=None):
    """one frame's px (Kc,2), velocity (Kc,2), presence (Kc,), effector channel ec → (state[39], effxy, first_mover)."""
    eff = px_row[ec]
    th = _heading(L, eff[0], eff[1]) if L is not None else 0.0   # M2 heading (anisotropy-gated; 0 on round effectors)
    movers = sorted([(px_row[c], vel_row[c]) for c in range(len(px_row)) if c != ec and pres_row[c] > 0.5],
                    key=lambda mv: -mv[0][1])                    # present non-effector channels, stable screen-y order
    s = [eff[0] / 84.0, eff[1] / 84.0, math.cos(th), math.sin(th)]
    for k in range(KG):
        if k < len(movers):
            p, v = movers[k]; dx = p[0] - eff[0]; dy = p[1] - eff[1]; dl = math.atan2(dy, dx) - th
            s += [dx / 84.0, dy / 84.0, v[0] / 5.0, v[1] / 5.0, 1.0, math.cos(dl), math.sin(dl)]
        else:
            s += [0, 0, 0, 0, 0, 0, 0]
    first = tuple(movers[0][0]) if movers else (0.0, 0.0)
    return np.array(s, np.float32), (float(eff[0]), float(eff[1])), first


def states_from_episode(game, dev, m1_stack, actions):
    """OFFLINE batched path (data-gen): m1_stack (T,4,84,84), actions (T,) → (S (T,39), EFF (T,2), ENT (T,2))."""
    kp, pres = P.detect_batch(game, m1_stack, dev); px = (kp + 1) / 2 * 84       # (T,Kc,2), (T,Kc)
    na = int(max(actions)) + 1 if len(actions) else 1
    ec = _effector_channel(px, actions, max(na, 2))
    vel = np.zeros_like(px); vel[1:] = np.diff(px, axis=0)
    S, EFF, ENT = [], [], []
    for t in range(len(px)):
        s, e, f = _build_one(px[t], vel[t], pres[t], ec, L=m1_stack[t, 0]); S.append(s); EFF.append(e); ENT.append(f)
    return np.array(S, np.float32), np.array(EFF, np.float32), np.array(ENT, np.float32)


def perceived_seed(game, m1_stack, action_idx, dev, ns):
    """SELF-SUPERVISED twin of config.role_slots — seed the world-model binder slot positions from the PROPOSER, no
    oracle. effector = slot 0 = the agency channel (argmax R² action→displacement, `_effector_channel`); movers =
    the present non-effector channels in the same stable screen-y order `perceived_state` uses, top ns-1; presence =
    the proposer's (absent → e_∅). Returns (POS[T,ns,2] in [-1,1], PRES[T,ns]) — the drop-in shape of role_slots.
    Game-general: no role names, strictly more self-supervised than the oracle role list."""
    import perception as _P
    kp, pres = _P.detect_batch(game, m1_stack.astype(np.float32), dev)          # (T,K,2)[-1,1], (T,K)
    px = (kp + 1) / 2 * 84; na = int(max(action_idx)) + 1 if len(action_idx) else 2
    ec = _effector_channel(px, action_idx, max(na, 2))
    T, K = pres.shape; POS = np.zeros((T, ns, 2), np.float32); PRES = np.zeros((T, ns), np.float32)
    for t in range(T):
        POS[t, 0] = kp[t, ec]; PRES[t, 0] = 1.0                                  # effector (agency-latched, always present)
        movers = sorted([c for c in range(K) if c != ec and pres[t, c] > 0.5], key=lambda c: -kp[t, c, 1])[:ns - 1]
        for j, c in enumerate(movers):
            POS[t, 1 + j] = kp[t, c]; PRES[t, 1 + j] = 1.0
    return POS, PRES


class PerceivedState:
    """ONLINE path (deployed play): feed frames as they come; a short warmup latches the effector channel."""
    def __init__(self, game, dev, num_actions, warmup=30):
        self.game = game; self.dev = dev; self.na = num_actions; self.warmup = warmup
        self.kbuf = []; self.abuf = []; self.eff_chan = None; self.prev_px = None

    def step(self, m1, prev_action):
        kp, pres, _ = P.detect(self.game, m1, self.dev); px = (kp + 1) / 2 * 84
        self.kbuf.append(px); self.abuf.append(int(prev_action))
        if self.eff_chan is None and len(self.kbuf) >= self.warmup:
            self.eff_chan = _effector_channel(np.array(self.kbuf), self.abuf, self.na)
        vel = (px - self.prev_px) if self.prev_px is not None else np.zeros_like(px); self.prev_px = px
        ec = self.eff_chan if self.eff_chan is not None else int(np.argmax(pres))   # pre-latch: most-salient fallback
        return _build_one(px, vel, pres, ec, L=m1[0])
