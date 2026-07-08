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
# NOTE (2026-07-07): mover→slot assignment is now CHANNEL-STABLE, not per-frame screen-y sorted. The old screen-y sort
# reassigned which keypoint landed in which slot every frame, so when two movers crossed in y they SWAPPED slots
# (measured: 38% of pong frames swapped, teleporting a slot ~full-field → a fake velocity spike the world model then
# had to fit). But the proposer's K heads are per-OBJECT stable (head c tracks the same thing), so pinning each slot
# to a persistent CHANNEL (the top MOTION×presence non-effector channels, `_mover_channels`) keeps slot IDENTITY
# through crossings: pong swaps 38%→0.3%, mover-jump p90 72→12px. Beats appearance-embedding matching (10%) and needs
# no motion model. A slot stays tied to its channel even when that channel is transiently absent (→ e_∅), not
# back-filled by the next present mover — identity over compactness. Channels are ranked by MOTION (not just presence)
# so static high-presence STRUCTURE (bricks, maze, alien block) isn't mistaken for a mover (breakout regressed to
# n=0 junctions when a static brick was picked). Movers move; structure is carried by the W3 occupancy field, not slots.
# (PRIOR NOTE, 2026-07-03) a CONSTANT-FREE motion-salience ranking (drop presence, rank by net displacement) FAILED
# the non-reg (pong 21→0, SI 62→37) — the unified proposer's presence is INVERTED on Combat (static maze corners ~1.0,
# movers 0.09–0.33), so any presence gate drops Combat's movers. That confound still applies; channel selection here
# is presence-RANKED (not hard-gated per frame for the latch), and a better Combat detector remains the real fix.


def _mover_channels(px, pres, ec, n):
    """Persistent mover→slot map: the `n` non-effector channels ranked by MOTION×presence, pinned to fixed slots.
    Movers MOVE — ranking by motion (mean per-frame speed when present) excludes static high-presence STRUCTURE
    (bricks, maze walls, the alien formation) that plain presence-ranking wrongly selected (breakout picked a static
    brick → a dead, motionless mover slot). Because the proposer heads are per-object stable, pinning a slot to its
    channel (not re-sorting by screen-y each frame) then keeps slot IDENTITY through crossings — no ball/opponent swap.
    px : ndarray (T,K,2) float — per-frame keypoint px (for the motion estimate); a single (K,2) frame ⇒ presence-only fallback.
    pres : ndarray (T,K) or (K,) float — per-channel presence; averaged over T when 2-D.
    ec : int — effector channel index to exclude from the mover set.
    n : int — number of mover slots to fill.
    returns : list[int] — up to n channel indices ordered by descending motion×presence (the fixed slot order)."""
    px = np.asarray(px); pres = np.asarray(pres)
    pm = pres.mean(0) if pres.ndim == 2 else pres
    if px.ndim < 3 or px.shape[0] < 5:                            # no temporal info yet → fall back to presence
        return sorted([c for c in range(len(pm)) if c != ec], key=lambda c: -pm[c])[:n]
    K = px.shape[1]; d = np.linalg.norm(np.diff(px, axis=0), axis=2)   # (T-1,K) per-frame speed
    motion = np.zeros(K)
    for c in range(K):                                           # mean speed over frames where the channel is present both ends
        m = (pres[1:, c] > 0.5) & (pres[:-1, c] > 0.5)
        motion[c] = d[m, c].mean() if m.sum() > 3 else 0.0
    score = motion * pm                                          # movers = present AND moving
    return sorted([c for c in range(K) if c != ec], key=lambda c: -score[c])[:n]


def _effector_channel(px, actions, na):
    """argmax R²(one-hot(action) → per-channel displacement) — EntitySeed's game-general agency rule (no oracle).
    px : ndarray (T,Kc,2) float — per-frame keypoint pixel coords; frame-diffed to (T-1,Kc,2) displacements.
    actions : sequence[int] length ≥ T-1 — action id taken at each step (truncated to the displacement length).
    na : int — number of distinct actions; width of the one-hot design matrix regressed against displacement.
    returns : int — index of the channel whose displacement is best explained (highest R²) by the action one-hot
              (the effector/agency channel)."""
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
    isotropic ⇒ returns 0 (general: no game name; θ=0 exactly where the oracle gstate used 0). Elongated tank ⇒ heading.
    L : ndarray (84,84) float — the M1 luminance channel the moments are read from.
    cx, cy : float — effector centre in pixels; rounded and clipped to a ±R window.
    R : int — half-window size in pixels (default 6) around the effector.
    returns : float — heading θ in radians (barrel-disambiguated), or 0.0 when empty/near-isotropic (l1/l2 < 1.6)."""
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


def _build_one(px_row, vel_row, pres_row, ec, mover_chans, L=None):
    """one frame's px (Kc,2), velocity (Kc,2), presence (Kc,), effector channel ec → (state[39], effxy, first_mover).
    px_row : ndarray (Kc,2) float — this frame's per-channel keypoint pixel coords.
    vel_row : ndarray (Kc,2) float — per-channel velocity (finite-diff px, px/frame).
    pres_row : ndarray (Kc,) float — per-channel presence; a mover slot is filled only if its channel's presence > 0.5.
    ec : int — effector channel index (its keypoint is slot 0 / origin of relative mover coords).
    mover_chans : list[int] — CHANNEL-STABLE slot map: slot k reads channel `mover_chans[k]` (persistent identity), so
                  a slot keeps tracking the same object; an absent channel leaves its slot empty (e_∅), not back-filled.
    L : ndarray (84,84) float | None — M1 luminance for the heading read; None ⇒ heading θ=0.
    returns : (state, effxy, first) — state (39,) float32 [eff_x/84,eff_y/84,cosθ,sinθ]+KG×[dx,dy,vx,vy,pres,cosΔ,sinΔ];
              effxy (float,float) effector pixel coords; first the first mover-slot's pixel coords (or (0,0) if empty)."""
    eff = px_row[ec]
    th = _heading(L, eff[0], eff[1]) if L is not None else 0.0   # M2 heading (anisotropy-gated; 0 on round effectors)
    s = [eff[0] / 84.0, eff[1] / 84.0, math.cos(th), math.sin(th)]
    first = (0.0, 0.0)
    for k in range(KG):
        c = mover_chans[k] if k < len(mover_chans) else -1       # slot k ← its pinned channel (identity-stable)
        if c >= 0 and pres_row[c] > 0.5:
            p = px_row[c]; v = vel_row[c]; dx = p[0] - eff[0]; dy = p[1] - eff[1]; dl = math.atan2(dy, dx) - th
            s += [dx / 84.0, dy / 84.0, v[0] / 5.0, v[1] / 5.0, 1.0, math.cos(dl), math.sin(dl)]
            if first == (0.0, 0.0):
                first = (float(p[0]), float(p[1]))
        else:
            s += [0, 0, 0, 0, 0, 0, 0]
    return np.array(s, np.float32), (float(eff[0]), float(eff[1])), first


def states_from_episode(game, dev, m1_stack, actions):
    """OFFLINE batched path (data-gen): m1_stack (T,4,84,84), actions (T,) → (S (T,39), EFF (T,2), ENT (T,2)).
    game : str — game name; selects the per-game proposer for detection.
    dev : str|torch.device — inference device.
    m1_stack : ndarray (T,4,84,84) float — the episode's M1 channels (frame 0 also supplies L for headings).
    actions : sequence[int] (T,) — behaviour-policy action per frame; used to latch the effector via agency R².
    returns : (S, EFF, ENT) — S (T,39) float32 controller states; EFF (T,2) effector pixel coords;
              ENT (T,2) top-mover pixel coords per frame."""
    kp, pres = P.detect_batch(game, m1_stack, dev); px = (kp + 1) / 2 * 84       # (T,Kc,2), (T,Kc)
    na = int(max(actions)) + 1 if len(actions) else 1
    ec = _effector_channel(px, actions, max(na, 2))
    mover_chans = _mover_channels(px, pres, ec, KG)                              # channel-stable, motion-ranked mover→slot map
    vel = np.zeros_like(px); vel[1:] = np.diff(px, axis=0)
    S, EFF, ENT = [], [], []
    for t in range(len(px)):
        s, e, f = _build_one(px[t], vel[t], pres[t], ec, mover_chans, L=m1_stack[t, 0]); S.append(s); EFF.append(e); ENT.append(f)
    return np.array(S, np.float32), np.array(EFF, np.float32), np.array(ENT, np.float32)


def perceived_seed(game, m1_stack, action_idx, dev, ns):
    """SELF-SUPERVISED twin of config.role_slots — seed the world-model binder slot positions from the PROPOSER, no
    oracle. effector = slot 0 = the agency channel (argmax R² action→displacement, `_effector_channel`); movers =
    the ns-1 highest-mean-presence non-effector channels, each pinned to a fixed slot (`_mover_channels`, channel-
    stable — identity survives crossings); presence = the proposer's (absent → e_∅). Returns (POS[T,ns,2] in [-1,1],
    PRES[T,ns]) — the drop-in shape of role_slots.
    Game-general: no role names, strictly more self-supervised than the oracle role list.
    game : str — game name; selects the per-game proposer.
    m1_stack : ndarray (T,4,84,84) — episode M1 channels (cast to float32 for detection).
    action_idx : sequence[int] (T,) — per-frame action id; used for the agency R² effector latch.
    dev : str|torch.device — inference device.
    ns : int — number of world-model binder slots to fill (slot 0 = effector, up to ns-1 movers).
    returns : (POS, PRES) — POS (T,ns,2) float32 keypoint positions in [-1,1] (unfilled slots 0);
              PRES (T,ns) float32 presence (1.0 for filled slots, 0.0 otherwise)."""
    import perception as _P
    kp, pres = _P.detect_batch(game, m1_stack.astype(np.float32), dev)          # (T,K,2)[-1,1], (T,K)
    px = (kp + 1) / 2 * 84; na = int(max(action_idx)) + 1 if len(action_idx) else 2
    ec = _effector_channel(px, action_idx, max(na, 2))
    mover_chans = _mover_channels(px, pres, ec, ns - 1)                          # channel-stable, motion-ranked movers
    T, K = pres.shape; POS = np.zeros((T, ns, 2), np.float32); PRES = np.zeros((T, ns), np.float32)
    for t in range(T):
        POS[t, 0] = kp[t, ec]; PRES[t, 0] = 1.0                                  # effector (agency-latched, always present)
        for j, c in enumerate(mover_chans):
            if pres[t, c] > 0.5:                                                 # slot j pinned to channel c; absent → e_∅ (stays 0)
                POS[t, 1 + j] = kp[t, c]; PRES[t, 1 + j] = 1.0
    return POS, PRES


class PerceivedState:
    """ONLINE path (deployed play): feed frames as they come; a short warmup latches the effector channel."""
    def __init__(self, game, dev, num_actions, warmup=30):
        """game : str — game name; selects the per-game proposer at each step.
        dev : str|torch.device — inference device.
        num_actions : int — action-space size (na); width of the one-hot for the effector agency latch.
        warmup : int — number of frames buffered before the effector channel is latched (default 30); pre-latch
                 uses the most-salient (argmax presence) channel as effector."""
        self.game = game; self.dev = dev; self.na = num_actions; self.warmup = warmup
        self.kbuf = []; self.abuf = []; self.pbuf = []; self.eff_chan = None; self.mover_chans = None; self.prev_px = None

    def step(self, m1, prev_action):
        """advance one online frame: detect, buffer, (latch effector + mover channels after warmup), finite-diff
        velocity, build state.
        m1 : ndarray (4,84,84) float — current frame's M1 channels (channel 0 = L used for the heading read).
        prev_action : int — action taken on the previous step; buffered for the agency R² effector latch.
        returns : (state, effxy, first) — same tuple as `_build_one`: state (39,) float32, effector px (float,float),
                  top-mover px."""
        kp, pres, _ = P.detect(self.game, m1, self.dev); px = (kp + 1) / 2 * 84
        self.kbuf.append(px); self.abuf.append(int(prev_action)); self.pbuf.append(pres)
        if self.eff_chan is None and len(self.kbuf) >= self.warmup:
            self.eff_chan = _effector_channel(np.array(self.kbuf), self.abuf, self.na)
            self.mover_chans = _mover_channels(np.array(self.kbuf), np.array(self.pbuf), self.eff_chan, KG)  # latch motion-ranked movers
        vel = (px - self.prev_px) if self.prev_px is not None else np.zeros_like(px); self.prev_px = px
        ec = self.eff_chan if self.eff_chan is not None else int(np.argmax(pres))   # pre-latch: most-salient fallback
        # pre-latch mover map: the currently-present non-effector channels by presence (a stable stand-in until warmup)
        mc = self.mover_chans if self.mover_chans is not None else _mover_channels(px, pres, ec, KG)
        return _build_one(px, vel, pres, ec, mc, L=m1[0])
