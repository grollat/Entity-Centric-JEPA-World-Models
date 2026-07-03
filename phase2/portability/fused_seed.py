"""
Combat build-1 front-end: a FUSED motion⊕appearance localizer feeding a REAL multi-object tracker.
GAME-GENERAL (Space-Invaders-unchanged): fusion is by per-track CHANNEL CONSISTENCY (no game/value template).

  • FUSION (magno/parvo, per track per frame): trust the APPEARANCE keypoint (C1 Transporter) where it AGREES
    with the track's constant-velocity prediction (a tight gate) — in a clean scene it agrees and gives the
    sub-pixel read; in clutter a barrel/wall keypoint is INCONSISTENT (off the prediction) and is rejected,
    falling back to the MOTION-COHERENCE proposal centroid (clutter-immune; static walls don't move). This
    consistency selector replaced an earlier motion-ENERGY selector that wrongly routed clean-game movers (a
    fast paddle) to the noisier motion read and regressed Pong/Breakout (measured) — the channels were right,
    the selection was wrong (the spec's FAIL-branch). Standstill is held by the tracker's coast (below).
  • TRACKER (the correspondence engine AND the variable-count slot-allocator): per-track constant-velocity
    prediction; gated Hungarian association of detections to predicted tracks (identity through a crossing
    held by velocity continuity, not nearest-neighbour); SPAWN on a new unmatched mover (a shell on FIRE),
    KILL after sustained loss (despawn); PERSISTENCE — coast through brief detection loss (standstill /
    occlusion / crossing). Tracked positions ARE the seed; identity stability = track stability.

No agency here (not needed for binding). Drop-in for SeedCandidates.seed_positions(frames, actions, n).
"""
from __future__ import annotations
import os, sys
import numpy as np
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from portability.seed_candidates import SeedCandidates
from portability.combat_rotation_probe import farneback


class FusedTrackerSeed:
    def __init__(self, dev, transporter_ckpt, num_actions=6, max_tracks=4, patch=8.0,
                 move_thresh=0.5, assoc_gate=1.6, refine_gate=0.5, vel_alpha=0.5, coast_decay=0.85,
                 kill_after=10, spawn_area=4, confirm_age=3):
        self.app = SeedCandidates(dev, transporter_ckpt, num_actions=num_actions)
        self.K = self.app.K; self.max = max_tracks; self.patch = patch
        self.move_thresh = move_thresh; self.gate = assoc_gate * patch; self.refine = refine_gate * patch
        self.va = vel_alpha; self.decay = coast_decay; self.kill = kill_after
        self.spawn_area = spawn_area; self.confirm = confirm_age

    # ---- detection channels ----
    def _proposals(self, flow_t):
        mag = np.hypot(flow_t[..., 0], flow_t[..., 1])
        thr = max(0.5, float(np.percentile(mag, 92)))
        lab, k = ndimage.label(mag > thr); out = []
        for i in range(1, k + 1):
            ys, xs = np.where(lab == i)
            if len(xs) < self.spawn_area:
                continue
            w = mag[ys, xs]; ws = w.sum() + 1e-9
            out.append(np.array([(xs * w).sum() / ws, (ys * w).sum() / ws]))
        return out

    def _energy(self, flow_t, pos, r=4):
        H, Wd = flow_t.shape[:2]
        x0, x1 = max(0, int(pos[0] - r)), min(Wd, int(pos[0] + r) + 1)
        y0, y1 = max(0, int(pos[1] - r)), min(H, int(pos[1] + r) + 1)
        sub = flow_t[y0:y1, x0:x1]
        return float(np.hypot(sub[..., 0], sub[..., 1]).mean()) if sub.size else 0.0

    # ---- the tracker ----
    def _track(self, frames):
        f = frames.astype(np.uint8) if frames.max() > 1 else (frames * 255).astype(np.uint8)
        flow = farneback(f); T = len(f)
        kp84 = (self.app.keypoints((f.astype(np.float32) / 255.0)) + 1) / 2 * 84.0      # (T,K,2)
        tracks = []; nid = 0; per_frame = []
        for t in range(flow.shape[0]):
            props = self._proposals(flow[t])
            for tr in tracks:
                tr["pred"] = tr["pos"] + tr["vel"]
            matched = {}                                                                      # track i -> ('app'/'mot', pos)
            # FUSION by channel CONSISTENCY (game-general, no motion-energy knob): trust the APPEARANCE keypoint
            # where it AGREES with the track's motion prediction (clean scenes → sub-pixel), else fall back to the
            # MOTION proposal (clutter — a barrel/wall keypoint is inconsistent and gets rejected by the gate).
            preds = [tr["pred"] for tr in tracks]
            # consistency gate scales with speed (Mahalanobis-like: a fast object's CV prediction is less certain
            # → wider gate so its appearance keypoint still matches; a still object keeps a tight gate so a
            # clutter keypoint can't sneak in). Game-general — no game constant, just |velocity|.
            agate = [self.refine + 0.5 * float(np.linalg.norm(tr["vel"])) for tr in tracks]
            taken_kp = set()
            if tracks and len(kp84[t]):                                                       # pass 1: appearance-if-consistent
                cost = np.array([[np.linalg.norm(preds[i] - kp84[t, k]) for k in range(self.K)] for i in range(len(tracks))])
                for a, b in np.dstack(np.unravel_index(np.argsort(cost, axis=None), cost.shape))[0]:
                    if a in matched or b in taken_kp or cost[a, b] > agate[a]:
                        continue
                    matched[a] = ("app", kp84[t, b]); taken_kp.add(b)
            taken_p = set()
            unm = [i for i in range(len(tracks)) if i not in matched]
            if unm and props:                                                                 # pass 2: motion fallback (gated)
                cost = np.array([[np.linalg.norm(preds[i] - p) for p in props] for i in unm])
                for a, b in np.dstack(np.unravel_index(np.argsort(cost, axis=None), cost.shape))[0]:
                    i = unm[a]
                    if i in matched or b in taken_p or cost[a, b] > self.gate:
                        continue
                    matched[i] = ("mot", props[b]); taken_p.add(b)
            taken = taken_p
            for i, tr in enumerate(tracks):
                if i in matched:
                    q = matched[i][1]; tr["moved"] += float(np.linalg.norm(q - tr["pos"]))     # cumulative path
                    tr["vel"] = self.va * tr["vel"] + (1 - self.va) * (q - tr["pos"])
                    tr["pos"] = q; tr["miss"] = 0; tr["hits"] += 1
                else:                                                                         # coast/persist
                    tr["pos"] = tr["pred"]; tr["vel"] = tr["vel"] * self.decay
                    # survive only if SOME detection is near (a stopped real object still has an appearance
                    # keypoint within a loose presence gate; a SPURIOUS track in empty space has nothing → dies).
                    near_kp = len(kp84[t]) and np.linalg.norm(kp84[t] - tr["pred"], axis=1).min() < 2 * self.patch
                    near_pr = props and min(np.linalg.norm(p - tr["pred"]) for p in props) < 2 * self.patch
                    tr["miss"] = 0 if (near_kp or near_pr) else tr["miss"] + 1
                tr["age"] += 1
            tracks = [tr for tr in tracks if tr["miss"] < self.kill]
            # spawn new tracks from unmatched proposals far from existing tracks (new movers: shells / init tanks)
            for b, p in enumerate(props):
                if b in taken or len(tracks) >= self.max:
                    continue
                if not tracks or min(np.linalg.norm(tr["pos"] - p) for tr in tracks) > self.gate:
                    tracks.append(dict(id=nid, pos=p.copy(), vel=np.zeros(2), miss=0, age=0, hits=1, moved=0.0)); nid += 1
            per_frame.append([(tr["id"], tr["pos"].copy(), tr["age"], tr["hits"], tr["moved"]) for tr in tracks])
        per_frame.append(per_frame[-1] if per_frame else [])                                  # flow is T-1
        return per_frame, nid

    # ---- outputs ----
    def tracks(self, frames):
        return self._track(frames)[0]

    def seed_positions(self, frames, actions=None, n_dynamic=2):
        """(T, n_dynamic, 2) in [-1,1]. A confirmed track holds its slot for life (persistence is the tracker's
        job — coasting tracks stay alive); when a track dies its slot frees and a new track may take it. Empty
        slots carry forward the last position (so the binder never sees a gap)."""
        per_frame, _ = self._track(frames); T = len(per_frame)
        out = np.full((T, n_dynamic, 2), np.nan)
        slot_of = {}; carry = [None] * n_dynamic
        for t, dets in enumerate(per_frame):
            seen = {d[0] for d in dets}
            for tid in [k for k in slot_of if k not in seen]:                                 # track died → free slot
                del slot_of[tid]
            # MOVERS first (a real entity has moved; static clutter that accrues appearance hits has not), then
            # by hits (persistence). This is what separates the 2 tanks from stable maze-corner keypoints.
            for tid, pos, age, hits, moved in sorted(dets, key=lambda d: (0 if d[4] > self.patch else 1, -d[3])):
                if tid not in slot_of:
                    free = [s for s in range(n_dynamic) if s not in slot_of.values()]
                    if age < self.confirm or not free:
                        continue
                    slot_of[tid] = free[0]
                s = slot_of[tid]; carry[s] = pos
                out[t, s] = [pos[0] / 84 * 2 - 1, pos[1] / 84 * 2 - 1]
            for s in range(n_dynamic):                                                        # carry-forward fill
                if np.isnan(out[t, s, 0]) and carry[s] is not None:
                    out[t, s] = [carry[s][0] / 84 * 2 - 1, carry[s][1] / 84 * 2 - 1]
        return np.clip(np.nan_to_num(out, nan=0.0), -1, 1)
