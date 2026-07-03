"""
Segmentation-lite STAGE 1 front-end — a MOTION-COHERENCE object seed with a PERSISTENCE memory. GAME-GENERAL:
"group what moves together (common fate), and hold a thing that was moving and is now still." No appearance /
pixel-value segmentation, no tank/maze/barrel template — reused verbatim by Space Invaders.

  • localizer: dense flow → moving mask (adaptive motion floor) → connected components → motion-weighted
    centroid (Stage 0 proved this localizes a MOVING tank at 0.43–0.47× conv-patch in maze clutter).
  • persistence/tracker: N tracks (= n_dynamic slots), each a position + EMA velocity. Per frame, proposals are
    Hungarian-associated to predicted track positions; a matched track snaps to the proposal, an UNMATCHED track
    COASTS on its velocity (which decays → it holds the spot where a stopped object came to rest, recovering the
    standstill loss; and it carries a track through a crossing-merge until the blob splits). Slot index is fixed
    at track creation → stable identity (the thing that addresses the swap-rate blocker).

Agency stays action→(translation, curl); here curl is read at the (better) tracked position.
"""
from __future__ import annotations
import os, sys
import numpy as np
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from portability.combat_rotation_probe import farneback, decomp


class MotionSeed:
    def __init__(self, n_dynamic, patch=8.0, vel_alpha=0.5, assoc_cap=2.0, coast_decay=0.8,
                 min_area=4, num_actions=6):
        self.n = n_dynamic; self.patch = patch; self.va = vel_alpha; self.cap = assoc_cap * patch
        self.decay = coast_decay; self.min_area = min_area; self.num_actions = num_actions

    def _proposals(self, flow_t):
        mag = np.hypot(flow_t[..., 0], flow_t[..., 1])
        thr = max(0.5, float(np.percentile(mag, 92)))
        lab, k = ndimage.label(mag > thr)
        out = []
        for i in range(1, k + 1):
            ys, xs = np.where(lab == i)
            if len(xs) < self.min_area:
                continue
            w = mag[ys, xs]; ws = w.sum() + 1e-9
            out.append(np.array([(xs * w).sum() / ws, (ys * w).sum() / ws]))
        return out

    def track(self, frames):
        """returns (T, n_dynamic, 2) track positions in 84-px (nan before a slot is ever initialized)."""
        f = frames.astype(np.uint8) if frames.max() > 1 else (frames * 255).astype(np.uint8)
        flow = farneback(f); T = len(f)
        tracks = []                                                   # slot i -> dict(pos,vel,miss)
        traj = np.full((T, self.n, 2), np.nan)
        for t in range(flow.shape[0]):
            props = self._proposals(flow[t])
            preds = [tr["pos"] + tr["vel"] for tr in tracks]
            taken = set()
            # associate existing tracks to nearest proposal (greedy Hungarian-equivalent for tiny n)
            if tracks and props:
                cost = np.array([[np.linalg.norm(p - q) for q in props] for p in preds])
                order = np.dstack(np.unravel_index(np.argsort(cost, axis=None), cost.shape))[0]
                matched_tr = {}
                for ti, pj in order:
                    if ti in matched_tr or pj in taken or cost[ti, pj] > self.cap:
                        continue
                    matched_tr[ti] = pj; taken.add(pj)
                for ti, tr in enumerate(tracks):
                    if ti in matched_tr:
                        q = props[matched_tr[ti]]
                        tr["vel"] = self.va * tr["vel"] + (1 - self.va) * (q - tr["pos"])
                        tr["pos"] = q; tr["miss"] = 0
                    else:                                             # COAST: persistence through stop/merge
                        tr["pos"] = tr["pos"] + tr["vel"]; tr["vel"] = tr["vel"] * self.decay; tr["miss"] += 1
            else:
                for tr in tracks:
                    tr["pos"] = tr["pos"] + tr["vel"]; tr["vel"] = tr["vel"] * self.decay; tr["miss"] += 1
            # spawn new tracks from unmatched proposals (fixed slot count)
            for pj, q in enumerate(props):
                if pj in taken or len(tracks) >= self.n:
                    continue
                tracks.append(dict(pos=q.copy(), vel=np.zeros(2), miss=0)); taken.add(pj)
            for i, tr in enumerate(tracks):
                traj[t, i] = tr["pos"]
        traj[T - 1] = traj[T - 2] if T >= 2 else traj[T - 1]          # last frame: carry (flow is T-1 long)
        return traj

    def seed_positions(self, frames, actions=None):
        return np.clip(self.track(frames) / 84.0 * 2 - 1, -1, 1)      # (T, n, 2) in [-1,1]

    @staticmethod
    def _r2(oh, y):
        y = y - y.mean(0, keepdims=True); tot = (y ** 2).sum()
        if tot < 1e-7:
            return 0.0
        coef, *_ = np.linalg.lstsq(oh, y, rcond=None)
        return float(1 - ((y - oh @ coef) ** 2).sum() / tot)

    def curl_at(self, frames, traj84, R=7):
        """per-slot per-step curl at the TRACKED position (84-px). (T-1, n)."""
        f = frames.astype(np.uint8) if frames.max() > 1 else (frames * 255).astype(np.uint8)
        flow = farneback(f); curl = np.zeros((flow.shape[0], self.n))
        for t in range(flow.shape[0]):
            for i in range(self.n):
                if not np.isnan(traj84[t, i, 0]):
                    curl[t, i] = decomp(flow[t], traj84[t, i, 0], traj84[t, i, 1], R)[0]
        return curl

    def effector_by_flow(self, frames, actions, R=7):
        """action→(translation, curl) on the TRACKED slots — same general agency form, read on the tank now."""
        traj = self.track(frames); disp = np.diff(traj, axis=0); curl = self.curl_at(frames, traj, R)
        n = min(len(disp), len(curl), len(actions))
        oh = np.eye(self.num_actions, dtype=np.float32)[np.asarray(actions[:n], int)]
        oh = oh - oh.mean(0, keepdims=True)
        r2t = np.array([self._r2(oh, np.nan_to_num(disp[:n, i])) for i in range(self.n)])
        r2c = np.array([self._r2(oh, np.nan_to_num(curl[:n, i])[:, None]) for i in range(self.n)])
        return int(np.argmax(r2t + r2c)), dict(r2_trans=r2t, r2_curl=r2c)
