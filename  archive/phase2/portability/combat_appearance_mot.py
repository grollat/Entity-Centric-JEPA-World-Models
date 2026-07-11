"""
APPEARANCE-based multi-object tracker for Combat presence labelling (game-GENERAL perception: "bright connected
blobs", no game semantics). Frame-diff MOT (combat_blob_mot) tracks via MOTION, so a tank that ROTATES in place
to aim produces no body-center motion → its track flickers/dies and barrel-edge motion manufactures spurious
shell tracks (measured: tank-count error 1.13, shell over-detection 3.75x under the aim/shoot policy). An
appearance detector sees an object whether it moves or not, so presence is stable (tank-count error 0.07).

Detector: threshold the frame above the wall level, connected-components, size-grade (large→tank, small→shell).
Tracker: per-frame Hungarian on position with a small gate; spawn on unmatched detection, coast a few frames then
kill. Returns the SAME per-frame format as BlobMOT.track — list[t] of (id, pos(x,y), size) — so mot_to_slots and
the rest of the VC pipeline are unchanged.

This lives in the MEASUREMENT layer (probing/labelling), never in the model/training path.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

WALL_LEVEL = 150        # tanks render 200, shells 255, walls 120 → >150 isolates entities from the field
MIN_AREA = 2            # ignore single-pixel speckle
TANK_AREA = 15          # area split: tank blobs ~38-46px, shell blobs ~6px (well separated)


def detect(frame):
    """generic appearance blobs: (x, y, area) for each bright connected component."""
    m = frame > WALL_LEVEL
    lab, n = ndimage.label(m)
    if n == 0:
        return []
    sz = ndimage.sum(m, lab, range(1, n + 1)); cen = ndimage.center_of_mass(m, lab, range(1, n + 1))
    return [(cen[i][1], cen[i][0], float(sz[i])) for i in range(n) if sz[i] >= MIN_AREA]


class AppearanceMOT:
    def __init__(self, max_tracks=7, gate=8.0, kill=4, vel_alpha=0.5):
        self.max = max_tracks; self.gate = gate; self.kill = kill; self.va = vel_alpha

    def track(self, frames):
        f = frames if frames.dtype == np.uint8 else (frames * 255).astype(np.uint8)
        tracks = []; nid = 0; per = [[]]
        for t in range(1, len(f)):
            dets = detect(f[t])
            dpos = [np.array([d[0], d[1]]) for d in dets]; dsz = [d[2] for d in dets]
            for tr in tracks:
                tr["pred"] = tr["pos"] + tr["vel"]
            matched = set(); assigned = set()
            if tracks and dets:
                C = np.array([[np.hypot(tr["pred"][0] - dpos[j][0], tr["pred"][1] - dpos[j][1])
                               for j in range(len(dets))] for tr in tracks])
                for i, j in zip(*linear_sum_assignment(C)):
                    if C[i, j] <= self.gate:
                        tr = tracks[i]; q = dpos[j]
                        tr["vel"] = self.va * tr["vel"] + (1 - self.va) * (q - tr["pos"]); tr["pos"] = q
                        tr["miss"] = 0; tr["size"] = 0.7 * tr["size"] + 0.3 * dsz[j]
                        matched.add(i); assigned.add(j)
            keep = []
            for i, tr in enumerate(tracks):
                if i in matched:
                    keep.append(tr); continue
                tr["pos"] = tr["pred"]; tr["vel"] = tr["vel"] * 0.85; tr["miss"] += 1   # coast
                if tr["miss"] < self.kill:
                    keep.append(tr)
            tracks = keep
            for j in range(len(dets)):                                                  # spawn unmatched
                if j in assigned or len(tracks) >= self.max:
                    continue
                if tracks and min(np.hypot(tr["pos"][0] - dpos[j][0], tr["pos"][1] - dpos[j][1])
                                  for tr in tracks) <= self.gate:
                    continue
                tracks.append(dict(id=nid, pos=dpos[j].astype(float).copy(), vel=np.zeros(2),
                                   miss=0, size=dsz[j])); nid += 1
            per.append([(tr["id"], tr["pos"].copy(), tr["size"]) for tr in tracks])
        return per
