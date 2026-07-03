"""
Combat build-10 GATE 1 — purpose-built BLOB multi-object tracker for the shell-dense regime (the deferred
variable-count MOT, LEDGER row 4/8). Proposals = FRAME-DIFF blobs (the 100%-shell detector, NOT optical flow
which misses tiny shells). Each blob is SIZE-graded by a proto-object region-grow (large→tank, small→shell — a
general prior, no entity typing, no value constant beyond a background floor). Tracker = CV-predict + gated
Hungarian + SIZE-GRADED coast (tanks coast long to bridge the rotating-in-place aiming gap; shells die fast on
despawn so their slot frees) + spawn-with-confirm (kills transient maze/occlusion spurious blobs). Motion-primary
(everything in Combat moves), flipping the Pong-era still-opponent appearance default.

    python -m portability.combat_blob_mot          # Gate-1 track-level: tanks + shells, spurious
"""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from sim import CombatCore
import portability.combat_episodes as ce
from portability.combat_shells import AIM_CFG

W, H = 200.0, 240.0


def _blobs(f0, f1, thr=40):
    d = np.abs(f1.astype(np.int16) - f0.astype(np.int16)) > thr
    lab, n = ndimage.label(d)
    if not n:
        return []
    cents = ndimage.center_of_mass(d, lab, range(1, n + 1)); sz = ndimage.sum(d, lab, range(1, n + 1))
    return [(c[1], c[0], float(s)) for c, s in zip(cents, sz)]            # (x,y,diff-area) in 84px


def _region(frame, cx, cy, tol=0.18, cap=200):
    """proto-object at a blob (build-5 region-grow): connected pixels of intensity similar to the seed. Returns
    (size, centroid). Frame-diff sits on the moving EDGE (lesson #8); region-grow recovers the whole figure, so
    the CENTROID is the object's CENTER — the tank body center from a barrel/edge blob, the shell from itself.
    Background (dark) → (0, blob). No per-game value constant (similarity, not a level)."""
    Hf, Wf = frame.shape; x, y = int(round(cx)), int(round(cy))
    if not (0 <= x < Wf and 0 <= y < Hf) or frame[y, x] < 30:
        return 0, (cx, cy)
    sim = np.abs(frame.astype(np.float32) - float(frame[y, x])) < tol * 255
    lab, n = ndimage.label(sim)
    if lab[y, x] == 0:
        return 0, (cx, cy)
    ys, xs = np.where(lab == lab[y, x])
    return min(len(xs), cap), (float(xs.mean()), float(ys.mean()))


class BlobMOT:
    def __init__(self, max_tracks=8, gate=11.0, kill_tank=16, kill_shell=2, confirm=3,
                 vel_alpha=0.5, decay=0.85, tank_region=10, min_move=3.0):
        self.max = max_tracks; self.gate = gate; self.kt = kill_tank; self.ks = kill_shell
        self.confirm = confirm; self.va = vel_alpha; self.decay = decay; self.tank_region = tank_region
        self.min_move = min_move

    def track(self, frames):
        f = frames if frames.dtype == np.uint8 else (frames * 255).astype(np.uint8)
        T = len(f); tracks = []; nid = 0; per = [[]]
        for t in range(1, T):
            blobs = _blobs(f[t - 1], f[t]); regs = [_region(f[t], x, y) for x, y, _ in blobs]
            bsz = [r[0] for r in regs]
            bpos = [np.array(regs[j][1]) if regs[j][0] >= self.tank_region else np.array(blobs[j][:2]) for j in range(len(blobs))]
            for tr in tracks:
                tr["pred"] = tr["pos"] + tr["vel"]
            matched = set(); assigned = set()
            if tracks and blobs:
                C = np.array([[np.hypot(tr["pred"][0] - bpos[j][0], tr["pred"][1] - bpos[j][1]) for j in range(len(blobs))] for tr in tracks])
                for i, j in zip(*linear_sum_assignment(C)):
                    if C[i, j] <= self.gate:
                        tr = tracks[i]; q = bpos[j]; tr["moved"] += float(np.linalg.norm(q - tr["pos"]))
                        tr["vel"] = self.va * tr["vel"] + (1 - self.va) * (q - tr["pos"]); tr["pos"] = q
                        tr["miss"] = 0; tr["hits"] += 1; tr["region"] = 0.7 * tr["region"] + 0.3 * bsz[j]
                        matched.add(i); assigned.add(j)
            keep = []
            for i, tr in enumerate(tracks):
                if i in matched:
                    keep.append(tr); continue
                tr["pos"] = tr["pred"]; tr["vel"] = tr["vel"] * self.decay; tr["miss"] += 1   # coast
                ka = self.kt if tr["region"] >= self.tank_region else self.ks                 # SIZE-GRADED kill
                if tr["miss"] < ka:
                    keep.append(tr)
            tracks = keep
            for j in range(len(blobs)):                                                      # spawn
                if j in assigned or len(tracks) >= self.max:
                    continue
                if tracks and min(np.hypot(tr["pos"][0] - bpos[j][0], tr["pos"][1] - bpos[j][1]) for tr in tracks) <= self.gate:
                    continue
                tracks.append(dict(id=nid, pos=bpos[j].astype(float).copy(), vel=np.zeros(2), miss=0, age=0,
                                   hits=1, region=float(bsz[j]), moved=0.0)); nid += 1
            for tr in tracks:
                tr["age"] += 1
            # report a confirmed track only if it has actually TRANSLATED (a static wall-occlusion region-grow
            # flickers in place → low cumulative motion → suppressed) OR is a fresh mover (new shell)
            per.append([(tr["id"], tr["pos"].copy(), tr["region"]) for tr in tracks
                        if tr["hits"] >= self.confirm and (tr["moved"] > self.min_move or tr["age"] < 12)])
        return per


def gate(n_eps=15, base=50000, **kw):
    mot = BlobMOT(**kw); tl = tt = sl = st = 0; trk_tot = 0; spur = 0
    for ep in range(n_eps):
        s = base + ep
        f, tanks, head, a, _ = ce.episode(s, decorrelate=False, policy="aim")
        if len(f) < 25:
            continue
        g = CombatCore(AIM_CFG()); g.reset(s); sh_t = []
        for t in range(len(a)):
            sh_t.append([(q["x"], q["y"]) for q in g.shells]); g.step(int(a[t]))
        per = mot.track(f)
        for t in range(len(f)):
            trk = [(p[0] / 84 * W, p[1] / 84 * H, reg) for (_id, p, reg) in (per[t] if t < len(per) else [])]
            for e in range(2):
                tt += 1; tl += any(np.hypot(tanks[t, e, 0] - x, tanks[t, e, 1] - y) < 12 for x, y, _ in trk)
            for sx, sy in (sh_t[t] if t < len(sh_t) else []):
                st += 1; sl += any(np.hypot(sx - x, sy - y) < 6 for x, y, _ in trk)
            ents = [(tanks[t, 0, 0], tanks[t, 0, 1]), (tanks[t, 1, 0], tanks[t, 1, 1])] + list(sh_t[t] if t < len(sh_t) else [])
            for x, y, _ in trk:
                trk_tot += 1; spur += all(np.hypot(ex - x, ey - y) >= 12 for ex, ey in ents)
    print("=" * 80)
    print(f"GATE 1 — BLOB-MOT (frame-diff + size-graded coast), {n_eps} eps  {kw}")
    print("-" * 80)
    print(f"  TANK  track-localization @12px (coast-bridged): {100*tl/max(tt,1):.1f}%")
    print(f"  SHELL track-localization @6px:                  {100*sl/max(st,1):.1f}%")
    print(f"  spurious tracks (near no entity):               {100*spur/max(trk_tot,1):.1f}%")
    print("-" * 80)
    ok = tl / max(tt, 1) > 0.85 and sl / max(st, 1) > 0.80 and spur / max(trk_tot, 1) < 0.20
    print(f"  tanks>85% AND shells>80% AND spurious<20%? {'YES → Gate 2 (binding)' if ok else 'NO — tune'}")
    print("=" * 80)


if __name__ == "__main__":
    gate()
