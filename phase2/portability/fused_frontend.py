"""
FusedFrontEnd — ONE variable-count motion⊕appearance perception front-end for ALL games (removes the
selection-by-game scaffold: Breakout/Pong learned-Transporter vs Combat blob-MOT). STRUCTURE is the fixed prior
(unchanged from combat_blob_mot + combat_appearance_mot): magno frame-diff blobs ⊕ parvo appearance region-grow,
size-graded by proto-object region-grow, tracked by CV + gated Hungarian + size-graded coast + spawn-confirm.
ONLY the ~8 Combat-tuned scalar constants are replaced by SELF-CALIBRATION from per-frame image statistics — no
per-game branch, no per-game constant. Variable-count subsumes fixed-count (a constant cast never spawns/dies).

Two interfaces (drop-in):
  • track(frames)                       → per-frame [(id,(x,y),size)] in 84px  → mot_to_slots (Combat / variable)
  • seed_positions(frames, acts, n_dyn) → (T,n_dyn,2) in [-1,1]               → SeedCandidates (Breakout/Pong / fixed)

Calibrated thresholds (the generality audit), all per-EPISODE from the frames, logged in self.cal:
  (a) image-stats:  θ_bg  ← adaptive 3-class Otsu (merges the upper classes when they are one bright entity
                            cluster ⇒ fields-present games get the wall|entity split, fieldless games the
                            bg|entity split); θ_d ← 0.3·θ_bg (a pixel "moved" iff it changed by ≳30% of the
                            entity-detection contrast); τ region-grow tol = 0.18 of the 8-bit RANGE (relative,
                            not a level); ρ size-split ← valley of a 1-D 2-means on the candidate-size dist.
  (b) dynamics:     gate ← 5·median inter-frame candidate motion (velocity prior from observed motion);
                    kill_large/kill_small tied to the ρ SIZE CLASS (large=persistent coast long, small=
                    transient die fast — a persistence prior, not a game constant).
  (c) residual:     vel_alpha, confirm, min_move, decay = generic tracker defaults (not game-specific); flagged
                    for cross-game-held-out optimization only if a gate needs it (none did → left as defaults).
"""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from portability.combat_vc import mot_to_slots


# ---------- (a) image-statistics calibration ----------
def _otsu3(frame, bins=64):
    h, e = np.histogram(frame.ravel(), bins=bins, range=(0, 256)); h = h.astype(float); h /= h.sum()
    w = np.cumsum(h); mids = (e[:-1] + e[1:]) / 2; mu = np.cumsum(h * mids); muT = mu[-1]
    best = -1.0; out = (mids[bins // 3], mids[2 * bins // 3], (0.0, 128.0, 255.0))
    for i in range(1, bins - 1):
        for j in range(i + 1, bins):
            w0, w1, w2 = w[i - 1], w[j - 1] - w[i - 1], 1 - w[j - 1]
            if min(w0, w1, w2) < 1e-6:
                continue
            m0 = mu[i - 1] / w0; m1 = (mu[j - 1] - mu[i - 1]) / w1; m2 = (muT - mu[j - 1]) / w2
            v = w0 * (m0 - muT) ** 2 + w1 * (m1 - muT) ** 2 + w2 * (m2 - muT) ** 2
            if v > best:
                best = v; out = (mids[i], mids[j], (m0, m1, m2))
    return out


def entity_threshold(frame):
    """θ_bg: adaptive 3-class Otsu. If the upper two classes are ONE bright cluster (a fieldless game: the
    'middle' level IS an entity, e.g. Pong paddle 200 vs ball 255), merge them ⇒ use the lower threshold
    (bg|entity). Else a genuine field is present (Combat bg|wall|entity) ⇒ use the upper threshold (wall|entity)."""
    t_lo, t_hi, (m0, m1, m2) = _otsu3(frame)
    return float(t_lo if (m2 - m1) < 0.5 * (m1 - m0) else t_hi)


# ---------- channels (STRUCTURE unchanged) ----------
def _magno(f0, f1, theta_d):
    d = np.abs(f1.astype(np.int16) - f0.astype(np.int16)) > theta_d
    lab, n = ndimage.label(d)
    if not n:
        return []
    cents = ndimage.center_of_mass(d, lab, range(1, n + 1)); sz = ndimage.sum(d, lab, range(1, n + 1))
    return [(c[1], c[0], float(s)) for c, s in zip(cents, sz)]


def _parvo(frame, theta_bg, static=None):
    # appearance entities = bright NOW but NOT part of the STATIC field (bricks/walls are bright every frame;
    # entities — even a slow/still mover — are not in the temporal median). Generalizes wall/brick exclusion
    # without an intensity rule that fails when the field spans many levels (Breakout colored bricks 80-130).
    m = frame > theta_bg
    if static is not None:
        m = m & (static <= theta_bg)
    lab, n = ndimage.label(m)
    if not n:
        return []
    cents = ndimage.center_of_mass(m, lab, range(1, n + 1)); sz = ndimage.sum(m, lab, range(1, n + 1))
    return [(c[1], c[0], float(s)) for c, s in zip(cents, sz) if s >= 1]


def _region(frame, cx, cy, tau, floor, cap=200):
    """proto-object region-grow (build-5): connected pixels of intensity similar to the seed → (size, centroid)."""
    Hf, Wf = frame.shape; x, y = int(round(cx)), int(round(cy))
    if not (0 <= x < Wf and 0 <= y < Hf) or frame[y, x] < floor:
        return 0, (cx, cy)
    sim = np.abs(frame.astype(np.float32) - float(frame[y, x])) < tau
    lab, n = ndimage.label(sim)
    if lab[y, x] == 0:
        return 0, (cx, cy)
    ys, xs = np.where(lab == lab[y, x])
    return min(len(xs), cap), (float(xs.mean()), float(ys.mean()))


def _two_means_split(sizes):
    """ρ: valley between a small and large size cluster (1-D 2-means). Single cluster ⇒ +inf (no split)."""
    s = np.asarray(sizes, float)
    if len(s) < 8 or s.max() - s.min() < 4:
        return np.inf
    c = np.array([np.percentile(s, 20), np.percentile(s, 80)])
    for _ in range(15):
        a = (np.abs(s[:, None] - c[None]) ).argmin(1)
        for k in range(2):
            if (a == k).any():
                c[k] = s[a == k].mean()
    return float(c.mean()) if c[1] - c[0] > 3 else np.inf


class FusedFrontEnd:
    def __init__(self, max_tracks=8, gate_c=4.0, kill_large=16, kill_small=2, confirm=3,
                 vel_alpha=0.5, decay=0.85, min_move=3.0, dedup=3.0, rho_scale=1.0,
                 use_magno=True, use_parvo=True, pin=False, pin_W=6, pin_gate_mult=2.5, pin_coast=8):
        self.max = max_tracks; self.gate_c = gate_c; self.kl = int(kill_large); self.ks = int(kill_small)
        self.confirm = int(confirm); self.va = vel_alpha; self.decay = decay; self.min_move = min_move
        self.dedup = dedup; self.rho_scale = rho_scale; self.use_magno = use_magno; self.use_parvo = use_parvo
        # IDENTITY-PINNING (Part 2): a track that survives pin_W frames is MATURE → re-acquires with a larger
        # gate (bounce-robust), coasts longer but REVOCABLY (a despawned mature track still dies after pin_coast →
        # no shell ghosting), and suppresses spawns in its neighborhood (no re-spawn under a new id). Keyed on
        # track PERSISTENCE (a measured signal), no game branch. pin=False ⇒ exact prior behavior.
        self.pin = pin; self.pin_W = int(pin_W); self.pin_gate_mult = pin_gate_mult; self.pin_coast = int(pin_coast)
        self.cal = {}

    def _calibrate(self, f):
        T = len(f); idx = range(1, min(T, 60))
        theta_bg = float(np.median([entity_threshold(f[t]) for t in idx]))
        theta_d = max(2.0, 0.3 * theta_bg)
        tau = 0.18 * 255.0; floor = 0.25 * theta_bg
        # gather candidate sizes + inter-frame motion scale for ρ and gate
        sizes = []; motion = []
        for t in idx:
            cand = _magno(f[t - 1], f[t], theta_d) + _parvo(f[t], theta_bg, self._static)
            P = np.array([[c[0], c[1]] for c in cand]) if cand else np.zeros((0, 2))
            for c in cand:
                r, _ = _region(f[t], c[0], c[1], tau, floor); sizes.append(r if r > 0 else c[2])
            if t > 1 and len(P) and len(self._prevP):
                D = np.hypot(P[:, None, 0] - self._prevP[None, :, 0], P[:, None, 1] - self._prevP[None, :, 1])
                motion.extend(D.min(1).tolist())                            # per-candidate nearest-match step
            self._prevP = P
        rho = _two_means_split(sizes) * self.rho_scale
        # gate must accommodate the FASTEST entities (shells), not the median (dominated by slow/still tanks):
        # use a high motion percentile so a fast mover's CV-predicted jump still associates.
        mscale = float(np.percentile(motion, 90)) if len(motion) > 5 else 2.0
        gate = max(8.0, self.gate_c * mscale)
        self.cal = dict(theta_bg=theta_bg, theta_d=theta_d, tau=tau, floor=floor, rho=rho,
                        gate=gate, mscale=mscale, kill_large=self.kl, kill_small=self.ks)
        return self.cal

    def track(self, frames):
        f = frames if frames.dtype == np.uint8 else (frames * 255).astype(np.uint8)
        self._static = np.median(f.astype(np.float32), axis=0)              # static field (bricks/walls) for parvo
        self._prevP = np.zeros((0, 2)); c = self._calibrate(f)
        tbg, td, tau, floor, rho, gate = c["theta_bg"], c["theta_d"], c["tau"], c["floor"], c["rho"], c["gate"]
        tracks = []; nid = 0; per = [[]]
        for t in range(1, len(f)):
            cand = _magno(f[t - 1], f[t], td) + _parvo(f[t], tbg, self._static)   # magno ⊕ parvo (static-field-free)
            # size-grade via region-grow; large (≥ρ) → region centroid (whole object), small → blob/CC centroid
            regs = [_region(f[t], cx, cy, tau, floor) for cx, cy, _ in cand]
            bsz = [(r[0] if r[0] > 0 else s) for (cx, cy, s), r in zip(cand, regs)]
            # CENTROID: prefer the region-grow centroid whenever it succeeds — it's the true object CENTER for
            # shells AND tanks (frame-diff sits on the moving EDGE, lesson #8). ρ governs only the coast class.
            bpos = [np.array(r[1]) if (r[0] > 0) else np.array([cx, cy])
                    for (cx, cy, s), r in zip(cand, regs)]
            # dedup co-located candidates (magno+parvo find the same mover)
            keepc = []
            for j in range(len(cand)):
                if all(np.hypot(bpos[j][0] - bpos[k][0], bpos[j][1] - bpos[k][1]) > self.dedup for k in keepc):
                    keepc.append(j)
            bpos = [bpos[j] for j in keepc]; bsz = [bsz[j] for j in keepc]
            for tr in tracks:
                tr["pred"] = tr["pos"] + tr["vel"]
            matched = set(); assigned = set()
            if tracks and bpos:
                C = np.array([[np.hypot(tr["pred"][0] - bpos[j][0], tr["pred"][1] - bpos[j][1])
                               for j in range(len(bpos))] for tr in tracks])
                for i, j in zip(*linear_sum_assignment(C)):
                    thr = gate * (self.pin_gate_mult if (self.pin and tracks[i]["hits"] >= self.pin_W) else 1.0)
                    if C[i, j] <= thr:                                       # mature tracks re-acquire wider (bounce)
                        tr = tracks[i]; q = bpos[j]; tr["moved"] += float(np.linalg.norm(q - tr["pos"]))
                        tr["vel"] = self.va * tr["vel"] + (1 - self.va) * (q - tr["pos"]); tr["pos"] = q
                        tr["miss"] = 0; tr["hits"] += 1; tr["region"] = 0.7 * tr["region"] + 0.3 * bsz[j]
                        matched.add(i); assigned.add(j)
            keep = []
            for i, tr in enumerate(tracks):
                if i in matched:
                    keep.append(tr); continue
                mature = self.pin and tr["hits"] >= self.pin_W
                # mature track on a MISS: do NOT extrapolate (CV overshoots a bounce by ~2×speed → it loses the
                # reversed ball); stay at last pos so the wide re-acq gate finds the bounced ball nearby.
                if not mature:
                    tr["pos"] = tr["pred"]
                tr["vel"] = tr["vel"] * self.decay; tr["miss"] += 1
                ka = self.pin_coast if mature else (self.kl if tr["region"] >= rho else self.ks)   # revocable coast
                if tr["miss"] < ka:
                    keep.append(tr)
            tracks = keep
            for j in range(len(bpos)):
                if j in assigned or len(tracks) >= self.max:
                    continue
                # SIZE-AWARE spawn-suppression: a new candidate is a duplicate only of a SAME-size-class track
                # nearby. Else parvo's strong large (tank) tracks would suppress a small (shell) spawning at the
                # muzzle within `gate` — the magno⊕parvo fusion interaction that was eating shells.
                same = [tr for tr in tracks if (tr["region"] >= rho) == (bsz[j] >= rho)
                        or (self.pin and tr["hits"] >= self.pin_W)]               # mature track owns its neighborhood
                if same and min(np.hypot(tr["pos"][0] - bpos[j][0], tr["pos"][1] - bpos[j][1]) for tr in same) <= gate:
                    continue
                tracks.append(dict(id=nid, pos=bpos[j].astype(float).copy(), vel=np.zeros(2), miss=0, age=0,
                                   hits=1, region=float(bsz[j]), moved=0.0)); nid += 1
            for tr in tracks:
                tr["age"] += 1
            per.append([(tr["id"], tr["pos"].copy(), tr["region"]) for tr in tracks
                        if tr["hits"] >= self.confirm and (tr["moved"] > self.min_move or tr["age"] < 12
                                                           or tr["region"] >= rho)])
        return per

    def seed_positions(self, frames, actions=None, n_dynamic=2, candidate=None):
        """SeedCandidates drop-in: variable tracks → mot_to_slots(ns=n_dynamic) → (T,n_dynamic,2) in [-1,1]."""
        f = frames if frames.dtype == np.uint8 else (frames * 255).astype(np.uint8)
        pos, pres = mot_to_slots(self.track(f), ns=n_dynamic)
        return pos.astype(np.float32)
