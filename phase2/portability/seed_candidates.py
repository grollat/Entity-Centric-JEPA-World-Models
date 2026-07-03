"""
Seed-robustness candidates (C0–C3) behind ONE shared front-end, for the seed-robustness experiment. All are
PIXELS-ONLY and game-general (no names/axes/counts/per-game constants). Each candidate scores "objectness"
per Transporter channel; selection = the action-discovered effector + the top-(n-1) deduped channels by that
score. True state is NEVER used here (it is eval-only, in the scoring harness).

Biological framing:
  C0 motion       — magnocellular / "the frog": rank by motion magnitude (the current seed; blind to still).
  C1 structural   — parvocellular / sustained: rank by the Transporter detector's CONFIDENCE (heatmap peak
                    concentration) — "is there a real, sharp feature here?", motion-free → sees the still.
  C2 self-motion  — microsaccade / active sensing: jitter the read-frame and rank by how well a channel
                    TRACKS the induced shift (a real object moves with the sensor; noise does not).
  C3 hybrid       — union of normalized C0∪C1∪C2 (magno catches fast, parvo/active catch slow).

Shared DEDUP (the cheap-test finding): the detector often puts 2 keypoints on a fast entity (the ball),
which eats slots and starves a slow entity. Merge channels whose trajectories overlap, keeping the
higher-objectness representative — game-general, no constant beyond a normalized-distance threshold.
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.transporter import Transporter

CANDIDATES = ["C0", "C1", "C2", "C3"]

# Deployment-time PERCEPTION-CHANNEL config — chosen by PLATFORM, not baked in. Both C1 and C2 achieve clean
# slow-entity binding-separation (gap +0.76 / +0.79 on decorrelated Pong); they differ only in cost:
#   C2 (self-motion/microsaccade) — BASE/DEFAULT: marginally best separation (+0.79); its read-frame-jitter
#      probes are ~5× in software but FREE on robotic vision HW that already microsaccades the sensor (the
#      target platform), so cost is not the deciding factor — separation quality is.
#   C1 (structural/parvocellular) — software-cheap (~2×) fallback when probe cost matters: SEED_MODE=C1.
#   C3 hybrid / C0 motion-only (the original bug) also selectable for ablation.
# Override per deployment via the SEED_MODE env var; otherwise the constructor default.
DEFAULT_SEED_MODE = os.environ.get("SEED_MODE", "C2")


class SeedCandidates:
    def __init__(self, dev, ckpt, num_actions=4, dedup_eps=0.12, mode=None, refine=None, refine_win=7):
        sd = torch.load(ckpt, map_location=dev)
        self.net = Transporter(K=sd["K"]).to(dev); self.net.load_state_dict(sd["model"]); self.net.eval()
        self.dev = dev; self.K = sd["K"]; self.num_actions = num_actions; self.dedup_eps = dedup_eps
        self.refine = refine; self.refine_win = refine_win   # 'centroid' → object-blob centroid (part→object fix)
        self.mode = mode or DEFAULT_SEED_MODE                # the configured perception channel (C0–C3)
        if self.mode not in CANDIDATES:
            raise ValueError(f"SEED_MODE {self.mode!r} not in {CANDIDATES}")

    def _refine_centroid(self, frames, kp):
        """GAME-AGNOSTIC part→object fix: snap each keypoint to the intensity CENTROID of the local pixel blob
        (a protruding rotating part — e.g. a tank barrel — pulls the detector's peak off the hull; the blob
        centroid sits on the object). Window in 84-px; intensity-weighted (no value/threshold constant)."""
        win = self.refine_win; out = kp.copy()
        for t in range(len(frames)):
            f = frames[t]
            for k in range(self.K):
                cx = (kp[t, k, 0] + 1) / 2 * 84; cy = (kp[t, k, 1] + 1) / 2 * 84
                x0, x1 = max(0, int(cx - win)), min(84, int(cx + win) + 1)
                y0, y1 = max(0, int(cy - win)), min(84, int(cy + win) + 1)
                sub = f[y0:y1, x0:x1]
                if sub.sum() > 1e-4:
                    ys, xs = np.mgrid[y0:y1, x0:x1]; w = sub / sub.sum()
                    out[t, k] = [(w * xs).sum() / 84 * 2 - 1, (w * ys).sum() / 84 * 2 - 1]
        return out

    @torch.no_grad()
    def keypoints(self, frames):
        frames = frames.astype(np.float32)
        x = torch.from_numpy(frames)[:, None].to(self.dev)
        kp = torch.cat([self.net.keypoints(x[i:i+256]) for i in range(0, len(x), 256)]).cpu().numpy()
        if self.refine == "centroid":
            kp = self._refine_centroid(frames, kp)
        elif self.refine == "ema":                           # temporal smoothing: barrel oscillation averages
            a = 0.6                                           # to the hull center (lag tradeoff — reported)
            for t in range(1, len(kp)):
                kp[t] = a * kp[t - 1] + (1 - a) * kp[t]
        return kp

    @torch.no_grad()
    def _confidence(self, frames):
        """C1: per-channel heatmap peak concentration (softmax max), averaged over the window. Motion-free."""
        x = torch.from_numpy(frames.astype(np.float32))[:, None].to(self.dev)
        out = []
        for i in range(0, len(x), 256):
            maps = self.net.kpt_head(self.net.kpt_trunk(x[i:i+256]))          # (B,K,h,w)
            p = F.softmax(maps.reshape(maps.shape[0], self.K, -1), dim=-1)
            out.append(p.max(-1).values.cpu().numpy())
        return np.concatenate(out).mean(0)                                    # (K,)

    @torch.no_grad()
    def _jitter_coherence(self, frames, kp, pix=3):
        """C2: shift the read-frame by ±pix px (a microsaccade); rank channels by cosine alignment of the
        observed keypoint displacement with the applied shift (a real object tracks the sensor)."""
        x = torch.from_numpy(frames.astype(np.float32))[:, None].to(self.dev)
        coh = np.zeros(self.K); n = 0
        for dx, dy in [(pix, 0), (-pix, 0), (0, pix), (0, -pix)]:
            ks = []
            xs = torch.roll(x, shifts=(dy, dx), dims=(-2, -1))
            for i in range(0, len(xs), 256):
                ks.append(self.net.keypoints(xs[i:i+256]).cpu().numpy())
            obs = np.concatenate(ks) - kp                                     # (T,K,2)
            exp = np.array([dx / 84 * 2, dy / 84 * 2])
            cos = (obs @ exp) / (np.linalg.norm(obs, axis=-1) * np.linalg.norm(exp) + 1e-8)
            coh += np.nanmean(cos, axis=0); n += 1
        return coh / n                                                        # (K,)

    def _motion(self, kp):
        return np.mean(np.linalg.norm(np.diff(kp, axis=0), axis=-1), axis=0)  # (K,)

    def _effector_channel(self, kp, actions):
        disp = np.diff(kp, axis=0); a = np.asarray(actions[:disp.shape[0]], int)
        oh = np.eye(self.num_actions, dtype=np.float32)[a]; oh = oh - oh.mean(0, keepdims=True)
        r2 = np.zeros(self.K)
        for k in range(self.K):
            y = disp[:, k] - disp[:, k].mean(0, keepdims=True); tot = (y ** 2).sum() + 1e-8
            coef, *_ = np.linalg.lstsq(oh, y, rcond=None)
            r2[k] = 1 - ((y - oh @ coef) ** 2).sum() / tot
        return int(np.argmax(r2))

    @staticmethod
    def _r2(oh, y):
        """R² of regressing y (T,d) on the centred action one-hot oh (T,A). Scale-free per target block. A
        (near-)CONSTANT target carries no agency signal → R²=0, NOT the 1−0/ε≈1 a tiny denominator would give
        (a zero-variance flow channel, e.g. a keypoint on static background, must not spuriously read as a
        perfectly action-predicted effector — this is the no-regression guard)."""
        y = y - y.mean(0, keepdims=True); tot = (y ** 2).sum()
        if tot < 1e-7:
            return 0.0
        coef, *_ = np.linalg.lstsq(oh, y, rcond=None)
        return float(1 - ((y - oh @ coef) ** 2).sum() / tot)

    @torch.no_grad()
    def flow_curl(self, frames, kp, R=7):
        """per-CHANNEL, per-step CURL ω of dense optic flow in a body-sized window at each keypoint — the
        generic MST/MSTd pose-CHANGE signal (vorticity of the first-order flow). R is a small fixed window in
        84-px (object scale), NO per-game constant; per-step (w=1) so ω aligns to the single action that caused
        it. Returns (T-1, K). Game-agnostic: curl operator only, no template, no pixel-value masking."""
        from portability.combat_rotation_probe import farneback, decomp        # shared flow operators
        f = frames.astype(np.float32)
        f = np.clip(f * 255.0 if f.max() <= 1.0 else f, 0, 255).astype(np.uint8)
        flow = farneback(f); Hh, Ww = f.shape[1], f.shape[2]
        curl = np.zeros((flow.shape[0], self.K))
        for t in range(flow.shape[0]):
            for k in range(self.K):
                cx = (kp[t, k, 0] + 1) / 2 * Ww; cy = (kp[t, k, 1] + 1) / 2 * Hh
                curl[t, k] = decomp(flow[t], cx, cy, R)[0]
        return curl

    def effector_by_flow(self, frames, kp, actions, R=7):
        """RE-POSED AGENCY (general, MST-grounded): effector = argmax_channel of action→(translation, curl).
        A STRICT generalization of action→displacement — the translation block is the old detector verbatim, the
        curl block only ADDS, so when ω≈0 (Pong/Breakout paddles) the ranking is unchanged and it reduces to the
        old detector; the curl term lifts a rotate-in-place effector (a tank) that displacement can't see.
        R (curl window, 84-px) is a small body-sized window; widening it past the seed's localization error does
        NOT help (an R-sweep showed curl gets DILUTED by static background + the other tank, halving wcurl), so
        agency stays partly hostage to localization rather than decoupled from it. Returns
        (eff_channel, {r2_trans, r2_curl, combined})."""
        disp = np.diff(kp, axis=0); curl = self.flow_curl(frames, kp, R=R)      # (T-1,K,2), (T-1,K)
        n = min(len(disp), len(curl), len(actions))
        oh = np.eye(self.num_actions, dtype=np.float32)[np.asarray(actions[:n], int)]
        oh = oh - oh.mean(0, keepdims=True)
        r2t = np.array([self._r2(oh, disp[:n, k]) for k in range(self.K)])      # action→(dx,dy) — old detector
        r2c = np.array([self._r2(oh, curl[:n, k][:, None]) for k in range(self.K)])  # action→curl — new term
        combined = r2t + r2c
        return int(np.argmax(combined)), dict(r2_trans=r2t, r2_curl=r2c, combined=combined)

    def scores(self, frames, kp, candidate):
        """per-channel objectness score for a candidate (higher = more entity-like)."""
        if candidate == "C0":
            return self._motion(kp)
        if candidate == "C1":
            return self._confidence(frames)
        if candidate == "C2":
            return self._jitter_coherence(frames, kp)
        if candidate == "C3":                                                 # union of normalized C0,C1,C2
            def nrm(s): r = s - s.min(); return r / (r.max() + 1e-8)
            return np.maximum.reduce([nrm(self._motion(kp)), nrm(self._confidence(frames)),
                                      nrm(self._jitter_coherence(frames, kp))])
        raise ValueError(candidate)

    def _dedup(self, kp, score):
        """merge channels whose median position is within dedup_eps; keep the max-score representative."""
        pos = np.median(kp, axis=0)                                           # (K,2)
        keep = list(range(self.K)); merged = set()
        for i in range(self.K):
            if i in merged:
                continue
            for j in range(i + 1, self.K):
                if j in merged:
                    continue
                if np.linalg.norm(pos[i] - pos[j]) < self.dedup_eps:
                    loser = j if score[i] >= score[j] else i
                    merged.add(loser)
        return [c for c in keep if c not in merged]

    def seed_positions(self, frames, actions, n_dynamic, candidate=None):
        """convenience: (T, n_dynamic, 2) seed positions for the configured channel — the deployed-path
        drop-in for the old EntitySeed.seed_positions (which returned (pos, chans, diag))."""
        chans, kp = self.select(frames, actions, n_dynamic, candidate)
        return kp[:, chans]

    def select(self, frames, actions, n_dynamic, candidate=None):
        """return n_dynamic channel indices: effector first, then top-(n-1) deduped by the candidate score.
        `candidate` defaults to the configured deployment mode (self.mode); pass it explicitly only to override
        for an experiment/ablation. Channels co-located with the EFFECTOR are dropped too (the detector often
        puts a 2nd keypoint on the effector — keeping it would eat the slot a distinct slow entity needs)."""
        candidate = candidate or self.mode
        kp = self.keypoints(frames)
        eff = self._effector_channel(kp, actions)
        score = self.scores(frames, kp, candidate)
        pos = np.median(kp, axis=0)
        live = self._dedup(kp, score)                                         # shared dedup (all candidates)
        rest = [c for c in live if c != eff and np.linalg.norm(pos[c] - pos[eff]) >= self.dedup_eps]
        rest.sort(key=lambda c: score[c], reverse=True)
        return [eff] + rest[:n_dynamic - 1], kp
