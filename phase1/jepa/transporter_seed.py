"""
STAGE 1 — TransporterSeed: a pixels-only, drop-in replacement for the true-state `posv` seed.
Consumes ONLY the frame stack. Identity is assigned appearance-free (ball = dominant 2D mover that
matches the motion-blob track; paddle = most action-responsive channel = the effector criterion),
then maintained by the Transporter's per-channel detector stability. Calibration to the binder's
position convention is fit against the motion-blob ball track (pixels-only), never true state.

Two configs (measure, don't assume):
  A = pure Transporter (ball kp + paddle kp), both calibrated;
  B = fused: ball <- motion-blob (~1px), paddle <- Transporter kp (~0.5px).
Optional EMA temporal smoothing knob (game-agnostic persistence; no appearance/region terms).
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.transporter import Transporter
from jepa.gen1_binding_v2 import motion_blobs
from breakout_sim.core import LEFT, RIGHT

S = 84.0


def _corr(a, b):
    if a.std() < 1e-6 or b.std() < 1e-6:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def action_signal(actions):
    return np.array([(-1.0 if a == LEFT else 1.0 if a == RIGHT else 0.0) for a in actions], np.float32)


class TransporterSeed:
    def __init__(self, dev, ckpt="jepa/transporter.pt"):
        sd = torch.load(ckpt, map_location=dev)
        self.net = Transporter(K=sd["K"]).to(dev); self.net.load_state_dict(sd["model"]); self.net.eval()
        self.dev = dev; self.K = sd["K"]

    @torch.no_grad()
    def keypoints(self, frames):
        """frames (T,84,84) in [0,1] -> (T,K,2) in [-1,1] (full-frame coords)."""
        out = []
        x = torch.from_numpy(frames.astype(np.float32))[:, None].to(self.dev)
        for i in range(0, len(x), 256):
            out.append(self.net.keypoints(x[i:i + 256]).cpu().numpy())
        return np.concatenate(out)

    def assign_identity(self, kp, actions):
        """kp (T,K,2). paddle = max action-responsiveness; ball = max 2D motion among the rest."""
        dx = np.diff(kp[:, :, 0], axis=0)                       # (T-1,K)
        act = action_signal(actions[: dx.shape[0]])
        resp = np.array([abs(_corr(dx[:, c], act)) for c in range(self.K)])
        motion = np.mean(np.linalg.norm(np.diff(kp, axis=0), axis=-1), axis=0)   # (K,)
        paddle_ch = int(np.argmax(resp))
        ball_ch = int(np.argmax([motion[c] if c != paddle_ch else -1 for c in range(self.K)]))
        return ball_ch, paddle_ch, resp, motion

    def motion_ball_track(self, frames, kp_ball_px, R=8.0):
        """pixels-only ~1px ball track: each frame, snap to the motion blob NEAREST the (rough, ~5px)
        Transporter ball keypoint — no running-track drift; fall back to the kp when motion is absent."""
        T = len(frames); track = kp_ball_px.copy()
        for t in range(1, T):
            blobs = motion_blobs((frames[t - 1] * 255), (frames[t] * 255))
            if blobs:
                B = np.array([[b[0], b[1]] for b in blobs])
                d = np.linalg.norm(B - kp_ball_px[t], axis=1)   # nearest to the KEYPOINT, not a running estimate
                if d.min() < R:
                    track[t] = B[int(np.argmin(d))]
        return track                                            # (T,2) px84

    def _calib(self, kp_xy, blob_xy):
        """fit per-axis scale/offset mapping kp[-1,1] -> blob-norm[-1,1] (pixels-only, no true state)."""
        bn = blob_xy / S * 2 - 1
        c = []
        for ax in range(2):
            A = np.vstack([kp_xy[:, ax], np.ones(len(kp_xy))]).T
            c.append(np.linalg.lstsq(A, bn[:, ax], rcond=None)[0])
        return np.array(c)                                      # (2axes,2params)

    def seed_positions(self, frames, actions, config="B", ema=0.0):
        """frames (T,84,84) [0,1], actions (T,) -> seed (T,2,2) in binder-norm [-1,1]; slot0=ball, slot1=paddle."""
        kp = self.keypoints(frames)                            # (T,K,2)
        ball_ch, paddle_ch, _, _ = self.assign_identity(kp, actions)
        kp_ball_px = (kp[:, ball_ch] + 1) / 2 * S
        blob = self.motion_ball_track(frames, kp_ball_px)      # (T,2) px84
        cal = self._calib(kp[:, ball_ch], blob)                # kp -> norm calibration (pixels-only)
        def cal_apply(kp_xy):
            return np.stack([cal[ax, 0] * kp_xy[:, ax] + cal[ax, 1] for ax in range(2)], -1)
        if config == "A":
            ball = cal_apply(kp[:, ball_ch])
        else:                                                   # B: ball <- motion blob
            ball = blob / S * 2 - 1
        paddle = cal_apply(kp[:, paddle_ch])
        if ema > 0:
            for arr in (ball, paddle):
                for t in range(1, len(arr)):
                    arr[t] = ema * arr[t - 1] + (1 - ema) * arr[t]
        return np.stack([ball, paddle], 1).astype(np.float32)  # (T,2,2)


    # ---- online / streaming use (closed loop): latch identity+calibration once, then per-tick ----
    def assign_and_calibrate(self, frames, actions):
        kp = self.keypoints(frames)
        b, p, _, _ = self.assign_identity(kp, actions)
        kpb = (kp[:, b] + 1) / 2 * S
        blob = self.motion_ball_track(frames, kpb)
        return b, p, self._calib(kp[:, b], blob)

    def step_seed(self, frame_prev, frame_cur, ball_ch, paddle_ch, cal, R=8.0):
        """one-tick pixels-only seed (config B): ball <- motion blob nearest the keypoint, paddle <- calib kp."""
        kp = self.keypoints(frame_cur[None])[0]                # (K,2)
        kpb = (kp[ball_ch] + 1) / 2 * S
        ball_px = kpb
        blobs = motion_blobs(frame_prev * 255, frame_cur * 255)
        if blobs:
            B = np.array([[b[0], b[1]] for b in blobs]); d = np.linalg.norm(B - kpb, axis=1)
            if d.min() < R:
                ball_px = B[int(np.argmin(d))]
        ball = ball_px / S * 2 - 1
        pad = np.array([cal[a, 0] * kp[paddle_ch, a] + cal[a, 1] for a in range(2)])
        return np.stack([ball, pad]).astype(np.float32)        # (2,2) binder-norm


if __name__ == "__main__":
    # self-test: identity stability across episodes (must be >99% consistent)
    from jepa.train import get_device
    from jepa.data import load_records, _replay_single_frames
    dev = get_device(); ts = TransporterSeed(dev)
    assigns = []
    for rec in load_records("data/records_rand", 18):
        f, s = _replay_single_frames(rec)
        acts = np.array(rec.actions)
        launched = np.array([st["launched"] for st in s])
        idx = np.nonzero(launched)[0]; idx = idx[idx < len(acts)]
        if len(idx) < 40:
            continue
        fr = f[idx].astype(np.float32) / 255.0
        kp = ts.keypoints(fr)
        b, p, resp, mot = ts.assign_identity(kp, acts[idx])
        assigns.append((b, p))
    from collections import Counter
    mode = Counter(assigns).most_common(1)[0]
    stab = 100 * mode[1] / len(assigns)
    print(f"identity assignment over {len(assigns)} eps: mode (ball_ch={mode[0][0]}, paddle_ch={mode[0][1]})  stability {stab:.0f}%")
    print(f"  per-episode assignments: {Counter(assigns)}")
    print(f"  -> {'STABLE' if stab >= 99 else 'UNSTABLE — window logic wrong, stop'}")
