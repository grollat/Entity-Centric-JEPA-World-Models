"""
Transporter (Kulkarni, Gregor, Schneider, et al., NeurIPS 2019) — unsupervised keypoints by
feature TRANSPORT reconstruction. IMPORTED method (not a from-scratch invention): the published
recipe, trained on Breakout frame pairs, to get a tighter game-agnostic entity seed than the
single-channel spatial-softmax (Stage-1 gave paddle 7px, no ball). Goal: clean <3px keypoints for
BOTH ball and paddle, INCLUDING the at-rest paddle. No appearance/region constants; true state is
eval-only scoring.

  python -m jepa.transporter --train      # train + save jepa/transporter.pt
  python -m jepa.transporter --eval       # score keypoints vs true ball/paddle
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.train import get_device
from jepa.data import load_records, _replay_single_frames

W, H = 200.0, 240.0
CKPT = "jepa/transporter.pt"


def spatial_softmax(maps):                     # (B,K,h,w) -> (B,K,2) in [-1,1]
    B, K, h, w = maps.shape
    p = F.softmax(maps.reshape(B, K, -1), dim=-1).reshape(B, K, h, w)
    xs = torch.linspace(-1, 1, w, device=maps.device)
    ys = torch.linspace(-1, 1, h, device=maps.device)
    ex = (p.sum(2) * xs).sum(-1)
    ey = (p.sum(3) * ys).sum(-1)
    return torch.stack([ex, ey], -1)


def gaussian_maps(kp, h, w, std=0.1):          # kp (B,K,2) -> (B,K,h,w)
    xs = torch.linspace(-1, 1, w, device=kp.device).view(1, 1, 1, w)
    ys = torch.linspace(-1, 1, h, device=kp.device).view(1, 1, h, 1)
    gx = torch.exp(-((xs - kp[..., 0:1].unsqueeze(-1)) ** 2) / (2 * std ** 2))
    gy = torch.exp(-((ys - kp[..., 1:2].unsqueeze(-1)) ** 2) / (2 * std ** 2))
    return gx * gy


def _trunk(out):
    return nn.Sequential(
        nn.Conv2d(1, 32, 7, 1, 3), nn.BatchNorm2d(32), nn.ReLU(),
        nn.Conv2d(32, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(),
        nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),   # 84 -> 42
        nn.Conv2d(64, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(),
        nn.Conv2d(64, out, 3, 2, 1), nn.BatchNorm2d(out), nn.ReLU(), # 42 -> 21
    )


class Transporter(nn.Module):
    def __init__(self, K=6, C=128):
        super().__init__()
        self.K = K
        self.feat = _trunk(C)
        self.kpt_trunk = _trunk(C)
        self.kpt_head = nn.Conv2d(C, K, 1)
        self.refine = nn.Sequential(
            nn.Conv2d(C, C, 3, 1, 1), nn.BatchNorm2d(C), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),   # 21 -> 42
            nn.Conv2d(C, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),   # 42 -> 84
            nn.Conv2d(64, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 1, 1),
        )

    def keypoints(self, x):
        return spatial_softmax(self.kpt_head(self.kpt_trunk(x)))   # (B,K,2)

    def forward(self, xs, xt):
        fs, ft = self.feat(xs), self.feat(xt)
        ks, kt = self.keypoints(xs), self.keypoints(xt)
        h, w = fs.shape[-2:]
        hs = gaussian_maps(ks, h, w).sum(1, keepdim=True).clamp(0, 1)
        ht = gaussian_maps(kt, h, w).sum(1, keepdim=True).clamp(0, 1)
        transported = fs * (1 - hs) * (1 - ht) + ft * ht
        recon = self.refine(transported)
        return recon, kt


def _load_frames(dirs="data/records,data/records_rand", n_eps=40):
    eps = []
    for rec in load_records(dirs, n_eps):
        f, s = _replay_single_frames(rec)
        launched = np.array([st["launched"] for st in s])
        idx = np.nonzero(launched)[0]
        if len(idx) > 20:
            eps.append((f[idx].astype(np.float32) / 255.0,
                        np.array([[st["ball"]["x"], st["ball"]["y"], st["paddle"]["x"]] for st in s])[idx]))
    return eps


def train(steps=3500, bs=32, K=6, lr=1e-3, dmax=4):
    dev = get_device()
    eps = _load_frames()
    print(f"transporter train: {len(eps)} episodes, {sum(len(e[0]) for e in eps)} launched frames, K={K}")
    net = Transporter(K=K).to(dev); opt = torch.optim.Adam(net.parameters(), lr=lr)
    rng = np.random.default_rng(0); net.train(); t0 = time.time()
    for it in range(steps):
        xs, xt = [], []
        for _ in range(bs):
            f, _st = eps[rng.integers(len(eps))]
            t = rng.integers(0, len(f) - dmax - 1)
            d = rng.integers(1, dmax + 1)
            xs.append(f[t]); xt.append(f[t + d])
        xs = torch.from_numpy(np.stack(xs))[:, None].to(dev)
        xt = torch.from_numpy(np.stack(xt))[:, None].to(dev)
        recon, _ = net(xs, xt)
        loss = F.mse_loss(recon, xt)
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 250 == 0 or it == steps - 1:
            print(f"  step {it:>4}  recon-mse {loss.item():.5f}  ({time.time()-t0:.0f}s)")
    torch.save({"model": net.state_dict(), "K": K}, CKPT)
    print(f"saved {CKPT}")


@torch.no_grad()
def evaluate(dirs="data/records_rand", n_eps=18):
    dev = get_device()
    sd = torch.load(CKPT, map_location=dev)
    net = Transporter(K=sd["K"]).to(dev); net.load_state_dict(sd["model"]); net.eval()
    eps = _load_frames(dirs, n_eps)
    KP, BX, BY, PX, PMOV = [], [], [], [], []
    for f, st in eps:
        for t in range(1, len(f)):
            x = torch.from_numpy(f[t])[None, None].to(dev)
            KP.append(net.keypoints(x)[0].cpu().numpy())     # (K,2) in [-1,1]
            BX.append(st[t, 0]); BY.append(st[t, 1]); PX.append(st[t, 2])
            PMOV.append(abs(st[t, 2] - st[t - 1, 2]) >= 0.5)
    KP = np.array(KP); BX, BY, PX = np.array(BX), np.array(BY), np.array(PX)
    PMOV = np.array(PMOV)
    # keypoints in [-1,1] over the 84 image -> sim coords
    sx = lambda k: (k + 1) / 2 * W
    sy = lambda k: (k + 1) / 2 * H
    K = KP.shape[1]

    def calib_err(kx, true, scale):
        A = np.vstack([kx, np.ones_like(kx)]).T
        c = np.linalg.lstsq(A, true, rcond=None)[0]
        return np.corrcoef(kx, true)[0, 1], np.median(np.abs(A @ c - true)), c

    best_ball = (None, 1e9); best_pad = (None, 1e9)
    ball_info = pad_info = None
    for k in range(K):
        cbx, ebx, _ = calib_err(KP[:, k, 0], BX, W)
        cby, eby, _ = calib_err(KP[:, k, 1], BY, H)
        berr = np.median(np.hypot(_fit(KP[:, k, 0], BX), _fit(KP[:, k, 1], BY)))
        if min(abs(cbx), abs(cby)) > 0.9 and berr < best_ball[1]:
            best_ball = (k, berr); ball_info = (k, cbx, cby, berr)
        cpx, epx, _ = calib_err(KP[:, k, 0], PX, W)
        if abs(cpx) > 0.9 and epx < best_pad[1]:
            best_pad = (k, epx); pad_info = (k, cpx, epx)
    print("=" * 72)
    print(f"TRANSPORTER keypoints — localization vs TRUE (eval-only), {len(KP)} frames, K={K}")
    if ball_info:
        print(f"  BALL  kp#{ball_info[0]}: corr_x {ball_info[1]:+.2f} corr_y {ball_info[2]:+.2f}  err {ball_info[3]:.1f}px")
    else:
        print(f"  BALL : no keypoint with |corr_x|&|corr_y|>0.9")
    if pad_info:
        k = pad_info[0]
        ax = np.vstack([KP[:, k, 0], np.ones(len(KP))]).T
        c = np.linalg.lstsq(ax, PX, rcond=None)[0]
        e = np.abs(ax @ c - PX)
        print(f"  PADDLE kp#{k}: corr_x {pad_info[1]:+.2f}  err {pad_info[2]:.1f}px   (AT-REST {np.median(e[~PMOV]):.1f}px / MOVING {np.median(e[PMOV]):.1f}px)")
    else:
        print(f"  PADDLE: no keypoint with |corr_x|>0.9")
    budget = "WITHIN 3px budget" if (ball_info and ball_info[3] < 3 and pad_info and pad_info[2] < 3) else "over budget (see numbers)"
    print(f"  -> {budget}")
    print("=" * 72)
    np.savez("results/transporter_eval.npz", ball=np.array(ball_info or []), pad=np.array(pad_info or []), K=K)


def _fit(kx, true):
    A = np.vstack([kx, np.ones_like(kx)]).T
    c = np.linalg.lstsq(A, true, rcond=None)[0]
    return A @ c - true


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="store_true"); p.add_argument("--eval", action="store_true")
    p.add_argument("--steps", type=int, default=3500); p.add_argument("--K", type=int, default=6)
    a = p.parse_args()
    if a.train:
        train(steps=a.steps, K=a.K)
    if a.eval:
        evaluate()
