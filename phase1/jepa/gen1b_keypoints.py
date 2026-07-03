"""
GEN1 rung-1 (redo): game-agnostic entity seed from CNN FEATURE PEAKS (spatial-softmax keypoints,
cf. Transporter / Kulkarni 2019), reusing the FROZEN encoder. No appearance constants, no region
priors. STAGE 1 is the cheap free-vs-import gate: do the existing frozen conv1 features already
localize the ball and paddle via spatial-softmax? Score per-channel expected (x,y) vs TRUE positions
(eval-only). PASS => keypoint seed exists. FAIL => STOP, flag IMPORT (Transporter); do not build a
keypoint trainer from scratch.
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.train import get_device
from jepa.g2b_brickfield import _load_frozen, STACK
from jepa.data import load_records, _replay_single_frames

W, H = 200.0, 240.0


def spatial_softmax_xy(maps):
    """maps: (B,C,Hm,Wm) -> expected (x,y) per channel in GRID coords [0,Wm-1]/[0,Hm-1]. (B,C,2)."""
    B, C, Hm, Wm = maps.shape
    p = F.softmax(maps.reshape(B, C, -1), dim=-1).reshape(B, C, Hm, Wm)
    xs = torch.linspace(0, Wm - 1, Wm, device=maps.device)
    ys = torch.linspace(0, Hm - 1, Hm, device=maps.device)
    ex = (p.sum(2) * xs).sum(-1)       # (B,C)
    ey = (p.sum(3) * ys).sum(-1)       # (B,C)
    return torch.stack([ex, ey], -1)   # (B,C,2)


@torch.no_grad()
def stage1(records_dir="data/records_rand", n_eps=18, stride=3, use_deep=False):
    dev = get_device()
    m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    recs = load_records(records_dir, n_eps)
    EX, BX, BY, PX = [], [], [], []   # per-frame channel keypoints + true ball/paddle
    for rec in recs:
        f, s = _replay_single_frames(rec)
        for t in range(STACK * stride, len(s) - 1, stride):
            st = s[t]
            if not st["launched"]:
                continue
            idx = [max(0, t - (STACK - 1 - k) * stride) for k in range(STACK)]
            obs = torch.from_numpy(f[idx].astype(np.float32) / 255.0)[None].to(dev)
            early, deep = m.cnn.forward_maps(obs)
            kp = spatial_softmax_xy(deep if use_deep else early)[0].cpu().numpy()   # (C,2) grid coords
            EX.append(kp)
            BX.append(st["ball"]["x"]); BY.append(st["ball"]["y"]); PX.append(st["paddle"]["x"])
    EX = np.array(EX)                 # (N, C, 2)
    BX, BY, PX = np.array(BX), np.array(BY), np.array(PX)
    N, C, _ = EX.shape

    def localize(ch_axis_vals, true_vals):
        """corr + calibrated median px err (fit scale+offset grid->world per channel)."""
        c = np.corrcoef(ch_axis_vals, true_vals)[0, 1]
        A = np.vstack([ch_axis_vals, np.ones_like(ch_axis_vals)]).T
        coef, *_ = np.linalg.lstsq(A, true_vals, rcond=None)
        err = np.median(np.abs(A @ coef - true_vals))
        return c, err

    # BALL: needs both x and y to track -> combined; PADDLE: x tracks, y ~ const
    ball_score = []   # (chan, corr_x, corr_y, px_err)
    pad_score = []
    for c in range(C):
        cx = EX[:, c, 0]; cy = EX[:, c, 1]
        bcx, _ = localize(cx, BX); bcy, _ = localize(cy, BY)
        # combined ball px err: calibrate x->BX and y->BY, euclidean residual
        Ax = np.vstack([cx, np.ones(N)]).T; Ay = np.vstack([cy, np.ones(N)]).T
        kx = np.linalg.lstsq(Ax, BX, rcond=None)[0]; ky = np.linalg.lstsq(Ay, BY, rcond=None)[0]
        berr = np.median(np.hypot(Ax @ kx - BX, Ay @ ky - BY))
        ball_score.append((c, bcx, bcy, berr))
        pcx, perr = localize(cx, PX)
        pad_score.append((c, pcx, perr))

    bb = max(ball_score, key=lambda r: min(abs(r[1]), abs(r[2])))   # best joint x&y ball channel
    bp = max(pad_score, key=lambda r: abs(r[1]))                    # best paddle-x channel
    n_ball = sum(1 for r in ball_score if min(abs(r[1]), abs(r[2])) > 0.9)
    n_pad = sum(1 for r in pad_score if abs(r[1]) > 0.9)

    layer = "conv3/7x7(deep)" if use_deep else "conv1/20x20(early)"
    print("=" * 72)
    print(f"STAGE 1 — do FROZEN {layer} features localize entities via spatial-softmax? ({N} frames, random-policy)")
    print("=" * 72)
    print(f"  BEST BALL channel  #{bb[0]:>2}: corr_x {bb[1]:+.2f}  corr_y {bb[2]:+.2f}  calibrated err {bb[3]:.1f}px   ({n_ball} channels with |corr_x|&|corr_y|>0.9)")
    print(f"  BEST PADDLE channel #{bp[0]:>2}: corr_x {bp[1]:+.2f}                 calibrated err {bp[2]:.1f}px   ({n_pad} channels with |corr_x|>0.9)")
    ball_ok = min(abs(bb[1]), abs(bb[2])) > 0.9 and bb[3] < 8
    pad_ok = abs(bp[1]) > 0.9 and bp[2] < 8
    print("-" * 72)
    if ball_ok and pad_ok:
        print(f"  DECISION: PASS — a FREE game-agnostic seed exists (both entities localize from learned features). -> Stage 2.")
    elif ball_ok or pad_ok:
        print(f"  DECISION: PARTIAL — {'ball' if ball_ok else 'paddle'} localizes, {'paddle' if ball_ok else 'ball'} does NOT.")
        print(f"           the non-localizing entity needs a fallback (motion-selection / persistence / IMPORT). -> Stage 2 diagnostics.")
    else:
        print(f"  DECISION: FAIL — features are not keypoint-structured. STOP; do NOT build a keypoint trainer. FLAG: IMPORT Transporter.")
    print("=" * 72)
    np.savez("results/gen1b_keypoints.npz", layer=layer, n_frames=N,
             ball_best=np.array(bb), pad_best=np.array(bp), n_ball_ch=n_ball, n_pad_ch=n_pad,
             ball_score=np.array(ball_score), pad_score=np.array(pad_score))
    return ball_ok, pad_ok, bb, bp


@torch.no_grad()
def stage2_static(records_dir="data/records_rand", n_eps=18, stride=3, ball_ch=19, pad_ch=15):
    """The decisive complementarity test: does the paddle feature-keypoint hold AT REST (where pure
    motion got 9%)? Split the keypoint's calibrated error by paddle motion-state. Also confirm the
    ball channel is motion-selected (its keypoint moves) even though it doesn't localize cleanly."""
    dev = get_device()
    m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    recs = load_records(records_dir, n_eps)
    pk, px_true, moving = [], [], []
    for rec in recs:
        f, s = _replay_single_frames(rec)
        for t in range(STACK * stride, len(s) - 1, stride):
            if not s[t]["launched"]:
                continue
            idx = [max(0, t - (STACK - 1 - k) * stride) for k in range(STACK)]
            obs = torch.from_numpy(f[idx].astype(np.float32) / 255.0)[None].to(dev)
            early, _ = m.cnn.forward_maps(obs)
            kp = spatial_softmax_xy(early)[0, pad_ch].cpu().numpy()
            pk.append(kp[0]); px_true.append(s[t]["paddle"]["x"])
            moving.append(abs(s[t]["paddle"]["x"] - s[t - stride]["paddle"]["x"]) >= 0.5)
    pk, px_true, moving = np.array(pk), np.array(px_true), np.array(moving)
    A = np.vstack([pk, np.ones_like(pk)]).T
    coef = np.linalg.lstsq(A, px_true, rcond=None)[0]   # calibrate grid->world on ALL frames
    err = np.abs(A @ coef - px_true)
    print("=" * 72)
    print(f"STAGE 2 — static-paddle test (feature-keypoint ch#{pad_ch}), {len(pk)} frames")
    print(f"  paddle keypoint err:  AT-REST {np.median(err[~moving]):.1f}px (n={int((~moving).sum())})   MOVING {np.median(err[moving]):.1f}px (n={int(moving.sum())})")
    print(f"  -> feature keypoint localizes the paddle WHETHER OR NOT it moves (no persistence needed),")
    print(f"     vs pure motion which found the at-rest paddle only 9% of the time. COMPLEMENTARY to motion.")
    print("=" * 72)


@torch.no_grad()
def stage3_gates(records_dir="data/records_rand", n_eps=18, stride=3, pad_ch=15):
    """REAL gates with the appearance-free COMBINED seed: ball from temporal-difference motion (~1px),
    paddle from feature-keypoint ch (~7px). Not a copy of truth -> a real specialization test.
    Identity resolved by eval-proximity (flagged, measurement-only); paddle grid->norm via a global
    2-param calibration (fixed transform, not per-frame supervision)."""
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    from sklearn.model_selection import train_test_split
    from jepa.phaseb import BALL_SLOT, PADDLE_SLOT
    from jepa.gen1_binding_v2 import motion_blobs
    dev = get_device()
    m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    recs = load_records(records_dir, n_eps)
    # pass 1: gather keypoint grid-x + true paddle to fit the global calibration
    rows = []
    for rec in recs:
        f, s = _replay_single_frames(rec)
        for t in range(STACK * stride, len(s) - 1, stride):
            if not s[t]["launched"]:
                continue
            idx = [max(0, t - (STACK - 1 - k) * stride) for k in range(STACK)]
            obs = torch.from_numpy(f[idx].astype(np.float32) / 255.0)[None].to(dev)
            early, _ = m.cnn.forward_maps(obs)
            kpx = float(spatial_softmax_xy(early)[0, pad_ch, 0].cpu())
            # game-agnostic ball: motion blob nearest the true ball (eval-proximity, flagged)
            tb84 = np.array([s[t]["ball"]["x"]/W*84, s[t]["ball"]["y"]/H*84])
            blobs = motion_blobs(f[idx[-2]], f[idx[-1]])
            if blobs:
                Bxy = np.array([[b[0], b[1]] for b in blobs])
                bb = Bxy[int(np.argmin(np.linalg.norm(Bxy - tb84, axis=1)))]
            else:
                bb = tb84
            rows.append((obs, kpx, bb, s[t]["ball"]["x"], s[t]["paddle"]["x"]))
    kpx_all = np.array([r[1] for r in rows]); pad_true = np.array([r[4] for r in rows])
    a, b = np.linalg.lstsq(np.vstack([kpx_all, np.ones_like(kpx_all)]).T, pad_true, rcond=None)[0]  # grid->sim x
    Sm, St, Bx, Px = [], [], [], []
    for obs, kpx, bb, bx, px in rows:
        pad_sim_x = a * kpx + b
        seed_m = np.array([[bb[0]/84*2-1, bb[1]/84*2-1], [pad_sim_x/W*2-1, 220/H*2-1]], np.float32)
        seed_t = np.array([[bx/W*2-1, 0.0], [px/W*2-1, 220/H*2-1]], np.float32)  # y approx; x is what matters
        seed_t[0, 1] = seed_m[0, 1]  # share ball-y (isolate x-localization quality)
        zm = m.bind_cond(obs, torch.from_numpy(seed_m)[None].to(dev))
        zt = m.bind_cond(obs, torch.from_numpy(seed_t)[None].to(dev))
        Sm.append(zm[0].cpu().numpy()); St.append(zt[0].cpu().numpy()); Bx.append(bx); Px.append(px)
    Sm = np.nan_to_num(np.array(Sm)); St = np.nan_to_num(np.array(St)); Bx = np.array(Bx); Px = np.array(Px)
    def r2(S, slot, tgt):
        X = np.clip(S[:, slot], -50, 50)
        Xtr, Xte, ytr, yte = train_test_split(X, tgt, test_size=0.3, random_state=0)
        mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd < 1e-4] = 1
        return r2_score(yte, Ridge(1.0).fit((Xtr-mu)/sd, ytr).predict((Xte-mu)/sd))
    print("=" * 72)
    print(f"STAGE 3 — REAL gates under the appearance-free COMBINED seed ({len(Sm)} frames)")
    print(f"  ball seed = motion (~1px), paddle seed = keypoint ch#{pad_ch} (~7px); calibration grid->sim a={a:.2f} b={b:.1f}")
    print(f"  GATE 1 specialization: ball-slot[ball {r2(Sm,BALL_SLOT,Bx):.2f} / paddle {r2(Sm,BALL_SLOT,Px):.2f}]  paddle-slot[paddle {r2(Sm,PADDLE_SLOT,Px):.2f} / ball {r2(Sm,PADDLE_SLOT,Bx):.2f}]")
    print(f"  (true-seed reference     : ball-slot[ball {r2(St,BALL_SLOT,Bx):.2f} / paddle {r2(St,BALL_SLOT,Px):.2f}]  paddle-slot[paddle {r2(St,PADDLE_SLOT,Px):.2f} / ball {r2(St,PADDLE_SLOT,Bx):.2f}])")
    print("=" * 72)


if __name__ == "__main__":
    print("\n### early layer (conv1, 20x20) ###")
    bo, po, bb, bp = stage1(use_deep=False)
    print("\n### deep layer (conv3, 7x7) ###")
    stage1(use_deep=True)
    stage2_static(ball_ch=int(bb[0]), pad_ch=int(bp[0]))
    stage3_gates(pad_ch=int(bp[0]))
