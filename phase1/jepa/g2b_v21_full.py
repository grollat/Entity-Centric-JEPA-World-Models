"""
G2b v2.1 FULL RUN — Form B (input injection, MASKED to brick region) on the FROZEN
predictor; train only occ_proj + L_gate + the dense occ head. Collision-rich sparse-board
natural data, geometry+density decorrelated. Gates: 1 no-regression (free by mask+frozen),
2 per-case present-bounce PER ROW >=0.89, 3 ghost<0.05, 4 DECISIVE rollout TRAJECTORY
through a mid-break. Per-case arrays persisted.
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.train import get_device
from jepa.phaseb import BALL_SLOT, PADDLE_SLOT
from jepa.data import load_records
from jepa.g2b_brickfield import BrickField, _load_frozen, in_brick_region, BL, BW, BTOP, BH, ROWS, COLS, STACK
from jepa.g2b_v21 import load_replays, build_cases
from jepa.g2b_precheck0 import geom_balance, materialize
from jepa.phaseb_rollout import fit_ball_readout

W, H = 200.0, 240.0
MARGIN = 2.0
LAM_GATE = float(os.environ.get("LAM_GATE", "0.5"))


def fit_y_readout(m, dev, stride):
    """torch-differentiable ball-y readout (sim units) for L_gate."""
    from sklearn.linear_model import Ridge
    from jepa.phaseb import PhaseBDataset
    from torch.utils.data import DataLoader
    ds = PhaseBDataset(load_records("data/records,data/records_rand", 20), stride=stride, n_steps=1)
    X, Y = [], []
    for obs, pos, *rest in DataLoader(ds, batch_size=128, shuffle=True):
        z = m.bind_cond(obs[:, 0].to(dev), pos[:, 0].to(dev))[:, BALL_SLOT]
        X.append(z.cpu().numpy()); Y.append(rest[-2][:, 1].numpy())   # ball y
        if sum(x.shape[0] for x in X) >= 6000: break
    X = np.clip(np.nan_to_num(np.concatenate(X)), -50, 50); Y = np.concatenate(Y)
    mu, sd = X.mean(0), X.std(0); sd[sd < 1e-4] = 1
    R = Ridge(1.0).fit((X - mu) / sd, Y)
    w = torch.tensor((R.coef_ / sd).astype(np.float32), device=dev)
    b = torch.tensor(float(R.intercept_ - (R.coef_ * mu / sd).sum()), device=dev)
    return lambda slot: slot @ w + b


class V21(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.bf = BrickField(d)                    # local_read + dense occ head
        self.occ_proj = nn.Linear(9, d)
        nn.init.zeros_(self.occ_proj.weight); nn.init.zeros_(self.occ_proj.bias)

    def pred_ball(self, m, z0, z1, O, bx, by, act):
        loc = self.bf.local_read(O, bx, by)
        inj = self.occ_proj(loc) * in_brick_region(bx, by).float()[:, None]   # MASKED to region
        z1m = z1.clone(); z1m[:, BALL_SLOT] = z1m[:, BALL_SLOT] + inj
        return z1[:, BALL_SLOT] + m.predictor(torch.stack([z0, z1m], 1), act, effector_slot=PADDLE_SLOT)[:, BALL_SLOT]

    def pred_full(self, m, z0, z1, O, bx, by, act):
        """full next slot-set (ball slot occupancy-injected, others frozen) for rollout."""
        loc = self.bf.local_read(O, bx, by)
        inj = self.occ_proj(loc) * in_brick_region(bx, by).float()[:, None]
        z1m = z1.clone(); z1m[:, BALL_SLOT] = z1m[:, BALL_SLOT] + inj
        return z1 + m.predictor(torch.stack([z0, z1m], 1), act, effector_slot=PADDLE_SLOT)


def train(records_dir="data/records_sparse", stride=3, steps=2500, save="jepa/g2b_v2.1.pt"):
    dev = get_device()
    m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    yread = fit_y_readout(m, dev, stride)
    reps = load_replays(records_dir, sparse=True, limit=260)
    ntr = 200
    tr_c = build_cases(reps[:ntr], stride); hd_c = build_cases(reps[ntr:], stride)
    bal = geom_balance(tr_c)
    print(f"train {len(bal)} balanced cases ({ntr} eps) | held-out {len(hd_c)} cases ({260-ntr} eps)")
    TR = materialize(tr_c[bal], reps[:ntr], m, dev, stride)
    # also need next-occupancy On for the cases (dense occ head); read from grids
    def next_occ(cases, reps):
        out = []
        for c in cases:
            f, s, g = reps[int(c["ep"])]; g = g.reshape(g.shape[0], ROWS, COLS)
            out.append(g[min(int(c["t"]) + stride, g.shape[0] - 1)])
        return torch.from_numpy(np.stack(out)).float()
    TR["On"] = next_occ(tr_c[bal], reps[:ntr]).to(dev)
    for k in TR: TR[k] = TR[k].to(dev)
    v2 = V21(cfg["d_slot"]).to(dev)
    opt = torch.optim.Adam(list(v2.occ_proj.parameters()) + list(v2.bf.parameters()), lr=1e-3)  # predictor FROZEN
    sig = (TR["z2"][:, BALL_SLOT] - TR["z1"][:, BALL_SLOT]).std().clamp_min(1e-3)
    n = TR["z1"].shape[0]
    for step in range(steps):
        bi = torch.randint(0, n, (256,), device=dev)
        act = torch.zeros(256, dtype=torch.long, device=dev)
        pred = v2.pred_ball(m, TR["z0"][bi], TR["z1"][bi], TR["O"][bi], TR["bx"][bi], TR["by"][bi], act)
        L_ball = (((pred - TR["z2"][bi][:, BALL_SLOT]) / sig) ** 2).mean()
        # L_gate: present should reverse (rev>0), empty should not (rev<0). rev = -Δy*sign(vy)
        dy = yread(pred) - yread(TR["z1"][bi][:, BALL_SLOT]); rev = -dy * torch.sign(TR["vy"][bi])
        pres = TR["present"][bi]
        L_gate = (pres * F.relu(MARGIN - rev) + (1 - pres) * F.relu(MARGIN + rev)).mean()
        occ_logit = v2.bf.next_occ(TR["O"][bi], TR["bx"][bi], TR["by"][bi])
        flip = ((TR["O"][bi] > 0.5) & (TR["On"][bi] < 0.5)).float()
        L_occ = (F.binary_cross_entropy_with_logits(occ_logit, TR["On"][bi], reduction="none") * (1 + 30 * flip)).mean()
        loss = L_ball + LAM_GATE * L_gate + L_occ
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 300 == 0:
            print(f"  step {step:4d} | ball {L_ball.item():.3f} | gate {L_gate.item():.3f} | occ {L_occ.item():.3f}")
    torch.save({"v2": v2.state_dict(), "config": cfg, "n_held_eps": 260 - ntr}, save)
    print(f"saved {save}")
    evaluate(save, records_dir, stride, _m=m, _hd=hd_c, _reps=reps[ntr:], _yread=yread, _v2=v2)


@torch.no_grad()
def evaluate(ckpt, records_dir, stride, _m=None, _hd=None, _reps=None, _yread=None, _v2=None):
    dev = get_device()
    sd = torch.load(ckpt, map_location=dev); cfg = sd["config"]
    if _m is None:
        _m, _ = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
        reps = load_replays(records_dir, sparse=True, limit=260); _reps = reps[200:]
        _hd = build_cases(_reps, stride); _yread = fit_y_readout(_m, dev, stride)
        _v2 = V21(cfg["d_slot"]).to(dev)
    _v2.load_state_dict(sd["v2"]); _v2.eval()
    Rball = fit_ball_readout(_m, load_records("data/records,data/records_rand", 20), dev, stride)
    HD = materialize(_hd, _reps, _m, dev, stride)
    for k in HD: HD[k] = HD[k].to(dev)
    idx = torch.arange(HD["z1"].shape[0], device=dev)
    act = torch.zeros(HD["z1"].shape[0], dtype=torch.long, device=dev)
    Op = HD["O"].clone(); Og = HD["O"].clone()
    for rr in (HD["row"], (HD["row"] + 1).clamp(0, ROWS - 1)):
        Op[idx, rr, HD["col"]] = 1.0; Og[idx, rr, HD["col"]] = 0.0
    pp = _v2.pred_ball(_m, HD["z0"], HD["z1"], Op, HD["bx"], HD["by"], act)
    pg = _v2.pred_ball(_m, HD["z0"], HD["z1"], Og, HD["bx"], HD["by"], act)
    y0 = Rball(HD["z1"][:, BALL_SLOT].cpu().numpy())[:, 1]
    vp = Rball(pp.cpu().numpy())[:, 1] - y0; vg = Rball(pg.cpu().numpy())[:, 1] - y0
    vy = HD["vy"].cpu().numpy(); pres = HD["present"].cpu().numpy() > 0.5; row = HD["row"].cpu().numpy()
    rev_p = np.sign(vp) != np.sign(vy); rev_g = np.sign(vg) != np.sign(vy)
    print("=" * 60)
    print(f"GATE 2 per-case present-bounce PER ROW (bar 0.89):")
    for r in range(ROWS):
        msk = pres & (row == r)
        if msk.sum() > 5:
            print(f"   row {r}: {np.mean(rev_p[msk]):.2f}  (n={int(msk.sum())})")
    print(f"   POOLED present-bounce {np.mean(rev_p[pres]):.2f} (n={int(pres.sum())})  "
          f"{'PASS' if np.mean(rev_p[pres]) >= 0.89 else 'FAIL'}")
    print(f"GATE 3 ghost (empty wrongly reverses): {np.mean(rev_g[~pres]):.3f}  "
          f"{'PASS' if np.mean(rev_g[~pres]) < 0.05 else 'FAIL'}")
    print("=" * 60)
    os.makedirs("results", exist_ok=True)
    np.savez("results/g2b_v2.1_full.npz", vp=vp, vg=vg, vy=vy, present=pres, row=row,
             rev_p=rev_p, rev_g=rev_g)
    print("  saved per-case arrays -> results/g2b_v2.1_full.npz")


@torch.no_grad()
def gate4(ckpt="jepa/g2b_v2.1.pt", records_dir="data/records_sparse", stride=3, K=5, cap=200):
    """DECISIVE: rollout TRAJECTORY (not reversal sign) through a brick break. For held-out
    present-bounce cases: roll the model from the approach with the field PRESENT (mutable)
    and EMPTY (counterfactual). Check (a) the present rollout tracks the TRUE bounce
    trajectory, (b) present vs empty rollouts DIVERGE matching bounce-vs-passthrough."""
    import re
    dev = get_device()
    sd = torch.load(ckpt, map_location=dev); cfg = sd["config"]
    m, _ = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    v2 = V21(cfg["d_slot"]).to(dev); v2.load_state_dict(sd["v2"]); v2.eval()
    Rball = fit_ball_readout(m, load_records("data/records,data/records_rand", 20), dev, stride)
    reps = load_replays(records_dir, sparse=True, limit=260)[200:]
    from jepa.g2b_precheck0 import _norm
    pat = re.compile(r"brick_hit\((\d+),(\d+)\)")
    def stk(f, e):
        idx = [max(0, e - (STACK - 1 - k) * stride) for k in range(STACK)]
        return torch.from_numpy(f[idx].astype(np.float32) / 255.0)[None].to(dev)
    def posv(s, tt):
        b = s[tt]["ball"]; pd = s[tt]["paddle"]
        return torch.from_numpy(np.stack([_norm(b["x"], b["y"]), _norm(pd["x"], 220)]))[None].to(dev)
    bounce_err, diverge, n = [], [], 0
    for f, s, g in reps:
        g = g.reshape(g.shape[0], ROWS, COLS); T = len(s) - 1
        for t in range(stride + 2, T - K * stride):
            hit = [pat.match(e) for e in s[t]["events"] if pat.match(e)]
            if not hit:
                continue
            ta = t - 1                                     # approach tick (brick present)
            r, c = int(hit[0].group(1)), int(hit[0].group(2))
            n += 1
            if n > cap:
                break
            z0 = m.bind_cond(stk(f, ta - stride), posv(s, ta - stride)); z1 = m.bind_cond(stk(f, ta), posv(s, ta))
            O = torch.from_numpy(g[ta]).float()[None].to(dev)
            act = torch.zeros(1, dtype=torch.long, device=dev)
            def roll(occ):
                zz0, zz1, Ok = z0, z1, occ.clone(); traj = []
                for k in range(K):
                    p = Rball(zz1[:, BALL_SLOT].cpu().numpy())[0]; traj.append(p)
                    bx = torch.tensor([float(p[0])], device=dev, dtype=torch.float32)
                    by = torch.tensor([float(p[1])], device=dev, dtype=torch.float32)
                    zn = v2.pred_full(m, zz0, zz1, Ok, bx, by, act)
                    Ok = Ok * (torch.sigmoid(v2.bf.next_occ(Ok, bx, by)) > 0.5).float()   # mutable
                    zz0, zz1 = zz1, zn
                traj.append(Rball(zz1[:, BALL_SLOT].cpu().numpy())[0])
                return np.array(traj)
            tr_pres = roll(O)                              # field present (mutable -> breaks brick)
            Ogap = O.clone(); Ogap[0, r, c] = 0.0          # counterfactual: target brick removed
            tr_gap = roll(Ogap)
            # true bounce trajectory (the episode actually bounced)
            true = np.array([[s[min(ta + k * stride, T)]["ball"]["x"], s[min(ta + k * stride, T)]["ball"]["y"]] for k in range(K + 1)])
            bounce_err.append(np.linalg.norm(tr_pres - true, axis=1).mean())
            diverge.append(np.linalg.norm(tr_pres - tr_gap, axis=1).max())   # present vs empty rollout divergence
        if n > cap:
            break
    be, dv = np.array(bounce_err), np.array(diverge)
    print("=" * 60)
    print(f"GATE 4 — rollout TRAJECTORY through the break ({n} present-bounce rollouts, K={K} steps):")
    print(f"   model-present vs TRUE-bounce trajectory error: mean {be.mean():.1f}px  median {np.median(be):.1f}")
    print(f"   present-field vs empty-field rollout DIVERGENCE (max): mean {dv.mean():.1f}px  median {np.median(dv):.1f}")
    print(f"   -> tracks bounce if err small (~< catch tol 18px); field CAUSAL if divergence large")
    np.savez("results/g2b_v2.1_gate4.npz", bounce_err=be, divergence=dv)
    print("=" * 60)


@torch.no_grad()
def watch_control(ckpt="jepa/g2b_v2.1.pt", seed=9001, out="results/g2b_v2.1_control.gif", K=14, scale=4, max_ctrl=180):
    """REAL game: the model CONTROLS the paddle (keep-alive MPC) using its brick-aware ball
    rollout to predict the paddle-plane crossing; overlay predicted trajectory + disappearing bricks."""
    from PIL import Image, ImageDraw
    from breakout_sim.env import BreakoutEnv
    from breakout_sim.core import BreakoutConfig, FIRE, LEFT, RIGHT, NOOP
    from breakout_sim.render import Renderer
    from jepa.g2b_precheck0 import _norm
    dev = get_device()
    sd = torch.load(ckpt, map_location=dev); cfg = sd["config"]; stride = cfg["stride"]
    m, _ = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    v2 = V21(cfg["d_slot"]).to(dev); v2.load_state_dict(sd["v2"]); v2.eval()
    Rball = fit_ball_readout(m, load_records("data/records,data/records_rand", 20), dev, stride)
    rng = np.random.default_rng(seed)
    mask = (rng.random((ROWS, COLS)) < 0.30).astype(np.uint8)
    for r in range(ROWS):
        if mask[r].sum() == 0: mask[r, rng.integers(COLS)] = 1
    env = BreakoutEnv(BreakoutConfig(endless=True, lives=1, max_steps=99999), obs_size=84, frame_stack=1, grayscale=True, scale_obs=False)
    env.reset(seed=seed); env.core.bricks = mask.copy()
    H_, Wd = 240 * scale, 200 * scale; sx, sy = Wd / 200.0, H_ / 240.0; pplane = env.core.cfg.paddle_y
    gray = Renderer(env.core, 84, 84, grayscale=True); rgb = Renderer(env.core, H_, Wd, grayscale=False)
    fb, pb, frames = [], [], []
    def snap():
        fb.append(gray.render().astype(np.float32) / 255.0)
        st = env.core.info(); pb.append(np.stack([_norm(st["ball"]["x"], st["ball"]["y"]), _norm(st["paddle"]["x"], pplane)]))
    snap()
    def stk(e):
        idx = [max(0, e - (STACK - 1 - k) * stride) for k in range(STACK)]
        return torch.from_numpy(np.stack([fb[i] for i in idx]))[None].to(dev)
    for ci in range(max_ctrl):
        st = env.core.info(); traj, gone, cross_x = None, [], None
        if not st["launched"]:
            a = FIRE
        elif len(fb) <= STACK * stride + stride:
            a = NOOP
        else:
            now = len(fb) - 1
            z0 = m.bind_cond(stk(now - stride), torch.from_numpy(pb[now - stride])[None].to(dev))
            z1 = m.bind_cond(stk(now), torch.from_numpy(pb[now])[None].to(dev))
            O = torch.from_numpy(env.core.bricks.reshape(ROWS, COLS).astype(np.float32))[None].to(dev)
            zz0, zz1, Ok = z0, z1, O.clone(); traj = []
            for k in range(K):
                p = Rball(zz1[:, BALL_SLOT].cpu().numpy())[0]; traj.append(p)
                bx = torch.tensor([float(p[0])], device=dev, dtype=torch.float32); by = torch.tensor([float(p[1])], device=dev, dtype=torch.float32)
                zn = v2.pred_full(m, zz0, zz1, Ok, bx, by, torch.zeros(1, dtype=torch.long, device=dev))
                Onew = Ok * (torch.sigmoid(v2.bf.next_occ(Ok, bx, by)) > 0.5).float()
                for rc in ((Ok > 0.5) & (Onew < 0.5))[0].nonzero().cpu().numpy(): gone.append(tuple(rc))
                Ok = Onew; zz0, zz1 = zz1, zn
                if p[1] >= pplane and cross_x is None: cross_x = p[0]
            traj.append(Rball(zz1[:, BALL_SLOT].cpu().numpy())[0])
            if cross_x is None: cross_x = traj[int(np.argmax([t[1] for t in traj]))][0]
            a = LEFT if cross_x < st["paddle"]["x"] - 2 else RIGHT if cross_x > st["paddle"]["x"] + 2 else NOOP
        dead = False
        for _ in range(stride):
            _, _, term, trunc, _ = env.step(a); snap()
            if term or trunc: dead = True; break
        img = Image.fromarray(rgb.render()); dr = ImageDraw.Draw(img)
        if traj is not None:
            for (bx, by) in traj: dr.ellipse([bx*sx-3, by*sy-3, bx*sx+3, by*sy+3], fill=(0, 230, 230))
            for (r, c) in set(gone):
                dr.rectangle([(BL+c*BW)*sx, (BTOP+r*BH)*sy, (BL+(c+1)*BW)*sx, (BTOP+(r+1)*BH)*sy], outline=(255, 230, 0), width=3)
            if cross_x is not None: dr.line([cross_x*sx, pplane*sy-6*scale, cross_x*sx, pplane*sy+2*scale], fill=(255, 0, 255), width=3)
        frames.append(np.array(img))
        if dead: break
    imgs = [Image.fromarray(f) for f in frames]
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=80, loop=0)
    print(f"saved {out} ({len(imgs)} control steps, {'BALL LOST' if dead else 'survived'})")
    print("  cyan=predicted ball path | yellow=brick predicted to disappear | magenta=predicted crossing (paddle target)")


@torch.no_grad()
def watch(ckpt="jepa/g2b_v2.1.pt", ep_idx=205, out="results/g2b_v2.1_play.gif", K=10, scale=4, max_ctrl=120):
    """GIF: the v2.1 model's predictions on a playing sparse-board game —
    cyan = predicted ball trajectory (model rollout); yellow box = the brick the model
    predicts will DISAPPEAR (occupancy head flips it 1->0 along the rollout)."""
    import glob
    from PIL import Image, ImageDraw
    from breakout_sim.env import BreakoutEnv
    from breakout_sim.core import BreakoutConfig
    from jepa.g2b_precheck0 import _norm
    dev = get_device()
    sd = torch.load(ckpt, map_location=dev); cfg = sd["config"]; stride = cfg["stride"]
    m, _ = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    v2 = V21(cfg["d_slot"]).to(dev); v2.load_state_dict(sd["v2"]); v2.eval()
    Rball = fit_ball_readout(m, load_records("data/records,data/records_rand", 20), dev, stride)
    path = sorted(glob.glob("data/records_sparse/*.npz"))[ep_idx]
    d = np.load(path, allow_pickle=True); core_cfg = BreakoutConfig.from_dict(d["config"].item())
    env = BreakoutEnv(core_cfg, obs_size=84, frame_stack=1, grayscale=True, scale_obs=False)
    env.reset(seed=int(d["seed"])); env.core.bricks = d["mask"].copy()
    H_, Wd = 240 * scale, 200 * scale; sx, sy = Wd / 200.0, H_ / 240.0
    from breakout_sim.render import Renderer
    gray = Renderer(env.core, 84, 84, grayscale=True); rgb = Renderer(env.core, H_, Wd, grayscale=False)
    fb, pb, frames = [], [], []
    def snap():
        fb.append(gray.render().astype(np.float32) / 255.0)
        st = env.core.info(); pb.append(np.stack([_norm(st["ball"]["x"], st["ball"]["y"]), _norm(st["paddle"]["x"], 220)]))
    snap()
    def stk(e):
        idx = [max(0, e - (STACK - 1 - k) * stride) for k in range(STACK)]
        return torch.from_numpy(np.stack([fb[i] for i in idx]))[None].to(dev)
    actions = d["actions"]
    for ci in range(max_ctrl):
        traj, gone = None, []
        if len(fb) > STACK * stride + stride:
            now = len(fb) - 1
            z0 = m.bind_cond(stk(now - stride), torch.from_numpy(pb[now - stride])[None].to(dev))
            z1 = m.bind_cond(stk(now), torch.from_numpy(pb[now])[None].to(dev))
            O = torch.from_numpy(env.core.bricks.reshape(ROWS, COLS).astype(np.float32))[None].to(dev)
            zz0, zz1, Ok = z0, z1, O.clone(); traj = []
            for k in range(K):
                p = Rball(zz1[:, BALL_SLOT].cpu().numpy())[0]; traj.append(p)
                bx = torch.tensor([float(p[0])], device=dev, dtype=torch.float32); by = torch.tensor([float(p[1])], device=dev, dtype=torch.float32)
                zn = v2.pred_full(m, zz0, zz1, Ok, bx, by, torch.zeros(1, dtype=torch.long, device=dev))
                Onew = Ok * (torch.sigmoid(v2.bf.next_occ(Ok, bx, by)) > 0.5).float()
                rem = ((Ok > 0.5) & (Onew < 0.5))[0].nonzero()        # cells predicted to disappear
                for rc in rem.cpu().numpy():
                    gone.append(tuple(rc))
                Ok = Onew; zz0, zz1 = zz1, zn
            traj.append(Rball(zz1[:, BALL_SLOT].cpu().numpy())[0])
        # advance the real game `stride` ticks
        for _ in range(stride):
            a = int(actions[min(ci * stride + _, len(actions) - 1)])
            env.step(a); snap()
        img = Image.fromarray(rgb.render()); dr = ImageDraw.Draw(img)
        if traj is not None:
            for (bx, by) in traj:
                dr.ellipse([bx*sx-3, by*sy-3, bx*sx+3, by*sy+3], fill=(0, 230, 230))
            for (r, c) in set(gone):                                  # predicted-disappearing bricks
                x0 = (BL + c*BW)*sx; y0 = (BTOP + r*BH)*sy; x1 = (BL+(c+1)*BW)*sx; y1 = (BTOP+(r+1)*BH)*sy
                dr.rectangle([x0, y0, x1, y1], outline=(255, 230, 0), width=3)
        frames.append(np.array(img))
        if env.core.terminated or env.core.truncated: break
    imgs = [Image.fromarray(f) for f in frames]
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=120, loop=0)
    print(f"saved {out} ({len(imgs)} frames)")
    print("  cyan = model's predicted ball trajectory | yellow box = brick model predicts will disappear")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(); p.add_argument("--eval", action="store_true"); p.add_argument("--gate4", action="store_true")
    p.add_argument("--watch", action="store_true"); p.add_argument("--control", action="store_true"); p.add_argument("--ep", type=int, default=205)
    p.add_argument("--steps", type=int, default=2500); args = p.parse_args()
    if args.control: watch_control(seed=args.ep)
    elif args.watch: watch(ep_idx=args.ep)
    elif args.gate4: gate4()
    elif args.eval: evaluate("jepa/g2b_v2.1.pt", "data/records_sparse", 3)
    else: train(steps=args.steps)
