"""
G2 — reward / event heads (the genuinely NEW prediction: brick DISAPPEARANCE + reward,
distinct from brick *bouncing* which the 80-window battery already covers).

A head on the FROZEN protected model: from the slot transition [z_t, z_{t+1}] predict
which events occur in that step — brick_hit, wall_bounce, paddle_bounce, life_lost —
plus the reward. "Which brick" comes free from the predicted ball position. This is the
prereq for G3b aiming and gives brick-x its long-missing dynamic range.

Gate: one-step F1 per event (events are ~1% of steps -> F1, not accuracy). Then
multi-step calibration (events fired along a model rollout vs truth).

  python -m jepa.g2_events --train --save jepa/g2_event_head.pt
  python -m jepa.g2_events --eval --ckpt jepa/g2_event_head.pt
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.models import EntityJEPA            # noqa: E402
from jepa.train import get_device             # noqa: E402
from jepa.phaseb import BALL_SLOT, PADDLE_SLOT  # noqa: E402
from jepa.data import _replay_single_frames, load_records  # noqa: E402
from breakout_sim.env import BreakoutEnv      # noqa: E402
from breakout_sim.core import BreakoutConfig  # noqa: E402


def _replay_with_bricks(rec):
    """Replay -> (frames[T+1,84,84], states, brick_grids[T+1, R*C] float occupancy)."""
    env = BreakoutEnv(BreakoutConfig.from_dict(rec.config), obs_size=84,
                      frame_stack=1, grayscale=True, scale_obs=False)
    obs, info = env.reset(seed=rec.seed)
    frames = [obs[0]]; states = [info]; grids = [env.core.bricks.reshape(-1).astype(np.float32).copy()]
    for a in rec.actions:
        obs, r, term, trunc, info = env.step(int(a))
        frames.append(obs[0]); states.append(info)
        grids.append(env.core.bricks.reshape(-1).astype(np.float32).copy())
        if term or trunc:
            break
    return np.stack(frames).astype(np.uint8), states, np.stack(grids)

EVENTS = ["brick_hit", "wall_bounce", "paddle_bounce", "life_lost"]
W, H = 200.0, 240.0
STACK = 4


def _norm(x, y):
    return np.array([x / W * 2 - 1, y / H * 2 - 1], np.float32)


def _events_in(states, t0, t1):
    """multi-hot over EVENTS for ticks (t0, t1], + summed reward proxy (brick points)."""
    hot = np.zeros(len(EVENTS), np.float32); rew = 0.0
    for t in range(t0 + 1, t1 + 1):
        for e in states[t]["events"]:
            if e.startswith("brick_hit"):
                hot[0] = 1.0; rew += 1.0
            elif "wall_bounce" in e:
                hot[1] = 1.0
            elif "paddle_bounce" in e:
                hot[2] = 1.0
            elif "life_lost" in e:
                hot[3] = 1.0
    return hot, np.float32(rew)


class EventDataset(Dataset):
    def __init__(self, records, stride=3):
        self.stride = stride
        self.frames, self.pos, self.states, self.grids, self.index = [], [], [], [], []
        for ep, rec in enumerate(records):
            f, s, g = _replay_with_bricks(rec)
            py = rec.config.get("paddle_y", 220.0)
            pos = np.stack([np.stack([_norm(st["ball"]["x"], st["ball"]["y"]),
                                      _norm(st["paddle"]["x"], py)]) for st in s])
            self.frames.append(f); self.pos.append(pos); self.states.append(s); self.grids.append(g)
            self.grid_dim = g.shape[1]
            T = f.shape[0] - 1
            for t in range(STACK * stride, T - stride):
                self.index.append((ep, t))

    def __len__(self):
        return len(self.index)

    def _stack(self, ep, end):
        s = self.stride
        idx = [max(0, end - (STACK - 1 - k) * s) for k in range(STACK)]
        return self.frames[ep][idx].astype(np.float32) / 255.0

    def __getitem__(self, i):
        ep, t = self.index[i]; s = self.stride
        o0, o1 = self._stack(ep, t), self._stack(ep, t + s)
        hot, rew = _events_in(self.states[ep], t, t + s)
        grid = self.grids[ep][t]                       # brick occupancy at start of step
        return (torch.from_numpy(o0), torch.from_numpy(self.pos[ep][t]),
                torch.from_numpy(o1), torch.from_numpy(self.pos[ep][t + s]),
                torch.from_numpy(hot), torch.tensor(rew), torch.from_numpy(grid))


class EventHead(nn.Module):
    def __init__(self, d_slot, num_slots, hidden=256, grid_dim=0):
        super().__init__()
        self.grid_dim = grid_dim
        self.net = nn.Sequential(nn.Linear(2 * num_slots * d_slot + grid_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 128), nn.ReLU())
        self.event = nn.Linear(128, len(EVENTS))
        self.reward = nn.Linear(128, 1)

    def forward(self, z0, z1, grid=None):
        x = [z0.flatten(1), z1.flatten(1)]
        if self.grid_dim:
            x.append(grid)
        h = self.net(torch.cat(x, 1))
        return self.event(h), self.reward(h).squeeze(-1)


def _load_frozen(ckpt, dev):
    sd = torch.load(ckpt, map_location=dev); cfg = sd["config"]
    m = EntityJEPA(num_slots=cfg["num_slots"], d_slot=cfg["d_slot"], use_decoder=True,
                   pred_window=cfg["pred_window"], conditional=True, n_dynamic=cfg.get("n_dynamic", 2),
                   locality_tau=cfg.get("locality_tau", 0.15),
                   motion_content=cfg.get("motion_content", False)).to(dev)
    m.load_state_dict(sd["model"], strict=False); m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, cfg


def train(model_ckpt, records_dir, steps=1500, batch=128, save="jepa/g2_event_head.pt", use_grid=False):
    dev = get_device()
    m, cfg = _load_frozen(model_ckpt, dev)
    recs = load_records(records_dir, 50)
    ds = EventDataset(recs, stride=cfg["stride"])
    grid_dim = ds.grid_dim if use_grid else 0
    n_val = len(ds) // 6
    tr, va = torch.utils.data.random_split(ds, [len(ds) - n_val, n_val],
                                           generator=torch.Generator().manual_seed(0))
    print(f"device={dev}; {len(ds)} transitions ({len(tr)} train / {len(va)} val) | "
          f"{'WITH observed brick grid (B-light)' if use_grid else 'slots only (baseline)'}")
    # class imbalance -> pos_weight per event
    Y = np.stack([ds[i][4].numpy() for i in tr.indices[:4000]])
    posw = torch.tensor([(len(Y) - Y[:, k].sum()) / max(Y[:, k].sum(), 1) for k in range(len(EVENTS))],
                        dtype=torch.float32, device=dev).clamp(1, 100)
    print("  event base rates:", {EVENTS[k]: round(float(Y[:, k].mean()), 3) for k in range(len(EVENTS))})
    head = EventHead(cfg["d_slot"], cfg["num_slots"], grid_dim=grid_dim).to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=3e-4)
    bce = nn.BCEWithLogitsLoss(pos_weight=posw)
    loader = DataLoader(tr, batch_size=batch, shuffle=True)
    it = iter(loader)
    for step in range(steps):
        try:
            o0, p0, o1, p1, hot, rew, grid = next(it)
        except StopIteration:
            it = iter(loader); o0, p0, o1, p1, hot, rew, grid = next(it)
        with torch.no_grad():
            z0 = m.bind_cond(o0.to(dev), p0.to(dev)); z1 = m.bind_cond(o1.to(dev), p1.to(dev))
        logits, rhat = head(z0, z1, grid.to(dev) if use_grid else None)
        loss = bce(logits, hot.to(dev)) + 0.5 * ((rhat - rew.to(dev)) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 250 == 0:
            print(f"  step {step:4d} | loss {loss.item():.4f}")
    torch.save({"head": head.state_dict(), "config": cfg, "model_ckpt": model_ckpt,
                "use_grid": use_grid, "grid_dim": grid_dim}, save)
    print(f"saved {save}")
    evaluate(save, records_dir, _val=va, _ds=ds, _m=m)


@torch.no_grad()
def evaluate(ckpt, records_dir, thresh=0.5, _val=None, _ds=None, _m=None):
    dev = get_device()
    sd = torch.load(ckpt, map_location=dev); cfg = sd["config"]
    if _m is None:
        _m, _ = _load_frozen(sd["model_ckpt"], dev)
        _ds = EventDataset(load_records(records_dir, 50), stride=cfg["stride"])
        n_val = len(_ds) // 6
        _, _val = torch.utils.data.random_split(_ds, [len(_ds) - n_val, n_val],
                                                generator=torch.Generator().manual_seed(0))
    use_grid = sd.get("use_grid", False)
    head = EventHead(cfg["d_slot"], cfg["num_slots"], grid_dim=sd.get("grid_dim", 0)).to(dev)
    head.load_state_dict(sd["head"]); head.eval()
    P, Yt = [], []
    for o0, p0, o1, p1, hot, rew, grid in DataLoader(_val, batch_size=256):
        z0 = _m.bind_cond(o0.to(dev), p0.to(dev)); z1 = _m.bind_cond(o1.to(dev), p1.to(dev))
        logits, _ = head(z0, z1, grid.to(dev) if use_grid else None)
        P.append(torch.sigmoid(logits).cpu().numpy()); Yt.append(hot.numpy())
    P = np.concatenate(P); Yt = np.concatenate(Yt)
    print(f"\nGATE — one-step event prediction F1 (val; {'WITH grid' if use_grid else 'slots only'}):")
    print(f"  {'event':14s} {'base%':>6s} {'prec':>6s} {'recall':>7s} {'F1':>6s}")
    f1s = []
    for k, e in enumerate(EVENTS):
        pred = P[:, k] >= thresh; tgt = Yt[:, k] > 0.5
        tp = (pred & tgt).sum(); fp = (pred & ~tgt).sum(); fn = (~pred & tgt).sum()
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9); f1s.append(f1)
        print(f"  {e:14s} {100*tgt.mean():6.2f} {prec:6.2f} {rec:7.2f} {f1:6.2f}")
    print(f"  brick_hit F1 = {f1s[0]:.2f} (the aiming-critical one); mean F1 {np.mean(f1s):.2f}")
    ok = f1s[0] > 0.6 and f1s[2] > 0.6
    print(f"  VERDICT: {'PASS' if ok else 'PARTIAL/FAIL'} — brick_hit & paddle_bounce F1 > 0.6 needed for aiming")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="store_true")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--model-ckpt", default="jepa/entity_jepa_phaseB1_motion.pt")
    p.add_argument("--ckpt", default="jepa/g2_event_head.pt")
    p.add_argument("--records", default="data/records,data/records_rand")
    p.add_argument("--save", default="jepa/g2_event_head.pt")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--grid", action="store_true", help="B-light: feed observed brick grid to the head")
    args = p.parse_args()
    if args.train:
        train(args.model_ckpt, args.records, steps=args.steps, save=args.save, use_grid=args.grid)
    elif args.eval:
        evaluate(args.ckpt, args.records)
