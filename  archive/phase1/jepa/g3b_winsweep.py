"""
Working-agent capstone: game-WIN competence sweep (NOT a necessity claim — winning is
reaction-solvable; necessity stays the aiming probe). WM controller = keep-alive MPC using
the COMBINED model (frozen base + brick mutable-field + english) to predict the ball's
paddle-plane crossing; the mutable field is load-bearing as the board depletes. REACTIVE +
RANDOM run on the same seeds. Saves self-play records (win AND loss) + a per-game npz + GIFs.

  python -m jepa.g3b_winsweep --sweep
"""
from __future__ import annotations
import os, sys, glob
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.train import get_device
from jepa.phaseb import BALL_SLOT, PADDLE_SLOT
from jepa.data import load_records
from jepa.g2b_brickfield import _load_frozen, ROWS, COLS, STACK
from jepa.g3b_aiming_full import CombinedAimer, _norm
from jepa.phaseb_rollout import fit_ball_readout
from breakout_sim.core import BreakoutConfig, BreakoutCore, FIRE, LEFT, RIGHT, NOOP
from breakout_sim.record import EpisodeRecord
from breakout_sim.render import Renderer

STRIDE = 3
SELF_DIR = "data/records_selfplay"


def tracker(core, st):                                          # BASELINE controller (reaction; true-state by design)
    bx, px = st["ball"]["x"], st["paddle"]["x"]  # BASELINE
    return LEFT if bx < px - 2 else RIGHT if bx > px + 2 else NOOP


class WM:
    """PIXELS-ONLY keep-alive controller (GEN1c + rung-2 close-out): seed bound from frames via
    TransporterSeed — identity self-discovered (launch, then a LEFT/RIGHT probe-wiggle reveals the
    effector), then streamed per tick. No core.info / no true (x,y) reads. The initial occupancy O is
    now PIXELS-DERIVED too (PixelFieldInit: conv1-residual decode at the pixels-derived keypoints) — the
    last sim read (core.bricks) is de-privileged. pfi=None falls back to the legacy sim seed (eval ref)."""
    def __init__(self, C, m, dev, Rball, ts, pfi=None, K=16, pplane=220.0):
        self.C, self.m, self.dev, self.Rball, self.ts, self.pfi, self.K, self.pplane = C, m, dev, Rball, ts, pfi, K, pplane
        self.reset()

    def reset(self):
        self.fb, self.acts, self.ident = [], [], None

    def observe(self, core, rend):
        self.fb.append(rend.render().astype(np.float32) / 255.0)   # pixels only

    def _stk(self, e):
        idx = [max(0, e - (STACK - 1 - k)) for k in range(STACK)]
        return torch.from_numpy(np.stack([self.fb[i] for i in idx]))[None].to(self.dev)

    @torch.no_grad()
    def act(self, core):
        now = len(self.fb) - 1
        if now < 2:                                            # launch (own-action memory, not sim state)
            self.acts.append(FIRE); return FIRE, None, None
        if self.ident is None:                                 # discover identity from a probe-wiggle window
            if now >= 14:
                self.ident = self.ts.assign_and_calibrate(np.stack(self.fb), np.array(self.acts))
            else:
                a = LEFT if now % 2 == 0 else RIGHT            # wiggle -> action-responsiveness signal
                self.acts.append(a); return a, None, None
        if now <= STACK + 1:
            self.acts.append(NOOP); return NOOP, None, None
        b, p, cal = self.ident
        seed0 = self.ts.step_seed(self.fb[now - 2], self.fb[now - 1], b, p, cal)
        seed1 = self.ts.step_seed(self.fb[now - 1], self.fb[now], b, p, cal)
        z0 = self.m.bind_cond(self._stk(now - 1), torch.from_numpy(seed0)[None].to(self.dev))
        z1 = self.m.bind_cond(self._stk(now), torch.from_numpy(seed1)[None].to(self.dev))
        if self.pfi is not None:                                # PIXELS-DERIVED initial field (de-privileged)
            O = self.pfi.infer_O(self._stk(now), seed1[0], seed1[1])   # conv1-residual decode at pixels-derived keypoints
        else:                                                   # legacy sim-seed (eval reference only)
            O = torch.from_numpy(core.bricks.reshape(ROWS, COLS).astype(np.float32))[None].to(self.dev)  # BASELINE
        act0 = torch.zeros(1, dtype=torch.long, device=self.dev); traj, gone, cross = [], [], None
        for k in range(self.K):
            pt = self.Rball(z1[:, BALL_SLOT].cpu().numpy())[0]; traj.append(pt)
            if pt[1] >= self.pplane and cross is None:
                cross = pt[0]
            bx = torch.tensor([float(pt[0])], device=self.dev, dtype=torch.float32); by = torch.tensor([float(pt[1])], device=self.dev, dtype=torch.float32)
            off = torch.tensor([0.0], device=self.dev)
            zn = self.C.pred_full(self.m, z0, z1, O, bx, by, off, act0)
            On = self.C.update_occ(O, bx, by)
            for rc in ((O > 0.5) & (On < 0.5))[0].nonzero().cpu().numpy(): gone.append(tuple(rc))
            O = On; z0, z1 = z1, zn
        if cross is None:
            cross = traj[int(np.argmax([t[1] for t in traj]))][0]
        paddle_x = (float(seed1[1, 0]) + 1) / 2 * 200.0        # decoded paddle x (pixels-only), not core.info
        a = LEFT if cross < paddle_x - 2 else RIGHT if cross > paddle_x + 2 else NOOP
        self.acts.append(a); return a, cross, (traj, gone)


def run_game(kind, cfg, seed, act_ticks, max_ctrl, wm=None, rend_core=None, capture=False):
    core = BreakoutCore(cfg); core.reset(seed)
    rend = Renderer(core, 84, 84, grayscale=True) if wm is not None else None
    if wm is not None:
        wm.reset()
    rng = np.random.default_rng(seed)
    steps = 0; last_brick_step = 0; prev = int(core.bricks.sum()); actions = []; frames = []
    rgb = Renderer(core, 360, 300, grayscale=False) if capture else None
    overlay = None
    for cs in range(max_ctrl):
        if wm is not None:
            wm.observe(core, rend)                              # PIXELS ONLY — no core.info on the agent path
            a, cross, overlay = wm.act(core)
        elif kind == "reactive":
            st = core.info()                                    # BASELINE (reaction baseline reads true state by definition)
            a = FIRE if not st["launched"] else tracker(core, st)
        else:
            st = core.info()                                    # BASELINE (random)
            a = FIRE if not st["launched"] else int(rng.choice([NOOP, LEFT, RIGHT]))
        dead = False
        for j in range(STRIDE):
            aa = a if (j < act_ticks or a == FIRE) else NOOP
            info, r, term, trunc = core.step(aa); steps += 1; actions.append(int(aa))
            nb = int(core.bricks.sum())
            if nb < prev:
                last_brick_step = steps; prev = nb
            if term or trunc:
                dead = True; break
        if capture:
            from PIL import Image, ImageDraw
            img = Image.fromarray(rgb.render()); dr = ImageDraw.Draw(img); sxx, syy = 300 / 200.0, 360 / 240.0
            if overlay is not None and len(overlay) == 2:
                for (bx, by) in overlay[0]:
                    dr.ellipse([bx*sxx-2, by*syy-2, bx*sxx+2, by*syy+2], fill=(0, 230, 230))
            frames.append(np.array(img))
        if dead:
            break
    win = int(core.bricks.sum()) == 0
    cleared = (ROWS * COLS) - int(core.bricks.sum())
    return dict(win=win, cleared=cleared, steps=steps, last_brick_step=last_brick_step,
                actions=actions, seed=seed, frames=frames, outcome=("win" if win else ("loss" if core.lives <= 0 else "capped")))


def _ci(wins):
    w = np.array(wins); p = w.mean(); n = len(w); se = np.sqrt(p * (1 - p) / max(n, 1))
    return p, 1.96 * se


def sweep(n=15, max_ctrl=1500):
    dev = get_device()
    m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    C = CombinedAimer(dev, cfg)
    from jepa.transporter_seed import TransporterSeed
    from jepa.gen1c_foldin import fit_ball_readout_pixels
    from jepa.gen2_field_init import fit_field_decoder
    ts = TransporterSeed(dev)
    Rball = fit_ball_readout_pixels(m, ts, dev, STRIDE)        # pixels-only readout
    pfi, fa = fit_field_decoder(m, ts, dev)                    # PIXELS-DERIVED initial field (de-privileged O)
    print(f"  field-init decode (held-out): bal-acc {fa['bal_acc']:.3f} F1 {fa['f1']:.3f}")
    wm = WM(C, m, dev, Rball, ts, pfi=pfi)
    os.makedirs(SELF_DIR, exist_ok=True)
    recs = []
    print("=" * 70)
    print(f"WIN-SWEEP (win = clear all {ROWS*COLS} bricks; competence NOT necessity), n={n}/cell")
    print("=" * 70)
    base = BreakoutConfig(lives=3, max_steps=99999)
    for ball_speed in [3.0]:
        for act_ticks in [3, 2, 1]:
            gcfg = BreakoutConfig(lives=3, max_steps=99999, ball_speed=ball_speed)
            res = {"wm": [], "reactive": [], "random": []}
            rate = {"wm": [], "reactive": [], "random": []}   # bricks per 1000 ticks of play
            for s in range(n):
                seed = 30000 + s
                for kind in ["wm", "reactive", "random"]:
                    g = run_game(kind, gcfg, seed, act_ticks, max_ctrl, wm=wm if kind == "wm" else None)
                    res[kind].append(g["win"])
                    rate[kind].append(g["cleared"] / max(g["steps"], 1) * 1000.0)
                    # self-play data (WM only, to keep it on-policy)
                    if kind == "wm":
                        nrec = len(glob.glob(os.path.join(SELF_DIR, "*.npz")))
                        EpisodeRecord(game_id=f"sp_{nrec}", seed=seed, config=gcfg.to_dict(), source="agent:wm",
                                      actions=g["actions"], rewards=[], outcome=g["outcome"], total_return=0.0,
                                      length=len(g["actions"])).save(os.path.join(SELF_DIR, f"sp_{nrec:04d}.npz"))
                    recs.append((ball_speed, act_ticks, kind, seed, g["win"], g["cleared"], g["steps"], g["last_brick_step"]))
            def ms(a): return f"{np.mean(a):.1f}±{1.96*np.std(a)/np.sqrt(len(a)):.1f}"
            print(f"  ball {ball_speed} | act_ticks {act_ticks} (~{act_ticks*4}px) | CLEARING RATE (bricks/1000 ticks):"
                  f"  WM {ms(rate['wm'])}  REACTIVE {ms(rate['reactive'])}  RANDOM {ms(rate['random'])}"
                  f"   [win-rate WM {np.mean(res['wm']):.2f} REA {np.mean(res['reactive']):.2f}]")
    print("=" * 70)
    print("  BASELINE metric = clearing rate (bricks/1000 ticks), continuous + cap-independent.")
    print("  This is the reproducibility reference for the scaffold-removal ladder (match after each removal).")
    print("  (win-rate is cap/survival-dependent and binary -> secondary.)")
    np.savez("results/g3b_winsweep.npz", rows=np.array(recs, dtype=object))
    print(f"  self-play records -> {SELF_DIR}/  ({len(glob.glob(SELF_DIR+'/*.npz'))} games)")


@torch.no_grad()
def stage5_pixels(n=8, max_ctrl=1500, gif=True, field_mode="pixel"):
    """GEN1c Stage 5 / rung-2 close-out — run the FULLY-PIXELS-ONLY WM closed loop; report clearing rate
    (yardstick 10-14 b/1k-tk; pixel-seed ref ~12.5). field_mode='pixel' uses the de-privileged
    PixelFieldInit initial O; 'sim' falls back to the legacy core.bricks seed (the eval reference for the
    de-privileging cost)."""
    dev = get_device()
    m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    C = CombinedAimer(dev, cfg)
    from jepa.transporter_seed import TransporterSeed
    from jepa.gen1c_foldin import fit_ball_readout_pixels
    from jepa.gen2_field_init import fit_field_decoder
    ts = TransporterSeed(dev)
    Rball = fit_ball_readout_pixels(m, ts, dev, STRIDE)
    pfi = None
    if field_mode == "pixel":
        pfi, fa = fit_field_decoder(m, ts, dev)               # PIXELS-DERIVED initial field (de-privileged O)
        print(f"  field-init decode (held-out): bal-acc {fa['bal_acc']:.3f} F1 {fa['f1']:.3f}")
    wm = WM(C, m, dev, Rball, ts, pfi=pfi)
    gcfg = BreakoutConfig(lives=3, max_steps=99999, ball_speed=3.0)
    rates = []
    for s in range(n):
        cap = (s == 0 and gif and field_mode == "pixel")
        g = run_game("wm", gcfg, 40000 + s, act_ticks=3, max_ctrl=max_ctrl, wm=wm, capture=cap)
        rates.append(g["cleared"] / max(g["steps"], 1) * 1000.0)
        if cap and g["frames"]:
            from PIL import Image
            ims = [Image.fromarray(fr) for fr in g["frames"][::2]]
            ims[0].save("results/gen1c_winsweep_pixelseed.gif", save_all=True, append_images=ims[1:], duration=50, loop=0)
    import numpy as _np
    mean = float(_np.mean(rates)); ci = float(1.96 * _np.std(rates) / _np.sqrt(max(len(rates), 1)))
    print("=" * 64)
    print(f"STAGE 5 — WM closed loop, field_mode={field_mode} ({n} games)")
    print(f"  clearing rate {mean:.1f}±{ci:.1f} bricks/1k-tk  (yardstick 10-14)  "
          f"-> {'IN BAND' if 9 <= mean <= 16 else 'CHECK'}")
    if field_mode == "pixel":
        print("  -> results/gen1c_winsweep_pixelseed.gif" if gif else "")
    np.savez(f"results/gen2_closedloop_{field_mode}.npz", rates=np.array(rates), mean=mean, ci=ci, field_mode=field_mode)
    print("=" * 64)
    return mean


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(); p.add_argument("--sweep", action="store_true"); p.add_argument("--gif", action="store_true")
    p.add_argument("--stage5", action="store_true"); p.add_argument("--n", type=int, default=8)
    p.add_argument("--field", default="pixel", choices=["pixel", "sim"]); a = p.parse_args()
    if a.stage5:
        stage5_pixels(n=a.n, field_mode=a.field)
    else:
        sweep(n=a.n)
