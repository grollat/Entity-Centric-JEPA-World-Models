"""
G1b — keep-alive control. Can the model, used as a closed-loop MPC planner, catch
the ball? This is the first COMPOSITION test (ball prediction + bounces + action->
paddle into actual control), not another component check.

BASELINE DISCIPLINE (it caught us twice): score against the data's REALIZED
conditional, never an idealized one. Actions are fed strided / interval-start
exactly as the planner deploys; the realized paddle reach-per-step is MEASURED in
the sim (Gate 1), not assumed. Gate 1 (this first, no model) establishes that
conditional and confirms the test setup.

  python -m jepa.g1b_keepalive --gate1          # no-model data check
  python -m jepa.g1b_keepalive --ckpt ...        # full MPC (gates 2-4)
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from breakout_sim.core import (FIRE, LEFT, NOOP, RIGHT,  # noqa: E402
                               BreakoutConfig, BreakoutCore)
from breakout_sim.render import Renderer  # noqa: E402

STRIDE = 3   # control/model step = 3 ticks (matches the model's strided prediction)
STACK = 4
W, H = 200.0, 240.0


def _norm(x, y):
    return np.array([x / W * 2 - 1, y / H * 2 - 1], np.float32)


def keepalive_config():
    # endless (no win termination) + 1 life (episode = ticks until first miss).
    return BreakoutConfig(endless=True, lives=1, max_steps=100000)


def run_episode(controller, seed, stride=STRIDE, max_ctrl=1500, act_ticks=None):
    """Strided closed-loop: each control step picks ONE action, applied for `act_ticks`
    of the `stride` ticks (rest NOOP -> slower paddle), then re-observe."""
    if act_ticks is None:
        act_ticks = stride
    core = BreakoutCore(keepalive_config()); core.reset(seed)
    bounces = 0; ticks = 0; reaches = []
    for _ in range(max_ctrl):
        st = core.info()
        a = FIRE if not st["launched"] else controller(st)
        px0 = core.paddle_x
        for j in range(stride):
            info, r, term, trunc = core.step(a if (j < act_ticks or a == FIRE) else NOOP)
            bounces += sum(("bounce" in e or e.startswith("brick_hit")) for e in info["events"])
            ticks += 1
            if term or trunc:
                return ticks, bounces, reaches
        if st["launched"]:
            reaches.append(abs(core.paddle_x - px0))
    return ticks, bounces, reaches


def tracker(state, dz=2.0):
    bx, px = state["ball"]["x"], state["paddle"]["x"]
    return LEFT if bx < px - dz else RIGHT if bx > px + dz else NOOP


def random_ctrl(rng):
    return lambda state: int(rng.choice([NOOP, LEFT, RIGHT]))


def _stats(lengths):
    a = np.array(lengths)
    return f"mean {a.mean():6.0f}  median {np.median(a):6.0f}  p10 {np.percentile(a,10):5.0f}  p90 {np.percentile(a,90):6.0f}"


def gate1(n_eps=100, act_ticks=None):
    cfg = keepalive_config()
    print("=" * 66)
    print(f"GATE 1 — no-model data check (act_ticks={act_ticks or STRIDE}/{STRIDE} -> "
          f"{'SLOW paddle' if act_ticks and act_ticks < STRIDE else 'fast paddle'})")
    print("=" * 66)
    print(f"  config: endless, lives=1, paddle_width {cfg.paddle_width:.0f}, "
          f"paddle_speed {cfg.paddle_speed:.0f}, ball_speed {cfg.ball_speed:.0f}, stride {STRIDE}")
    catch_tol = cfg.paddle_width / 2 + cfg.ball_radius
    print(f"  catch tolerance |ball_x - paddle_x| < {catch_tol:.1f}px (paddle half {cfg.paddle_width/2:.0f} + ball r {cfg.ball_radius:.1f})")

    trk_len, rnd_len, reaches = [], [], []
    for s in range(n_eps):
        t, b, rch = run_episode(tracker, seed=1000 + s, act_ticks=act_ticks)
        trk_len.append(t); reaches += rch
        rng = np.random.default_rng(5000 + s)
        rt, rb, _ = run_episode(random_ctrl(rng), seed=1000 + s, act_ticks=act_ticks)
        rnd_len.append(rt)
    reaches = np.array(reaches)
    print(f"\n  REALIZED paddle reach per control step (action held {STRIDE} ticks):")
    print(f"    mean {reaches.mean():.1f}px  median {np.median(reaches):.1f}  max {reaches.max():.1f}"
          f"   (ideal held = {STRIDE*cfg.paddle_speed:.0f}px; clamping/at-target reduce it)")
    print(f"\n  episode length (ticks survived), {n_eps} episodes each:")
    print(f"    tracker:  {_stats(trk_len)}")
    print(f"    random :  {_stats(rnd_len)}")
    ratio = np.mean(trk_len) / max(np.mean(rnd_len), 1e-6)
    print(f"    tracker / random = {ratio:.1f}x")
    print("=" * 66)
    if ratio > 3 and np.mean(trk_len) > 200:
        print(f"  GATE 1 PASS — the sim's own tracker keeps the ball alive {ratio:.0f}x random.")
        print(f"  Test setup valid. Realized reach {reaches.mean():.1f}px/step is the conditional the")
        print(f"  model-planner is scored against (NOT an idealized full-speed paddle).")
    else:
        print(f"  GATE 1 FAIL — tracker doesn't keep the ball alive (ratio {ratio:.1f}); fix setup before model.")
    print("=" * 66)
    return dict(reach=reaches.mean(), catch_tol=catch_tol, tracker=np.mean(trk_len), random=np.mean(rnd_len))


# ----------------------------- model MPC -----------------------------
def _load_model(ckpt, dev):
    import torch
    from jepa.models import EntityJEPA
    sd = torch.load(ckpt, map_location=dev); cfg = sd["config"]
    m = EntityJEPA(num_slots=cfg["num_slots"], d_slot=cfg["d_slot"], use_decoder=True,
                   pred_window=cfg["pred_window"], conditional=True, n_dynamic=cfg.get("n_dynamic", 2),
                   locality_tau=cfg.get("locality_tau", 0.15),
                   motion_content=cfg.get("motion_content", False)).to(dev)
    m.load_state_dict(sd["model"], strict=False); m.eval()
    return m, cfg


def cv_planner(state, cfg, reach=7.7):
    """Constant-velocity geometric baseline: extrapolate the ball STRAIGHT to the
    paddle plane (ignoring walls -> fails when a bounce intervenes), move toward it."""
    b = state["ball"]; px = state["paddle"]["x"]
    if b["vy"] <= 0.1:
        target = b["x"]
    else:
        t = (cfg.paddle_y - b["y"]) / b["vy"]
        target = b["x"] + b["vx"] * t            # NO wall reflection (the CV blind spot)
    return LEFT if target < px - 2 else RIGHT if target > px + 2 else NOOP


def make_model_mpc(m, cfg, dev, horizon=16):
    """Controller = model predicts WHERE the ball crosses the paddle plane (event-
    bounded rollout, incl. bounces — the tested dynamics); paddle moves there with the
    realized reach (trivial kinematics, NOT the model's soft-paddle prediction, which is
    miscalibrated to held-action deployment). This isolates the model's ball forecast."""
    import torch
    from jepa.phaseb import BALL_SLOT, PADDLE_SLOT
    from jepa.phaseb_rollout import fit_ball_readout
    from jepa.data import load_records
    recs = load_records("data/records,data/records_rand", 20)
    Rball = fit_ball_readout(m, recs, dev, cfg["stride"])
    pplane = 220.0

    def predict_crossing(z0, z1):
        # ball is action-independent before paddle contact -> NOOP rollout gives its path
        xs = m.roll([z0, z1], [torch.tensor([NOOP], device=dev)] * horizon, horizon,
                    effector_slot=PADDLE_SLOT)
        by = np.stack([Rball(x[:, BALL_SLOT].cpu().numpy())[0] for x in xs])   # (H+1,2)
        descending = np.where(np.diff(by[:, 1]) > 0)[0]
        cross = np.where(by[:, 1] >= pplane)[0]
        if len(cross):
            return by[cross[0], 0], cross[0]
        return by[int(np.argmax(by[:, 1])), 0], int(np.argmax(by[:, 1]))   # deepest predicted

    def controller(z0, z1, paddle_x):
        cross_x, k = predict_crossing(z0, z1)
        a = LEFT if cross_x < paddle_x - 2 else RIGHT if cross_x > paddle_x + 2 else NOOP
        return a, cross_x
    return controller, Rball


def run_model_episode(m, cfg, dev, controller, seed, max_ctrl=400, act_ticks=None):
    import torch
    from jepa.phaseb import BALL_SLOT, PADDLE_SLOT
    stride = cfg["stride"]
    if act_ticks is None:
        act_ticks = stride
    core = BreakoutCore(keepalive_config()); core.reset(seed)
    rend = Renderer(core, 84, 84, grayscale=True)
    fbuf, pbuf = [], []   # per-tick frame + true positions
    def snap():
        fbuf.append(rend.render().astype(np.float32) / 255.0)
        st = core.info(); pbuf.append(np.stack([_norm(st["ball"]["x"], st["ball"]["y"]),
                                                _norm(st["paddle"]["x"], cfg.get("paddle_y", 220))]))
    snap()
    bounces = 0; ticks = 0; margins = []
    def stack_at(end):
        idx = [max(0, end - (STACK - 1 - k) * stride) for k in range(STACK)]
        return np.stack([fbuf[i] for i in idx])
    for _ in range(max_ctrl):
        st = core.info()
        if not st["launched"]:
            a = FIRE
        elif len(fbuf) <= STACK * stride + stride:
            a = NOOP                                  # brief warmup to fill the buffer
        else:
            now = len(fbuf) - 1
            with torch.no_grad():
                o1 = torch.from_numpy(stack_at(now))[None].to(dev)
                p1 = torch.from_numpy(pbuf[now])[None].to(dev)
                o0 = torch.from_numpy(stack_at(now - stride))[None].to(dev)
                p0 = torch.from_numpy(pbuf[now - stride])[None].to(dev)
                z1 = m.bind_cond(o1, p1); z0 = m.bind_cond(o0, p0)
                a, cross_x = controller(z0, z1, st["paddle"]["x"])
            margins.append((cross_x, st["ball"]["x"], st["ball"]["y"]))
        for j in range(stride):
            info, r, term, trunc = core.step(a if (j < act_ticks or a == FIRE) else NOOP)
            bounces += sum(("bounce" in e or e.startswith("brick_hit")) for e in info["events"])
            ticks += 1; snap()
            if term or trunc:
                return ticks, bounces, margins
    return ticks, bounces, margins


def gates234(ckpt, n_eps=30, max_ctrl=400, act_ticks=None):
    import torch
    from jepa.train import get_device
    dev = get_device()
    base = gate1(n_eps=100, act_ticks=act_ticks)
    m, cfg = _load_model(ckpt, dev)
    controller, _ = make_model_mpc(m, cfg, dev)
    print("\n" + "=" * 66)
    print(f"GATES 2-4 — model MPC keep-alive ({n_eps} eps, cap {max_ctrl}, "
          f"act_ticks={act_ticks or STRIDE}/{STRIDE})")
    print("=" * 66)
    mdl, cvp, trk, bounces_at = [], [], [], []
    allmarg = []
    for s in range(n_eps):
        t, b, marg = run_model_episode(m, cfg, dev, controller, seed=1000 + s, max_ctrl=max_ctrl, act_ticks=act_ticks)
        mdl.append(t); bounces_at.append(b); allmarg += marg
        tc, bc, _ = run_episode(lambda st: cv_planner(st, BreakoutConfig()), seed=1000 + s, max_ctrl=max_ctrl, act_ticks=act_ticks)
        cvp.append(tc)
        tk, _, _ = run_episode(tracker, seed=1000 + s, max_ctrl=max_ctrl, act_ticks=act_ticks)   # same cap+speed -> fair
        trk.append(tk)
    mdl, cvp, trk = np.array(mdl), np.array(cvp), np.array(trk)
    base["tracker"] = trk.mean()
    rng = np.random.default_rng(0)
    def boot(a, b, n=2000):
        r = [np.mean(rng.choice(a, len(a))) / max(np.mean(rng.choice(b, len(b))), 1e-6) for _ in range(n)]
        return np.percentile(r, [2.5, 97.5])
    print(f"  episode length (ticks):")
    print(f"    random      : {_stats([base['random']]*2)}  (~{base['random']:.0f})")
    print(f"    CV-planner  : {_stats(cvp)}")
    print(f"    MODEL MPC   : {_stats(mdl)}")
    print(f"    tracker     : ~{base['tracker']:.0f} (ceiling)")
    print(f"  MODEL vs random   = {mdl.mean()/max(base['random'],1e-6):.1f}x   (gate2: >=10x)")
    ci_cv = boot(mdl, cvp)
    print(f"  MODEL vs CV-planner = {mdl.mean()/max(cvp.mean(),1e-6):.2f}x  bootstrap95 [{ci_cv[0]:.2f},{ci_cv[1]:.2f}]  (gate3: CI excludes 1)")
    print(f"  MODEL / tracker   = {100*mdl.mean()/max(base['tracker'],1e-6):.0f}%   (gate4: >=80%)")
    if allmarg:
        am = np.array(allmarg)
        print(f"  ball forecast: {len(am)} decisions; mean predicted crossing-x {am[:,0].mean():.0f}px"
              f"  (sanity: in [0,200])")
    print("=" * 66)
    g2 = mdl.mean() / max(base['random'], 1e-6) >= 10
    g3 = ci_cv[0] > 1
    g4 = mdl.mean() / max(base['tracker'], 1e-6) >= 0.8
    print(f"  GATE2 beats-random {'PASS' if g2 else 'FAIL'} | GATE3 beats-CV(CI>1) {'PASS' if g3 else 'FAIL'} | GATE4 approaches-tracker {'PASS' if g4 else 'FAIL'}")
    print("=" * 66)
    return dict(model=mdl, cv=cvp, base=base)


def watch_pred(ckpt, seed=1003, max_ctrl=260, out="results/g1b_prediction.gif", scale=3, horizon=16):
    """Render the model-controlled episode AND overlay what the model PREDICTS:
    cyan = model's predicted ball rollout (bends at bounces); magenta dashed = the
    CV-planner's straight-line-to-paddle (goes THROUGH walls — its blind spot);
    yellow tick = model's predicted crossing x at the paddle plane."""
    import torch
    from PIL import Image, ImageDraw
    from jepa.train import get_device
    from jepa.phaseb import BALL_SLOT, PADDLE_SLOT
    from jepa.phaseb_rollout import fit_ball_readout
    from jepa.data import load_records
    dev = get_device(); torch.set_grad_enabled(False)
    m, cfg = _load_model(ckpt, dev); stride = cfg["stride"]
    controller, _ = make_model_mpc(m, cfg, dev)
    Rball = fit_ball_readout(m, load_records("data/records,data/records_rand", 20), dev, stride)
    core = BreakoutCore(keepalive_config()); core.reset(seed)
    H_, Wd = 240 * scale, 200 * scale
    gray = Renderer(core, 84, 84, grayscale=True); rgb = Renderer(core, H_, Wd, grayscale=False)
    sx, sy = Wd / 200.0, H_ / 240.0; pplane = 220.0
    fb, pb, frames = [], [], []
    def snap_in():
        fb.append(gray.render().astype(np.float32) / 255.0); st = core.info()
        pb.append(np.stack([_norm(st["ball"]["x"], st["ball"]["y"]), _norm(st["paddle"]["x"], 220)]))
    def stk(e):
        ii = [max(0, e - (STACK - 1 - k) * stride) for k in range(STACK)]
        return torch.from_numpy(np.stack([fb[i] for i in ii]))[None].to(dev)
    snap_in()
    pred_traj, cv_line, cross_x = None, None, None
    catches = 0
    for _ in range(max_ctrl):
        st = core.info(); b = st["ball"]
        if not st["launched"]:
            a = FIRE
        elif len(fb) <= STACK * stride + stride:
            a = NOOP
        else:
            now = len(fb) - 1
            z1 = m.bind_cond(stk(now), torch.from_numpy(pb[now])[None].to(dev))
            z0 = m.bind_cond(stk(now - stride), torch.from_numpy(pb[now - stride])[None].to(dev))
            xs = m.roll([z0, z1], [torch.tensor([NOOP], device=dev)] * horizon, horizon, effector_slot=PADDLE_SLOT)
            pred_traj = np.stack([Rball(x[:, BALL_SLOT].cpu().numpy())[0] for x in xs])   # model rollout
            a, cross_x = controller(z0, z1, st["paddle"]["x"])
            # CV straight-line to paddle plane (ignores walls)
            if b["vy"] > 0.1:
                tt = np.linspace(0, (pplane - b["y"]) / b["vy"], 12)
                cv_line = np.stack([b["x"] + b["vx"] * tt, b["y"] + b["vy"] * tt], 1)
            else:
                cv_line = None
        dead = False
        for _ in range(stride):
            info, r, term, trunc = core.step(a); snap_in()
            img = Image.fromarray(rgb.render()); d = ImageDraw.Draw(img)
            if pred_traj is not None:
                for i, (bx, by) in enumerate(pred_traj):
                    rad = 3
                    d.ellipse([bx*sx-rad, by*sy-rad, bx*sx+rad, by*sy+rad], fill=(0, 220, 220))
            if cv_line is not None:
                pts = [(x*sx, y*sy) for x, y in cv_line]
                for i in range(0, len(pts)-1, 2):
                    d.line([pts[i], pts[i+1]], fill=(255, 0, 255), width=2)
            if cross_x is not None:
                d.line([cross_x*sx, pplane*sy-8*scale, cross_x*sx, pplane*sy+2*scale], fill=(255, 230, 0), width=3)
            frames.append(np.array(img))
            if "paddle_bounce" in info["events"]:
                catches += 1
            if term or trunc:
                dead = True; break
        if dead:
            break
    imgs = [Image.fromarray(f) for f in frames]
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=50, loop=0)
    print(f"saved {out}  ({len(imgs)} ticks, {catches} catches, {'BALL LOST' if dead else 'survived to cap'})")
    print("  overlay: cyan=model predicted ball path | magenta dashed=CV straight-line | yellow=model predicted crossing")


def watch(ckpt, seed=1003, max_ctrl=300, out="results/g1b_keepalive.gif", scale=3):
    """Render a model-controlled keep-alive episode to an animated GIF (human view)."""
    import torch
    from PIL import Image
    from jepa.train import get_device
    dev = get_device()
    torch.set_grad_enabled(False)
    m, cfg = _load_model(ckpt, dev)
    controller, _ = make_model_mpc(m, cfg, dev)
    stride = cfg["stride"]
    core = BreakoutCore(keepalive_config()); core.reset(seed)
    gray = Renderer(core, 84, 84, grayscale=True)                 # what the MODEL sees
    rgb = Renderer(core, 240 * scale // 1, 200 * scale // 1, grayscale=False)  # human view (H,W)
    fb, pb, frames = [], [], []
    def snap():
        fb.append(gray.render().astype(np.float32) / 255.0)
        st = core.info(); pb.append(np.stack([_norm(st["ball"]["x"], st["ball"]["y"]),
                                              _norm(st["paddle"]["x"], cfg.get("paddle_y", 220))]))
        frames.append(rgb.render())
    snap()
    def stk(e):
        ii = [max(0, e - (STACK - 1 - k) * stride) for k in range(STACK)]
        return torch.from_numpy(np.stack([fb[i] for i in ii]))[None].to(dev)
    catches = 0
    for _ in range(max_ctrl):
        st = core.info()
        if not st["launched"]:
            a = FIRE
        elif len(fb) <= STACK * stride + stride:
            a = NOOP
        else:
            now = len(fb) - 1
            z1 = m.bind_cond(stk(now), torch.from_numpy(pb[now])[None].to(dev))
            z0 = m.bind_cond(stk(now - stride), torch.from_numpy(pb[now - stride])[None].to(dev))
            a, _ = controller(z0, z1, st["paddle"]["x"])
        dead = False
        for _ in range(stride):
            info, r, term, trunc = core.step(a); snap()
            if "paddle_bounce" in info["events"]:
                catches += 1
            if term or trunc:
                dead = True; break
        if dead:
            break
    imgs = [Image.fromarray(f) for f in frames]
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=40, loop=0)
    print(f"saved {out}  ({len(imgs)} ticks, {catches} catches, {'BALL LOST' if dead else 'survived to cap'})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gate1", action="store_true")
    p.add_argument("--watch", action="store_true")
    p.add_argument("--watch-pred", action="store_true")
    p.add_argument("--seed", type=int, default=1003)
    p.add_argument("--ckpt", default="jepa/entity_jepa_phaseB1_motion.pt")
    p.add_argument("--n-eps", type=int, default=30)
    p.add_argument("--max-ctrl", type=int, default=400)
    p.add_argument("--act-ticks", type=int, default=None, help="ticks (of stride) the action is applied; <stride = slower paddle")
    args = p.parse_args()
    if args.gate1:
        gate1(100, act_ticks=args.act_ticks)
    elif args.watch_pred:
        watch_pred(args.ckpt, seed=args.seed, max_ctrl=args.max_ctrl)
    elif args.watch:
        watch(args.ckpt, seed=args.seed, max_ctrl=args.max_ctrl)
    else:
        gates234(args.ckpt, n_eps=args.n_eps, max_ctrl=args.max_ctrl, act_ticks=args.act_ticks)
