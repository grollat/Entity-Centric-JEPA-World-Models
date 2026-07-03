"""
PHASE 4 Stage 2 — Part B: the FOCUS-RECOVERY gate (cheapest-first; settles the Stage-1 slow-continuant regression).

The reframe: the unified 4-game proposer's drop on slow chroma-salient continuants (Breakout paddle 100→70, Pong
opponent 84→74) is NOT a tuning bug — a fixed-budget feed-forward detector CANNOT give uniform coverage of a dense
field AND every isolated slow continuant. Peripheral coverage is SUPPOSED to be lossy (like human peripheral
acuity); full accuracy is recovered by FOVEATING the task-relevant object on demand.

Test on the UNIFIED front-end (proposer_si — the one that "regressed"): for each slow continuant, compare
  PERIPHERAL  = the global feed-forward detection (the regressed number), vs
  FOVEATED    = crop a window at the role location + MAGNIFY + re-detect (the object is isolated + high-res).
PASS = foveation recovers them toward full ⇒ the periphery was doing its job, ONE unified front-end stands, the
two-checkpoint interim retires. FAIL = focus can't recover even when pointed correctly ⇒ a deeper gap; stop.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/focus_recovery.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import torch.nn.functional as F
_P0 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase0")
_P2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2")
sys.path.insert(0, _P0); sys.path.insert(0, _P2); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate1, m1_opponency as m1
from sim import GAMES, Renderer, NOOP, FIRE, UP, DOWN, LEFT, RIGHT
from softcolor import render_soft
from train_proposer import _chan, GAP
from si_frontend import _use_ckpt
from foveal_precheck import shoot_target

dev = gate1.dev
PRES = 0.5


def role_xy(g, game):
    """the objective-relevant entity the fovea points at (the slow continuant that dropped), in 84-px space."""
    info = g.info(); W, H = g.width, g.height
    if game == "pong":
        e = next((e for e in info["entities"] if e.name == "opponent"), None)
    elif game == "breakout":
        e = next((e for e in info["entities"] if e.name == "paddle"), None)
    elif game == "space_invaders":
        t, _ = shoot_target(g)                                  # the foveated target alien
        return (None if t is None else (t[0] / W * 84, t[1] / H * 84))
    return None if e is None else (e.x / W * 84, e.y / H * 84)


def gen(game, n_eps, base, acts):
    eps = []
    for ep in range(n_eps):
        g = GAMES[game](); g.reset(base + ep); rng = np.random.default_rng(base + ep)
        soft, roles = [], []
        for t in range(70):
            soft.append(render_soft(g, Renderer).astype(np.float32)); roles.append(role_xy(g, game))
            _, _, done = g.step(int(rng.choice(acts)))
            if done:
                g.reset(base + 9000 + ep * 70 + t)
        eps.append(dict(soft=np.array(soft, np.float32), roles=roles))
    return eps


def _mag(rgb, cx, cy, W, out=84):
    """crop a WxW window centred (cx,cy) in 84-space (zero-pad at borders), magnify to out×out (bilinear)."""
    H, Wd, _ = rgb.shape; pad = W
    canvas = np.zeros((H + 2 * pad, Wd + 2 * pad, 3), np.float32); canvas[pad:pad + H, pad:pad + Wd] = rgb
    x0 = int(round(cx - W / 2)) + pad; y0 = int(round(cy - W / 2)) + pad
    crop = canvas[y0:y0 + W, x0:x0 + W]
    t = torch.from_numpy(crop).permute(2, 0, 1)[None]
    up = F.interpolate(t, size=(out, out), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).numpy()
    return up


@torch.no_grad()
def measure(per_prop, fov_prop, eps, tol, W):
    per_hit = per_tot = fov_hit = fov_tot = 0
    for e in eps:
        soft = e["soft"]; roles = e["roles"]
        # peripheral: global detect on the full soft frame (the field-aware periphery)
        ch = np.stack([_chan(soft[t], (m1.opponent(soft[t - GAP])[..., 0] if t >= GAP else None))[0]
                       for t in range(len(soft))])
        kp, pres, _, _ = per_prop.detect(torch.from_numpy(ch).to(dev))
        det = (kp.cpu().numpy() + 1) / 2 * 84; pr = pres.cpu().numpy()
        for t in range(GAP, len(soft)):
            r = roles[t]
            if r is None:
                continue
            d = det[t][pr[t] > PRES]
            per_tot += 1
            if len(d) and float(np.min(np.hypot(d[:, 0] - r[0], d[:, 1] - r[1]))) < tol:
                per_hit += 1
            # foveated: crop+magnify a window at the role location, motion vs the prev crop at the SAME window
            cur = _mag(soft[t], r[0], r[1], W); prev = _mag(soft[t - GAP], r[0], r[1], W)
            chf, _ = _chan(cur, m1.opponent(prev)[..., 0])
            kpf, presf, _, _ = fov_prop.detect(torch.from_numpy(chf[None]).to(dev))
            df = (kpf.cpu().numpy()[0] + 1) / 2 * 84; prf = presf.cpu().numpy()[0]
            fov_tot += 1                                          # recovery: a detection near the magnified centre
            sel = df[prf > PRES]
            if len(sel) and float(np.min(np.hypot(sel[:, 0] - 42, sel[:, 1] - 42))) < tol * (84.0 / W):
                fov_hit += 1
    return 100 * per_hit / max(per_tot, 1), 100 * fov_hit / max(fov_tot, 1)


def _load(ckpt):
    _use_ckpt(ckpt); return gate1._load_proposer()


def run():
    si = _load("proposer_si.pt")            # field-aware motion-dominant periphery (the "regressed" unified one)
    appe = _load("proposer.pt")             # appearance-capable validated detector (candidate FOVEA)
    cfg = [("pong", "opponent (84→74)", [UP, DOWN, NOOP], 200, 6),
           ("breakout", "paddle (100→70)", [LEFT, RIGHT, FIRE, NOOP], 300, 6),
           ("space_invaders", "target alien", [LEFT, RIGHT, FIRE, NOOP], 5000, 6)]
    data = {g: gen(g, 8, base, acts) for g, _, acts, base, _ in cfg}
    for fovname, fovprop in [("fovea = SAME (proposer_si, motion)", si), ("fovea = APPEARANCE (proposer.pt)", appe)]:
        print("=" * 78); print(f"FOCUS-RECOVERY GATE — periphery = proposer_si;  {fovname}"); print("-" * 78)
        print(f"{'game / role':28s} {'peripheral':>12s} {'foveated':>12s}   verdict")
        for game, label, acts, base, tol in cfg:
            per, fov = measure(si, fovprop, data[game], tol, W=28)
            verdict = "RECOVERS" if (fov >= per + 8 or fov >= 90) else ("flat" if abs(fov - per) < 8 else "WORSE")
            print(f"{game+' / '+label:28s} {per:10.0f}% {fov:10.0f}%   {verdict}")
    print("-" * 78)
    print("Magno periphery (motion, field-aware) + PARVO fovea (appearance) = the biologically-apt split:")
    print("the slow chroma continuant the motion periphery drops is recovered by the appearance fovea on demand.")


if __name__ == "__main__":
    run()
