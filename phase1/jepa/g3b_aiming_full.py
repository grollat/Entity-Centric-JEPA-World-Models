"""
G3b CAPSTONE — aiming MPC necessity test.
Combined model = frozen base predictor + TWO masked injections (disjoint regions):
  brick-occupancy (g2b_v2.1) over the brick region, paddle-english (g3b_english) over the
  paddle region. Predictor FROZEN; only the injections active.

STAGE GATE S0 (this first): verify the COMBINED model preserves brick (present-bounce ~0.79),
english (offset->vx corr ~0.97), and core (out-of-region ||delta||~0) before building the MPC.
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.train import get_device
from jepa.phaseb import BALL_SLOT, PADDLE_SLOT
from jepa.data import load_records
from jepa.g2b_brickfield import _load_frozen, in_brick_region, ROWS, COLS, BL, BW, BTOP, BH, STACK
from jepa.g2b_v21_full import V21
from jepa.g3b_english import PaddleEnglish, in_paddle_region, build_paddle_cases
from jepa.g3b_english import materialize as eng_materialize
from jepa.g2b_v21 import load_replays, build_cases
from jepa.g2b_precheck0 import materialize as brick_materialize
from jepa.phaseb_rollout import fit_ball_readout

W, H = 200.0, 240.0
def _norm(x, y): return np.array([x / W * 2 - 1, y / H * 2 - 1], np.float32)


class CombinedAimer:
    def __init__(self, dev, cfg):
        sdv = torch.load("jepa/g2b_v2.1.pt", map_location=dev)
        self.v21 = V21(cfg["d_slot"]).to(dev); self.v21.load_state_dict(sdv["v2"]); self.v21.eval()
        sde = torch.load("jepa/g3b_english.pt", map_location=dev)
        self.pe = PaddleEnglish(cfg["d_slot"]).to(dev); self.pe.load_state_dict(sde["pe"]); self.pe.eval()
        self.dev = dev

    def _inj(self, z1, O, bx, by, off):
        loc = self.v21.bf.local_read(O, bx, by)
        brick = self.v21.occ_proj(loc) * in_brick_region(bx, by).float()[:, None]
        eng = self.pe.inj((off / 16.0).unsqueeze(-1)) * in_paddle_region(by).float()[:, None]
        z1m = z1.clone(); z1m[:, BALL_SLOT] = z1m[:, BALL_SLOT] + brick + eng
        return z1m

    def pred_ball(self, m, z0, z1, O, bx, by, off, act):
        z1m = self._inj(z1, O, bx, by, off)
        return z1[:, BALL_SLOT] + m.predictor(torch.stack([z0, z1m], 1), act, effector_slot=PADDLE_SLOT)[:, BALL_SLOT]

    def pred_full(self, m, z0, z1, O, bx, by, off, act):
        z1m = self._inj(z1, O, bx, by, off)
        return z1 + m.predictor(torch.stack([z0, z1m], 1), act, effector_slot=PADDLE_SLOT)

    def update_occ(self, O, bx, by):
        return O * (torch.sigmoid(self.v21.bf.next_occ(O, bx, by)) > 0.5).float()


@torch.no_grad()
def s0(stride=3):
    dev = get_device()
    m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    C = CombinedAimer(dev, cfg)
    Rball = fit_ball_readout(m, load_records("data/records,data/records_rand", 20), dev, stride)
    print("=" * 62)
    print("STAGE GATE S0 — composition no-regression on the COMBINED model")
    print("=" * 62)
    # ---- brick: present-bounce counterfactual on held sparse data ----
    breps = load_replays("data/records_sparse", sparse=True, limit=260)[200:]
    bc = build_cases(breps, stride)
    HB = brick_materialize(bc, breps, m, dev, stride)
    for k in HB: HB[k] = HB[k].to(dev)
    idx = torch.arange(HB["z1"].shape[0], device=dev); act = torch.zeros(HB["z1"].shape[0], dtype=torch.long, device=dev)
    Op = HB["O"].clone()
    for rr in (HB["row"], (HB["row"] + 1).clamp(0, ROWS - 1)): Op[idx, rr, HB["col"]] = 1.0
    off0 = torch.zeros(HB["z1"].shape[0], device=dev)
    pp = C.pred_ball(m, HB["z0"], HB["z1"], Op, HB["bx"], HB["by"], off0, act)
    y0 = Rball(HB["z1"][:, BALL_SLOT].cpu().numpy())[:, 1]; vy = HB["vy"].cpu().numpy()
    vp = Rball(pp.cpu().numpy())[:, 1] - y0; pres = HB["present"].cpu().numpy() > 0.5
    pb = np.mean((np.sign(vp) != np.sign(vy))[pres])
    print(f"  BRICK present-bounce (combined): {pb:.2f}   (v2.1 standalone 0.79)  "
          f"{'OK' if pb >= 0.72 else 'REGRESSED'}")
    # ---- english: offset->vx corr on held english data ----
    ereps = load_replays("data/records_english", sparse=True, limit=60)
    ec = build_paddle_cases(ereps, stride); ec = ec[int(len(ec) * 0.8):]
    HE = eng_materialize(ec, ereps, m, dev, stride)
    for k in HE: HE[k] = HE[k].to(dev)
    Oempty = torch.zeros(HE["z1"].shape[0], ROWS, COLS, device=dev)
    bx_e = torch.full((HE["z1"].shape[0],), 100.0, device=dev)
    acte = torch.zeros(HE["z1"].shape[0], dtype=torch.long, device=dev)
    pe_pred = C.pred_ball(m, HE["z0"], HE["z1"], Oempty, bx_e, HE["by"], HE["off"], acte)
    x0 = Rball(HE["z1"][:, BALL_SLOT].cpu().numpy())[:, 0]
    pvx = Rball(pe_pred.cpu().numpy())[:, 0] - x0
    off = HE["off"].cpu().numpy(); cc = np.corrcoef(off, pvx)[0, 1]
    edge = np.abs(off) > 11
    cc_edge = np.corrcoef(off[edge], pvx[edge])[0, 1] if edge.sum() > 10 else float("nan")
    print(f"  ENGLISH offset->vx corr (combined): {cc:+.2f}  edge-quartile {cc_edge:+.2f}   (standalone 0.97)  "
          f"{'OK' if cc > 0.85 else 'REGRESSED'}")
    # ---- core: out-of-region injection magnitude ----
    far_by = torch.full((HE["z1"].shape[0],), 150.0, device=dev)   # below bricks, above paddle
    z1m = C._inj(HE["z1"], Oempty, bx_e, far_by, HE["off"] * 0)
    core_delta = (z1m[:, BALL_SLOT] - HE["z1"][:, BALL_SLOT]).norm(dim=-1).mean().item()
    print(f"  CORE out-of-region injection ||delta||: {core_delta:.4f}   {'OK (~0)' if core_delta < 0.02 else 'LEAKS'}")
    print("=" * 62)
    ok = pb >= 0.72 and cc > 0.85 and core_delta < 0.02
    print(f"  S0 {'PASS — composition preserves both capabilities + core; proceed to MPC' if ok else 'FAIL — fix composition before MPC'}")
    print("=" * 62)
    return ok


@torch.no_grad()
def _true_shot(cfg, mask, px, offset, target, max_t=400):
    """Fire a shot: ball descends onto paddle at `offset`, paddle english sends it up;
    return (hit_target, first_brick_hit, traj_xy)."""
    from breakout_sim.core import BreakoutCore, NOOP
    import re
    core = BreakoutCore(cfg); core.reset(0); core.bricks = mask.copy()
    core.paddle_x = float(px); core.ball_x = float(px + offset); core.ball_y = cfg.paddle_y - cfg.ball_radius - 1.0
    core.ball_vx = 0.0; core.ball_vy = cfg.ball_speed; core.launched = True
    traj = []
    for _ in range(max_t):
        info, r, term, trunc = core.step(NOOP); traj.append((core.ball_x, core.ball_y))
        for e in info["events"]:
            mm = re.match(r"brick_hit\((\d+),(\d+)\)", e)
            if mm:
                rc = (int(mm.group(1)), int(mm.group(2)))
                return rc == target, rc, np.array(traj)
        if core.ball_y > cfg.paddle_y + 30:
            return False, None, np.array(traj)
    return False, None, np.array(traj)


@torch.no_grad()
def _wm_score_offset(C, m, dev, Rball, cfg, mask, px, offset, target, stride, K=22):
    """Roll the COMBINED model from the ball descending onto the paddle at `offset`; return
    predicted distance of the rolled trajectory to the TARGET cell center (small = predicts a hit)."""
    from breakout_sim.core import BreakoutCore, NOOP
    from breakout_sim.render import Renderer
    core = BreakoutCore(cfg); core.reset(0); core.bricks = mask.copy()
    core.paddle_x = float(px); core.ball_x = float(px + offset); core.ball_y = cfg.paddle_y - cfg.ball_radius - 1.0
    core.ball_vx = 0.0; core.ball_vy = cfg.ball_speed; core.launched = True
    rend = Renderer(core, 84, 84, grayscale=True); fb, pb = [], []
    def snap():
        fb.append(rend.render().astype(np.float32) / 255.0); s = core.info()
        pb.append(np.stack([_norm(s["ball"]["x"], s["ball"]["y"]), _norm(s["paddle"]["x"], cfg.paddle_y)]))
    for _ in range(STACK * stride + 1):
        snap(); core.step(NOOP)
    def stk(e):
        idx = [max(0, e - (STACK - 1 - k) * stride) for k in range(STACK)]
        return torch.from_numpy(np.stack([fb[i] for i in idx]))[None].to(dev)
    now = len(fb) - 1
    z0 = m.bind_cond(stk(now - stride), torch.from_numpy(pb[now - stride])[None].to(dev))
    z1 = m.bind_cond(stk(now), torch.from_numpy(pb[now])[None].to(dev))
    O = torch.from_numpy(mask.astype(np.float32))[None].to(dev)
    tcx = BL + (target[1] + 0.5) * BW; tcy = BTOP + (target[0] + 0.5) * BH
    act = torch.zeros(1, dtype=torch.long, device=dev); mindist = 1e9; traj = []
    pxx = float(px)
    for k in range(K):
        p = Rball(z1[:, BALL_SLOT].cpu().numpy())[0]; traj.append(p)
        mindist = min(mindist, np.hypot(p[0] - tcx, p[1] - tcy))
        bx = torch.tensor([float(p[0])], device=dev, dtype=torch.float32); by = torch.tensor([float(p[1])], device=dev, dtype=torch.float32)
        off = torch.tensor([float(p[0] - pxx)], device=dev)               # english offset at the paddle
        zn = C.pred_full(m, z0, z1, O, bx, by, off, act)
        O = C.update_occ(O, bx, by); z0, z1 = z1, zn
    return mindist, np.array(traj)


@torch.no_grad()
def aiming(seed=4242, n_boards=12, stride=3):
    from breakout_sim.core import BreakoutConfig
    from jepa.g3b_aiming import simulate_shot
    dev = get_device()
    m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    C = CombinedAimer(dev, cfg)
    Rball = fit_ball_readout(m, load_records("data/records,data/records_rand", 20), dev, stride)
    bcfg = BreakoutConfig(endless=True, lives=1, max_steps=99999)
    rng = np.random.default_rng(seed)
    PX = np.linspace(BL + 5, BL + BW * COLS - 5, 30); OFFS = np.linspace(-14, 14, 15)
    rows = {"wm": [], "reactive": [], "oracle": [], "random": []}; epi = []
    for b in range(n_boards):
        mask = (rng.random((ROWS, COLS)) < 0.30).astype(np.uint8)
        for r in range(ROWS):
            if mask[r].sum() == 0: mask[r, rng.integers(COLS)] = 1
        # for each (px,offset) shot: which brick is hit + #wall-bounces en route
        shots = {}
        for px in PX:
            for off in OFFS:
                hit, rc, tr = _true_shot(bcfg, mask, px, off, target=(-1, -1))
                if rc is not None:
                    wb = 0  # count wall bounces in traj
                    txy = tr; wb = int(np.sum(np.abs(np.diff(np.sign(np.diff(txy[:, 0])))) > 0))
                    shots.setdefault(rc, []).append((px, off, wb))
        bounce_req = [rc for rc, lst in shots.items() if min(w for _, _, w in lst) >= 1]
        for target in bounce_req[:3]:
            nb = min(w for _, _, w in shots[target])
            # ORACLE: best true shot for this target
            orc = any(_true_shot(bcfg, mask, px, off, target)[0] for px, off, w in shots[target])
            # WM: pick (px,offset) the MODEL predicts gets closest to target, execute true
            cand = shots[target] + [(px, off, 0) for px in PX[::3] for off in OFFS[::2]]
            best, bestpo = 1e9, None
            for px, off, w in cand:
                d, _ = _wm_score_offset(C, m, dev, Rball, bcfg, mask, px, off, target, stride)
                if d < best: best, bestpo = d, (px, off)
            wm_hit = _true_shot(bcfg, mask, bestpo[0], bestpo[1], target)[0]
            # REACTIVE: straight-up (offset 0) under a paddle aligned to the target column center
            tcx = BL + (target[1] + 0.5) * BW
            rea_hit = _true_shot(bcfg, mask, tcx, 0.0, target)[0]
            # RANDOM
            rpx, roff = rng.choice(PX), rng.choice(OFFS); ran_hit = _true_shot(bcfg, mask, rpx, roff, target)[0]
            rows["wm"].append((nb, wm_hit)); rows["oracle"].append((nb, orc))
            rows["reactive"].append((nb, rea_hit)); rows["random"].append((nb, ran_hit))
            epi.append(dict(target=target, nbounce=nb, wm=wm_hit, oracle=orc, reactive=rea_hit, picked=bestpo))
    def rate(key, nb=None):
        v = [h for n, h in rows[key] if (nb is None or n == nb)]
        return (np.mean(v), len(v)) if v else (float("nan"), 0)
    print("=" * 62)
    print(f"G3b AIMING — necessity on the BOUNCE-REQUIRED band ({len(rows['wm'])} targets):")
    for nb in [1, 2]:
        wmr, n = rate("wm", nb); orr, _ = rate("oracle", nb); rer, _ = rate("reactive", nb); rar, _ = rate("random", nb)
        if n:
            print(f"  {nb}-bounce (n={n}): WM {wmr:.2f}  REACTIVE {rer:.2f}  ORACLE {orr:.2f}  RANDOM {rar:.2f}")
    wmr, n = rate("wm"); orr, _ = rate("oracle"); rer, _ = rate("reactive")
    print(f"  POOLED: WM {wmr:.2f}  REACTIVE {rer:.2f}  ORACLE {orr:.2f}  (n={n})")
    print(f"  GATE 1 necessity: WM {'>>' if wmr > rer + 0.15 else '~='} REACTIVE  -> "
          f"{'NECESSITY ESTABLISHED' if wmr > rer + 0.15 else 'not established'}")
    print(f"  GATE 2 planning-vs-precision: WM/ORACLE = {wmr/max(orr,1e-6):.2f}  -> "
          f"{'planning works, gap is precision' if wmr > 0.6*orr else 'planning itself limited'}")
    print("=" * 62)
    # Fisher exact: WM-hits vs reactive-hits (necessity in kind)
    wm_h = sum(h for _, h in rows["wm"]); re_h = sum(h for _, h in rows["reactive"]); N = len(rows["wm"])
    try:
        from scipy.stats import fisher_exact
        _, pval = fisher_exact([[wm_h, N - wm_h], [re_h, N - re_h]])
    except Exception:
        pval = float("nan")
    print(f"  NECESSITY IN KIND: WM {wm_h}/{N} vs REACTIVE {re_h}/{N}  (Fisher p={pval:.4f})  "
          f"-> {'ESTABLISHED in kind (model routes where reaction 0)' if wm_h > 0 and re_h == 0 and pval < 0.05 else 'thin'}")
    np.savez("results/g3b_aiming.npz", episodes=epi, wm=np.array(rows['wm']), oracle=np.array(rows['oracle']),
             reactive=np.array(rows['reactive']), random=np.array(rows['random']), wm_hits=wm_h, n=N, fisher_p=pval)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(); p.add_argument("--s0", action="store_true"); p.add_argument("--aim", action="store_true")
    a = p.parse_args()
    if a.aim: aiming()
    else: s0()
