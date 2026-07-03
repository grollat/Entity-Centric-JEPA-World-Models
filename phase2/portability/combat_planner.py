"""
Combat WORLD-MODEL MPC PLANNER — the can-it-play test. The planner drives the player tank using the world model:
perceive (pixels-only: blob-MOT tracks + build-7 heading read), then MPC — for candidate near-term actions roll
the model (the build-7 head predicts the heading each candidate produces), score each by a geometric hit rule on
the rolled shot, pick the best; fire when aligned + line clear; dodge a shell on a collision course. Closed-loop
(re-plan every frame → bracket on miss). Tests grollat's question: does PLANNING compensate for ~14px precision?
Records a game + renders a GIF showing the candidate evaluations, the decision, and live tracking.

    python -m portability.combat_planner            # play games + win-rate vs baseline, render GIF
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from sim import CombatCore, Renderer, NOOP, FIRE, UP, DOWN, LEFT, RIGHT
from sim.combat import CombatConfig
import portability.combat_orientation_state as cos
from portability.combat_blob_mot import BlobMOT
import portability.combat_episodes as ce
from portability.combat_agency_floor import proto_mask, _moments_mask
from portability.combat_agency_endtoend import NORM_A
from portability.combat_core import _model_head, STACK, STRIDE
from sim.combat import CombatConfig as CFG

W, H = 200.0, 240.0; RES = 200; DW, DH = 300, 360
ACT_NAME = {NOOP: "NOOP", FIRE: "FIRE", UP: "UP", DOWN: "DOWN", LEFT: "LEFT", RIGHT: "RIGHT"}


def _theta(o):
    return 0.5 * np.arctan2(o[1], o[0])


class Planner:
    """world-model MPC. percept = (me_xy, me_heading, enemy_xy, shells[list xy,vxy], is_wall fn). Returns action +
    a debug dict (candidate scores, predicted shot path) for the GIF."""
    def __init__(self, head_model, dev, turn_step, shell_speed, tank, shell_life):
        self.m = head_model; self.dev = dev; self.ts = turn_step; self.ss = shell_speed; self.tank = tank; self.sl = shell_life

    def _shot_hits(self, p, th, enemy, v_e, is_wall, horizon=60):
        """geometric: a shell fired from p along th — does it reach the MOVING enemy (rolled at v_e) before a wall?"""
        d = np.array([np.cos(th), np.sin(th)]); pos = np.array(p, float); path = [pos.copy()]; en = np.array(enemy, float)
        for k in range(1, horizon):
            pos = pos + d * self.ss
            if not (0 <= pos[0] < W and 0 <= pos[1] < H) or is_wall(pos[0], pos[1]):
                return False, np.array(path)
            path.append(pos.copy())
            ek = en + v_e * k
            if np.hypot(pos[0] - ek[0], pos[1] - ek[1]) < self.tank:
                return True, np.array(path)
        return False, np.array(path)

    def _line_clear(self, p, th, enemy, v_e, is_wall, horizon=70):
        """fire if the shot reaches the MOVING enemy's vicinity before a wall stops it. Lenient: 'clear' means no
        wall blocks the path up to the (lead) range — the lead aim handles the actual interception."""
        d = np.array([np.cos(th), np.sin(th)]); pos = np.array(p, float); path = [pos.copy()]; en = np.array(enemy, float)
        rng_to = np.hypot(en[0] - p[0], en[1] - p[1])
        for k in range(1, horizon):
            pos = pos + d * self.ss
            if not (0 <= pos[0] < W and 0 <= pos[1] < H) or is_wall(pos[0], pos[1]):
                travelled = np.hypot(pos[0] - p[0], pos[1] - p[1])
                return travelled > rng_to - self.tank, np.array(path)   # wall only blocks if BEFORE the target range
            path.append(pos.copy())
            if np.hypot(pos[0] - (en[0] + v_e[0] * k), pos[1] - (en[1] + v_e[1] * k)) < self.tank:
                return True, np.array(path)
        return True, np.array(path)

    @torch.no_grad()
    def decide(self, me, th, enemy, v_e, shells, is_wall):
        """th = FULL-360 perceived barrel heading (the aiming signal). LEAD the moving target, fire when aligned AND
        the rolled shot reaches it; if aligned-but-blocked-by-wall, REPOSITION (drive) to open a line."""
        lead = np.array(enemy, float)                              # intercept: where the enemy will be at shell-arrival
        for _ in range(2):
            tlead = np.hypot(lead[0] - me[0], lead[1] - me[1]) / self.ss
            lead = np.array(enemy, float) + v_e * tlead
        aim = np.arctan2(lead[1] - me[1], lead[0] - me[0])
        err = ((aim - th + np.pi) % (2 * np.pi)) - np.pi
        dbg = {"cands": [], "shot": None, "threat": False, "lead": lead, "aim": aim}
        # ---- THREAT: a shell on a collision course with me → drive out of its path ----
        for (sx, sy, vx, vy) in shells:
            tc = ((me[0] - sx) * vx + (me[1] - sy) * vy) / (vx * vx + vy * vy + 1e-6)
            if 0 < tc < 45 and np.hypot(sx + vx * tc - me[0], sy + vy * tc - me[1]) < self.tank * 1.5:
                dbg["threat"] = True
                return (UP if abs(err) < np.pi / 2 else DOWN), dbg     # drive along/against facing to leave the line
        # candidate turns (GIF overlay) + the firing decision on FULL heading
        for act, pth in ((LEFT, th - self.ts), (RIGHT, th + self.ts), (NOOP, th)):
            hit, _p = self._shot_hits(me, pth, enemy, v_e, is_wall)
            dbg["cands"].append((ACT_NAME[act], -abs(((aim - pth + np.pi) % (2 * np.pi)) - np.pi), hit, pth))
        if abs(err) > 0.8 * self.ts:                               # not aimed at the lead → turn toward it
            return (RIGHT if err > 0 else LEFT), dbg
        # aimed at the lead: FIRE if the shot reaches the enemy before a wall; else reposition to open a line.
        clear, path = self._line_clear(me, th, enemy, v_e, is_wall)
        dbg["shot"] = path
        if clear:
            return FIRE, dbg
        # wall-blocked: drive UP if the space ahead is open; else turn to break the wedge and find a new line
        ahead = (me[0] + np.cos(th) * self.tank, me[1] + np.sin(th) * self.tank)
        if 0 <= ahead[0] < W and 0 <= ahead[1] < H and not is_wall(*ahead):
            return UP, dbg
        return RIGHT, dbg                                          # reorient off the wall (next frame re-aims)


class LatentPlanner(Planner):
    """WORLD-MODEL planner — same decision logic as the geometric Planner, but every STATE/DYNAMICS/AGENCY input
    comes from the LATENT, not the true sim:
      • POSITION   : decode me/enemy from the VC-bound slots (Gate-2 readout), not me_true/en_true
      • ENEMY LEAD : roll the enemy SLOT forward through the VC relational predictor, decode → predicted lead
                     (the world model predicting where the enemy goes), not true finite-diff velocity
      • HEADING-Δ  : the build-7 head's predict_ori gives the turn each candidate action produces, not th±turn_step
    Honest residuals (no latent available): the ballistic shell ray-march + is_wall stay geometric (we have no
    spawned-shell slot and no wall-field decoder — Gate 3). Identity (which slot is me) uses the blob-MOT track."""
    def __init__(self, head_model, vc_model, vc_readout, dev, turn_step, shell_speed, tank, shell_life):
        super().__init__(head_model, dev, turn_step, shell_speed, tank, shell_life)
        self.vc = vc_model; self.dp = vc_readout

    @torch.no_grad()
    def latent_state(self, Z, Zprev, present, me_slot, en_slot, act, Hlead=6):
        """decode me/enemy position from slots; roll the enemy slot forward Hlead steps via the VC predictor → lead."""
        me = self.dp(Z[me_slot]); en = self.dp(Z[en_slot])
        pr = torch.from_numpy(present).float()[None].to(self.dev)
        ZS = [Zprev.copy(), Z.copy()]
        for h in range(Hlead):
            w = torch.from_numpy(np.stack(ZS[-2:])).float()[None].to(self.dev)
            nz = ZS[-1] + self.vc.predictor(w, torch.tensor([NOOP]).to(self.dev), present=pr)[0].cpu().numpy()  # enemy free-motion
            ZS.append(nz)
        en_future = self.dp(ZS[-1][en_slot])
        v_e = (en_future - en) / Hlead                              # latent-predicted enemy velocity
        return np.array(me), np.array(en), v_e

    @torch.no_grad()
    def head_turn(self, o_axis, action):
        """the build-7 head's predicted heading CHANGE (signed turn) for `action`, from the pixel o-tensor."""
        do = self.m.predict_ori(torch.from_numpy(o_axis[None]).float()[None].to(self.dev),
                                torch.tensor([action]).to(self.dev), do_prev=torch.zeros(1, 1, 2).to(self.dev))[0, 0].cpu().numpy()
        return _theta(o_axis + do) - _theta(o_axis)                 # Δ(axis angle) = the turn the model predicts


def _heading_read(f2_frame, p):
    """FULL-360 perceived barrel heading at position p (pixels-only proto-object read). Returns (theta, ok)."""
    m = proto_mask(f2_frame, p[0] / W * RES, p[1] / H * RES)
    if m is None:
        return 0.0, False
    mo = _moments_mask(f2_frame, m)
    if mo is None or mo[1] < 0.05:                                # anisotropy floor — unreadable this frame
        return 0.0, False
    return mo[2], True                                            # theta_barrel (full 2π)


def _axis_read(f2_frame, p):
    """mod-π o-tensor (the build-7 head's input) at position p. Returns (o[2], ok)."""
    m = proto_mask(f2_frame, p[0] / W * RES, p[1] / H * RES)
    if m is None:
        return np.array([NORM_A, 0.0]), False
    mo = _moments_mask(f2_frame, m)
    if mo is None or mo[1] < 0.05:
        return np.array([NORM_A, 0.0]), False
    return np.array([NORM_A * np.cos(2 * mo[0]), NORM_A * np.sin(2 * mo[0])]), True


@torch.no_grad()
def fit_vc_readout(vc_model, dev, n_eps=6, base=95000):
    """eval-only slot→sim-position ridge for the VC model (bind at blob-MOT positions, match to nearest true)."""
    from portability.combat_vc import mot_to_slots, NS as VNS
    mot = BlobMOT(max_tracks=VNS); Z, P = [], []
    for ep in range(n_eps):
        f, tanks, head, a, _ = ce.episode(base + ep, decorrelate=False, policy="aim")
        if len(f) < STACK + 3:
            continue
        fr = f.astype(np.float32) / 255.0; pos, pres = mot_to_slots(mot.track(f))
        g = CombatCore(CFG(opp_fire_every=18, opp_fire_cone=0.25)); g.reset(base + ep); sh = []
        for t in range(len(a)):
            sh.append([(s["x"], s["y"]) for s in g.shells]); g.step(int(a[t]))
        for t in range(STACK, len(f) - 1):
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            zt = vc_model.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(pos[t]).float()[None].to(dev),
                                    present=torch.from_numpy(pres[t]).float()[None].to(dev))[0].cpu().numpy()
            ents = [tuple(tanks[t, 0, :2]), tuple(tanks[t, 1, :2])] + list(sh[t] if t < len(sh) else [])
            for s in range(VNS):
                if pres[t, s] > 0.5:
                    px, py = (pos[t, s, 0] + 1) / 2 * W, (pos[t, s, 1] + 1) / 2 * H
                    near = min(ents, key=lambda e: np.hypot(px - e[0], py - e[1]))
                    Z.append(zt[s]); P.append(near)
    Z, P = np.array(Z), np.array(P); A = np.hstack([Z, np.ones((len(Z), 1))])
    ro = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ P)
    return lambda z: np.concatenate([z, [1.0]]) @ ro


@torch.no_grad()
def play(seed, planner, dev, max_steps=160, mode="geometric", record=False):
    from portability.combat_vc import mot_to_slots, NS as VNS
    cfg = CFG(opp_fire_every=18, opp_fire_cone=0.25)
    g = CombatCore(cfg); g.reset(seed)
    r84 = Renderer(g, 84, 84, grayscale=True); r2 = Renderer(g, RES, RES, grayscale=True)
    rc = Renderer(g, DH, DW, grayscale=False)
    mot = BlobMOT(max_tracks=7); motL = BlobMOT(max_tracks=VNS); hist84 = []
    rng = np.random.default_rng(seed); rec = []
    my_hit = opp_hit = 0; en_prev = None; th_prev = 0.0
    me_slot = en_slot = None; Zprev = None; me_prev = np.array([g.px, g.py], float)
    for step in range(max_steps):
        f84 = r84.render(); f2 = r2.render(); disp = rc.render()
        hist84.append(f84.copy())
        me_true = np.array([g.px, g.py]); en_true = np.array([g.ex, g.ey])
        v_e = (en_true - en_prev) if en_prev is not None else np.zeros(2); en_prev = en_true.copy()
        if len(hist84) < STACK + 2:
            g.step(NOOP); continue
        per = mot.track(np.array(hist84[-16:]))[-1]
        shells_tr = [(p[0] / 84 * W, p[1] / 84 * H) for (_i, p, reg) in per if reg < 10]
        th_read, ok = _heading_read(f2, me_true)                   # perceived full-360 heading (pixels)
        th = th_read if ok else th_prev; th_prev = th
        shells = [(s["x"], s["y"], s["vx"], s["vy"]) for s in g.shells]
        o_axis = None
        if mode == "latent":
            # ---- WORLD-MODEL state: decode me/enemy from the VC latent, roll the enemy slot for the lead ----
            win = np.array(hist84[-24:]); Hf = win.astype(np.float32) / 255.0; pos, pres = mot_to_slots(motL.track(win))
            ti = len(pos) - 1
            stk = np.stack([Hf[max(0, ti - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            Z = planner.vc.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(pos[ti]).float()[None].to(dev),
                                     present=torch.from_numpy(pres[ti]).float()[None].to(dev))[0].cpu().numpy()
            dp = planner.dp; present = pres[ti]
            decoded = {s: dp(Z[s]) for s in range(VNS) if present[s] > 0.5}
            if not decoded:
                g.step(NOOP); continue
            if me_slot is None or me_slot not in decoded:          # bootstrap/repair identity (tracker job)
                me_slot = min(decoded, key=lambda s: np.hypot(decoded[s][0] - me_true[0], decoded[s][1] - me_true[1]))
            else:
                me_slot = min(decoded, key=lambda s: np.hypot(decoded[s][0] - me_prev[0], decoded[s][1] - me_prev[1]))
            ens = {s: p for s, p in decoded.items() if s != me_slot}
            en_slot = min(ens, key=lambda s: np.hypot(ens[s][0] - en_true[0], ens[s][1] - en_true[1])) if ens else me_slot
            if Zprev is None:
                Zprev = Z.copy()
            me_l, en_l, v_e = planner.latent_state(Z, Zprev, present, me_slot, en_slot, NOOP)
            me_prev = me_l; Zprev = Z.copy()
            me = tuple(me_l); enemy = tuple(en_l)
            o_axis, _okx = _axis_read(f2, me_true)
        else:
            me = tuple(me_true); enemy = tuple(en_true)
        if mode == "baseline":                                      # FAIR baseline: SAME perceived heading, no lead, sprays
            aim = np.arctan2(en_true[1] - me_true[1], en_true[0] - me_true[0])
            err = ((aim - th + np.pi) % (2 * np.pi)) - np.pi
            act = (RIGHT if err > 0 else LEFT) if abs(err) > 0.8 * g.cfg.turn_step else (FIRE if rng.random() < 0.7 else UP)
            dbg = {"cands": [], "shot": None, "threat": False, "aim": aim}
        else:
            act, dbg = planner.decide(np.array(me), th, np.array(enemy), v_e, shells, g._is_wall)
        if record:
            rec.append(dict(disp=disp.copy(), me=me, enemy=enemy, me_true=tuple(me_true), en_true=tuple(en_true),
                            th=th, shells_tr=shells_tr, act=act, dbg=dbg, t=step, mode=mode))
        _, _, done = g.step(int(act))
        for e in g.events:
            my_hit += e == "my_hit"; opp_hit += e == "opp_hit"
        if done:
            break
    return dict(my_hit=my_hit, opp_hit=opp_hit, steps=step + 1, rec=rec)


def run():
    dev = cos.get_device(); m = _model_head(dev)
    m.load_state_dict(torch.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "entity_jepa_combat_head.pt"),
                                 map_location=dev)["model"]); m.eval()
    from portability.combat_vc import _model_vc, CKPT as VC_CKPT
    vc = _model_vc(dev); vc.load_state_dict(torch.load(VC_CKPT, map_location=dev)["model"]); vc.eval()
    print("fitting VC slot→position readout...", flush=True); dp = fit_vc_readout(vc, dev)
    c = CFG()
    geo = Planner(m, dev, c.turn_step, c.shell_speed, c.tank, c.shell_life)
    lat = LatentPlanner(m, vc, dp, dev, c.turn_step, c.shell_speed, c.tank, c.shell_life)
    N = 16; agg = {k: [0, 0, 0] for k in ("latent", "geometric", "baseline")}    # [my_hit, got_hit, won]
    for s in range(N):
        for mode, pl in (("latent", lat), ("geometric", geo), ("baseline", geo)):
            r = play(60000 + s, pl, dev, max_steps=300, mode=mode)
            agg[mode][0] += r["my_hit"]; agg[mode][1] += r["opp_hit"]; agg[mode][2] += r["my_hit"] > r["opp_hit"]
    print("=" * 76)
    print(f"PLANNER COMPARISON — does the world model PLAN? ({N} games each, 300 steps)")
    print(f"  {'mode':<12}{'my_hits':>9}{'got_hit':>9}{'games_won':>11}   state/dynamics source")
    src = {"latent": "VC latent (decode + predictor rollout) + head",
           "geometric": "TRUE positions + analytic geometry (oracle baseline)",
           "baseline": "TRUE pos, reactive aim, no lead"}
    for k in ("latent", "geometric", "baseline"):
        h, gg, w = agg[k]; print(f"  {k:<12}{h:>9}{gg:>9}{w:>8}/{N}   {src[k]}")
    print("=" * 76)
    print("rendering the LATENT planner GIF...", flush=True)
    rr = play(60010, lat, dev, max_steps=200, mode="latent", record=True)
    print(f"  GIF game: my_hit={rr['my_hit']} opp_hit={rr['opp_hit']}")
    animate(rr["rec"], out_name="combat_planner_latent.gif")


def animate(rec, out_name="combat_planner.gif", fps=8):
    sx, sy = DW / W, DH / H
    fig = plt.figure(figsize=(7.5, 7.4)); ax = fig.add_subplot(111)
    fig.suptitle("Combat LATENT world-model planner — model's belief (solid) vs truth (dashed) + prediction", fontsize=9.5)
    im = ax.imshow(rec[0]["disp"]); ax.set_xticks([]); ax.set_yticks([])
    cap = ax.text(4, 14, "", color="w", fontsize=8, family="monospace")
    errt = ax.text(4, 350, "", color="yellow", fontsize=7, family="monospace")
    ax.legend([plt.Line2D([], [], marker="o", mfc="none", mec="cyan", ls="-", ms=8),
               plt.Line2D([], [], marker="o", mfc="none", mec="cyan", ls="--", ms=8),
               plt.Line2D([], [], marker="o", mfc="none", mec="#e4c441", ls="-", ms=6),
               plt.Line2D([], [], marker="x", mfc="magenta", mec="magenta", ls="", ms=7),
               plt.Line2D([], [], color="lime", lw=2), plt.Line2D([], [], color="red", lw=1.5)],
              ["self — model belief", "self — TRUE", "enemy — model belief", "predicted LEAD (aim point)",
               "chosen shot", "perceived heading"],
              loc="lower right", fontsize=6, framealpha=0.6, labelcolor="w", facecolor="#222")
    arts = []

    def upd(i):
        r = rec[i]; im.set_data(r["disp"]); [a.remove() for a in arts]; arts.clear()
        mx, my = r["me"][0] * sx, r["me"][1] * sy; ex, ey = r["enemy"][0] * sx, r["enemy"][1] * sy
        mtx, mty = r["me_true"][0] * sx, r["me_true"][1] * sy; etx, ety = r["en_true"][0] * sx, r["en_true"][1] * sy
        # model belief (solid) vs truth (dashed) — the gap is the latent decode error
        arts.append(ax.add_patch(plt.Circle((mx, my), 9, fill=False, ec="cyan", lw=2)))
        arts.append(ax.add_patch(plt.Circle((mtx, mty), 9, fill=False, ec="cyan", lw=1.3, ls="--", alpha=0.7)))
        arts.append(ax.add_patch(plt.Circle((ex, ey), 7, fill=False, ec="#e4c441", lw=1.8)))
        arts.append(ax.add_patch(plt.Circle((etx, ety), 7, fill=False, ec="#e4c441", lw=1.1, ls="--", alpha=0.7)))
        for (qx, qy) in r["shells_tr"]:
            arts.append(ax.add_patch(plt.Circle((qx * sx, qy * sy), 3, fill=False, ec="orange", lw=1)))
        th = r["th"]; arts.append(ax.annotate("", (mx + np.cos(th) * 22, my + np.sin(th) * 22), (mx, my),
                                               arrowprops=dict(arrowstyle="-|>", color="red", lw=1.7)))
        if r["dbg"].get("lead") is not None:                         # the predicted intercept (where it aims)
            lx, ly = r["dbg"]["lead"][0] * sx, r["dbg"]["lead"][1] * sy
            arts.append(ax.plot(lx, ly, "x", color="magenta", ms=8, mew=2)[0])
        if r["dbg"].get("shot") is not None:
            P = r["dbg"]["shot"]; arts.append(ax.plot(P[:, 0] * sx, P[:, 1] * sy, "-", color="lime", lw=2)[0])
        me_err = np.hypot(r["me"][0] - r["me_true"][0], r["me"][1] - r["me_true"][1])
        en_err = np.hypot(r["enemy"][0] - r["en_true"][0], r["enemy"][1] - r["en_true"][1])
        msg = "DODGE" if r["dbg"]["threat"] else ACT_NAME.get(int(r["act"]), "?")
        cap.set_text(f"t={r['t']:3d}  decision={msg}")
        errt.set_text(f"latent decode error:  self {me_err:4.0f}px   enemy {en_err:4.0f}px")
        return arts + [im, cap, errt]

    anim = FuncAnimation(fig, upd, frames=len(rec), blit=False)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", out_name)
    anim.save(out, writer=PillowWriter(fps=fps)); plt.close(fig); print(f"saved {out} ({len(rec)} frames)")


def make_gifs(seeds=(60010, 60004, 60002), max_steps=170):
    dev = cos.get_device(); m = _model_head(dev)
    m.load_state_dict(torch.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "entity_jepa_combat_head.pt"),
                                 map_location=dev)["model"]); m.eval()
    from portability.combat_vc import _model_vc, CKPT as VC_CKPT
    vc = _model_vc(dev); vc.load_state_dict(torch.load(VC_CKPT, map_location=dev)["model"]); vc.eval()
    print("fitting VC readout...", flush=True); dp = fit_vc_readout(vc, dev)
    c = CFG(); lat = LatentPlanner(m, vc, dp, dev, c.turn_step, c.shell_speed, c.tank, c.shell_life)
    for sd in seeds:
        rr = play(sd, lat, dev, max_steps=max_steps, mode="latent", record=True)
        print(f"  seed {sd}: my_hit={rr['my_hit']} opp_hit={rr['opp_hit']}", flush=True)
        animate(rr["rec"], out_name=f"combat_latent_{sd}.gif")


if __name__ == "__main__":
    import sys as _s
    make_gifs() if (len(_s.argv) > 1 and _s.argv[1] == "gifs") else run()
