"""
Per-game GIFs (4 per game: 2 win + 2 loss, unless 100% win): each frame shows
  (left)  game render + PERCEIVED slot detections (effector ★ / movers □) + the WORLD-MODEL rollout of the effector
          (dotted predicted trajectory K steps ahead under the chosen action);
  (right) the WIN-PROB (multi-channel value, progress channels) over the episode so far, current frame marked.
Deployed = perception-only (perception.detect → perceived_state → value/AWR). One game arg optional.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python full_architecture/results/make_gifs.py [game]
"""
import os, sys
for p in [".", "phase0", "phase1", "phase2", "phase4", "full_architecture"]:
    sys.path.insert(0, p)
ONLY = sys.argv[1] if len(sys.argv) > 1 else None
sys.argv = ["x"]
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from sklearn.linear_model import Ridge
import config as C
import perception as P
import world_model as WM
import nonreg_allgames as NR
import perceived_controller as PC
import portability.combat_orientation_state as cos
from perceived_state import PerceivedState
from simulator import GAMES, Renderer
from softcolor import render_soft
from train_proposer import _chan

dev = cos.get_device(); FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"); os.makedirs(FIG, exist_ok=True)
GAMES5 = [ONLY] if ONLY else ["pong", "breakout", "combat", "space_invaders", "pacman"]
ROLL = 5
# GIF win/loss LABEL within the 500-frame render cap (the full-clear ADAPT metrics are unreachable in a short GIF,
# so for the illustrative GIF only we use a within-cap reachable proxy where needed — SI: destroyed most of the block).
GIF_WIN = {"space_invaders": lambda g, info: info.get("score", 0) >= 10 and info.get("lives", 0) > 0}  # destroyed ≳10 AND survived (reachable in the 500-frame clip)


def load_wm(game):
    m = WM._model(game, dev); m.load_state_dict(torch.load(WM.CKPT(game), map_location=dev)["model"]); m.eval(); return m


@torch.no_grad()
def fit_readout(game, wm):
    """Ridge: effector px ← bound slot latent, so the world-model rollout can be decoded to a predicted trajectory."""
    X, Y = [], []
    for ep in range(6):
        f, pos, pres, a, ori = WM.episode(game, 40000 + ep)
        for t in range(WM.STACK, len(f)):
            z = WM._bind_field(wm, torch.from_numpy(f[t][None]).float().to(dev), torch.from_numpy(pos[t][None]).float().to(dev),
                               torch.from_numpy(ori[t][None]).float().to(dev), torch.from_numpy(pres[t][None]).float().to(dev))[0, 0].cpu().numpy()
            X.append(z); Y.append([(pos[t][0, 0] + 1) / 2 * 84, (pos[t][0, 1] + 1) / 2 * 84])
    return Ridge(10.0).fit(np.array(X), np.array(Y))


@torch.no_grad()
def wm_rollout(game, wm, readout, m1, posn, pres, ori, act):
    """bind the frame, roll the relational predictor ROLL steps under `act`, decode the effector px trajectory."""
    z = WM._bind_field(wm, torch.from_numpy(m1[None]).float().to(dev), torch.from_numpy(posn[None]).float().to(dev),
                       torch.from_numpy(ori[None]).float().to(dev), torch.from_numpy(pres[None]).float().to(dev))  # (1,K,d)
    win = [z, z]; traj = [readout.predict(z[0, 0][None].cpu().numpy())[0]]      # z[0,0] = effector slot latent
    prm = torch.from_numpy(pres[None]).float().to(dev)
    for k in range(ROLL):
        out = wm.predictor(torch.stack(win, 1), torch.tensor([act]).to(dev), present=prm); zn = win[-1] + out
        traj.append(readout.predict(zn[0, 0][None].cpu().numpy())[0]); win = [win[1], zn]
    return np.array(traj)


def main():
    for game in GAMES5:
        print(f"=== {game} ===", flush=True)
        A = NR.ADAPT[game]; na = len(A["acts"])
        wm = load_wm(game); readout = fit_readout(game, wm)
        tr = PC.gen(game, 48, 10000); Hp, Ht = NR.measure_hp(game, tr)
        val, Hv = NR.train_value(tr, Hp, Ht, 0); pol = NR.train_policy(val, tr, na, Hv, 0)
        prog = np.where(val.mu.detach().cpu().numpy() > 0)[0]                       # progress (win) channels

        @torch.no_grad()
        def rollout(seed):
            g = GAMES[game](); g.reset(seed); info = g.info(); ps = PerceivedState(game, dev, na)
            R = Renderer(g, 240, 240, grayscale=False); Lprev = None; pi = 0
            frames, DET, EFF, WP, ROLLP = [], [], [], [], []
            for t in range(min(A["maxstep"], 500)):
                rgb_soft = render_soft(g, Renderer); m1, Lprev = _chan(rgb_soft, Lprev)
                st, _, _ = ps.step(m1, pi)
                kp, pres, _ = P.detect(game, m1, dev); dpx = (kp + 1) / 2 * 84
                wp = float(val(torch.from_numpy(st[None]).float().to(dev))[1][0, prog].sum()) if len(prog) else 0.0
                posn, gpr = C.role_slots(info, C.NS[game], game); ori = np.zeros((C.NS[game], 2), np.float32)
                traj = wm_rollout(game, wm, readout, m1, posn, gpr, ori, pi)
                frames.append(R.render()); DET.append((dpx, pres)); EFF.append(((posn[0, 0] + 1) / 2 * 84, (posn[0, 1] + 1) / 2 * 84, gpr))
                WP.append(wp); ROLLP.append(traj)
                pi = int(torch.argmax(pol(torch.from_numpy(st[None]).float().to(dev))[0]))
                info, _, done = g.step(int(A["acts"][pi]))
                if done:
                    break
            return frames, DET, EFF, WP, ROLLP, bool(GIF_WIN.get(game, lambda gg, ii: A["win"](gg, ii))(g, info))

        wins, losses = [], []
        for seed in range(92000, 92120):
            data = rollout(seed)
            (wins if data[5] else losses).append((seed, data))
            if len(wins) >= 2 and len(losses) >= 2:
                break
        picks = [("win", w) for w in wins[:2]] + [("loss", l) for l in losses[:2]]
        if not losses:                                                             # ~100% win game
            picks = [("win", w) for w in wins[:4]]

        for k, (tag, (seed, (frames, DET, EFF, WP, ROLLP, _))) in enumerate(picks):
            SC = 240 / 84
            fig, (axg, axv) = plt.subplots(1, 2, figsize=(8, 3.7), gridspec_kw={"width_ratios": [1, 1]}); fig.patch.set_facecolor("#0b0e14")
            axg.axis("off"); im = axg.imshow(frames[0])
            scd = axg.scatter([], [], s=45, facecolors="none", edgecolors="white", lw=1.2)
            sce = axg.scatter([], [], s=110, marker="*", color="lime", edgecolors="k")
            (rl,) = axg.plot([], [], "c.--", lw=1.2, ms=4)
            axv.set_facecolor("#12151c"); axv.set_xlim(0, len(WP)); axv.set_ylim(min(WP) - .05, max(WP) + .05)
            axv.plot(WP, color="#6fa8dc", lw=1.5); (vmark,) = axv.plot([], [], "o", color="yellow")
            axv.set_title("win-prob (multi-channel value)", color="#ddd", fontsize=9); axv.tick_params(colors="#888")
            ttl = fig.suptitle(f"{game} — {tag} (perception-only) — world-model rollout dotted", color="#eee", fontsize=11)

            def upd(i):
                im.set_data(frames[i]); dpx, pres = DET[i]
                d = dpx[pres > 0.5]; scd.set_offsets(d * SC if len(d) else np.empty((0, 2)))
                ex, ey, gpr = EFF[i]; sce.set_offsets([[ex * SC, ey * SC]])
                rl.set_data(ROLLP[i][:, 0] * SC, ROLLP[i][:, 1] * SC)
                vmark.set_data([i], [WP[i]])
                return [im, scd, sce, rl, vmark]

            animation.FuncAnimation(fig, upd, frames=len(frames), interval=90).save(
                os.path.join(FIG, f"gif_{game}_{tag}{k}.gif"), writer=animation.PillowWriter(fps=11))
            plt.close(fig); print(f"  wrote gif_{game}_{tag}{k}.gif (seed {seed}, {len(frames)} frames)", flush=True)
    print("GIFS_DONE", flush=True)


if __name__ == "__main__":
    main()
