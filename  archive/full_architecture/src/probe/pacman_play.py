"""A4 — Pac-Man deployed perception-only play at the competent bar (score≥300), + a play GIF."""
import os, sys
sys.argv = ["x"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model"))
import numpy as np, torch
from PIL import Image
import perceived_controller as PC
import nonreg_allgames as NR
from perceived_state import PerceivedState
from simulator import GAMES, Renderer
from softcolor import render_soft
from train_proposer import _chan

dev = PC.dev; A = NR.ADAPT["pacman"]; na = len(A["acts"])
print("gen + train pacman perceived controller...", flush=True)
tr = PC.gen("pacman", 48, 10000); Hp, Ht = NR.measure_hp("pacman", tr)
m, Hv = NR.train_value(tr, Hp, Ht, 0); pol = NR.train_policy(m, tr, na, Hv, 0)


@torch.no_grad()
def play(seed, rec=False):
    g = GAMES["pacman"](); g.reset(seed); info = g.info(); ps = PerceivedState("pacman", dev, na)
    rng = np.random.default_rng(seed ^ 7); Lprev = None; pi = 0; frames = []
    R = Renderer(g, 240, 240, grayscale=False)
    for t in range(A["maxstep"]):
        m1, Lprev = _chan(render_soft(g, Renderer), Lprev)
        st, _, _ = ps.step(m1, pi)
        pi = int(torch.argmax(pol(torch.from_numpy(st[None]).float().to(dev))[0]))
        if rec:
            frames.append(Image.fromarray(R.render()))
        info, _, done = g.step(int(A["acts"][pi]))
        if done:
            break
    return bool(A["win"](g, info)), info["score"], frames


@torch.no_grad()
def play_rand(seed):
    g = GAMES["pacman"](); g.reset(seed); info = g.info(); rng = np.random.default_rng(seed ^ 7)
    for t in range(A["maxstep"]):
        info, _, done = g.step(int(rng.choice(A["acts"])))
        if done:
            break
    return bool(A["win"](g, info)), info["score"]


n = 30; win = rand = 0; pscores = []; rscores = []
for i in range(n):
    w, s, _ = play(90000 + i); win += w; pscores.append(s)
    wr, sr = play_rand(90000 + i); rand += wr; rscores.append(sr)
print(f"PACMAN PERCEIVED (no oracle, bar score>=300): {win}/{n} = {100*win/n:.0f}% vs random {rand}/{n} = {100*rand/n:.0f}%", flush=True)
print(f"  median score: perceived {int(np.median(pscores))} vs random {int(np.median(rscores))}", flush=True)
# GIF of a winning episode
for seed in range(91000, 91050):
    w, s, fr = play(seed, rec=True)
    if w and len(fr) > 30:
        fr[0].save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pacman_perceived.gif"),
                   save_all=True, append_images=fr[1:], duration=70, loop=0)
        print(f"saved pacman_perceived.gif (seed {seed}, score {int(s)}, {len(fr)} frames)", flush=True); break
print("PACMAN_PLAY_DONE", flush=True)
