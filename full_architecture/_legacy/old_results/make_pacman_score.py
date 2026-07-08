"""FIG 7 — Pac-Man competence (the robust metric): distribution of episode score (pellets eaten) for the perceived
controller vs random, across 3 seeds. Reports per-seed medians (appended to MEASUREMENTS.csv)."""
import os, sys, csv
for p in [".", "phase4", "full_architecture"]:
    sys.path.insert(0, p)
sys.argv = ["x"]
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nonreg_allgames as NR
import perceived_controller as PC
from perceived_state import PerceivedState
from simulator import GAMES

dev = PC.dev; FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"); HERE = os.path.dirname(os.path.abspath(__file__))
A = NR.ADAPT["pacman"]; na = len(A["acts"])


@torch.no_grad()
def score_perceived(pol, seed):
    g = GAMES["pacman"](); g.reset(seed); ps = PerceivedState("pacman", dev, na); Lprev = None; pi = 0
    from softcolor import render_soft; from train_proposer import _chan; from simulator import Renderer
    for t in range(A["maxstep"]):
        m1, Lprev = _chan(render_soft(g, Renderer), Lprev); st, _, _ = ps.step(m1, pi)
        pi = int(torch.argmax(pol(torch.from_numpy(st[None]).float().to(dev))[0])); _, _, done = g.step(int(A["acts"][pi]))
        if done:
            break
    return g.info()["score"]


def score_random(seed):
    g = GAMES["pacman"](); g.reset(seed); rng = np.random.default_rng(seed ^ 7)
    for t in range(A["maxstep"]):
        _, _, done = g.step(int(rng.choice(A["acts"])))
        if done:
            break
    return g.info()["score"]


def main():
    per_all, rnd_all, meds = [], [], []
    for seed in range(3):
        tr = PC.gen("pacman", 48, 10000 + seed * 7000); Hp, Ht = NR.measure_hp("pacman", tr)
        m, Hv = NR.train_value(tr, Hp, Ht, seed); pol = NR.train_policy(m, tr, na, Hv, seed)
        ps = [score_perceived(pol, 90000 + seed * 500 + i) for i in range(20)]
        rs = [score_random(90000 + seed * 500 + i) for i in range(20)]
        per_all += ps; rnd_all += rs; meds.append((seed, int(np.median(ps)), int(np.median(rs))))
        print(f"  seed {seed}: perceived median {int(np.median(ps))} vs random {int(np.median(rs))}", flush=True)
    fig, ax = plt.subplots(figsize=(5.2, 4))
    parts = ax.violinplot([per_all, rnd_all], showmedians=True)
    for pc, c in zip(parts["bodies"], ["#59a14f", "#bab0ac"]):
        pc.set_facecolor(c); pc.set_alpha(.7)
    ax.set_xticks([1, 2]); ax.set_xticklabels(["perceived\n(perception-only)", "random"])
    ax.set_ylabel("episode score (pellets eaten ×10 + bonuses)")
    ax.set_title(f"FIG 7 — Pac-Man competence (3 seeds, n=60)\nmedian {int(np.median(per_all))} vs {int(np.median(rnd_all))}")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_pacman_score.png"), dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
    with open(os.path.join(HERE, "MEASUREMENTS.csv"), "a", newline="") as f:
        w = csv.writer(f)
        for seed, pm, rm in meds:
            w.writerow(["pacman", "median_score_perceived", pm, 20, seed, "make_pacman_score.py"])
            w.writerow(["pacman", "median_score_random", rm, 20, seed, "make_pacman_score.py"])
    print("wrote fig_pacman_score.png + appended per-seed medians to MEASUREMENTS.csv\nPACMAN_SCORE_DONE")


if __name__ == "__main__":
    main()
