"""Section-1 figure pack — perception panels: FIG 1 (Combat front-end), FIG 2 (5-game montage), FIG 3 (Pac-Man).
Renders through the SAME unified perception path (render_soft → _chan M1 → perception.detect → perceived_state)."""
import os, sys, math
for p in [".", "phase0", "phase1", "phase2", "phase4", "full_architecture"]:
    sys.path.insert(0, p)
sys.argv = ["x"]
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C
import perception as P
import world_model as WM
import portability.combat_orientation_state as cos
from perceived_state import _effector_channel, _heading
from foveal import _moments
from simulator import GAMES, Renderer
from softcolor import render_soft
from train_proposer import _chan

dev = cos.get_device(); FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"); os.makedirs(FIG, exist_ok=True)


def frame(game, seed, steps):
    g = GAMES[game](); g.reset(seed); rng = np.random.default_rng(seed); Lprev = None
    from nonreg_allgames import ADAPT
    for t in range(steps):
        rgb = render_soft(g, Renderer); m1, Lprev = _chan(rgb, Lprev)
        a = ADAPT[game]["heur"](g, g.info(), rng) if rng.random() > 0.3 else int(rng.choice(ADAPT[game]["acts"]))
        g.step(int(a))
    rgb = render_soft(g, Renderer); m1, _ = _chan(rgb, Lprev)
    return g, rgb, m1


def px_of(det_norm):
    return (det_norm + 1) / 2 * 84


# ================= FIG 1 — Combat front-end panel =================
g, rgb, m1 = frame("combat", 5003, 40)
kp, pres, _ = P.detect("combat", m1, dev); kp_px = px_of(kp)
L, RG, BY, MG = m1
# conv1 occupancy residual from the world model
m = WM._model("combat", dev); m.load_state_dict(torch.load(WM.CKPT("combat"), map_location=dev)["model"]); m.eval()
with torch.no_grad():
    early = m.cnn.forward_maps(torch.from_numpy(m1[None]).float().to(dev))[0][0].abs().mean(0).cpu().numpy()
th = _heading(L, g.px / g.width * 84, g.py / g.height * 84)     # M2 barrel heading at the tank
fig, ax = plt.subplots(1, 8, figsize=(20, 2.9))
ax[0].imshow(rgb); ax[0].set_title("(a) soft-colour RGB", fontsize=9)
for i, (ch, t) in enumerate([(L, "(b) M1 L (luminance)"), (RG, "(c) M1 RG chroma"), (BY, "(d) M1 BY chroma"), (MG, "(e) M1 magno (motion)")]):
    ax[i + 1].imshow(ch, cmap="magma"); ax[i + 1].set_title(t, fontsize=9)
ax[5].imshow(L, cmap="gray"); ax[5].scatter(kp_px[pres > 0.5, 0], kp_px[pres > 0.5, 1], s=40, facecolors="none", edgecolors="lime", linewidths=1.6)
ax[5].set_title("(f) proposer detections", fontsize=9)
ax[6].imshow(L, cmap="gray"); tx, ty = g.px / g.width * 84, g.py / g.height * 84
ax[6].arrow(tx, ty, 12 * math.cos(th), 12 * math.sin(th), color="cyan", head_width=3, lw=2); ax[6].set_title(f"(g) M2 orientation (θ={math.degrees(th):.0f}°)", fontsize=9)
ax[7].imshow(early, cmap="viridis"); ax[7].set_title("(h) conv1 occupancy (W3 field)", fontsize=9)
for a in ax:
    a.axis("off")
fig.suptitle("FIG 1 — one Combat frame through the perception front-end (M1 colour · proposer · M2 pose · W3 field)", y=1.02, fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_perception_panel.png"), dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("wrote fig_perception_panel.png")

# ================= FIG 2 — five-game montage =================
SEEDS = {"pong": (200, 30), "breakout": (300, 60), "combat": (5003, 40), "space_invaders": (5000, 40), "pacman": (70001, 60)}
FIELD = {"pong": "none", "breakout": "bricks", "combat": "maze", "space_invaders": "alien block", "pacman": "maze+pellets"}
fig, ax = plt.subplots(1, 5, figsize=(18, 3.7))
for i, gm in enumerate(["pong", "breakout", "combat", "space_invaders", "pacman"]):
    s, stp = SEEDS[gm]; g, rgb, m1 = frame(gm, s, stp)
    kp, pres, _ = P.detect(gm, m1, dev); dpx = px_of(kp)
    # role slots (eval-only groundtruth for the effector/mover labels)
    posn, gpr = C.role_slots(g.info(), C.NS[gm], gm); gp = px_of(posn)
    ax[i].imshow(rgb)
    ax[i].scatter(dpx[pres > 0.5, 0], dpx[pres > 0.5, 1], s=55, facecolors="none", edgecolors="white", linewidths=1.4, label="detections")
    ax[i].scatter(gp[0, 0], gp[0, 1], s=90, marker="*", color="lime", edgecolors="k", label="effector")
    mv = gp[1:][gpr[1:] > 0.5]
    if len(mv):
        ax[i].scatter(mv[:, 0], mv[:, 1], s=70, marker="s", facecolors="none", edgecolors="red", linewidths=1.8, label="movers")
    ax[i].set_title(f"{gm}  (NS={C.NS[gm]}, field={FIELD[gm]})", fontsize=9); ax[i].axis("off")
ax[0].legend(fontsize=7, loc="lower left")
fig.suptitle("FIG 2 — one architecture across five games: perceived detections + role slots (effector ★ / movers □) + field", y=1.02, fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_five_game_montage.png"), dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("wrote fig_five_game_montage.png")

# ================= FIG 3 — Pac-Man perception (OP-1) =================
g, rgb, m1 = frame("pacman", 70002, 50)
kp, pres, _ = P.detect("pacman", m1, dev); dpx = px_of(kp)
posn, gpr = C.role_slots(g.info(), C.NS["pacman"], "pacman"); gp = px_of(posn)
L, RG, BY, MG = m1
fig, ax = plt.subplots(1, 4, figsize=(15, 3.9))
ax[0].imshow(rgb)
ax[0].scatter(dpx[pres > 0.5, 0], dpx[pres > 0.5, 1], s=60, facecolors="none", edgecolors="white", linewidths=1.4)
for r in range(C.NS["pacman"]):
    if gpr[r]:
        hit = len(dpx[pres > 0.5]) and float(np.min(np.hypot(dpx[pres > 0.5, 0] - gp[r, 0], dpx[pres > 0.5, 1] - gp[r, 1]))) < 8
        ax[0].scatter(gp[r, 0], gp[r, 1], s=110, marker="*" if r == 0 else "o", color="lime" if hit else "red", edgecolors="k", linewidths=0.8)
ax[0].set_title("(a) proposer_pacman detections\n(★=Pac-Man, ○=ghosts; green=hit vs GT)", fontsize=9)
ax[1].imshow(L, cmap="gray"); ax[1].set_title("(b) M1 L", fontsize=9)
ax[2].imshow(RG, cmap="RdYlGn_r"); ax[2].set_title("(c) M1 RG (yellow-Pac / green)", fontsize=9)
ax[3].imshow(BY, cmap="coolwarm"); ax[3].set_title("(d) M1 BY (blue walls)", fontsize=9)
for a in ax:
    a.axis("off")
fig.suptitle("FIG 3 — Pac-Man perception (dense maze + 4 near-identical ghosts): ghost recall 86% · Pac-Man 99% · median err 3.5px", y=1.02, fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_pacman_perception.png"), dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("wrote fig_pacman_perception.png")
print("PERCEPTION_FIGS_DONE")
