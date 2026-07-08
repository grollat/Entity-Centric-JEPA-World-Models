"""Section-1 figure pack — MEASUREMENTS.csv + the data-driven bar figures (FIG 4b rollout@junction, FIG 5 slot-std,
FIG 6 controller win-rate). Numbers traced to the BFO scorecards + the all-5 non-reg (2026-07-05)."""
import os, csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(HERE, "figures"); os.makedirs(FIG, exist_ok=True)
G = ["pong", "breakout", "combat", "space_invaders", "pacman"]
# --- source of truth (BFO scorecards + non-reg, 2026-07-05) ---
DATA = {  # game: dict
    "pong":           dict(bfo="PASS", r2_eff=0.99, r2_mov=0.99, err_eff=2.6, err_mov=3.0, slot_std=0.24, roll=3.9, cv=17.4, orc=100, orc_rand=0, per=0, per_rand=0, ns=3),
    "breakout":       dict(bfo="PASS", r2_eff=1.00, r2_mov=1.00, err_eff=0.5, err_mov=1.2, slot_std=1.94, roll=4.7, cv=13.7, orc=100, orc_rand=12, per=100, per_rand=17, ns=2),
    "combat":         dict(bfo="PASS", r2_eff=1.00, r2_mov=1.00, err_eff=1.1, err_mov=1.5, slot_std=1.22, roll=9.6, cv=37.7, orc=58, orc_rand=25, per=29, per_rand=25, ns=5),
    "space_invaders": dict(bfo="PASS", r2_eff=1.00, r2_mov=1.00, err_eff=0.9, err_mov=0.9, slot_std=1.14, roll=21.0, cv=60.1, orc=75, orc_rand=28, per=62, per_rand=17, ns=3),
    "pacman":         dict(bfo="PASS", r2_eff=0.99, r2_mov=0.99, err_eff=1.9, err_mov=1.8, slot_std=0.11, roll=8.1, cv=12.9, orc=22, orc_rand=35, per=58, per_rand=29, ns=5),
}
PROV = "full_architecture/{world_model_eval.py (BFO) | nonreg_allgames.py (oracle) | perceived_controller.py (perceived)}"
lbl = ["pong", "breakout", "combat", "space inv.", "pacman"]

# ---------------- MEASUREMENTS.csv ----------------
with open(os.path.join(HERE, "MEASUREMENTS.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["game", "metric", "value", "n", "seed", "provenance"])
    for g in G:
        d = DATA[g]
        w.writerow([g, "bfo_verdict", d["bfo"], "", 0, "world_model_eval.py"])
        w.writerow([g, "continuant_R2_effector", d["r2_eff"], 48, 0, "world_model_eval.py (oracle-seed)"])
        w.writerow([g, "continuant_R2_movers", d["r2_mov"], 48, 0, "world_model_eval.py (oracle-seed)"])
        w.writerow([g, "continuant_err_effector_px", d["err_eff"], 48, 0, "world_model_eval.py"])
        w.writerow([g, "continuant_err_movers_px", d["err_mov"], 48, 0, "world_model_eval.py"])
        w.writerow([g, "slot_std", d["slot_std"], 24, 0, "world_model_eval.py"])
        w.writerow([g, "rollout_junction_model_px", d["roll"], "", 0, "world_model_eval.py"])
        w.writerow([g, "rollout_junction_cv_px", d["cv"], "", 0, "world_model_eval.py"])
        w.writerow([g, "oracle_win_pct", d["orc"], 40, 0, "nonreg_allgames.py (oracle gstate)"])
        w.writerow([g, "oracle_random_pct", d["orc_rand"], 40, 0, "nonreg_allgames.py"])
        w.writerow([g, "perceived_win_pct", d["per"], 24, 0, "perceived_controller.py (perception-only)"])
        w.writerow([g, "perceived_random_pct", d["per_rand"], 24, 0, "perceived_controller.py"])
        w.writerow([g, "num_slots_NS", d["ns"], "", "", "config.py"])
    # pacman proposer probe
    for m, v in [("pacman_proposer_ghost_recall", 86), ("pacman_proposer_pacman_recall", 99), ("pacman_proposer_precision", 56), ("pacman_proposer_median_err_px", 3.5)]:
        w.writerow(["pacman", m, v, 12, 70000, "pacman_probe.py"])
print("wrote MEASUREMENTS.csv")

# ---------------- FIG 5 — slot-std ----------------
fig, ax = plt.subplots(figsize=(6.2, 3.4))
std = [DATA[g]["slot_std"] for g in G]
bars = ax.bar(lbl, std, color=["#4c78a8", "#59a14f", "#e15759", "#b279a2", "#f2a900"])
ax.axhline(0.15, color="gray", ls=":", lw=1.2); ax.axhspan(0.15, max(std) * 1.15, color="#e8f5e9", zorder=0)
ax.axhline(0.067, color="red", ls="--", lw=1.2, label="forked/collapsed (0.067)")
ax.text(4, 0.20, "healthy band", color="gray", fontsize=8)
for b, s in zip(bars, std):
    ax.text(b.get_x() + b.get_width() / 2, s + 0.03, f"{s:.2f}", ha="center", fontsize=8)
ax.set_ylabel("slot-std (bound-latent variance)"); ax.set_title("FIG 5 — slot health: the field module keeps slots from collapsing")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_slot_std.png"), dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("wrote fig_slot_std.png")

# ---------------- FIG 4b — rollout@junction ----------------
fig, ax = plt.subplots(figsize=(6.6, 3.4)); x = np.arange(5); wd = 0.38
ax.bar(x - wd / 2, [DATA[g]["roll"] for g in G], wd, label="world model (rollout)", color="#4c78a8")
ax.bar(x + wd / 2, [DATA[g]["cv"] for g in G], wd, label="constant-velocity", color="#bab0ac")
ax.set_xticks(x); ax.set_xticklabels(lbl); ax.set_ylabel("prediction error @junction (px, lower=better)")
ax.set_title("FIG 4b — dynamics: the model beats constant-velocity at direction changes (all 5)")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_bfo_rollout_junction.png"), dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("wrote fig_bfo_rollout_junction.png")

# ---------------- FIG 6 — controller win-rate ----------------
fig, ax = plt.subplots(figsize=(7.2, 3.6)); x = np.arange(5); wd = 0.27
ax.bar(x - wd, [DATA[g]["orc"] for g in G], wd, label="oracle controller", color="#4c78a8")
ax.bar(x, [DATA[g]["per"] for g in G], wd, label="perceived (perception-only)", color="#59a14f")
ax.bar(x + wd, [DATA[g]["per_rand"] for g in G], wd, label="random", color="#bab0ac")
ax.set_xticks(x); ax.set_xticklabels(lbl); ax.set_ylabel("WIN%"); ax.set_ylim(0, 108)
ax.set_title("FIG 6 — controller scorecard (5 games, one architecture)")
ax.annotate("perception-precision\ngaps", xy=(0, 8), xytext=(0.2, 45), fontsize=7, color="#e15759",
            arrowprops=dict(arrowstyle="->", color="#e15759"))
ax.annotate("", xy=(2, 30), xytext=(0.6, 44), arrowprops=dict(arrowstyle="->", color="#e15759"))
ax.text(4.05, 24, "oracle high-var\ndip (pacman)", fontsize=6.5, color="#996600")
ax.legend(fontsize=8, loc="upper center", ncol=3); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_controller_winrate.png"), dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("wrote fig_controller_winrate.png")
print("BARS_DONE")
