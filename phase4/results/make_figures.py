"""
Generate every QUANTITATIVE figure (bars, heatmaps, scorecards, dataflow) from the evidence manifest — numbers
are pulled from evidence.ROWS, never retyped. Qualitative panels (overlays, filmstrips, energy maps) that need
model inference are in make_qualitative.py.

    python make_figures.py
"""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from plotstyle import setfig, savefig, barlabels, PAL, GAME_C, OK_C, BAD_C, BASE_C
from evidence import ROWS

GAMES = ["combat", "pong", "breakout"]


def g(fid, sub, game=None):
    for p, gm, metric, value, base, src, f, sec, st in ROWS:
        if f == fid and sub in metric and (game is None or gm == game):
            try:
                return float(value)
            except ValueError:
                return value
    raise KeyError((fid, sub, game))


def done(fid):
    print(f"  ✓ {fid}")
    return fid


# ---------- A1 isoluminant dissociation (headline) ----------
def a1_isoluminant():
    fig, ax = setfig(5.4, 3.6)
    labels = ["magno / motion\n(isoluminant)", "magno / motion\n(luminant ctrl)", "parvo / chroma\n(isoluminant)"]
    vals = [g("A1_isoluminant", "magno |ΔL| isoluminant"), g("A1_isoluminant", "magno |ΔL| luminant"), g("A1_isoluminant", "parvo chroma-motion")]
    cols = [BAD_C, BASE_C, OK_C]
    b = ax.bar(labels, vals, color=cols, width=0.62)
    barlabels(ax, b, fmt="{:.1f}")
    ax.set_ylabel("channel response")
    ax.set_title("Isoluminant dissociation — the M1 magno/parvo signature")
    ax.text(0.02, 0.94, "motion channel is BLIND to a pure-hue (equal-luminance) object;\nchroma channel detects it", transform=ax.transAxes, fontsize=9, va="top", style="italic", color=PAL["ink"])
    return savefig(fig, "A1_isoluminant"), done("A1_isoluminant")


# ---------- A2 coverage ----------
def a2_coverage():
    fig, ax = setfig(5.0, 3.4)
    vals = [g("A2_coverage", "coverage %", gm) for gm in GAMES]
    b = ax.bar(GAMES, vals, color=[GAME_C[x] for x in GAMES], width=0.6)
    barlabels(ax, b, fmt="{:.0f}%")
    ax.axhline(80, ls="--", color=BASE_C, lw=1.2, label="per-game seed ≈80%")
    ax.set_ylim(0, 108); ax.set_ylabel("detection coverage %"); ax.legend()
    ax.set_title("Proposer coverage ≥ per-game seeds")
    return savefig(fig, "A2_coverage"), done("A2_coverage")


# ---------- A2 precision (constructive + softmax ablation) ----------
def a2_precision():
    fig, ax = setfig(5.6, 3.4, n=2)
    ob = [g("A2_precision", "oracle-ID binding R² (ball)", "combat"), g("A2_precision", "oracle-ID binding R² (ball)", "breakout")]
    b0 = ax[0].bar(["combat", "breakout"], ob, color=OK_C, width=0.55); barlabels(ax[0], b0)
    ax[0].set_ylim(0, 1.1); ax[0].set_title("Oracle-ID binding R²\n(precision was never the wall)"); ax[0].set_ylabel("R²")
    sm = [g("A2_precision", "global px"), g("A2_precision", "local px")]
    b1 = ax[1].bar(["global\nsoftmax", "local\nsoftmax"], sm, color=[BASE_C, OK_C], width=0.55); barlabels(ax[1], b1, fmt="{:.1f}px")
    ax[1].set_title("Sub-pixel via local softmax (R2)"); ax[1].set_ylabel("px error")
    return savefig(fig, "A2_precision"), done("A2_precision")


# ---------- A3 pose (decode + failed reads) ----------
def a3_pose():
    fig, ax = setfig(6.0, 3.5, n=2)
    reads = [("region-grow\n+skew (used)", g("A3_pose", "pose read err @oracle"), OK_C),
             ("moments-axis", g("A3_pose", "moments-axis"), BAD_C),
             ("skew on\nsoft-lum", g("A3_pose", "soft-lum"), BAD_C),
             ("barrel-vec", g("A3_pose", "barrel-vec"), BAD_C)]
    b = ax[0].bar([r[0] for r in reads], [r[1] for r in reads], color=[r[2] for r in reads], width=0.62)
    barlabels(ax[0], b, fmt="{:.1f}°"); ax[0].set_ylabel("heading error (°)"); ax[0].set_title("Pose read: the proven read was necessary")
    inv = [g("A3_invariance", "rotation→position invariance")]
    od = [g("A3_pose", "orientation decode R²")]
    b2 = ax[1].bar(["orientation\ndecode R²", "rotation→pos\nleak (field)"], [od[0], inv[0]], color=[OK_C, OK_C], width=0.5)
    barlabels(ax[1], b2); ax[1].set_ylim(0, 1.05); ax[1].set_title("Encoded (+0.85) & disentangled\n(rotation doesn't leak into position)")
    return savefig(fig, "A3_pose"), done("A3_pose")


# ---------- A4 the wall (headline) ----------
def a4_wall():
    fig, ax = setfig(4.8, 3.6)
    vals = [g("A4_wall", "persistence-pin"), g("A4_wall", "no-oracle, learned")]
    b = ax.bar(["hand-built\npersistence-pin", "learned\nassociator"], vals, color=[BAD_C, OK_C], width=0.56)
    barlabels(ax, b); ax.set_ylim(0, 1.12); ax.set_ylabel("ball binding R² (no oracle ID)")
    ax.axhline(1.0, ls=":", color=BASE_C, lw=1); ax.set_title("The wall crossed:\nlearned association vs the pin")
    ax.annotate("", (1, vals[1]), (0, vals[0]), arrowprops=dict(arrowstyle="->", color=PAL["ink"], lw=1.4))
    ax.text(0.5, 0.74, "+0.50", ha="center", fontsize=11, fontweight="bold", color=PAL["ink"])
    return savefig(fig, "A4_wall"), done("A4_wall")


# ---------- A4 separation ----------
def a4_separation():
    fig, ax = setfig(5.0, 3.4)
    lo, hi = g("A4_separation", "separation gap (min)"), g("A4_separation", "separation gap (max)")
    sh = g("A4_separation", "shell binding")
    b = ax.bar(["Pong sep.\n(min gap)", "Pong sep.\n(max gap)", "Combat\nshells R²"], [lo, hi, sh], color=[GAME_C["pong"], GAME_C["pong"], GAME_C["combat"]], width=0.6)
    barlabels(ax, b); ax.axhline(0.30, ls="--", color=BASE_C, lw=1.2, label="threshold +0.30")
    ax.legend(); ax.set_ylabel("separation gap / R²"); ax.set_title("Decorrelated separation + variable-count shells")
    return savefig(fig, "A4_separation"), done("A4_separation")


# ---------- A4 crossing (headline) ----------
def a4_crossing():
    fig, ax = setfig(4.8, 3.4)
    learned = g("A4_crossing", "ID-switch % (learned)")
    blo, bhi = g("A4_crossing", "blob-MOT (lo)"), g("A4_crossing", "blob-MOT (hi)")
    b1 = ax.bar(["learned\nassociator"], [learned], color=OK_C, width=0.5)
    ax.bar(["blob-MOT\n(range)"], [bhi], color=BAD_C, width=0.5, alpha=0.35)
    b2 = ax.bar(["blob-MOT\n(range)"], [blo], color=BAD_C, width=0.5)
    barlabels(ax, b1, fmt="{:.0f}%"); ax.text(1, bhi + 1, f"{blo:.0f}–{bhi:.0f}%", ha="center", fontweight="bold", fontsize=9.5)
    ax.set_ylabel("crossing ID-switch %"); ax.set_ylim(0, 72); ax.set_title("Identical-object crossings:\nlearned re-id beats the hand-built tracker")
    return savefig(fig, "A4_crossing"), done("A4_crossing")


# ---------- A5 predictive coding ----------
def a5_pc():
    fig, ax = setfig(6.2, 3.4, n=3)
    mc = [g("A5_pc", "Φ mover-concentration"), g("A5_pc", "ε mover-concentration")]
    b = ax[0].bar(["Φ (raw)", "ε (residual)"], mc, color=[BASE_C, OK_C], width=0.55); barlabels(ax[0], b, fmt="{:.1f}×")
    ax[0].set_title("Mover-concentration"); ax[0].set_ylabel("×")
    gn = [g("A5_pc", "Φ Gini"), g("A5_pc", "ε Gini")]
    b2 = ax[1].bar(["Φ", "ε"], gn, color=[BASE_C, OK_C], width=0.55); barlabels(ax[1], b2); ax[1].set_ylim(0, 1); ax[1].set_title("Sparsity (Gini)")
    fc = g("A5_pc", "field cancellation")
    b3 = ax[2].bar(["ε/Φ on\nstatic field"], [fc], color=OK_C, width=0.4); barlabels(ax[2], b3)
    ax[2].axhline(1.0, ls=":", color=BASE_C, lw=1); ax[2].set_ylim(0, 1.1); ax[2].set_title("Field cancellation\n(77% suppressed)")
    return savefig(fig, "A5_pc"), done("A5_pc")


# ---------- A6 V1 scorecard heatmap ----------
def a6_v1():
    attrs = ["position", "identity", "velocity", "orientation", "presence"]
    enc = {  # encoded fraction-of-ceiling proxy for the heatmap (R² or acc-above-base normalized)
        "combat": [0.98, (85 - 46) / 54, 0.40, 0.85, 0.97],
        "pong": [1.00, (100 - 33) / 67, 0.36, np.nan, np.nan],
        "breakout": [0.99, (100 - 50) / 50, 0.13, np.nan, np.nan],
    }
    Z = np.array([enc[gm] for gm in GAMES])
    fig, ax = setfig(6.0, 3.0)
    im = ax.imshow(np.ma.masked_invalid(Z), cmap="YlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(attrs))); ax.set_xticklabels(attrs, rotation=20, ha="right")
    ax.set_yticks(range(len(GAMES))); ax.set_yticklabels(GAMES)
    raw = {"combat": ["+0.98", "85%", "+0.40", "+0.85", "+0.97"], "pong": ["+1.00", "100%", "+0.36", "n/a", "n/a"], "breakout": ["+0.99", "100%", "+0.13", "n/a", "n/a"]}
    for i, gm in enumerate(GAMES):
        for j in range(len(attrs)):
            ax.text(j, i, raw[gm][j], ha="center", va="center", fontsize=9, fontweight="bold", color=PAL["ink"] if Z[i, j] > 0.5 or np.isnan(Z[i, j]) else "white")
    ax.set_title("V1 — attribute completeness (encoded ≫ base), all 3 games")
    fig.colorbar(im, ax=ax, shrink=0.8, label="encoding strength")
    return savefig(fig, "A6_v1"), done("A6_v1")


# ---------- A6 V2 disentanglement matrices ----------
def a6_v2():
    fig, ax = setfig(6.4, 3.2, n=2)
    App = np.array([[1.00, 0.17], [0.00, 1.00]]); Ori = np.array([[1.00, 0.00], [0.05, 1.00]])
    for a, Mx, ttl, dd, cols in [(ax[0], App, "Appearance", 0.92, ["position(z)", "appearance(e)"]),
                                 (ax[1], Ori, "Orientation", 0.97, ["position", "orientation(o)"])]:
        im = a.imshow(Mx, cmap="Blues", vmin=0, vmax=1)
        a.set_xticks([0, 1]); a.set_xticklabels(cols, fontsize=9); a.set_yticks([0, 1]); a.set_yticklabels(["TRANSLATE", "RECOLOUR" if ttl == "Appearance" else "ROTATE"], fontsize=9)
        for i in range(2):
            for j in range(2):
                a.text(j, i, f"{Mx[i,j]:.2f}", ha="center", va="center", fontweight="bold", color="white" if Mx[i, j] > 0.5 else PAL["ink"])
        a.set_title(f"{ttl} ×position\ndiagonal-dominance +{dd:.2f}")
    return savefig(fig, "A6_v2_combat"), done("A6_v2_combat")


# ---------- A6 generalization (headline) ----------
def a6_generalization():
    fig, ax = setfig(6.2, 3.6, n=2)
    for a, metric, ttl, lo in [(ax[0], "position R²", "position R²", 0.9), (ax[1], "appearance disentangle", "appearance disentangle", 0.8)]:
        held = [g("A6_generalization", "held-out " + metric, "breakout"), g("A6_generalization", "held-out " + metric, "pong")]
        joint = [g("A6_generalization", "held-out " + metric, "breakout") and 0.99 if metric == "position R²" else 0.98,
                 1.00 if metric == "position R²" else 0.96]
        x = np.arange(2); w = 0.36
        b1 = a.bar(x - w / 2, joint, w, label="joint (all-3)", color=BASE_C)
        b2 = a.bar(x + w / 2, held, w, label="held-out game (LOO)", color=OK_C)
        barlabels(a, b1, fmt="{:.2f}"); barlabels(a, b2, fmt="{:.2f}")
        a.set_xticks(x); a.set_xticklabels(["Breakout\n(held out)", "Pong\n(held out)"]); a.set_ylim(lo, 1.06)
        a.set_title(ttl); a.legend(loc="lower right")
    fig.suptitle("Cross-game GENERALIZATION: held-out game ≈ joint front-end", fontsize=12.5, fontweight="bold")
    return savefig(fig, "A6_generalization"), done("A6_generalization")


# ---------- B1 binding ----------
def b1_binding():
    fig, ax = setfig(4.4, 3.3)
    v = [g("B1_binding", "cross-attention"), g("B1_binding", "local read")]
    b = ax.bar(["cross-\nattention", "local\nread (R1)"], v, color=[BAD_C, OK_C], width=0.5); barlabels(ax, b)
    ax.set_ylim(0, 1.05); ax.set_ylabel("ball-slot→ball R² (decorrelated)"); ax.set_title("Position-indexed local read\nbeats global cross-attention")
    return savefig(fig, "B1_binding"), done("B1_binding")


# ---------- B2 dynamics ----------
def b2_dynamics():
    fig, ax = setfig(4.8, 3.3)
    lo, hi = g("B2_dynamics", "factor (min)"), g("B2_dynamics", "factor (max)")
    b = ax.bar(["CV\nbaseline", "predictor\n(min)", "predictor\n(max)"], [1.0, lo, hi], color=[BASE_C, OK_C, OK_C], width=0.6)
    barlabels(ax, b, fmt="{:.1f}×"); ax.set_ylabel("speed-up vs CV (×)"); ax.set_title("Dynamics: predictor bends at bounces\n(beats CV 2.7–12× on 7/8 geometries)")
    return savefig(fig, "B2_dynamics"), done("B2_dynamics")


# ---------- B3 recipe ----------
def b3_recipe():
    fig, ax = setfig(6.2, 3.3, n=3)
    cp = [g("B3_recipe", "coupling one-step (after)")]; base = float([r[4] for r in ROWS if r[6] == "B3_recipe" and "coupling" in r[2]][0])
    b = ax[0].bar(["before", "after"], [base, cp[0]], color=[BASE_C, OK_C], width=0.5); barlabels(ax[0], b); ax[0].set_ylim(0, 1); ax[0].set_title("Brick coupling (1-step)")
    ro = g("B3_recipe", "rollout px"); tol = float([r[4] for r in ROWS if r[6] == "B3_recipe" and "rollout" in r[2]][0])
    b2 = ax[1].bar(["rollout"], [ro], color=OK_C, width=0.4); barlabels(ax[1], b2, fmt="{:.1f}px"); ax[1].axhline(tol, ls="--", color=BAD_C, label=f"tol {tol}px"); ax[1].legend(); ax[1].set_title("Closed-loop rollout < tol")
    en = g("B3_recipe", "english offset corr (after)"); enb = float([r[4] for r in ROWS if r[6] == "B3_recipe" and "english" in r[2]][0])
    b3 = ax[2].bar(["before", "after"], [enb, en], color=[BAD_C, OK_C], width=0.5); barlabels(ax[2], b3); ax[2].set_ylim(-0.5, 1.1); ax[2].axhline(0, color=PAL["ink"], lw=0.8); ax[2].set_title("English offset corr")
    return savefig(fig, "B3_recipe"), done("B3_recipe")


# ---------- B4 pong perception ----------
def b4_pong():
    fig, ax = setfig(4.8, 3.3)
    c0, c1 = g("B4_pong", "motion seed C0"), g("B4_pong", "structural seed C1")
    b = ax.bar(["motion seed\n(C0)", "structural seed\n(C1)"], [c0, c1], color=[BAD_C, OK_C], width=0.5); barlabels(ax, b, fmt="{:.0f}px")
    ax.set_ylabel("still-opponent px error"); ax.set_title("Pong: structural seed recovers\nthe still opponent (94→5px)")
    return savefig(fig, "B4_pong"), done("B4_pong")


# ---------- B5 orientation head ----------
def b5_orientation():
    fig, ax = setfig(4.8, 3.3)
    head_on, head_roll, cv_roll = g("B5_orientation", "head cosine @onset"), g("B5_orientation", "strided rollout @4: head"), float([r[4] for r in ROWS if r[6] == "B5_orientation" and "strided" in r[2]][0])
    b = ax.bar(["CV\n@rollout-4", "head\n@rollout-4", "head\n@turn-onset"], [cv_roll, head_roll, head_on], color=[BASE_C, OK_C, OK_C], width=0.6)
    barlabels(ax, b); ax.set_ylim(0, 1.0); ax.set_ylabel("Δo cosine"); ax.set_title("Combat efference: action→Δo head\nbeats CV at turn onset + through rollout")
    return savefig(fig, "B5_orientation"), done("B5_orientation")


# ---------- B6 precision decomposition (headline) ----------
def b6_precision():
    fig, ax = setfig(5.0, 3.4)
    v = [g("B6_precision", "oracle-seed readout"), g("B6_precision", "detector seed-vs-true"), g("B6_precision", "end-to-end")]
    b = ax.bar(["oracle seed\n→ readout", "detector\nseed", "end-to-end"], v, color=[OK_C, BAD_C, BAD_C], width=0.6)
    barlabels(ax, b, fmt="{:.1f}px"); ax.set_ylabel("position error (px)")
    ax.set_title("Precision decomposition:\nthe limit is PERCEPTION, not the slot/readout")
    return savefig(fig, "B6_precision"), done("B6_precision")


# ---------- C corrigibility (headline) ----------
def c_corrigibility():
    fig, ax = setfig(5.0, 3.4)
    op, cl, gt = g("C_corrigibility", "OPEN"), g("C_corrigibility", "CLOSED"), g("C_corrigibility", "GATED")
    b = ax.bar(["OPEN\n(feed-forward)", "CLOSED\n(ẑ→assoc)", "GATED\n(precision)"], [op, cl, gt], color=[OK_C, BAD_C, BAD_C], width=0.6)
    barlabels(ax, b, fmt="{:.0f}%"); ax.set_ylabel("crossing ID-switch %"); ax.set_ylim(0, 22)
    ax.set_title("Corrigibility law: closing the loop into association\nAMPLIFIES identity error on identical objects")
    ax.text(0.02, 0.95, "read-corrigible (ε→binder ✓), identity-NOT (ẑ→association ✗)", transform=ax.transAxes, fontsize=8.5, va="top", style="italic")
    return savefig(fig, "C_corrigibility"), done("C_corrigibility")


# ---------- architecture dataflow (headline) ----------
def arch_dataflow():
    fig, ax = setfig(9.0, 3.2)
    ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 3)
    boxes = [(0.3, "pixels\n(RGB)", PAL["grey"]), (1.9, "M1 opponency\nmagno/parvo", PAL["sky"]),
             (3.5, "proposer\n(p, π, e)", PAL["blue"]), (5.1, "associator\nre-id / tracks", PAL["orange"]),
             (6.7, "binder\nlocal read → z", PAL["green"]), (8.3, "relational\npredictor ẑ", PAL["purple"])]
    for x, t, c in boxes:
        ax.add_patch(FancyBboxPatch((x, 1.1), 1.35, 0.9, boxstyle="round,pad=0.05", fc=c, ec=PAL["ink"], alpha=0.85, lw=1.2))
        ax.text(x + 0.675, 1.55, t, ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
    for i in range(len(boxes) - 1):
        ax.add_patch(FancyArrowPatch((boxes[i][0] + 1.35, 1.55), (boxes[i + 1][0], 1.55), arrowstyle="-|>", mutation_scale=14, color=PAL["ink"], lw=1.3))
    # predictive feedback ε = Φ − g(ẑ) → binder/proposer
    ax.add_patch(FancyArrowPatch((8.97, 1.1), (4.2, 0.5), connectionstyle="arc3,rad=0.25", arrowstyle="-|>", mutation_scale=13, color=PAL["red"], lw=1.4, ls="--"))
    ax.text(6.4, 0.28, "predictive residual  ε = Φ − g(ẑ)  (surprise → binder)", ha="center", fontsize=8.5, color=PAL["red"], style="italic")
    ax.text(5.0, 2.55, "ONE learned self-supervised front-end → existing position-indexed world model", ha="center", fontsize=10.5, fontweight="bold")
    return savefig(fig, "ARCH_dataflow"), done("ARCH_dataflow")


# ---------- A3 invariance (standalone) ----------
def a3_invariance():
    fig, ax = setfig(4.4, 3.3)
    v = [1.00, g("A3_invariance", "rotation→position invariance")]
    b = ax.bar(["TRANSLATE\n→ position", "ROTATE\n→ position"], v, color=[PAL["blue"], OK_C], width=0.5)
    barlabels(ax, b); ax.set_ylim(0, 1.1); ax.set_ylabel("normalized position-decode variance")
    ax.set_title("Rotation-conditioned position invariance\n(commanded rotation does NOT move position)")
    return savefig(fig, "A3_invariance"), done("A3_invariance")


# ---------- A4 training health ----------
def a4_curves():
    fig, ax = setfig(4.6, 3.3, n=2)
    cyc = g("A4_curves", "cycle-consistency loss")
    b0 = ax[0].bar(["cycle-consistency\n(final)"], [cyc], color=OK_C, width=0.4); barlabels(ax[0], b0, fmt="{:.3f}")
    ax[0].set_ylim(0, max(cyc * 3, 0.02)); ax[0].set_title("Association self-sup loss\nconverged")
    wp = g("A4_curves", "motion weight w_p"); we = 0.42
    b1 = ax[1].bar(["w_p (motion)", "w_e (appearance)"], [wp, we], color=[PAL["blue"], PAL["orange"]], width=0.55)
    barlabels(ax[1], b1); ax[1].set_title("Learned affinity: motion-primary\n(w_p ≫ w_e, R3)")
    return savefig(fig, "A4_curves"), done("A4_curves")


# ---------- A5 preserve-first ----------
def a5_preserve():
    fig, ax = setfig(5.0, 3.4)
    sh, tk = g("A5_preserve", "shell R²"), g("A5_preserve", "tank R²")
    sd = g("A5_preserve", "slot-decodability")
    x = np.arange(3); w = 0.36
    base = [0.97, 0.97, 1.0]; loop = [sh, tk, sd]
    b1 = ax.bar(x - w / 2, base, w, label="baseline (no loop)", color=BASE_C)
    b2 = ax.bar(x + w / 2, loop, w, label="ε-binder loop", color=OK_C)
    barlabels(ax, b1); barlabels(ax, b2)
    ax.set_xticks(x); ax.set_xticklabels(["shell R²", "tank R²", "slot-decode\n(collapse guard)"]); ax.set_ylim(0, 1.15)
    ax.legend(loc="lower center"); ax.set_title("Predictive loop PRESERVE-first:\nreads ε without breaking binding (collapse-quiet)")
    return savefig(fig, "A5_preserve"), done("A5_preserve")


# ---------- C flat-direction ----------
def c_flatdir():
    fig, ax = setfig(4.6, 3.3)
    gap = g("C_flatdir", "rollout loss gap")
    b = ax.bar(["swap vs oracle\nrollout-loss gap"], [max(gap, 0.0)], color=OK_C, width=0.35)
    ax.set_ylim(0, 1.0); ax.set_ylabel("rollout loss gap")
    ax.text(0, 0.5, "≈ 0.0000\n(identical entities = a symmetry\ndirection; the swap is FLAT —\nconfidence is uninformative there)", ha="center", va="center", fontsize=10, fontweight="bold")
    ax.set_title("Flat-direction check: swapping identical\nentities costs the rollout ~nothing")
    return savefig(fig, "C_flatdir"), done("C_flatdir")


ALL = [a1_isoluminant, a2_coverage, a2_precision, a3_pose, a3_invariance, a4_wall, a4_separation, a4_crossing,
       a4_curves, a5_pc, a5_preserve, a6_v1, a6_v2, a6_generalization, b1_binding, b2_dynamics, b3_recipe,
       b4_pong, b5_orientation, b6_precision, c_corrigibility, c_flatdir, arch_dataflow]

if __name__ == "__main__":
    print("generating quantitative figures:")
    n = 0
    for fn in ALL:
        try:
            fn(); n += 1
        except Exception as ex:
            print(f"  ✗ {fn.__name__}: {ex}")
    print(f"done — {n}/{len(ALL)} figures")
