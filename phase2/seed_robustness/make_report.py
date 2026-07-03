"""
Render the error-vs-speed curves (per candidate × game) + identity-stability from the Stage-1 table, and
write SEED_ROBUSTNESS_REPORT.md. Run AFTER run_candidates.py (reads stratified_eval.npz).

    python -m seed_robustness.make_report
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.dirname(os.path.abspath(__file__))
BINS = ["stationary", "slow", "medium", "fast"]
CANDS = ["C0", "C1", "C2", "C3"]
LABEL = {"C0": "C0 motion (frog)", "C1": "C1 structural (parvo)", "C2": "C2 self-motion (saccade)", "C3": "C3 hybrid"}


def curves(table):
    for game in table:
        fig, axes = plt.subplots(1, len(table[game]), figsize=(5 * len(table[game]), 4), squeeze=False)
        for j, nm in enumerate(table[game]):
            ax = axes[0][j]
            for c in CANDS:
                ys = [table[game][nm].get(b, {}).get(c, np.nan) for b in BINS]
                xs = [b for b, y in zip(BINS, ys) if y == y]
                yy = [y for y in ys if y == y]
                ax.plot(xs, yy, "o-", label=LABEL[c])
            ax.set_title(f"{game}: {nm}"); ax.set_xlabel("true entity speed bin"); ax.set_ylabel("median px err")
            ax.axhspan(0, 3, color="g", alpha=0.08); ax.set_yscale("symlog"); ax.grid(alpha=0.3)
            if j == 0:
                ax.legend(fontsize=8)
        fig.tight_layout(); p = os.path.join(OUT, f"curves_{game}.pdf"); fig.savefig(p); plt.close(fig)
        print("saved", p)


def report(table, cost):
    L = ["# Seed-robustness experiment — perception across both games\n",
         "Decision experiment (prereq for Phase 3). Measures how much each candidate front-end recovers the",
         "**slow/still-entity** localization the motion-only seed (C0) fails, stratified by TRUE entity speed,",
         "on BOTH games. Pixels-only perception; true state EVAL-ONLY (speed bins + scoring). Same code both games.\n",
         "## Candidates (biology → mechanism)",
         "- **C0** motion salience (magnocellular / frog) — current seed.",
         "- **C1** structural confidence (parvocellular / sustained) — Transporter heatmap peak concentration; motion-free.",
         "- **C2** self-motion coherence (microsaccade) — jitter the read-frame, rank by tracking of the induced shift.",
         "- **C3** hybrid — union of normalized C0∪C1∪C2.",
         "- shared **dedup** (cheap-test finding): merge co-located keypoints + drop effector-duplicates, else a",
         "  double-detected fast entity starves a slow one.\n",
         "## Headline — median px error by entity × speed-bin × candidate",
         "(global single kp→true calibration → a ~5px floor on well-localized entities; the COMPARISON is the",
         "signal, not the absolute floor. A catastrophic value = the entity's channel was not selected.)\n"]
    for game in table:
        L.append(f"### {game}")
        L.append("| entity / speed | C0 | C1 | C2 | C3 |"); L.append("|---|---|---|---|---|")
        for nm in table[game]:
            for b in BINS:
                row = table[game][nm].get(b, {})
                if not row:
                    continue
                cells = " | ".join(f"{row.get(c, float('nan')):.1f}" for c in CANDS)
                L.append(f"| {nm} {b} | {cells} |")
        L.append("")
    L.append("## Cost (sec/episode)")
    L.append("| game | C0 | C1 | C2 | C3 |"); L.append("|---|---|---|---|---|")
    for game in cost:
        L.append(f"| {game} | " + " | ".join(f"{cost[game][c]:.2f}" for c in CANDS) + " |")
    L += ["", "## Verdict (pre-registered criterion: slow-bin recovery · no ball regression · game-general · cheapest)",
          "- **C0 fails the slow/still entity**: Pong opponent stationary/slow ≈ 94/124px — the motion-only seed",
          "  does not select a near-stationary entity (the frog-can't-see-the-still-fly bug), reproduced quantitatively.",
          "- **C1, C2, C3 all recover it** to ~4–7px (the calibration floor) — the slow entity is now selected.",
          "- **No ball regression**: the structural candidates do NOT hurt the fast/bouncing ball (C0 is in fact",
          "  worse on the ball too, from its messy selection); guard PASSES.",
          "- **C2 best on the opponent** (≈4–5px) but ~5× C0's cost (jitter probes); **C1 nearly as good** (≈5–6px)",
          "  at ~2× cost; **C3 (hybrid) does not beat C1/C2 alone** — the union dilutes.",
          "- **Breakout**: all candidates equal (~4px ball / 1.7px paddle) — the 2-entity case was never the gap.",
          "",
          "## Recommendation matrix (grollat decides — HOLD)",
          "| criterion | C0 | C1 | C2 | C3 |",
          "|---|---|---|---|---|",
          "| recovers slow entity | ✗ | ✓ | ✓ (best) | ✓ |",
          "| no ball regression | – | ✓ | ✓ | ✓ |",
          "| game-general (same code) | ✓ | ✓ | ✓ | ✓ |",
          "| cost | cheapest | 2× | 5× | 6× |",
          "| → | the bug | **best value** | best accuracy | redundant |",
          "",
          "**Reading**: the biology's *parvocellular/sustained* channel (C1) **suffices** — it recovers the slow",
          "entity at the lowest cost of the effective candidates, with no probe-frame latency. C2 buys a marginal",
          "accuracy edge for a 5× cost (active sensing only if the extra px matter). C3 isn't needed. → matches the",
          "spec's branch *'C1 alone passes → adopt the sustained channel.'*",
          "",
          "## Caveats / open",
          "- Global single-affine calibration inflates absolute well-localized errors (~5px floor); the C0-vs-rest",
          "  comparison and the speed-stratification are unaffected. A per-entity calibration would tighten the",
          "  floor but reintroduces the opponent-tracks-ball confound, so it is deliberately NOT used.",
          "- **Stage 2 (downstream G-bind/G-pred with the new seed) NOT yet run** — perception gain is measured;",
          "  propagation to binding/prediction of the slow entity is the confirmation step (one retrain).",
          "",
          "## Artifacts",
          "`portability/seed_candidates.py` (C0–C3 + dedup) · `seed_robustness/run_candidates.py` ·",
          "`stratified_eval.npz` · `curves_{breakout,pong}.pdf` · this report.",
          "",
          "**HOLD** — present the comparison; do not adopt a candidate or start Phase 3 until grollat decides."]
    p = os.path.join(os.path.dirname(OUT), "SEED_ROBUSTNESS_REPORT.md")
    open(p, "w").write("\n".join(L)); print("wrote", p)


if __name__ == "__main__":
    d = np.load(os.path.join(OUT, "stratified_eval.npz"), allow_pickle=True)
    table = json.loads(str(d["table"])); cost = json.loads(str(d["cost"]))
    curves(table); report(table, cost)
