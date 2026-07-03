# Claude Code — figures + numbers for the planner architecture doc (`paper/planner_reference.tex`)

I wrote a new planner architecture reference (`paper/planner_reference.tex`, Part III). It references figures by
exact filename that do NOT exist yet. **Generate each figure from the existing checkpoints/code, save it to the
exact path below, and — critically — print the underlying number so no value in the doc is hand-entered. If any
regenerated number disagrees with what the doc states (listed per figure), report the discrepancy so it can be
reconciled; do NOT silently edit the doc.** Then compile all three docs.

**Save all figures to `phase4/results/figures/`** (the doc's `\graphicspath` includes it). Use the existing
matplotlib style. Keep them clean and legible at half-text-width.

## Figures to generate

1. **`planner_pipeline.pdf`** — the planner dataflow schematic (boxes + arrows, TikZ-rendered-to-pdf or matplotlib):
   `perceived slots + field` → `multi-channel value V_1..V_N` → `counterfactual objective sal(e) / per-channel
   advantage A_i` → `optimistic policy π ∝ exp(A/λ)` → `action`, closed each frame. Annotate that only the
   **action set** and **reward** are game-specific. (No metrics; a diagram.)

2. **`value_auc.png`** — ROC of the perceived value vs. an oracle-state value on held-out episodes.
   Source: `si_perceived_value.py` (`si_perceived_value.pt`). *Doc states AUC ≈ 0.91 (perceived) matching oracle
   — print both AUCs.*

3. **`value_attention.png`** — the value model's attention mass over perceived candidates on a representative
   frame (bar or overlaid heat). Source: `si_perceived_value` / `si_attention.AttnValue(..., return_attn=True)`.

4. **`counterfactual_saliency.png`** — bar chart of threat-selection %: surprise 49, win-prob attention 1,
   counterfactual idea-check 79, perceived world-model rollout 81 (oracle-seed 98), geometric ~100.
   Source: the recorded results in `si_cf_perceived.py` / `si_counterfactual.py` / `PHASE4_REPORT.md`.
   *Print each bar's value; flag if any differ from the report.*

5. **`multichannel_routing.png`** — grouped bars: per-channel responsibility ρ on KILL events vs HIT events
   (channels 0–3). Source: `si_multichannel.py` (`si_multichannel.pt`). *Doc/Table state ch0,3→(0.50,0.00),
   ch1,2→(0.00,0.50) and centroids μ=[+1,−7.98,−7.9,+1] — print the actual μ and ρ.*

6. **`multichannel_entity.png`** — per-channel value correlation with (a) nearest-bomb column distance and
   (b) #aliens-remaining (grouped bars, threat vs progress). Source: `si_multichannel.py` eval probes.
   *Doc states progress V·#aliens=+0.35, threat V·bombdist=+0.10 — print the actual correlations.*

7. **`awr_winrate.png`** — grouped bars of WON% (and, as a second panel or secondary axis, fire% / aliens-cleared
   / got-hit%) for: one-step-AWR (0% won, 14% fire, 0 cleared, 92% hit), random (35%), BC-balanced (67%),
   **multi-channel (~71% won, ~59% fire, 22.8 cleared, ~19% hit)**, oracle-attention (95%), geometric (100%).
   Source: `si_multichannel.py` `run_71` / `bench_fire` (held-out seeds 80000+). *Print the per-seed and mean.*

8. **`horizon_credit.png`** — THE mechanism figure, and it needs a **new small sweep**: compute
   `ΔG(FIRE−NOOP) = mean over fire-eligible states of [G_progress^H(FIRE) − G_progress^H(NOOP)]` across horizons
   `H ∈ {1,2,4,8,12,16,24,32}` (truncated per-channel progress return). Plot ΔG vs H. It should be ≈0 at H=1
   (the GATE-4 failure) and clearly >0 by H=16 (doc states +0.082 at Hp=16). Source: extend the FIRE−NOOP
   diagnostic already in `si_multichannel.py`. *Print the curve values.*

9. **`si_policy_strip.png`** — a horizontal filmstrip (≈5–7 frames) sampled from the play GIF you are producing
   (`phase4/results/si_policy_play.gif`), showing the multi-channel controller firing-while-moving and dodging.

## Compile
After the figures exist, compile and confirm each renders (no missing-figure boxes):
- `paper/planner_reference.tex` (new — the priority)
- `paper/paper_v2.tex` and `paper/perceptor_reference.tex` (the perception/world-model doc, formerly
  `architecture_reference.tex`; I edited both — recompile to confirm they still build)

Report the page counts and any LaTeX warnings (undefined refs/citations, missing figures). If a `\bibitem`
key I used in `planner_reference.tex` is cited but the entry is missing, list it.

## Honesty check (important)
For figures 2, 4, 5, 6, 8 the doc quotes specific numbers. Regenerate them from the checkpoints and **confirm or
correct** each. The doc's closing note claims "no number is hand-entered" — make that true by emitting a
`figures/NUMBERS.txt` with every plotted value, so the doc and the figures are provably consistent.
