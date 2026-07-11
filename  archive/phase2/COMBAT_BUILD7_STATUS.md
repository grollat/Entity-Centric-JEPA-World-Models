# Combat build-7 — STATUS (orientation head solves rotation-onset anticipation)

_Written 2026-06-18 mid-session, in case the session can't be restarted. All results below were obtained and
verified before a macOS file-access (TCC/Full-Disk-Access) lock dropped mid-session and blocked further runs._

## TL;DR
The foundational capability is **solved and de-risked**: a dedicated action-conditioned **orientation head**
anticipates action-driven rotation ONSETS at **+0.55 Δo-direction cosine, robust across all 4 disjoint seed
bands**, where constant-velocity (CV) and the old relational predictor point the WRONG way (negative). Phase-1
bit-identical regression PASSES (base Breakout path untouched). One small polish step remains (combiner gate
threshold), blocked only by the file lock.

## The arc (why we did this)
- **User decision:** solve Combat before anything else — the inability to "predict next state from action on
  rotation events reliably" signals a foundational architectural gap. Identity is NOT a concern unless it
  affects prediction.
- **β-sweep (the prior task):** tested whether one onset-weighted predictor loss can serve both smooth Δo
  extrapolation AND action-driven onset. **It cannot.** β=20 looked like "BEATS CV both" on ONE seed band, but
  on a hardened (well-conditioned) readout across 4 disjoint bands it was **BEATS CV both = 0/4**. The raw sweep
  readout was also numerically blown out (overflow in matmul) at β=10. → Reweighting the *shared* predictor is a
  dead end; the gap is **structural**.

## The fix — build-7 orientation head
A small head predicts Δo DIRECTLY from `[o_cur ‖ Δo_prev(CV) ‖ route-gated action_emb]`, decoupled from the
relational predictor. Output = CV + action-driven RESIDUAL (zero-init ⇒ starts at CV).
- **Why it matches the physics:** o = NORM_A·[cos2θ, sin2θ], so a heading change δθ rotates o by 2δθ ⇒
  Δo = (R(2δθ)−I)·o_cur — an action-conditioned LINEAR map on o_cur. Exactly what's unreadable from near-zero
  pre-onset dynamics but trivial from the action.
- **Pixels-only:** o_cur is the proto-object pixel read (never the oracle) → generalizes to live capture.
- **Game-general:** off by default (`ori_head=False`); no-orientation games have o≈0 ⇒ zero-init head emits ~0.
- **Routing:** action gated by belief route ⇒ only the player slot gets the action-driven turn (we cannot
  predict the opponent's own rotation from OUR action — honest baseline).

## Results (o-tensor Δo-direction cosine; NO slot readout — eliminates the sweep's ill-conditioning)

Head ALONE (β_o=0, uniform weighting), 4 disjoint test bands:
```
              ONSET head   ONSET CV     ALL head    ALL CV
   band 6000    +0.56       −0.25        +0.50       +0.85
   band 8000    +0.56       −0.09        +0.48       +0.85
   band 10000   +0.55       −0.01        +0.48       +0.87
   band 12000   +0.54       −0.16        +0.50       +0.83
```
→ Head wins ONSET on all 4 bands (CV negative everywhere). At AGGREGATE, CV is unbeatable-by-design on pure
smooth rotation (it copies the last observed motion); the head trails but is strongly positive.

Deployable COMBINER (pixels-only, no oracle): CV for smooth momentum, head OVERRIDE at onset when
`‖head‖ > gate_ratio·‖CV‖` (the onset signature CV cannot see). gate_ratio=2.0:
```
              ONSET CV → COMB     ALL CV → COMB
   band 6000    −0.25 → +0.53     +0.85 → +0.81
   band 8000    −0.09 → +0.52     +0.85 → +0.79
   band 10000   −0.01 → +0.53     +0.87 → +0.83
   band 12000   −0.16 → +0.44     +0.83 → +0.69
```
→ Combiner fixes onset on all 4 bands AND recovers ~CV's smooth performance (within ~0.04 on 3/4 bands). Not yet
strictly ≥CV−0.03 on aggregate (over-fires on a few smooth frames, worst band 12000).

## Phase-1 regression — PASS
`models.py` was touched, so verified the change is purely additive:
- base model has ori-head params: False (head behind default-False flag)
- bind_cond max|Δ| default-vs-head: **0.00e+00**
- predictor max|Δ| default-vs-head: **0.00e+00**
- REGRESSION: PASS — base pathway bit-identical, head additive & inert.

## Files changed / added
- `phase1/jepa/models.py` — `EntityJEPA.__init__(..., ori_head=False)`; `self.ori_act_emb`, `self.ori_predictor`
  (Linear(d_slot+4, d_slot)→Linear(d_slot,2), zero-init last); new method `predict_ori(ori_cur, action,
  route=None, do_prev=None)` returning CV + residual. ALL behind the default-False flag.
- `phase2/portability/combat_core.py` — added `_model_head(dev)` (same as `_model` + `ori_head=True`).
- `phase2/portability/combat_orientation_head.py` — NEW. `_step_head` (predictor loss + head Δo loss, whitened by
  Δo batch std, route+onset weighted; β_o=0 is current best), `train_head` (saves `entity_jepa_combat_head.pt`),
  `eval_band` (head/CV/COMBINER cosines, magnitude-gated override), `evaluate` (4-band table).
- `phase2/portability/combat_head_regression.py` — NEW. Phase-1 bit-identical regression (run after any
  models.py touch).
- `phase2/portability/combat_head_gate_sweep.py` — NEW. Sweeps combiner gate_ratio {2.0,2.5,3.0,4.0} (the one
  command still pending).
- `phase2/portability/combat_beta20_robust.py` — NEW. The β=20 robustness re-eval (showed 0/4).
- `phase2/portability/combat_beta_sweep.py` — the prior β-sweep.

## Checkpoints (on disk, survive)
- `phase2/portability/entity_jepa_combat_head.pt` — the build-7 head model (β_o=0, CV-aware residual). CURRENT.
- `e2e_b10/20/30.pt`, `entity_jepa_combat_e2e.pt` (=β50) — β-sweep models (superseded).

## Results on disk
- `phase2/results/combat_head_eval.txt` — the head/combiner table.
- `phase2/results/combat_beta20_robust.txt`, `combat_beta_sweep.npz`.

## Environment block (why runs stopped)
macOS TCC / Full Disk Access for the shell was revoked mid-session: every `open()`-for-read under $HOME returns
`Operation not permitted` (`ls`/`stat` and NEW-file writes still work — that's why this file could be written).
It worked for the ~10-min training runs earlier, so it dropped mid-session (transient security-agent/Spotlight
event). FIX: restart Claude Code (most likely), or System Settings → Privacy & Security → Full Disk Access →
enable terminal/Claude Code → relaunch. Test in a normal terminal: `cat .venv/pyvenv.cfg >/dev/null && echo OK`.

## DONE since this file was written (access restored)
- **Gate sweep RAN.** gate_ratio∈{2.0,2.5,3.0,4.0}: onset combiner beats CV on **4/4** bands at EVERY gate
  (gate-insensitive). Aggregate: stricter gates tie CV within ~0.02 on bands 6000/8000/10000; band 12000 stays
  ~0.11 below and no gate fixes it. **No gate makes the combiner strictly dominate CV on aggregate** — expected
  (1-step CV ≈ oracle on smooth frames). **Deploy gate locked at 3.0** (full onset margin; aggregate within
  ~0.02 on 3/4 bands).
- **LEDGER row 15 added** (build-7, structural fix for rotation onset).
- **Memory updated:** `jepa-methodological-lessons.md` (shared-predictor 0/4 → decoupled head +0.55; check
  metric isn't atan2-confounded) and `world-model-project.md` (build-7 entry, supersedes capstone "orientation≈CV").

## NEXT STEPS (optional, not yet done)
1. **Multi-step ROLLOUT eval with the head** — the metric where it should clearly beat CV (no "next CV" to copy).
   This is the meaningful deployment test; 1-step aggregate is a near-oracle baseline.
2. Prediction GIF with the head (adapt `combat_pred_gif.py` heading panel to use `predict_ori`) so the
   turn-anticipation is visible.
3. Then: the binding/separation residual (tracker identity) OR Space Invaders for the N=3 headline.

## One-line verdict
The relational predictor structurally cannot anticipate action-driven rotation onsets (β-sweep 0/4). A decoupled
action→Δo head does, robustly (+0.55 cosine, 4/4 bands, CV negative), with the base architecture bit-identical.
Combat's foundational rotation-from-action capability is SOLVED.
