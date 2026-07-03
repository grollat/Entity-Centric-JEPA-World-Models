# Claude Code — Game #2: the portability test (general, or just Breakout?)

> GATED on rung-2 close (gated-coupling routing passed + de-privilege/clearing/BFO). Do NOT start until
> the de-scaffolded pipeline is what's being ported — porting a half-scaffolded model proves nothing.
> Designed ahead so it's ready.

## Why this is THE test
Every result so far is Breakout evidence. The roadmap's actual claim is **the same de-scaffolded code +
the decorrelate-cover-condition recipe learn a DIFFERENT game's entity dynamics.** The honest metric is
not "does it play well" but **"how much of the core survives untouched when pointed at a new game."**
A token grep of `models.py` looked clean (entity names only in comments); this measures it for real.

## The game: a custom Pong (near-neighbor, privileged eval kept)
Pong is the rung-1 game on the ladder: it adds **exactly one** new structural demand — a **second agent**
(opponent paddle with its own policy) — while reusing ball + paddle + bounce + (optional) english. Build
it in the `breakout_sim/` style: pure-numpy, deterministic, pixels obs + privileged `info` true state
(so the probes/gates still work — the controlled first port; ALE/no-true-state is the later wild test,
feasible now that binding is unsupervised but out of scope here).
- Entities: ball, my-paddle (action-driven), opponent-paddle (scripted/tracking policy).
- NO brick field (this matters — see Stage 4).
- Keep the record/replay determinism gate (seed+actions → frames).

## DISCIPLINE
- **The jepa/ model code is FROZEN as source** — encoder, pixels-only seed (`transporter_seed`), binder,
  relational predictor, gated field coupling. The ONLY new code allowed is (a) the Pong sim and (b) a
  game-config (entity count / num_slots / action set). **Every edit to `models.py` /
  `transporter_seed.py` / the predictor is a CAUGHT Breakout assumption — log it.**
- Retrain weights on Pong (weights don't transfer — the CLAIM is the architecture + recipe port, not the
  checkpoint). Pixels-only; privileged state eval-only.

## STAGE 0 — the portability ledger (the headline result)
Instantiate the pipeline on Pong. Record, line by line, **what had to change in the core** to make it
run + bind + predict Pong's entities:
- pre-registered expectation: encoder / seed / binder / predictor need **~0 changes**; only the sim +
  config are new. `num_slots` and entity count are config, not architecture.
- ANY required change to `models.py` etc. is the answer to "what was secretly Breakout-specific" — name
  it, classify it (genuine generality gap vs trivial config-that-should-have-been-config).
Artifact: `results/game2_portability_ledger.md` (the diff + classification). **This ledger is the
deliverable** — the rest is the evidence it's real.

## STAGE 1 — pixels-only seed ports (identity generalizes)
Train the Transporter keypoints on Pong; run the appearance-free identity assignment UNCHANGED:
- my-paddle = the keypoint whose motion correlates with the agent's actions (effector criterion);
- ball = dominant 2D-mover among the rest;
- **opponent paddle = the new case** — a mover NOT driven by the agent's actions. Does the assignment
  still separate it cleanly (a 2nd dynamic entity)? Report identity-stability and seed px-error vs true.
- Gate: identity stable ≥99%, seed within the binder budget — the SAME criteria as GEN1c, no new rules.

## STAGE 2 — binding specializes (one slot per entity, on a new entity count)
On random-policy Pong data (decorrelated), the specialization diagonal: each slot decodes its own entity,
off-diagonals low. New here: 3 dynamic entities (ball, 2 paddles) vs Breakout's 2 — tests the binder at a
different entity count with no architecture change (just `num_slots`/`n_dynamic` config).

## STAGE 3 — predictor learns Pong dynamics + the opponent
- Bounce interactions: beat constant-velocity on Pong wall/paddle bounces (the Breakout result, re-run on
  new geometry) — the relational predictor should port directly.
- **The one new demand — opponent modeling:** does the predictor model the opponent paddle's motion (a
  second agent)? Measure prediction of the opponent's trajectory vs a static/CV baseline. This is the
  rung-1-game new structural demand; a clean pass is the "models inter-entity dynamics" claim ported.

## STAGE 4 — the gated field coupling is correctly INERT (a real generality check)
Pong has no brick field. The **gated coupling (`gate(0)=0`) should therefore fire ~nowhere** — no field
structure → no field interaction → ~0 correction on every slot. Verify it: the coupling is silent on
Pong, the dynamics run on slots alone. This is a strong test that the field machinery is **conditioned on
the world having a field**, not hard-wired to always inject — i.e. that `gate(0)=0` was the right,
portable inductive bias. (If the coupling fires spuriously on Pong, the field construction is leaking.)

## STAGE 5 — (optional, the recipe) a new interaction via the same method
If Pong needs a new interaction the base predictor averages out (e.g. paddle english, or
spin/angle), apply the **decorrelate-cover-condition recipe** unchanged (offset-rich data, condition the
prediction, make the variable necessary). A pass here is the recipe's cross-GAME instance — the strongest
generality claim. Scope-limited; only if Stages 0–4 pass.

## Verdict (what to report)
- **The ledger:** lines of core changed (target ~0) + classification of any change.
- Seed identity (incl. opponent), binding diagonal, predictor-beats-CV + opponent modeling, gated
  coupling inert.
- Honest framing: this is the **near-neighbor** port with privileged eval — it tests that the
  ball/paddle/bounce/seed/binder/predictor machinery ports and that the field machinery correctly
  stands down. It does NOT yet claim a far game or no-true-state (ALE) — that's the next rung, now
  unblocked by unsupervised binding. State exactly what ported and what's still owed.

## Guardrails
- Core jepa/ code frozen as source; only sim + config are new; every core edit logged as a finding.
- Weights retrained on Pong (architecture+recipe port, not the checkpoint).
- Same gates/criteria as the Breakout rungs — do not invent new, easier bars for Pong.
- Privileged state eval-only; pixels-only model path.
- HOLD at the verdict; the far-game / ALE wild test is a separate later pass.

## Artifacts
`pong_sim/` (new, breakout_sim style) · `results/game2_portability_ledger.md` (headline) ·
`results/game2_seed.npz`, `results/game2_binding.npz`, `results/game2_predictor.npz`,
`results/game2_coupling_inert.npz` · `GAME2_PORTABILITY_REPORT.md`. Reuses the jepa/ pipeline unchanged
(that's the point); new training = the model retrained on Pong data.
