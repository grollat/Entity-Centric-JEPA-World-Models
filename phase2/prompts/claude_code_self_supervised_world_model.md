# Claude Code — make the world-model training FULLY SELF-SUPERVISED (remove the oracle seed)

**Role split:** this is the spec; you implement + measure. The world model is currently trained with the ORACLE seed
(`world_model.py::episode()` calls `config.role_slots(info,…)`, which reads `g.info()` for the slot positions that
seed the binder). The goal: **seed the binder from the self-supervised proposer instead, so the world model trains
with no oracle** — after this the whole model path (world model + controller) would run with `g.info()` deleted,
except an eval-only scorer. This closes the last oracle dependency.

## The single change (seed source), and nothing else
Replace the oracle seed with a PERCEIVED seed everywhere the world model is trained and evaluated. Keep the objective,
binder, field, predictor, efference, and loss weights identical — **only the source of the slot positions changes.**

1. **New shared function `perceived_seed(game, m1_stack, actions, dev) → (POS[T,NS,2] in [-1,1], PRES[T,NS])`** —
   the perceived twin of `config.role_slots`, built from the proposer, reusing the existing assignment logic (do not
   invent a new rule):
   - `perception.detect_batch` → K=8 keypoints + presence per frame.
   - effector = slot 0 by the agency rule already in `perceived_state._effector_channel` (argmax R² of
     action→displacement); movers = the salient non-effector detections in the stable screen-y order
     `perceived_state` already uses; presence from the proposer (detected+assigned → present, else absent → `e_∅`).
   - Output normalized positions + presence, exactly the shape `config.role_slots` returns, so `episode()` is a
     drop-in swap. **No per-game role names** (ball/opponent/ghost…) — the assignment is game-general (effector +
     salient movers), which is strictly more self-supervised than the oracle role list.
2. **`world_model.py::episode()`**: swap `p, pr = config.role_slots(info, …)` → `perceived_seed(...)`; read M2
   orientation (`_ori_read`) at the PERCEIVED positions. **Data-gen exploration should be random** (no `g.info`) — the
   world model needs coverage, not competence, so random rollouts suffice and keep training fully `g.info`-free. (If a
   game genuinely needs guided coverage, a `g.info`-driven exploration policy is a data-gen-only fallback, but the
   SEED stays perceived regardless.)
3. Grep test after: `world_model.py` on the training path has **no `g.info` / `config.role_slots`** — "would it run
   with `g.info()` deleted?" must be YES for training.

## Evaluation — honest, and this is the point of the build
The oracle seed was a scaffold precisely because perceived seeds are noisier, so this **may regress the BFO** on the
games where the proposer is weak (Space Invaders ghost/field recall 0.46; it is strong on pong 0.99 / breakout 0.98 /
combat 0.88 / pacman 0.86). Measure the true cost; do not tune to hide it.

- **Train both** per game: oracle-seeded (the current baseline) and perceived-seeded (new). 
- **BFO on the perceived-seeded model, perceived-seeded eval** (deployed reality): seed the binder from the proposer;
  score continuant decode against an **eval-only** groundtruth (`g.info`, used only to SCORE, matched perceived-slot↔
  true-entity by agency for the effector / nearest for movers). Report continuant R², slot-std, and rollout@junction.
- **Emit one comparison table** per game: oracle-seed BFO vs perceived-seed BFO (ΔR², Δslot-std, Δjunction). That gap
  is the honest cost of full self-supervision — the headline result of this build.
- **Gate (honest, not pass/fail-to-ship):** where the perceived-seeded model still passes BFO (continuant decodes +
  beats CV @junction), self-supervision holds; where it collapses, that is the documented cost (likely SI's dense
  field), reported straight.

## Guardrails
- `g.info` permitted ONLY in the eval-only continuant-decode scorer (never on the training/model path). Per
  [[oracle-is-datagen-only]] + [[perception-only-invariant]].
- One code path; the change is the seed source only. No hand constants (agency/salience thresholds measured). Re-run
  the standing all-5 BFO.
- The deployed controller already uses the perceived seed (it does not touch the world model), so it is unaffected —
  but note in the report that with this change the **entire** model path is now `g.info`-free.

## Persist
Rewrite each `BFO_SCORECARD_<game>.md` for the perceived-seeded model + a `SELF_SUPERVISED_BFO.md` comparison table
(oracle vs perceived seed, all 5). Update `world_model.py` docstring (no longer oracle-seeded) and memory
([[full-architecture-unification]], [[perception-only-invariant]], [[oracle-is-datagen-only]]). **Honest headline
either way:** "the world model is fully self-supervised, BFO holds within Δ of the oracle-seeded scaffold" if it
holds, or "self-supervised BFO regresses on \{games\} where the proposer is weak — the measured cost of removing the
oracle seed" if it does not. The reviewer folds the new numbers into `full_architecture_reference.tex` + the paper
(the world model becomes fully self-supervised; the scorecard becomes perceived-seeded).
