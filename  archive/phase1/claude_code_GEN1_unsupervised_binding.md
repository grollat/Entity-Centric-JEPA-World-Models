# Claude Code — GENERALIZATION rung 1: UNSUPERVISED BINDING (remove the true-position seed)

## Why this is first (the keystone)
The biggest Breakout-specific scaffold is **conditional slot seeding from TRUE positions**
(`bind_cond(obs, positions)` — slots seeded at the sim's true ball/paddle (x,y)). It's the entry
ticket to every cross-game rung: a new game exposes no true positions to seed from. The fully
unsupervised binder (`SlotAttention.bind`) **collapsed** earlier (constant-attention fixed point;
within-slot std 0.002; variance reg provably can't escape it). That collapse is the motivating
problem — this rung solves it the de-risked way, by *swapping the seed source*, not rebuilding the
binder from scratch.

## The removal (minimal: one scaffold → one self-supervised signal)
Keep the **position-indexed conv1-local read** (RF 8px < 37px spacing — the mechanism that gave the
clean specialization diagonal). Change only **where the slot positions come from**: seed them from
the **blob-track MOTION sensor** (`jepa/motion.py`, corr 0.98 with true ball displacement — proven,
unsupervised) instead of true (x,y). Motion is the established binding signal here (optical flow
failed for the 2px ball; blob-track works). This replaces a *privileged* input with a *self-supervised*
one — the smallest honest step, and it addresses both jobs the seed did: it provides positions AND is
input-dependent (which is what breaks the collapse).

## The hidden second scaffold to handle: IDENTITY
The seed gave position AND identity for free (slot `BALL_SLOT` *is* the ball). Motion gives you "two
moving blobs" but not which is which. Resolve identity the **game-agnostic** way — **temporal
continuity** (each slot keeps tracking the same blob across frames) — NOT by Breakout heuristics
("the ball is the small fast one"), which would just be a new scaffold. Flag that downstream modules
currently hardcode `BALL_SLOT`/`PADDLE_SLOT`; they must instead read "the slot tracking entity k"
(continuity-assigned), or be made permutation-tolerant. Keep this rung's scope to *correct
correspondence by continuity*; full permutation-invariant downstream is a follow-on only if needed.

## Locked decisions
1. Seed slot positions from `jepa/motion.py` (blob-track), NOT true state. True positions become
   **eval-only** (specialization scoring / probe labels), never fed to the binder.
2. Keep the position-indexed conv1-local read unchanged. Only the seed source changes.
3. Bricks stay a FIELD (not slots); motion seeds the MOVING entities (ball, paddle).
4. Identity by temporal continuity (game-agnostic), not appearance heuristics.
5. Judge binding by **masks on DECORRELATED (random-policy) data** — never position decodability,
   never tracking data (corr 0.999 confound). (Lessons #1, #9.)

## CHEAP PRECHECKS before the build (de-risk the collapse — this is the whole point)
The unsupervised binder collapsed before; verify motion-seeding avoids it BEFORE the full rebuild:
- **Motion coverage:** does blob-track find BOTH ball AND paddle across frames, including the
  paddle when slow/at-rest (via persistence/tracking)? Report per-entity corr(motion-blob, true pos).
  If it misses an entity, fix the sensor first — the seed must be complete.
- **Collapse precheck:** with motion seeds, is slot attention **input-dependent** (attn varies with
  input; within-slot std ≫ the 0.002 collapse floor)? If it still collapses, STOP — motion-seed
  alone is insufficient → escalate to the fallback (below).
- **Identity stability:** does continuity keep each slot on the same entity across a window (no
  identity swaps when ball/paddle cross)? Report swap rate.

## Gates (vs the SEEDED baseline `entity_jepa_phaseB1_motion.pt` — "same performance" is the bar)
| gate | definition | target |
|---|---|---|
| 1 specialization diagonal | on RANDOM-policy data: ball-slot decodes ball / not paddle, and vice versa | match seeded (ball 0.97 / paddle 0.12 off-diag) |
| 2 no collapse | within-slot std + attn input-dependence | healthy (not 0.002) |
| 3 downstream preserved | bounce rollout + brick gate-4 + english corr, on the MOTION-bound slots | ≈ seeded baseline (the recipe still works on unsupervised slots) |
| 4 portability | binder consumes ONLY motion + pixels, zero true-state input | assert (no privileged input anywhere in the binder path) |

## Reading (localize, don't absorb)
- **Diagonal + no collapse + downstream preserved** ⇒ binding generalized; the seed was a removable
  scaffold. Proceed to rung 2 (discovered field structure).
- **Collapse returns** ⇒ motion-seed insufficient → **fallback: SAVi-style motion-CONDITIONED slot
  attention** (use the motion sensor as the SAVi first-frame cue, then track) — the literature path
  in GENERALIZATION_ROADMAP.md.
- **Diagonal OK but downstream degrades** ⇒ unsupervised slots are noisier than seeded; localize
  whether it's *seed precision* (motion-blob vs true-position error) — the same precision theme, now
  in the binder, and quantifiable from the precheck's per-entity corr.
- **Identity swaps** ⇒ continuity assignment too weak; strengthen tracking before blaming binding.

## Persist
`results/gen1_binding.npz`: per-entity specialization matrices (random data), collapse metrics
(within-slot std, attn std), motion-seed-vs-true-position error per entity, identity-swap rate, and
the downstream-gate numbers — on disjoint episode splits.

## Do NOT
- Do NOT feed true positions to the binder — that's the scaffold being removed (eval-only).
- Do NOT judge binding on tracking-policy data or position decodability (the two recurring confounds).
- Do NOT assign identity by Breakout-specific appearance heuristics (that's a new scaffold).
- Do NOT proceed to other rungs until specialization AND downstream match the seeded baseline.
- Do NOT touch tank / precision-feedback / efficiency — those are downstream of finishing generalization.

## Transferable result this rung banks
The first scaffold removed: entity slots bind from a **self-supervised motion signal**, not
privileged positions — the binding *mechanism* (position-indexed local read) was portable; only the
*seed source* and *identity* were Breakout-specific, and both are now game-agnostic. This is the
literal entry ticket to applying the architecture to a different game.
