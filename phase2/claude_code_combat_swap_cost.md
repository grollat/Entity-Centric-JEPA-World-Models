# Claude Code — Does identity-swap actually cost the world model? (the gate before any re-ID build)

## Why
Build-2 measured re-ID **accuracy** (66% < a 75% bar) and called it failure — but that's the wrong
objective. A human loses which-is-which through a close tank crossing and still predicts the scene and
plays, because **predicting where the tanks/shells go needs each entity's observable state (position,
velocity, heading), not the identity LABEL.** If the relational predictor is permutation-equivariant,
swapping which slot is "tank A" vs "tank B" yields the **same predicted scene** — so a swap costs ≈0 for
scene prediction, and the *only* real cost is **action→effector routing** (predicting the player tank's
response to *your* action), which is narrow and recovers once the tanks separate.

So before building any re-ID, measure the thing that actually matters: **what does a swap cost the
rollout?** This decides between two very different solves — perfect re-ID (heavy, needs appearance
embeddings, out of current scope) vs **redundancy** (tolerate transient ambiguity like human MOT; soft
identity + label-invariant prediction + recovery; in-thesis). It isolates the problem on the clean
2-tank case — and the capability (robustness to transient identity ambiguity) is what the many-slot /
concurrent-phenomena future will need, so it's worth solving here rather than dodging.

## Scope
Measurement (+ a small architectural probe). Reuse the existing build-1/build-2 tracker (which swaps) and
the trained predictor. **No new re-ID mechanism in this run.**

## Method
1. **Cost-of-swap (the headline number).** On two-tank episodes with real crossings, run N-step
   crutch-honest rollouts under two identity conditions: (a) the **real swapping tracker** identity, (b) an
   **identity-oracle** (eval-only, never swaps). Compare per-entity rollout prediction error (both tanks +
   shells) as a function of horizon N and specifically in a ±window around each crossing. The gap = the
   cost of swapping.
2. **Decompose the gap:**
   - **Label-invariance probe (architectural):** permute the two tank slot labels at the predictor input
     and check the predicted **scene** (the set of future positions) is unchanged. Report whether scene
     prediction is permutation-equivariant. If yes → swaps cost ~0 for scene prediction *by construction*.
     If no → name the non-equivariant component (e.g. action hard-routed to a fixed slot index, slot-index-
     dependent params) — that's a fixable design issue, not a perception one.
   - **Action-routing cost:** isolate the error attributable to the action being applied to the wrong tank
     during a swap window — player-tank prediction error in swap windows vs matched non-swap windows. This
     is the real, narrow cost.
3. **Transience / recovery.** After the tanks separate, can a **soft** agency belief re-anchor the player
   identity, and within how many frames? Report time-to-recover and residual error after recovery.
   (Contrast build-2's *hard, stable-but-66%-wrong* commit — the redundancy approach keeps a belief, it
   does not commit.)
4. **The human-relevant bar.** Report whether the swap-induced error is **small + transient + recovers**
   (tolerable, like human multi-object tracking) or **large + persistent** (load-bearing).

## Decision (pre-registered)
- **Swap cost small/transient, concentrated in action-routing, recovers** ⇒ identity-swap does NOT prevent
  playing. The in-thesis solve is **REDUNDANCY**, greenlit as the next build: soft probabilistic identity
  (P(slot = player), no hard commit; action routed by the belief) + confirmed label-invariant scene
  prediction + agency-driven post-crossing recovery. **No appearance embeddings, no per-game value cue.**
- **Swap cost large/persistent** (scene prediction itself degrades, or action-routing error compounds and
  doesn't recover) ⇒ identity is load-bearing ⇒ appearance re-ID / heading-state is genuinely needed; then
  the scope-expansion decision is real.

## Do NOT
- Do NOT optimize re-ID accuracy — measure **prediction cost**. (Banked lesson: validate the quantity the
  consumer eats; the consumer here is the rollout, not the label.)
- Oracle identity is **eval-only** (for the swap-vs-oracle gap) — never fed to the model.
- Per-entity, per-crossing distributions + horizon sweep + ±crossing windows — not pooled means.
- No new re-ID / appearance mechanism in this run; this gates whether one is even needed.

## Persist
`results/combat_swap_cost.npz`: swap-vs-oracle rollout error per entity / horizon / crossing-window; the
label-invariance probe result; the action-routing cost; recovery time + residual. Write a verdict block
into `SEED_ROBUSTNESS_REPORT.md`, `LEDGER.md`, `PHASE3_COMBAT_PLAN.md`, and memory.

## Transferable result
A measured answer to whether transient identity ambiguity is a real blocker or a tolerable, recoverable
cost — turning "re-ID failed the 75% bar" into "here is what a swap actually costs the world model." If
tolerable, it greenlights an in-thesis **redundancy** architecture (soft identity + label-invariant
prediction + agency recovery) that scales to the many-object / concurrent-phenomena regime far better than
per-object appearance re-ID — solving, on the clean 2-tank case, the problem that will otherwise recur
harder as input complexity grows.
