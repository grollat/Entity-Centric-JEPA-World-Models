# Claude Code — Win-probability value model `V(s)` + swing `δ_t` (step 1 of the key-moment model)

## What this is, and what it is NOT
Build ONLY the foundation for a self-supervised "key-moment" model: a win-probability value function
`V(s_t)` trained from the terminal win/loss outcome on the existing (frozen) slot-state latent, and the
per-step swing `δ_t = V(s_{t+1}) − V(s_t)` that is the moment-importance signal.

Do **NOT** build hierarchy, segmentation, moment-clustering, or any causal `do(¬m)` replay here. Those are
later rungs, gated on this one passing. `V` is only useful if it is *honest* — predicts the outcome,
doesn't collapse, and its swings land on real pivotal events — so prove that first.

`V` is an **evaluator, not a controller.** Playing = `V` inside an action-selection loop (MPC over the
world-model rollout — `combat_planner.py` already scaffolds this). That coupling is the NEXT rung. State
this so nobody expects this task to output a policy.

## The reframe that defines the loss (replaces the original "rare moments" idea)
"Important = rare" is a biased proxy: it flags rare-but-inconsequential events and misses
common-but-decisive ones (the killing shot is mechanically like any other shot). The correct target is
**outcome-belief swing**: a moment is important if it sharply moved `P(win | history)`. That is the
observational shadow of "if this hadn't happened they might not have won," and it is self-supervised — the
only label is the terminal win/loss, which the game gives for free.

## The representation question is the crux: is the latent Markov? (READ — this drives Step 0)
The Bellman/TD math requires the state to be Markov: the bootstrap `V(s_t) → V(s_{t+1})` is only consistent
if `s_t` is a sufficient statistic for the future. Two facts to hold precisely:

- **A non-Markov state does not blow up TD — it biases it silently.** On-policy TD(0) on an aliased state
  still converges (we are in the safe corner of the deadly triad: on-policy evaluation, frozen features),
  but to a biased fixed point — the best Markov *projection* of the true value. The result is a
  plausible-looking `V` that predicts the coarse outcome yet whose swings land on noise. That is exactly the
  feared Gate-3 failure, and it is invisible unless you test for it. So we measure Markov order FIRST.
- **Two different operations, opposite consequences — do not conflate them:**
  - Adding **history** `s_{t-1}, s_{t-2}, …` *changes the state definition* to a window `W_t=(s_{t-k..t})`.
    This is the textbook POMDP→MDP lift and is Markov-safe **as long as the window is used identically on
    both sides of the TD target** (predict from `W_t`, bootstrap from `W_{t+1}` — never mix window and
    single-frame). The swing stays well-defined: `δ_t = V(W_{t+1}) − V(W_t)` still localizes to t+1.
  - Adding a **rollout** `rollout(s_t)` is a *deterministic function of `s_t`* (the world model is
    autoregressive), so it is **information-neutral** — it cannot change Markov-ness or the TD fixed point.
    It only re-features what is already in `s_t` so a small head can read an occurrent/threat ("predicted
    collision in k steps") linearly. Keep it as a SEPARATE, optional featurization knob, never as the
    Markov fix.

Why this matters for Combat specifically: a win is the ultimate **occurrent**, and the pivotal events
(a shot connecting, a death) are occurrents. Our banked lesson + the VC BFO card say occurrents read
≈chance from a single-frame slot decode (hit-forecast AP +0.06 vs base 0.02). So we *expect* a raw
single-frame Combat state to predict coarse positional advantage but miss the sharp hit-swings — the
rollout-augmented featurization (Step 5) is the pre-registered test of that hypothesis.

---

# PRECISE STEPS (do in order; stop at the first failing gate)

## Step 0 — Measure the Markov order, pick the state window `k` (cheap, uses existing predictor)
Before any value learning, decide the state definition empirically. Using the **existing relational
predictor**, measure 1-step prediction error as a function of input window length `w ∈ {1,2,3,4}` on
decorrelated data, for BOTH Pong and Combat.
- We already know `w=1` is insufficient (the predictor uses `w=2` because velocity is a slot difference →
  the latent is ≥2nd-order non-Markov by design). Find the `w=k` at which error **plateaus**.
- Because `V` is a function of the rolled-out dynamics to terminal, the **dynamics-Markov order is the
  correct proxy for the value-Markov order** — no separate test needed.
- **Output:** the chosen `k` per game (likely 2–3). The V-state is `W_t = (s_{t-k+1..t})` from here on.
- Make `k` a knob and report V-quality vs `k` later (Gate 1), so the Markov-sufficiency claim is measured,
  not assumed.

## Step 0.5 — Data audit (Gate 0): the value model is worthless without this
For BOTH games, define and verify the outcome:
- **Define the terminal label `Y` explicitly.** Pong: first to N points (clean). **Combat: define it now**
  — e.g. first-to-N-hits or first death — and confirm logged episodes actually *terminate* with a decisive
  `Y`. (The current "aim"-policy Combat data is ~42 hits / 884 misses per 100 eps — hits are rare, so
  decisive/close games may be scarce. Check before spending the build.)
- **Report win/loss balance and a game-closeness distribution.** If data is ~all-wins/all-losses or has few
  genuinely-close games, `V` collapses to the base-rate constant and swings vanish → rebalance (balanced
  opponent / self-play) BEFORE trusting anything. Pre-registered abort condition.
- **Log per frame:** the V-state window, the trajectory's terminal `Y`, and (EVAL-ONLY, never fed to `V`)
  the pre-registered ground-truth pivotal events for Gate 3: {hit landed, death, lead change, decisive
  dodge/escape}. Fix this event list NOW (no post-hoc additions).

## Step 1 — Build the value head (frozen encoder, windowed state)
- `V_θ(W_t) = σ(z_t) ∈ [0,1]`, a single scalar win-probability (sigmoid on a logit).
- Input = the `k`-window slot-state from Step 0 (entity slots + velocities already in the window).
- **Encoder FROZEN.** This is a readout, not a representation retrain. (Encoder fine-tune is a later variant,
  not now.)

## Step 2 — De-risk on Pong with Monte-Carlo return regression FIRST (collapse-proof floor)
On Pong (validated slots, clean outcome), the first target is the **realized return**, not a bootstrap:
```
loss = BCE( V_θ(W_t), sg[Y] )          # Y = the trajectory's true terminal outcome (1/0), fully detached
```
- This is the simplest honest value model: target is the true label, fully detached → **no bootstrap, no
  constant-collapse failure mode at all.** It de-risks everything except variance.
- Confirm Gates 1–3 (below) pass on Pong under MC. If they do, the TD/representation pipeline is sound and a
  later Combat failure is attributable, not ambiguous.

## Step 3 — Add the TD(0) bootstrap on Pong (lower variance), with the mandatory stop-grad
Replace the MC target with the TD(0) target:
```
target  y_t = Y                  if W_{t+1} terminal      (true win/loss, 1/0)
        y_t = V_θ̄(W_{t+1})       otherwise                (bootstrap; θ̄ = STOP-GRADIENT / detached)
loss    ℓ_t = BCE( V_θ(W_t), sg[y_t] )
```
- **STOP-GRADIENT ON THE TARGET IS MANDATORY.** The un-detached `(V_θ(W_{t+1}) − V_θ(W_t))²` is globally
  minimized by a CONSTANT `V≡c` — the same degenerate fixed point as constant-attention slot-attention and
  the lazy latent-alignment optimum. The frozen target turns "pull two free things together" (collapse)
  into "regress one thing toward a fixed point anchored at terminal `Y`" (does not collapse). Get this wrong
  and `V` goes flat.
- Gradient is `−δ_t · ∇_θ V_θ(W_t)` with `δ_t = y_t − V_θ(W_t)` (sigmoid+BCE logit-gradient is exactly the
  raw TD error). Gradient flows ONLY through the prediction `V_θ(W_t)`, never the target.
- **Consistency:** predict from `W_t`, bootstrap from `W_{t+1}`, same window definition both sides.
- This is **on-policy evaluation** → stable; it will not diverge. Start TD(0); only if the terminal signal
  propagates back too slowly add a small `λ>0` (TD(λ)/n-step). Confirm Gates 1–3 still pass on Pong.

## Step 4 — Run on Combat, raw `k`-window state (representation attribution)
Apply the proven TD code to Combat's `k`-window VC slot-state. A failure here, given Pong passed, is now
interpretable as **representation insufficiency**, not TD-code error. Report all three gates.

## Step 5 — Combat rollout-augmented featurization variant (the pre-registered occurrent test)
Run a SECOND Combat value head whose input is `W_t` **augmented with a short world-model rollout**
`rollout(s_t)` (a few autoregressive steps), so threat/occurrent features ("predicted shell reaches me in
k") are linearly readable.
- This is **information-neutral** (a function of `s_t`): it cannot break the TD fixed point — log this
  explicitly so it is not mistaken for a Markov fix.
- **Pre-registered prediction:** raw (Step 4) decodes coarse positional advantage but Gate-3 swings miss the
  hit-events; rollout-augmented (Step 5) recovers them. If raw FAILS and augmented PASSES, you have
  localized the gap to single-frame occurrent-blindness, exactly as the BFO card predicted. Report the
  raw-vs-augmented Gate-3 comparison as the headline Combat result.

---

# GATES (pre-committed; stop at the first failure)

## Gate 1 — `V` predicts the outcome above chance AND sharpens honestly (clock-hardened)
- `V_θ(W_t)` predicts true `Y` above the base-rate baseline: report **AUC and calibration vs the trivial
  "always predict base rate."**
- **Clock-confound guard (REQUIRED):** "sharpens toward the end" is trivially satisfiable by any
  time-correlated feature. So instead/also report **AUC at *matched* game-time `t`** (does `V` discriminate
  eventual winners from losers at fixed t?), and check sharpening is **steeper in decisive games than in
  close ones.** A monotonic `V`-vs-time curve alone does NOT pass.
- Report V-quality vs window `k` (the Markov-sufficiency measurement from Step 0).

## Gate 2 — `V` is not collapsed (stop-grad / balance sanity)
- `V` must have meaningful **variance across states**; report `std(V)` on a decorrelated state sample. Near-
  zero std = collapse = stop-grad or data-balance is wrong. Cheap guard against the degenerate fixed point.

## Gate 3 — DECISIVE: the largest swings land on pre-registered pivotal events
Compute `δ_t = V_θ(W_{t+1}) − V_θ(W_t)`. Take the top-k largest-`|δ|` timesteps (both signs — your hit ↑,
getting hit ↓).
- **Quantitative:** precision/recall of high-`|δ|` timesteps against the EVAL-ONLY ground-truth event list
  (Step 0.5), **with a ±w-frame match window** (a single spike can sit one step off the labeled frame), vs a
  random-timestep baseline.
- **Qualitative:** overlay `δ` on replays; eyeball whether spikes are where a human would point.
- **PASS** = high-`|δ|` moments align with real pivotal events well above the random baseline. **FAIL** =
  swings land on noise → `V` is dishonest or the state doesn't carry decision-relevant info; the
  Pong-vs-Combat and raw-vs-rollout splits tell you which, BEFORE any segmentation.

---

# Report — `WINPROB_VALUE_MODEL_REPORT.md`
- **Verdict** PASS/PARTIAL/FAIL + the failing gate.
- **Step 0:** measured Markov order (predictor error vs `w`) and the chosen `k`, per game.
- **Step 0.5:** win/loss balance + game-closeness distribution; the Combat win-condition you defined; the
  pre-registered pivotal-event list.
- **Pong (MC then TD) vs Combat (raw vs rollout-augmented)** side by side — so a Combat failure is
  attributable to representation vs TD-code.
- **Gate 1:** AUC/calibration vs base rate; AUC at matched game-time; decisive-vs-close sharpening; V-vs-`k`.
- **Gate 2:** `std(V)` (collapse check).
- **Gate 3:** high-`|δ|` vs ground-truth-event precision/recall (±window) vs random baseline; annotated
  replay frames.
- Confirm in text: **stop-gradient is on the target**, loss is **BCE**, state window is **used consistently**
  on both sides, and this is **on-policy evaluation**.

# Caveats to record (don't claim more than measured)
- **Policy-dependence:** `V = P(win | s_t, π_data)`, not absolute. State the conditioning; flag that planning
  with `V` under a different deploy policy is a train/deploy distribution mismatch (the evaluator→planner
  handoff).
- **Correlation ≠ causation:** swing measures informativeness about the outcome, not causal necessity. A
  moment can swing `V` by *revealing* a latent advantage, not *creating* it. The deterministic sim affords
  the `do(¬m)` replay check — note it as the NEXT-step validation, do not run it here.
- **Markov sufficiency:** if `V` predicts poorly even at the plateau `k`, a missing-context state (reload
  cooldown spanning frames) is the suspect → try a longer window / recurrent `V` before blaming the TD code.

# Out of scope (do NOT do here)
- No segmentation into multi-frame "moments", no clustering of swing-bursts, no hierarchy/options/boundaries.
- No causal `do(¬m)` replay.
- No slot-encoder retrain (value head only).
- No fix to the Combat binding/identity blocker — this runs on whatever slot-state exists (which is exactly
  why the Pong de-risk + the raw-vs-rollout attribution matter).

# Why this is the right first build (one line)
The swing `δ_t` is both the TD learning signal and the moment-importance signal; everything hierarchical is
a readout on it — so prove `V` is honest (predicts, doesn't collapse, swings land on real pivots) on a
Markov-correct state, de-risked on Pong, then on Combat raw-vs-rollout, before building any moment structure.
