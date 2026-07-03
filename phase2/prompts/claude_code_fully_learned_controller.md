# Claude Code — Fully-learned, perception-only controller with surprise+objective attention (gated build)

## Goal
A controller that is **fully learned end-to-end and sees only through perception**: perception produces
slots/field/pose, attention recruits and selects slots from **surprise + counterfactual-reward objective**,
and the **action is inferred from the value model — no geometric rule anywhere.** Build it as a sequence of
**intermediate gates**; each isolates ONE change, cheapest-first; **stop at the first failing gate and
re-diagnose** (do not proceed past a red gate).

## GOVERNING RULE — the perception-only invariant
The model may see ONLY through the perception layer: bound **slots** (position, identity, presence,
appearance/velocity-from-the-window), the **field/gist** (occupancy), the **orientation/pose head**. Every
input to value/attention/policy/world-model comes from those. **Forbidden in the model path:** `g.info()` /
true positions; sim config (`base_speed`, `speedup`, `dir`, `bomb_speed`, …); oracle entity lists/types;
geometric rules on true state (`shoot_target`, `dodge_target`, analytic intercept / time-to-impact, "close
approach"). **Permitted game-specific:** the sim, the action set, the **reward** — nothing else. Test every
gate: *if `g.info()` were deleted, would it still run on perception alone?*

## Already GREEN (foundation — do not redo) and banked NEGATIVES
- ✓ Perceived value holds: $V$ AUC **0.91** on perceived inputs (proposer detections + perceived
  velocity/appearance + M1 field gist), matching oracle. The perception-only direction is viable.
- ✓ Surprise signal: unexplained-motion $\varepsilon$ marks the unmodeled entity **4×** (bound vs unbound),
  selects it 84% at the detection level. (Bottom-up half works.)
- ✗ Decoder-reconstruction $\varepsilon$ is too coarse (use unexplained-motion $\varepsilon$).
- ✗ Surprise alone can't select the right entity (bomb is the peak 49% — bullet/trailing aliens also
  isolated movers). ✗ Long-horizon win-prob $V$ has no per-entity saliency (value-attention picked the threat
  **1%** — with 3 lives no single bomb is win-decisive). ⇒ the objective must be **short-horizon
  counterfactual reward**, below.
- ✗ TD collapsed on perceived inputs (std 0.05). Mostly moot now (the objective is a rollout, not a TD value);
  keep $V$ on **MC**; target-net TD only if a learned short-horizon value is later needed.

## The mechanism (concise — full rationale banked in prior prompt versions)
**Priority map over the perceived field = surprise $\varepsilon$ (bottom-up) × counterfactual-reward saliency
(top-down).** Foveate the peak → **update** an existing slot or **recruit** a new one (variable-count binder +
presence; parvo fovea for the high-res bind), evidence-gated (no phantom slots) and budget-bounded (the field
carries the bulk).
**Objective = per-entity COUNTERFACTUAL short-horizon REWARD impact (reward-defined, never geometric).** Roll
the world model $k$ frames; $\text{sal}(e)=R(\text{act on }e)-R(\text{ignore }e)$ on the game's *intermediate*
reward (score/life, denser than terminal). **Roll under the consequence-of-IGNORING (default/passive), NEVER
the reward-optimal policy** (optimal already dodges everything → saliency vanishes, circular). $\ge 2$ paths
per entity (act-vs-ignore); conservative/worst-case for threats (a missed threat $\gg$ a wasted glance — and
the source of "almost-hit still flags," via expected reward under rollout uncertainty, no hand-set $\sigma$).
Correct where geometry is wrong (a post-power-pellet PacMan ghost flips threat→target automatically).
**Action = AWR policy** (below); **distractor resistance** = transient surprise, persistent objective, IOR.

## THE TRAP (Phase-3 — for the policy gate)
"Action = argmax-V over a rollout" is the **pessimistic vmpc that froze and lost 0**. The policy MUST be
optimistic: advantage-weighted regression, $\pi$ pulled toward high-advantage actions $\propto\exp(A/\beta)$,
**act-biased + commitment, NO laziness/deadband**. Validate it ACTS, not just scores.

---

## INTERMEDIATE GATES (build in order; stop at the first red)

**GATE 1 — counterfactual-reward saliency selects the threat (objective half, isolated).**
Build only the per-entity counterfactual short-horizon reward impact (consequence-of-ignoring rollout, k
frames, conservative threats). No surprise, no recruitment yet — isolate the objective.
*PASS iff:* it ranks the task-relevant entity (the threat bomb) as top-saliency **well above** surprise-alone
(49%) and value-attention (1%) — toward the geometric reference (~100%); and it's perception-only (rollout on
perceived slots, reward only). *If red:* check the reward density (use intermediate score/life, not terminal),
the rollout horizon $k$, and that you rolled the **ignore** path not the optimal one.

- **✅ GATE 1 idea-check PASSED (2026-06-28):** $\text{sal}(e)$ selects the lethal threat **79%** (vs surprise
  49%, value-attention 1%, geometric ~100%). The 3-lives problem that killed value-attention doesn't touch
  this — acting-vs-ignoring a bomb costs a life *in the rollout*, so the threat is unmissable. Two harness
  fixes: an **exposed-ship data regime** (the dodging controller hides all threats) and a **horizon matching a
  bomb's fall time**.
- **⏭️ GATE 1 perceived sub-gate (the actual perception-only step) — IMPLEMENT THIS NEXT.** Take the
  idea-check (`si_counterfactual.py`) and remove its two remaining scaffolds: the **rollout engine** (true-sim
  `deepcopy` → roll the **world-model predictor** on bound slots, `si_world` + the `si_world_eval` readout) and
  the **reward** (true score/lives → a reward scored on the world model's **decoded** positions). Concrete
  recipe that should work:
  - **Saliency:** `sal(e) = max_act R(act on e) − R(ignore=NOOP)`, computed on the **{ship, e}-isolated** scene
    via the **present-mask** (zero every slot but ship + e; the model's learned $e_\varnothing$ handles
    absent). Bind two consecutive stride-frames to seed the predictor window, roll `ROLLK≈12` stride-steps
    (≈36 frames ≈ a bomb's fall) under each of `{NOOP, LEFT, RIGHT}`, decode positions each step with the
    linear readout.
  - **Reward = SOFT collision** on decoded positions: $R=-\text{LIFE\_PEN}\cdot\exp(-d_{\min}^2/2\sigma^2)$,
    $d_{\min}=\min_k\lVert \text{ship}_k-e_k\rVert$ over the roll, $\sigma\approx7$px (84-space). Soft is the
    point — an *almost*-hit still drops reward, so the precision cap is **OK by design** (occurrents validate
    by rollout, not single-frame decode; the bomb need only come NEAR). Under NOOP a real threat's $d_{\min}$
    is small (big penalty); under LEFT/RIGHT the ship slides away ($d_{\min}$ grows) → high `sal`.
  - **Run two seed variants to localize any gap (change one variable at a time):** **A = oracle seed**
    (binding seeded from role positions — isolates the *world-model-rollout* variable alone); **B = perceived
    seed** (binding seeded from the **proposer's detections** with perception-only role assignment from
    position + perceived velocity — the full perception-only path). Eval on EXPOSED-ship (non-dodging) frames
    where a passive-lethal bomb exists; metric = top-saliency slot's **decoded** position matches the lethal
    bomb. A≈79 & B≪A ⇒ binding/perception is the gap; A≪79 ⇒ the world-model rollout is.
  - ***PASS bar:* clear the surprise baseline (49%) and degrade gracefully toward 79%; do NOT demand the
    true-sim 79% exactly.** Key diagnostic to print: does the predicted collision still drop reward when the
    bomb is near-but-not-exactly on the ship (soft term working)?

**GATE 1.5 — value-equivalent direct-horizon prediction (the "imprecise path, precise hit" rollout). UPSTREAM
of GATE 1's saliency and the GATE 3.5 predictive-ε — do this FIRST of the remaining work.**

*Why (diagnosis, 2026-06-29).* The autoregressive rollout is the precision wall: genuine predictive ε grows
~1px/frame on a ~7px per-step floor, so the world-model bomb prediction is **worse than assuming the bomb is
stationary until ~24 frames** (horizon sweep: drop −165%@3f, −42%@12f, +22%@24f). Composing next-frames to reach
a reward event inherits all the upstream drift. But a human imagining a shell hitting a target predicts an
*imprecise path yet the correct hit* — i.e. is accurate about the **decision-relevant consequence**, vague
about the path. That is **value-equivalent / value-aware model learning** (MuZero lineage): train the model so
*reward / value-change* is right, not so observations/trajectories are.

*The architectural change — jump, don't compose.* Reweighting the next-frame loss ALONE cannot create anchor
precision: a forward rollout has no backward influence from a future anchor. So add **direct multi-horizon
heads** that predict the consequential future *directly* from the current bound state, and value-weight them:
- **Head:** $h(\mathbf{z}_t, e, a, T) \rightarrow \Delta V_T$ — from the bound slot latent of entity $e$ and an
  action $a$ (act vs ignore), predict the **value-change at horizon $T$ directly** (a small set of horizons
  $T$, tied to MEASURED event timescales — fractions of the measured bomb-lifetime 58, not hand-picked). The
  head reads the **same entity-centric latent the dynamics model uses** (NOT a separate value net) so it
  inherits the imperfect physics — this is what makes it "imprecise physics → precise event," not model-free.
- **Target:** realized $\Delta V_T$ = stop-grad perceived-$V$ change over the window (and/or the binary reward
  event — life-lost / alien-cleared — in $[t, t+T]$).
- **Value-weighted loss:** $w = 1 + \lambda|\Delta V_T|$ (NOT $|\Delta V_T|$ — keep a base term so the latent
  stays grounded; $\lambda$ **derived** so high-$|\Delta V|$ frames get a target share of the loss mass, not
  hand-set). Stop-grad value as the weight source (no self-gaming). This operationalizes the banked BFO
  insight: events are rare and far from the entity most frames → weight the anchor moments.
- **Keep** the base dynamics/recon term (so the model still learns physics + the path is interpolatable
  between current state and the predicted anchor — used only if intermediate reasoning is needed).

*Re-plumb GATE 1 saliency onto it:* $\text{sal}(e) = \max_a h(\mathbf z,e,a,T) - h(\mathbf z,e,\text{ignore},T)$
— read the predicted value-change **directly**, dropping the decoded-position soft-collision. Trajectory
precision leaves the critical path → the precision wall dissolves (consistent with the standing "precision
wasn't the wall" reframe).

*Decisive experiment (the anchor test — must distinguish three things):*
- **(a) Beats the rollout, earlier.** Event-prediction accuracy (AUC/calibration for "hit/score within $T$")
  of the direct head **vs the autoregressive rollout** (current soft-collision), as a function of $T$. PASS =
  the direct head is accurate at the short/mid horizons where the rollout flatlines (<24f).
- **(b) Precise hit without precise path.** Restrict to frames where the rollout's decoded position error is
  large (> the measured floor): does the direct head still call the event right? That is the "imprecise path,
  precise hit" claim, measured.
- **(c) NOT model-free collapse.** Compare the **entity-centric** head (reads the per-entity slot latent) to a
  **global control** head (reads only global/value features, no per-entity slot). The entity-centric head must
  WIN — else it's a value function, not a physics-grounded world model.
- **(d)** Re-run GATE 1 threat-selection on the re-plumbed saliency, **per game stage** (early/mid/late) — hold
  ≥ the 79/81% band, and crucially NOT degrade at short horizons.

*PASS iff:* (a) direct head beats the autoregressive rollout at event prediction and is accurate before ~24f;
(b) it predicts events even where the path is imprecise; (c) entity-centric ≫ global control; (d) re-plumbed
GATE 1 holds per stage — all perception-only, $\lambda$ and horizons derived not hand-set.

**GATE 2 — priority map (surprise × objective) selects AND recruits.**
Combine $\varepsilon$ × the Gate-1 saliency into one priority map over the perceived field; foveate the peak;
recruit a new slot if the peak is unbound (variable-count binder + presence; parvo fovea bind), evidence-gated
+ budget-bounded.
*PASS iff:* (a) **recruitment** — an entity that was NOT a slot becomes one when it's the priority peak;
(b) **selection** — the combined priority picks the threat, and combining **does not hurt** (resolve the
earlier 84→55 regression); (c) no phantom slots (evidence gate), budget respected.

> **⚠️ AUDIT of the first GATE 2 cut (`si_gate2.py`, 2026-06-28) — mechanism PASS, two claims corrected:**
> - **Selection is NEUTRAL, not synergistic.** Same-run: surprise 74% / saliency 76% / priority 75%. Priority
>   ≤ saliency-alone; do NOT claim "combining helps / ≥ both" (the code's `-0.02·tot` slack masked priority <
>   saliency). The honest result: the value-attention 84→55 *regression is resolved* (a real objective no
>   longer drags selection down) — combining neither helps nor hurts. The priority map earns its keep via
>   **recruitment + distractor suppression**, NOT better selection. Drop "helps"; the bar is "does not hurt."
> - **Recruitment must be the MECHANISM, not a proxy.** The first cut scored `recruit = selection ∧ surprise>0`
>   (≈ the selection rate) and hand-forced the bomb unbound (`fpres[1]=fpres[2]=0`). That is NOT recruitment.
>   The real test: the priority peak has **no bound slot within τ** → the variable-count binder **instantiates a
>   new slot** (presence head turns ON) → and that slot **persists and is tracked by the world model across the
>   next frames** (decode its position for ≥N steps). Report instantiation rate, presence-on, and persistence —
>   not "selection landed on a surprising detection."
> - **Perception-only debt (defer to GATE 5 grep-clean, but log now):** candidate enumeration uses
>   `cf.candidates(g)`=`g.info()` (oracle list; perceived seeds but oracle SET) and the surprise tracked-set
>   uses oracle `w._slots(g)`. Replace both with the **proposer detection set** + the **actual bound-slot set**
>   so the priority map runs perception-only.

*IMPLEMENT (recipe that should work):*
- **Two-stage priority (cheap + biological): bottom-up surprise PROPOSES, top-down objective SCORES.** The
  Gate-1 saliency is $O(\text{candidates}\times\text{rollouts})$ — do NOT evaluate it everywhere. Use the
  unexplained-motion $\varepsilon$ map (already built: marks unmodeled 4×, selects 84%) to pick the **top-few
  surprise peaks + the currently-bound slots** as candidates, then score only those with the Gate-1
  counterfactual-reward saliency. Priority $= \varepsilon_{\text{novelty}} \times \text{sal}_{\text{objective}}$
  (multiplicative = "surprising AND consequential"); report additive as an ablation if multiplicative
  under-selects.
- **Two mechanisms, not one (per the user's framing):** **recruitment** is driven by **surprise** (an
  unmodeled mover with no nearby slot → bind a NEW slot via the variable-count binder + presence head, parvo
  fovea for the high-res read); **selection/foveation** among *bound* slots is driven by the **objective**
  (foveate the max-saliency slot). The priority map is where they meet.
- **Recruitment gate:** recruit iff (peak has no bound slot within $\tau$px) AND (proposer presence > thresh =
  evidence-gated, no hallucinated slots) AND (slot budget not exceeded; else evict the lowest-priority slot).
  This is the mechanism the GIF/oracle-fovea audit demanded — "something that wasn't a slot becomes a slot when
  focused on."
- **Resolve the 84→55 regression decisively:** the prior regression came from combining surprise with the
  *diffuse* win-prob value-attention (1%). The objective term is now a real threat signal (perceived 81%), so
  combined selection should be **≥ max(surprise-alone 84%, objective-alone 81%)** — print all three side by
  side; combining must not drag selection below either component.

**GATE 3 — distractor resistance / return-to-goal.**
Add transient-surprise decay + inhibition-of-return (surprise perturbs, objective is the steady-state driver).
*PASS iff:* an injected **irrelevant** surprise (high $\varepsilon$, ~zero counterfactual reward) captures the
fovea **briefly then attention returns** to the goal-relevant slot; the irrelevant entity is not held and not
persistently recruited. (Low-stakes in SI; the real stress-test is Section-2/real — but the mechanism gates
here.)

> **⚠️ AUDIT of the first GATE 3 cut (`si_gate3.py`, 2026-06-28) — design OK, validation rigged. Redo with:**
> - **Fix the constants from a principle, then SWEEP the distractor.** The first cut set `GAIN=1.4·smax` (forces
>   capture) and `IOR=1.5·smax` (forces dismissal) so 100/100/100 were preordained. Instead: fix
>   boost-gain/IOR/decay ONCE, then sweep distractor surprise strength and show the **regime** where it
>   captures-then-returns AND where it breaks (held too long / never orients). A flat 100% across no variation
>   is a tautology, not a result.
> - **Use a REAL distractor, with NONZERO saliency.** Don't append a synthetic `(sur=5×, sal=0)` row into the
>   arrays — inject a real surprising detection (or a real off-task entity) so surprise and saliency both come
>   from perception. Test a distractor with *small but nonzero* saliency (the hard case), not exactly 0.
> - **RECONCILE the priority function with GATE 2 (architectural blocker).** GATE 2 used **multiplicative**
>   priority (surprise × saliency); GATE 3 needs **additive** (`sal + boost − ior`) or it never orients (the
>   first cut showed the product gives 0% orienting). The integrated loop needs ONE priority function — pick it
>   (likely additive-with-decay) and **re-run GATE 2 selection under it** so the two gates agree.

**GATE 3.5 — RECONCILE the priority function into one, with NO hand-chosen constants, validated across game
stages.** (Blocks GATE 4 — the policy consumes a single priority map.)

The dispute (GATE 2 multiplicative vs GATE 3 additive) dissolves once priority is **regime-switched by whether
the candidate is BOUND** — which is also the "two mechanisms" intuition (surprise recruits, objective selects):
- **Unbound candidate** (no slot yet): you *cannot* compute counterfactual saliency (no slot → no rollout), so
  the only signal is **surprise** $\varepsilon$. Surprise drives **orienting/recruitment**.
- **Bound candidate** (has a slot): you have a saliency estimate, so priority is the **counterfactual
  saliency**. Saliency drives **selection**.
- **The transient/decay/IOR are EMERGENT, not parameters:** foveating an unbound entity **binds** it →
  its motion is now *explained* → its $\varepsilon$ **drops endogenously** next frame (the predictive loop, not
  a decay constant) → it moves into the bound/saliency regime, where if its saliency is ~0 it simply has low
  priority (no negative IOR magnitude needed). Capture-then-return falls out for free: a sudden distractor is
  unbound → high $\varepsilon$ → orient → bind → saliency≈0 **and** $\varepsilon$ now explained → priority
  collapses → attention returns to the high-saliency bomb. **No GAIN, no IOR magnitude, no decay rate.**

**No-hand-constant rule (applies to the whole attention+saliency design — replace every magic number with a
measured or reward-derived quantity, and assert each in the report). TRANSFERABILITY BAR: "measured" is not
enough — a constant measured against `g.info()`/true state is as non-transferable as a hand-set one. Each must
self-calibrate from PERCEPTION, the REWARD, or the model's OWN PREDICTIONS, so the same procedure re-derives on
real video (Mario) with no oracle. The first-cut estimators FAIL this and must be re-grounded:**
- σ — first cut measured vs *true positions* (oracle). Transferable form = the model's OWN positional
  uncertainty (slot predictive variance / bind→predict→bind cycle residual). No ground truth.
- LIFE-vs-point — first cut read `rows×cols/lives` from sim config (oracle structure; Mario has no fixed
  clearable score). Transferable form = the **value drop of a death read from $V$** (or empirical reward-per-
  life from experience).
- horizon — first cut tracked labeled bomb spawn→despawn (oracle entities). Transferable form = a measured
  **reward-event timescale** (surprise-onset→reward-event latency, or rollout-error saturation time).
- ε-floor — first cut (percentile over explained regions) IS transferable, but only with **predictive ε**;
  masked frame-difference ε is swamped by ego-motion/texture on real video (scrolling = global motion).

- **Surprise evidence gate** = calibrated to the **measured $\varepsilon$ noise floor** over already-explained/
  bound regions (e.g. its high percentile), NOT a literal `0.05`. An unbound candidate orients only if its
  $\varepsilon$ exceeds what "explained" pixels produce.
- **Soft-collision width $\sigma$** = the **readout's own decode/rollout position error** (measure it), so
  "near" means within the model's measured uncertainty — NOT a literal `7px`.
- **Life-vs-point scale in the reward** = **derived from the game reward** (e.g. expected remaining score
  enabled by a life), NOT a literal `LIFE_PEN=8`.
- **Rollout horizon** = tie to a measured dynamical timescale (e.g. median frames for a bomb to traverse the
  field), not a literal `K`.
- Cross-regime comparison (unbound $\varepsilon$ vs bound saliency) is resolved by the regime switch + a
  one-fixation orienting **budget**, NOT by scaling one into the other's units.

**Experimental protocol — REAL scenarios, stratified BY GAME STAGE (no synthetic injected distractors):**
- **Stratify every metric by stage:** early (full formation, slow aliens, sparse bombs), mid (partial
  depletion, faster), late/endgame (few fast aliens low on screen, dense bombs). Report selection /
  recruitment / distractor-return **per stage** — the rollout precision and threat density differ sharply, and
  a single pooled number hides where it breaks.
- **Distractors are REAL game entities, not appended rows:** a far bomb that won't reach the ship, a bullet, an
  off-lane alien column — naturally surprising but low (NONZERO) saliency. No `sur=5×, sal=0` injection, no
  hand-set distractor strength; the "sweep" is over the stages and the natural range the game presents.
- **Multi-threat / sustained (late game):** frames with ≥2 incoming bombs — does attention hold the lethal one
  while orienting to a second, and not thrash?
- **Re-validate BOTH gates under the one reconciled rule:** GATE 2 selection (now saliency-driven among bound)
  and GATE 3 capture-then-return (now emergent) must both still pass, per stage, with the constants gone.

*PASS iff:* one priority rule (regime-switched, zero hand constants); GATE 2 + GATE 3 both hold per stage; the
emergent transient is demonstrated (foveation→$\varepsilon$ drop measured, not imposed).

> **⚠️ AUDIT of the first GATE 3.5 cut (`si_gate35.py`, 2026-06-29) — constants real, emergent transient NOT:**
> - **The four measured constants validate** (σ=1.3 / floor=0.095 / LIFE=8 / horizon=58, all computed from
>   data/reward). Keep them.
> - **The "ε drops 65% on binding" is tautological — `surprise_map` is MASKED FRAME-DIFFERENCE, not a predictive
>   residual.** It computes `|frame_t−frame_{t−1}| × (1 − gaussian mask at bound slots)` (`si_recruit.py:51`) —
>   no `predictor`, no `decoder`. So "binding *explains* → ε drops" is really "binding *masks* → ε drops," the
>   drop is governed by an UNELIMINATED hand constant (mask `σ=4`), and 65%/100%-of-frames is automatic. (Also
>   fix the false `si_recruit.py` HEADER docstring claiming `ε = input − decoder(bound slots)`.)
> - **REQUIRED upgrade — predictive ε (this is now load-bearing, not optional):** define surprise as **actual
>   next-frame motion − the slot's WORLD-MODEL-PREDICTED motion** (`ε = Φ_obs − g(ẑ)` per the architecture).
>   Then the binding ε-drop is genuinely emergent — it falls only when the model actually predicts the entity's
>   trajectory — and the mask `σ` constant disappears. This same ε underpins GATE 2 recruitment, so the upgrade
>   fixes both. *PASS for the emergent transient requires predictive ε, not masked motion.*
> - **The reconciliation payoff is still unrun:** the single regime-switched LOOP with GATE 2 selection + GATE 3
>   capture-then-return both re-passing **per stage** under predictive ε is the actual GATE 3.5 deliverable;
>   measuring constants + a masking demo is not it.

**GATE 4 — AWR policy: action inferred from $V$, optimistic (remove the hand-coded action logic + analytic
leading).**
Train $\pi(a\mid s)$ by advantage-weighted regression, $V$ (MC) as critic, world model for $s'$, act-biased,
no laziness.
*PASS iff:* (a) it **acts** — fires%/movement comparable to the geometric controller (NOT the vmpc freeze);
(b) **leading is emergent** — ablate any kinematic helper; the policy still leads (else leading was
scaffolded); (c) it **plays** — win-rate above the dodging/random floor.

**GATE 5 — grep-clean end-to-end + bench.**
Full loop: perceived slots ← priority-map attention (surprise × counterfactual reward) → recruit → AWR policy
→ action.
*PASS iff:* (a) **grep-clean** — no `g.info()`, sim-config, `shoot_target`/`dodge_target`, analytic
intercept/TTI in the deployed model+control path; **including the GATE-2 debt — replace `cf.candidates(g)`
(oracle candidate list) with the proposer detection set and the surprise tracked-set `w._slots(g)` (oracle)
with the actual bound-slot set;** (b) **perceived, not oracle** — inputs trace to perception,
positions **jitter** (perfect tracking is the oracle tell); (c) **benched** vs the geometric (100%) and
oracle-attention (95%) references — report the gap as the honest cost of full learning.

**GATE 6 — transfer (deferred to after SI is grep-clean).**
The *same* perception-only controller, no per-game rule, ported to Combat / the next game.
*PASS iff:* it plays without a new geometric rule — the real proof the scaffolding is gone for good, not just
for SI. (Section-2 also stress-tests distractor-resistance on real/texture-rich input.)

---

## Persist
`phase4/` + `PHASE4_REPORT.md`: each gate's result (pass/red + the number), the grep-clean proof, the
recruitment + distractor + emergent-leading evidence, the end-to-end win-rate vs the two references. Update
`LEDGER.md`, memory, paper §III. Headline if Gates 1–5 land: **perception → surprise×counterfactual-reward
attention → recruited slots → value → action, end to end, no geometric rule** — the last scaffold removed, and
$\varepsilon$ doing double duty (binder read + bottom-up attention).
