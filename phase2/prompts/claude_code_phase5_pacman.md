# Claude Code — PHASE 5: Pac-Man (value-based selection under competition, in a maze)

**Role split:** this is the spec. Implement in a new `phase5/` on the **unified multi-game engine** — Pac-Man is
added as another game, only the sim + action set + reward game-specific. Backward-compat (Breakout / Pong /
Combat / Space Invaders still pass on the shared path) is a hard gate.

## Why Pac-Man, and what it FORCES
Each game on the ladder has forced one durable, general capability the simpler games did not demand. Pac-Man
forces **value-based attention selection under GENUINE competition, in a maze, with dynamic role-reversal** ---
precisely the regime Space Invaders could not supply:
- **Competition:** four ghosts of differential, time-varying threat compete for a scarce slot budget. On SI the
  threat was low-cardinality and near-static, so combining surprise×objective was *selection-neutral* (74/76/75)
  and recruitment was a proxy. Pac-Man is where those propped-up claims can become real --- or fail honestly.
- **Maze topology:** "near" is graph distance, not Euclidean --- a ghost two tiles away behind a wall is not a
  threat. A geometric planner would need a hand-coded maze graph; our **reward-grounded, model-based**
  objective gets this for free (roll the world model, which respects corridors, and score reward).
- **Role-reversal:** a power-pellet flips ghosts threat→prey. This is the exact case the counterfactual-reward
  objective was designed for (a frightened ghost, rolled forward, yields $+200$ if eaten = target, not $-$life
  = threat) --- no mode-logic, no new mechanism.

**Thesis to prove:** the perception → world-model → multi-channel-value → counterfactual-objective → policy
stack, ported *unchanged*, handles Pac-Man's maze, competition, and role-reversal --- capabilities a geometric
planner would need hand-coded maze-graph + ghost-mode logic for. That is the generalization payoff and the
all-five-games proof.

## GOVERNING RULES (unchanged, and now load-bearing)
- **Perception-only:** every model input is a perception output; only sim/action/reward are game-specific. Test:
  "would it run with `g.info()` deleted?"
- **One code path, all 5 games:** Pac-Man must run on the same engine; do not fork a Pac-Man-specific model.
  Re-run the prior four games as a regression after each change.
- **No hand constants / transferable:** horizons, thresholds, channel count derived/measured, asserted in the
  report.

## The field/slot hybrid on Pac-Man (the representation)
Mirror the SI hybrid at larger scale: the ~240 **pellets are the FIELD** (an occupancy/gist map, never 240
slots); the **4 ghosts + Pac-Man are SLOTS** (few, high-value, goal-foveated); **power-pellets** are a small set
of special high-value field/slot cells. This is the same "foveate the few task-relevant entities, see the rest
as gist" capability SI forced --- now stress-tested by real competition among the slotted ghosts.

## Gated build --- cheapest-first, stop at the first red.

**P5.0 --- Port perception + world model; BFO scorecard (the foundation).**
Bring Pac-Man onto the engine: proposer detections + M1 channels + field gist (pellets), foveal-role slots
(Pac-Man, 4 ghosts, power-pellets). Train the slot-JEPA world model. The new dynamics challenge is
**maze-constrained movement** --- entities move along corridors, not free 2D.
*PASS iff:* (a) BFO scorecard --- continuants (Pac-Man, ghost positions) decode from the bound latent
(ENCODED); (b) the predictor **respects the maze** --- rolled ghost/Pac-Man trajectories follow corridors and
turn at junctions (beat a free-2D constant-velocity baseline *at junctions*, the Pac-Man analogue of SI's
formation step-down); (c) effector = Pac-Man by agency (action→displacement); (d) backward-compat: the prior
four games still pass.

**P5.1 --- Multi-channel value generality (GATE 7.4, reframed after the SI audit).**
Run the SAME `N`-channel value + reward-decomposition code. Pac-Man reward sources: pellet $+10$, power-pellet
$+50$, ghost-eaten $+200$, fruit, caught $-$.
*PASS iff:* MORE channels populate by reward-source and play/credit improves --- demonstrating the
credit-assignment decomposition is **general**, not SI-fitted.
> **Do NOT claim "emergent disentanglement."** The router is state-independent reward-*value* clustering, and
> Pac-Man's rewards are ALSO sparse temporally-disjoint discrete events (just more magnitudes), so more channels
> populating is multimodal-magnitude clustering --- useful for credit, not disentanglement. A true
> disentanglement claim needs rewards that co-occur/sum into one scalar AND a state/entity-conditioned router
> --- a separate, optional track, not something Pac-Man hands you.

**P5.2 --- Value-based attention selection under competition (where Pac-Man earns its place).**
Re-run the attention cluster in the genuine-competition venue. This is the decisive Pac-Man science.
*PASS iff:*
- **(a) Selection among 4 ghosts:** the counterfactual short-horizon reward objective picks the actually-lethal
  ghost above the SI thin-competition ceiling (report the number; the maze/graph structure is handled by the
  world-model rollout, no maze-graph code).
- **(b) Combining HELPS (the SI-neutral result should now separate):** priority = surprise × objective should
  now beat *either signal alone* --- because with four differential ghosts, disambiguation genuinely needs both.
  This is the test the SI thin competition could not provide.
- **(c) Recruitment as a persistent slot:** a ghost leaving the house / rounding a corner toward Pac-Man becomes
  a *tracked* slot (instantiate → presence on → persists across frames) --- the real recruitment test SI could
  only proxy.
- **(d) Role-reversal (the clincher):** after a power-pellet, the counterfactual-reward objective flips a ghost
  from threat to *target* automatically (its rolled-forward consequence becomes $+200$, not $-$life) --- with no
  mode-logic on the model path.
- **(e) Distractor / return-to-goal:** a transient surprise (a far ghost, a fruit) captures briefly, then
  attention returns to the goal-relevant slot.

**P5.3 --- The controller plays Pac-Man.**
Multi-channel value + counterfactual attention + optimistic AWR policy, action inferred from the per-channel
horizon-truncated advantage, on the perceived state.
*PASS iff:* it plays --- clears pellets, avoids ghosts, uses power-pellets to hunt --- above the random/naive
floor, perception-only, grep-clean (no `g.info()`, no maze-graph, no ghost-mode logic on the deployed path).
Report the honest gap to a scripted reference.

## Prior work / targets
Hybrid Reward Architecture cracked Ms. Pac-Man with a **hand-specified** reward decomposition (van Seijen et
al.) --- our decomposition is *learned*, and our attention is reward-grounded and model-based, so the maze/mode
structure is inherited from the world model rather than coded. That contrast is the paper story.

## Persist
`phase5/` + `PHASE5_REPORT.md` + a Pac-Man BFO scorecard: the port + maze-dynamics validation, the channel
generality, the five attention results (selection / combining-helps / recruitment / role-reversal / distractor),
the controller play + grep-clean, and the all-five-games regression. Update `RESEARCH_PLAN.md`, memory, and the
paper (a Pac-Man Part-III result + a second BFO scorecard). **Headline if it lands:** the same perception-only,
reward-grounded planner that plays Space Invaders plays Pac-Man --- selecting among competing ghosts, recruiting
them as slots, and flipping threat↔prey on a power-pellet --- with no maze-graph and no ghost-mode logic, proving
the attention machinery on the competition SI could not supply.
