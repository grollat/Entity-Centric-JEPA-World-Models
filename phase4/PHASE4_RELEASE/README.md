# PHASE 4 — Space Invaders — CLOSE-OUT RELEASE

Self-contained snapshot that closes Phase 4. **Headline: a fully-learned, PERCEPTION-ONLY Space Invaders player at
~71% win (held-out)** — no game-specific code on the model path beyond the action set and the reward. The forced
capability of this rung — **goal-directed foveal attention over a field** (humans never represent 40 invaders; they
foveate the 1–2 task-relevant ones and see the rest as gist) — is realized end to end, and the controller's action
is inferred from a **learned multi-channel value** that self-organizes into emergent progress/threat channels.

## Architecture (the closed pipeline — `code/` + `checkpoints/`)
Each frame, perception-only:

```
 sensory frame ─► PERCEPTION ─► WORLD MODEL ─► VALUE ─────────────► POLICY ─► action
   (Renderer)     proposer      EntityJEPA     perceived V (0.91)    AWR π∝e^{A/λ}
                  + M1 chans     foveal-role    multi-channel V_1..N   act-biased,
                  + gist         slots (bind)   (progress/threat)      no laziness
```

| stage | file | checkpoint | what it does |
|---|---|---|---|
| perception | `si_perceived_value.perceive`, `si_frontend` | `proposer_si.pt` | proposer detections (jittery pos + assoc-velocity + appearance) + M1 opponency + field gist — **perception-only** |
| world model | `si_world.py`, `si_world_eval.py` | `entity_jepa_si.pt` | EntityJEPA: `bind_cond(obs,pos,present)` → foveal-role slot latents (ship/bomb/bullet/4-aliens); `predictor` rolls latents |
| perceived value | `si_perceived_value.py`, `si_attention.py` | `si_perceived_value.pt`, `si_attnvalue.pt` | win-prob V(s) with attention bottleneck; AUC 0.91 (MC; TD collapses) |
| multi-channel value | `si_multichannel.py` | `si_multichannel.pt`, `si_mc_value.pt` | N learned value channels + reward-decomposition (mixture-of-reward-experts); emergent progress/threat |
| policy | `si_policy.py` | `si_mc_policy.pt`, `si_policy.pt` | AWR policy on the perceived wide state; action inferred from the per-channel horizon-truncated advantage |
| objective / attention | `si_cf_perceived.py`, `si_counterfactual.py` | — | counterfactual-reward saliency (threat selection 81% perceived) |
| scorecard / viz | `si_bfo.py`, `si_mc_gif.py`, `si_policy_gif.py`, `make_planner_figures.py` | — | BFO scorecard, play GIFs, paper figures |

**External deps (shared infra, not duplicated here):** the sim `phase2/sim/space_invaders.py` (+ `Renderer`), the
phase-0 proposer/M1 modules. The `code/` files import them by the usual `sys.path` inserts to `phase0`/`phase2`.

> `code/` is an **archival snapshot** of the architecture source (the canonical, runnable copies live in `phase4/`;
> the `sys.path` inserts resolve against `phase4/`). To reproduce, run the `phase4/*.py` entry points below.

## Results
**BFO scorecard** (`BFO_SCORECARD_SI.md`) — continuants decoded from the world-model latent, occurrents forecast by
the value channels:
- CONTINUANTS (position, decode-from-latent): ship 1.4px/R²0.99 · alien 1.4px/R²1.00 · bomb 4.2px/R²0.89 · bullet 4.9px/R²0.91 — all ✓ ENCODED.
- OCCURRENTS (forecast, not single-frame decode): alien_destroyed AUC **0.92** (base 0.34) · player_hit AUC **0.79** (base 0.03).
- ROLE: effector = ship, action→displacement R²0.99.

**Controller** (held-out, 3 seeds; `figures/awr_winrate.png`):

| policy | WON | fire% | aliens-cleared | got-hit |
|---|---|---|---|---|
| one-step AWR (scalar value) | 0% | 14% | ~0 | 92% |
| random | 35% | 25% | — | 60% |
| BC-balanced | 67% | 16% | — | 33% |
| **multi-channel (this work)** | **~71%** | **~59%** | **22.8/24** | **~19%** |
| oracle-attention | 95% | — | — | — |
| geometric (hand intercept+dodge) | 100% | 3% | 24/24 | 0% |

**Figures** (`figures/`, png+pdf, every value in `figures/NUMBERS.txt`): pipeline schematic; perceived-vs-oracle value
ROC (0.93/0.85); value attention; counterfactual threat-selection bars; multi-channel routing (μ=[+1,−7.98,−7.9,+1],
ρ 0.50/0.00); channel→entity correlations (progress·#aliens +0.35, threat·bombdist +0.10); win-rate bars;
**firing-credit vs horizon** (≈0 at H=1 — the scalar-value failure — → +0.086 at the measured fire→kill horizon 16);
play filmstrip.

**Media** (`media/`): `si_multichannel_play.{gif,mp4}` — the closed player winning, overlaid with latent-decoded slot
positions, the fovea (cyan target / red threat), and the live progress/threat value channels. Also `si_policy_play`
(the GATE-4 pre-multi-channel failure, for contrast) and `space_invaders_play` (geometric reference).

## Reproduce (from repo root, `PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python`)
- controller train+bench (3 seeds): `phase4/si_multichannel.py policy`
- specialization probe (GATE 7.0): `phase4/si_multichannel.py`
- BFO scorecard: `phase4/si_bfo.py`
- figures + NUMBERS: `phase4/make_planner_figures.py`
- play GIF: `phase4/si_mc_gif.py`

## Honest negatives banked (see `reports/`)
- **Value-equivalent rollout NOT demonstrated on SI** (`VALUE_EQUIVALENT_ROLLOUT.md`): SI's determinism makes the
  outcome statically inferable — the isolation experiment showed the win was representation, not learned forward
  dynamics. That agenda belongs on a non-deterministic game (Combat), not SI.
- **The perception-only controller's true wall was value-CREDIT, not perception** (`GATE45_...md` + correction): the
  one-step scalar advantage can't credit a delayed/parallel action (FIRE); the multi-channel horizon-truncated
  advantage fixed it. A residual perceived-velocity limit (fast-bomb association) exists but was not binding.
- **GATE 2/3 attention caveats** accepted for this controller (selection-neutral value-attention; masked-motion ε).

## Cross-game non-regression (the architecture plays ALL FOUR games)
`code/nonreg_allgames.py` → `NONREG_ALLGAMES.md` + `media/nonreg/*.gif`. Same value+policy code on every game; only
the action set and reward differ. Generic entity-slot state **with an orientation channel** (effector heading +
per-slot relative bearing — general, inert for the lateral games, load-bearing in Combat).

| game | learned WIN% | random | occurrent+ AUC | occurrent− AUC | note |
|---|---|---|---|---|---|
| pong | **100%** | 0% | — (no +reward) | 1.00 | learns pure defence (unbeatable opponent) |
| breakout | **100%** | 12% | 0.99 | 1.00 | self-organizes a **4-valued** reward decomposition (μ=[7,4,1,−1]) |
| combat | **58%** | 25% | 0.86 | 0.95 | recovered 8%→58% by adding orientation to the state |
| space_invaders | **75%** | 28% | 0.87 | 0.99 | matches the dedicated controller |

**Every game clears the random floor.** The value/reward-decomposition generalizes cleanly everywhere (channels
forecast reward events at 0.86–1.00). Combat's first failure (8% < random) was a **state-completeness gap** — the
generic state lacked the heading its aiming needed — fixed by the orientation channel with **no regression** on the
lateral games. Residual Combat gap = leading a moving opponent (the forward-dynamics thread, deferred to Combat), not
orientation. ⇒ the earlier Combat miss was a wiring omission, not an architectural limit.

## → PHASE 5 (PacMan) handoff
The multi-channel decomposition is the natural bridge. **7.0 on SI is a LOW bar** (two-valued, temporally-disjoint
reward → clustering a bimodal scalar, not emergent disentanglement). The real test — **GATE 7.4** — is PacMan, where
reward sources arrive **simultaneously fused** in one number (eat a pellet while closing on a ghost in the same
step): run the SAME N-channel code and check that MORE channels populate with distinct, interpretable specialization
(pellets / ghosts / power-pellet-mode / fruit). That is where "learned reward decomposition" earns the claim.
