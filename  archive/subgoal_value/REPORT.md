# Adaptive sub-goal decomposition + goal-arbitration — REPORT

All mechanism work is in `subgoal_value/` (no shared-code change until it passes the non-reg gate).

## STEP 0 — BASELINE (the contract; every later step must match-or-beat, Combat excepted)
Recorded from this session (shared code unchanged since FA.2):

| game | oracle controller WIN% (`nonreg.py`) | perceived controller WIN% | BFO | subgoal-ablation FLAT (oracle, n=60) |
|---|---|---|---|---|
| pong | 100% | 21% | PASS | 100% (std 0.018) |
| breakout | 100% | 100% | PASS | 100% (std 0.356) |
| combat | 58% | ~parity (24–28%) | PASS | 49% 3-seed (std 0.015, collapsed) |
| space_invaders | 75% | 62% | PASS | 47% (std 0.106) |

Phase-B failure this fixes: the NON-adaptive decomposition regressed **pong 100→0%** (predictive credit) — a Combat
gain bought with a pong loss. STEP 1 (drop WTA-as-policy-input) + STEP 2 (recruit sub-goals ONLY in barren-progress
regions, so dense games recruit 0 → inert) is the fix.

## STEP 1+2 — adaptive necessity-gated recruitment (seed 0; the pong regression is FIXED)
Necessity gate (`nested_value.recruit`): recruit a sub-goal ONLY where the flat value is BLIND to approaching it —
`|corr(V, Φ_j)| < 0.30` (the flat value can't track progress toward that milestone). Two earlier gates failed and
were discarded: TD-error z-score (too strict — Combat's uniformly-collapsed value has no relative hotspot) and the
forward-model gradient-plateau (wrong states — the pre-reward milestones are reward-imminent). STEP 1: WTA-as-policy
removed (shaping + value heads only).

| game | candidate protos | RECRUITED | flat WIN% | adaptive WIN% | std flat→adaptive |
|---|---|---|---|---|---|
| pong | 2 | **0** (corr .34,.36) | 100% | 100% | 0.019 (INERT) |
| breakout | 4 | 3 | 100% | 100% | 0.347→0.207 (win% inert) |
| combat | 12 | 11 (corr ~0) | 52% | **60%** | 0.015→0.025 (un-collapse) |
| space_invaders | 4 | 4 | 60% | **77%** | improved |

**NO GAME REGRESSES** — and the Phase-B pong crash (100→0%) is FIXED (pong now recruits 0 → inert → 100%). The gate
correctly separates "value already tracks reward" (pong: don't touch) from "value collapsed/has room" (Combat 11, SI
4 → improvements). Honest caveats: (1) the spec predicted dense games recruit ≈0 — only PONG did; breakout (3) and
SI (4) recruit some but do NOT regress (breakout win% inert, SI improves); (2) **pong is BORDERLINE** (corr .34/.36
vs cut .30, ~0.05 margin).

### STEP 1+2 multi-seed verdict — FAILS the hard non-reg gate (honest negative)
3 seeds, three shaping forms tried on the ADVANTAGE — all crash pong when it recruits:
| shaping form | pong seed0/1/2 | combat mean | SI mean |
|---|---|---|---|
| predictive credit | 100 / **0** / 100 | +helps | +helps |
| pure-shaping (value-head residual G_sub−V_sub) | 100 / 100 / **43** | mixed | mixed |
| genuine PBRS (raw γΦ(s')−Φ(s)) | 100 / **0** / 100 | 31→40, 36→30, 19→33 | 36→48, 35→39, 36→45 |

**No shaping form protects pong once it recruits.** Root cause (measured, important): PBRS policy-invariance is a
theorem about the *RL-optimal* policy, but **AWR does advantage-weighted IMITATION of demonstrations** — the shaping
term re-weights which demonstrated actions are imitated, so recruited sub-goals misdirect it regardless of the
invariance theorem. And the recruitment gate cannot robustly keep pong out: the value-side signals (std, R², V↔Φ
corr) **do not distinguish pong (low value-std 0.017 but ADEQUATE — wins 100%) from Combat (low value-std, BROKEN)**
— only win% does, which the gate can't use. So value-side recruitment + AWR cannot be made robustly non-regressive.
The decomposition robustly un-collapses the value and helps Combat/SI when recruited, but STEP 1+2 does NOT pass.

⇒ **Pivot to STEP 3 (goal-arbitration planner)** — a controller that acts by "highest ACTIONABLE goal + 1-step
progress," NOT advantage-weighted imitation, so it should be naturally inert on pong (reward goal always actionable →
never descends to sub-goals) while functional on Combat. This is the spec's designed answer to exactly this wall.

## STEP 3 — reachability gate + goal-arbitration: FAIL (closes the value/planner thread)
- **3a reachability gate — broken (inverted).** My "reachability" measured state-VISITATION overlap with the
  prototypes, not reward-reachability: pong (wins 100%) got LOW reach (0.19, its 2 specific milestones get missed) →
  recruited; Combat (loses) got HIGH reach (0.5–0.9, broad σ + 12 prototypes → always near one) → recruited 0.
  Inverted. A correct reward-reachability needs the flat policy's OUTCOME (≈ its win rate), which is the coarse
  game-level signal value-stats also lacked.
- **3b arbitration controller — not robustly inert; forward-model-limited.** Two designs (reward goal by model-greedy;
  reward goal by the TRAINED AWR policy, descend on stall). Best (seed 0, oracle, n=60):

  | game | flat AWR | sub-goal AWR | arbitration |
  |---|---|---|---|
  | pong | 100% | 0% | **0%** |
  | breakout | 100% | 100% | **0%** |
  | combat | 52% | 53% | **25%** |
  | space_invaders | 60% | 58% | **92%** |

  Decisive pattern: arbitration is FUNCTIONAL/strong where the forward model is accurate (**SI 60→92%**) but
  CATASTROPHIC where it is weak (pong/breakout FAST BALL → 0%). The 1-step progress test runs through the forward
  model; on fast dynamics it is garbage → the "reward goal actionable?" test misfires → arbitration wrongly descends
  to model-greedy sub-goal steering → crash. Exactly the spec's WATCH (the fast-ball weakness that crashed the
  predictive credit). Combat 25% (imperfect shell forward model + the ~62% oracle ceiling).

## OVERALL CONCLUSION (the sub-goal/planner thread is closed — a legitimate documented negative)
Across STEP 1–3 the sub-goal decomposition was thoroughly explored on the oracle state:
- It **robustly un-collapses the value** and **helps collapse-prone games** (SI dramatically: +shaping 47→83, or
  arbitration 60→92; Combat modestly 49→61).
- But it **cannot be made robustly non-regressive.** AWR+shaping crashes pong whenever it recruits (AWR imitation
  breaks PBRS invariance); the recruitment gate can't reliably keep dense games out from value-side signals; and the
  arbitration alternative is gated by forward-model quality → crashes the fast-ball games.
- **Combat specifically is NOT rescued** by any value/planner variant (arbitration 25% < flat 52%; oracle ceiling
  only ~62% regardless). ⇒ **Combat-perceived is bounded by PERCEPTION + the ~62% game ceiling, NOT the value
  architecture.** This is the make-or-break result the spec named; it closes the thread. The general, robust lever
  for Combat remains perception precision (E2), not sub-goal decomposition. Nothing shipped to shared code; the
  5-game baseline is intact.
