# BFO scorecards — Breakout · Pong · Combat

The per-game "what is actually modeled" accounting. A structure is **ENCODED** only if it decodes from the
latent above its base rate, **USED** only if intervening on it changes the prediction, and a continuant is
**SEPARATED** only on the *decorrelated* off-diagonal gate (never a confounded diagonal).

---

## BREAKOUT — combined model (base + brick-field + english), pixels-only seed

```
Completeness: 6/13 encoded+used   (11/13 present)

CONTINUANTS — 3/3
  ball       self-decode R² 1.00    own/other sep 17.9×        → ENCODED+USED
  paddle     self-decode R² 1.00    own/other sep  5.9×        → ENCODED+USED
  brick      occupancy bal-acc 0.56 (chance 0.50)              → EXPLICIT field
             field-ablation Δdynamics 61% (ball in brick region)

QUALITIES — 2/6
  ball.position     diag R² 1.00   use 1.00                    → ENCODED+USED
  paddle.position   diag R² 1.00   use 1.00                    → ENCODED+USED
  ball.velocity     diag R² 0.64                               ← encoded, use weak
  paddle.velocity   diag R² 0.32                               ← weak
  paddle.shape                                                 → N/A (constant)
  brick.position                                               → N/A (constant)

OCCURRENTS — 0/4
  paddle_bounce   AP 0.01   (5× base)                          ← readable, not simulated
  wall_bounce     AP 0.17   (15× base)                         ← readable, not simulated
  brick_destroy   AP 0.19   (17× base)                         ← readable, not simulated
  life_lost       AP 0.00   (0× base)                          → ABSENT

PARTICIPATIONS — 1/1
  brick_destroy : ball + brick   participant-loc R² 0.96       → ENCODED+USED

ROLES — 0/1
  effector   action-decode 0.44 vs other 0.31 (base 0.33), cf 4.1×
                                       ← USED (causal), decode-weak = correct role signature
```

**What this says, plainly:** the model *perceives more than it simulates* — every continuant and key
position is bound and used, but the bounce/destroy **events** are readable yet not simulated. The gap is
the predictor's, not perception's.

---

## PONG — entity_jepa_pong.pt, seed C2, pixels-only

```
Continuant separation: 3/3 SEPARATED  (decorrelated off-diagonal gate, gap ≥ 0.30)
decorrelation sanity: max |inter-entity position corr| = 0.17  (OK)

CONTINUANTS  (separation = decorrelated off-diagonal — the confound-robust binding status)
  ball       decorr diag R² 0.998   SEP GAP +0.829   dyn 0.032 vs CV 0.047   → SEPARATED+USED (beats CV)
  paddle     decorr diag R² 1.000   SEP GAP +0.724   dyn 0.075 vs CV 0.060   → SEPARATED (ties CV)
  opponent   decorr diag R² 1.000   SEP GAP +0.717   dyn 0.024 vs CV 0.017   → SEPARATED (ties CV)

ROLES — 1/1
  effector   action→displacement lands on the true effector (G-seed 100%)   → USED

OCCURRENTS / PARTICIPATIONS — N/A  (Pong has no field)
```

**What this says, plainly:** all three entities are cleanly separated on the *honest* gate. The
opponent-tracks-ball confound makes correlated-play diagonals ≈1.0 and meaningless, so separation is
measured decorrelated — this is the continuant-binding result the cross-game port turned on.

---

## COMBAT — build-7 head  (WORK IN PROGRESS)

```
CONTINUANTS & QUALITIES
  tank.position       R² +0.37     ← modeled, but modest (the precision ceiling shows up here)
  opponent.position   R² +0.13     ← weakly modeled
  tank.heading        R² −0.00     ← from the slot latent (orientation lives in the HEAD, not the slot)

SHELL continuant (the projectile)
  shell present?      AP +0.21 vs base 0.23     → ABSENT
  enemy shell present AP +0.13 vs base 0.13     → ABSENT
  shell position      R² +0.07                  → ABSENT
  seed lands on a shell (not a tank): 11.5% of frames  → shells COMPETE for slots

OCCURRENTS (the win/lose dynamics)
  opp_fire perceived  AP +0.02 vs base 0.02     → ABSENT
  my shot will hit    base 0.00                 → too rare to even score
  I will be hit       base 0.00                 → too rare to even score
```

**What this says, plainly:** the model represents two roaming tanks' positions (and the player's heading,
via the head) — but the **shells** and the **fire/hit events that *are* the game** are unmodeled. Shells
are variable-count and the model carries `n_dynamic=2` (tanks only), so the projectile never gets a slot.
Closing Combat as a *playable* world model needs variable-count shell binding — the next inventory item.
