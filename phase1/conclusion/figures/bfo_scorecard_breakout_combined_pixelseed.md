# BFO SCORECARD — breakout (model: combined (base + brick-field + english) · PIXEL-SEED)

**Completeness: 6/13 encoded+used** (11/13 present: encoded and/or used)

Legend: ✓ encoded+used · ~ encoded(use weak) · ▷ used(decode weak) · ! weak · ✗ absent · — N/A(degenerate)

## CONTINUANTS — 3/3 ✓
- ✓ **ball** — `ENCODED+USED`  ·  self-decode R²1.00 | sep own/other 17.9×
- ✓ **paddle** — `ENCODED+USED`  ·  self-decode R²1.00 | sep own/other 5.9×
- ✓ **brick** — `ENCODED+USED`  ·  occupancy-from-slots bal-acc 0.56 (chance 0.50) over 28 cells | EXPLICIT field — field-ablation Δdynamics 61% (ball-in-brick-region)

## QUALITYS — 2/6 ✓
- ✓ **ball.position** — `ENCODED+USED`  ·  diag R²1.00 adv +1.00 (vs n/a) | use 1.00
- ✓ **paddle.position** — `ENCODED+USED`  ·  diag R²1.00 adv +0.56 (vs ball) | use 1.00
- ~ **ball.velocity** — `ENCODED (use weak)`  ·  diag R²0.64 adv +0.63 (vs paddle) | use n/a
- ! **paddle.velocity** — `WEAK`  ·  diag R²0.32 adv +0.32 (vs n/a) | use n/a
- — **paddle.shape** — `N/A-degenerate`  ·  constant in this game
- — **brick.position** — `N/A-degenerate`  ·  constant in this game

## OCCURRENTS — 0/4 ✓
- ~ **paddle_bounce** — `ENCODED (use weak)`  ·  AP 0.01 (base 0.003, 5× lift) | participant Δ 0.8×
- ~ **wall_bounce** — `ENCODED (use weak)`  ·  AP 0.17 (base 0.011, 15× lift) | participant Δ 1.0×
- ~ **brick_destroy** — `ENCODED (use weak)`  ·  AP 0.19 (base 0.011, 17× lift) | participant Δ 0.5×
- ✗ **life_lost** — `ABSENT`  ·  AP 0.00 (base 0.000, 0× lift) | participant Δ n/a

## PARTICIPATIONS — 1/1 ✓
- ✓ **brick_destroy:ball+brick** — `ENCODED+USED`  ·  participant-loc R²0.96 | ablation ΔAP 0.12

## ROLES — 0/1 ✓
- ▷ **effector** — `USED (decode weak)`  ·  action-decode paddle 0.44 / other 0.31 (base 0.33) | cf 4.1×
