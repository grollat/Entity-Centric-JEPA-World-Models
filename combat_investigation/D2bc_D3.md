# COMBAT D2b/D2c/D3 — agency, heading, teacher (measured)

## D2b — effector agency: is the action's effect on POSITION or HEADING?
- R²(action → Δposition) = **0.61**   ·   R²(action → Δheading) = **1.00**   → agency is HEADING-dominant (the Δpos agency rule is blind to a rotation-effector)
## D2c — perceived heading reliability (at the TRUE effector)
- `_heading` non-zero on **92%** of frames · mean angular error when non-zero **31°**
## D3 — teacher competence (50 eps each)
- combat_heur (current): win 66% (33/50) | mix {FIRE:97%, LEFT:2%, RIGHT:2%}
- approach-augmented: win 60% (30/50) | mix {FIRE:8%, UP:87%, LEFT:2%, RIGHT:3%}
  (AWR can only imitate what the teacher demonstrates; if the current teacher never drives (UP=0%), the policy can't learn to approach.)
