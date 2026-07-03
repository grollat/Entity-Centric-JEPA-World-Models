# BFO SCORECARD — space_invaders  (entity_jepa_si.pt · foveal-role slots · multi-channel value)

Legend: ✓ ENCODED (decode ≫ base) · forecast = validated by rollout-of-value, not single-frame decode.

## CONTINUANTS & QUALITIES — position decoded from the bound slot latent (readout R², 84-px field)
- **ship** — `✓ ENCODED`  ·  decode err 1.4px | x-R² 0.99  (n=11187)
- **bomb** — `✓ ENCODED`  ·  decode err 4.2px | y-R² 0.89  (n=2534)
- **alien** — `✓ ENCODED`  ·  decode err 1.4px | x-R² 1.00  (n=44748)
- **bullet** — `✓ ENCODED`  ·  decode err 4.9px | y-R² 0.91  (n=7977)

Presence is supplied by the PERCEPTION detector (proposer, ~91% bomb detection), not a latent decode (per method: presence = detector/slot-attention, not a single-frame code).

## OCCURRENTS — the score/life EVENTS (forecast from the emergent value channels, horizon 16f)
- **alien_destroyed** (score) — `FORECAST` by V_progress: AUC 0.92 (base rate 0.34); also leading-shot head 0.88 (does-firing-now-hit).
- **player_hit** (life) — `FORECAST` by V_threat/danger: AUC 0.79 (base rate 0.03).
Single-frame decode of these event labels reads ~chance (entity far from the event at almost every frame); the value channels forecast them by rolling expected future reward — the BFO occurrent-by-rollout rule.

## ROLES
- **effector = ship** — `USED`  ·  action→ship-displacement R² 0.99 (the controllable body).

## Closes the phase
Perception-only, fully-learned SI player at ~71% win (held-out); continuants decoded from the world-model latent; occurrents forecast by the self-organized value channels; effector identified by agency. No game-specific code on the model path beyond the action set and reward.
