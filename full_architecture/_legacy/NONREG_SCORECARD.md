# FA NON-REGRESSION SCORECARD — one architecture, all games

Controller non-reg (multi-channel value + AWR, orientation-complete state). `field_module?` = does the FIELD
MODULE route on this game's WORLD-MODEL path (FA.0: only Breakout — the fork; FA.2 target: all True).

| game | learned WIN% (n) | random | continuant R² | occurrent+ AUC | occurrent− AUC | field_module? |
|---|---|---|---|---|---|---|
| pong | **100%** (40/40) | 0% | 0.47 | nan | 1.00 | ✓ |
| breakout | **100%** (40/40) | 12% | 0.93 | 0.99 | 1.00 | ✓ |
| combat | **58%** (23/40) | 25% | -0.28 | 0.86 | 0.95 | ✓ |
| space_invaders | **75%** (30/40) | 28% | 0.77 | 0.87 | 0.99 | ✓ |

grep-clean: no game name on the model path except the config (checked in FA.2).
See `FULL_ARCHITECTURE.md` for the baseline and the anti-fork charter.
