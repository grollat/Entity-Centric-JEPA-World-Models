# Section-1 figure pack — manifest

All PNGs in `full_architecture/results/figures/` (300 dpi, white bg); numbers in `full_architecture/results/MEASUREMENTS.csv`
(rows = game, metric, value, n, seed, provenance-script). Generated from the trained checkpoints via the SAME unified
code paths as the scorecard. Perceived/GIF panels are the perception-only path (`perception.detect` → `perceived_state`).

## Static figures (PNG)
| file | what it shows |
|---|---|
| `fig_perception_panel.png` | **FIG 1** — one Combat frame (seed 5003) through the front-end: (a) soft-colour RGB · (b–e) M1 L/RG/BY/magno · (f) proposer detections on L · (g) M2 barrel orientation on the tank · (h) conv1 occupancy residual (W3 field). |
| `fig_five_game_montage.png` | **FIG 2** — one frame per game with perceived detections + role slots (effector ★ / movers □) + field; caption has NS + field-vs-slots per game. |
| `fig_pacman_perception.png` | **FIG 3** — Pac-Man maze frame: proposer_pacman detections vs eval-only GT (★ Pac-Man / ○ ghosts, green=hit) + M1 colour channels (yellow-Pac / green / blue walls). Ghost recall 86% · Pac-Man 99% · 3.5px. |
| `fig_bfo_continuant.png` | **FIG 4a** — decoded-vs-true entity position (px) from the frozen bound latent, 5 panels, annotated R² (effector/movers). |
| `fig_bfo_rollout_junction.png` | **FIG 4b** — grouped bar: rollout error vs constant-velocity **@junction** (px, lower=better), all 5 (pong 3.9/17.4 · breakout 4.7/13.7 · combat 9.6/37.7 · SI 21.0/60.1 · pacman 8.1/12.9). |
| `fig_slot_std.png` | **FIG 5** — per-game slot-std vs the 0.067 forked/collapsed line + healthy band (pong 0.24 · breakout 1.94 · combat 1.22 · SI 1.14 · pacman 0.11). |
| `fig_controller_winrate.png` | **FIG 6** — grouped bar: oracle · perceived (perception-only) · random WIN% per game; the two perception gaps (pong, combat) + Pac-Man's high-variance dip marked. |
| `fig_pacman_score.png` | **FIG 7** — Pac-Man episode-score violin, perceived vs random, 3 seeds (per-seed medians in the CSV). |

## GIFs (per game: 2 win + 2 loss, unless ~100% win → 4 win)
`gif_<game>_<win|loss><k>.gif` — each frame: (left) game render + perceived slot detections (★ effector / ○ detections)
+ the WORLD-MODEL rollout of the effector (cyan dotted, ROLL=5 steps under the chosen action); (right) the win-prob
(multi-channel value, progress channels) over the episode, current frame marked.
- **combat** — win0, win1, loss2, loss3
- **breakout** — win0–win3 (≈100% win game → 4 wins)
- **pong** — win0, win1, loss2, loss3
- **space_invaders** — win0, win1, loss2, loss3
- **pacman** — win0, win1, loss2, loss3

## ⚠ Numbers to flag for the reviewer (came out different / need a caveat)
1. **Pac-Man is high-variance** (pellet-info-limited controller — pellets are FIELD not slots, so play is
   ghost-avoidance + incidental pellet-eating). FIG 7 per-seed medians (perceived vs random): seed0 **410 vs 175**,
   seed2 **355 vs 85** (strongly above), but **seed1 200 vs 225** (BELOW random). And the all-5 non-reg *oracle*
   Pac-Man draw was 22% < random 35%. Overall median favors perceived, but it is NOT a robust margin — cite the
   distribution (FIG 7), not a single win%.
2. **pong-perceived is marginal/high-variance** — the headline scorecard run scored 0% (n=24), but the GIF search
   found winning episodes (perceived paddle sometimes defends). Report as ~chance / high-variance, not a hard 0.
3. **SI GIF win/loss label** uses a within-cap proxy (score≥10 destroyed AND survived, reachable in the 500-frame
   render) because the full-clear ADAPT metric needs ~2400 steps; the scorecard SI perceived 62% uses the full clear.

## Provenance
BFO numbers ← `world_model_eval.py` (oracle-seed). Controller WIN% ← `nonreg_allgames.py` (oracle) /
`perceived_controller.py` (perception-only). Pac-Man probe ← `pacman_probe.py`. Figure scripts:
`results/make_bars.py`, `make_perception_figs.py`, `make_bfo_scatter.py`, `make_pacman_score.py`, `make_gifs.py`.
