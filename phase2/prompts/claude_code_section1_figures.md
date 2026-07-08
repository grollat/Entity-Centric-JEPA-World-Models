# Claude Code — Section-1 figure pack (single data-gen run for the paper + architecture doc)

**Role split:** this is the spec; you generate the figures + numeric data the reviewer needs to finalize the paper
and `full_architecture_reference.tex`. No new mechanisms — this is rendering/plotting from the existing unified code
and the trained checkpoints. Save EVERY figure as a PNG (300 dpi, tight bbox, transparent-safe white bg) into
**`full_architecture/results/figures/`**, and write one `full_architecture/results/MEASUREMENTS.csv` with all the
scorecard numbers. Use the SAME code paths as the scorecard (no re-implementation). List the exact filenames you
wrote at the end.

Deployed/perceived panels must use the perception-only path (`perception.detect` → `perceived_state`), and label the
oracle-vs-perceived provenance in each caption-data line. Every plotted number must trace to a script + seed (put the
seed in the CSV) so the reviewer can cite it.

## FIG 1 — perception front-end panel (`fig_perception_panel.png`)
For one representative frame of **Combat** (has all channels): a row of sub-panels —
(a) the soft-colour RGB render; (b–e) the four M1 channels L, RG, BY, magno (`train_proposer._chan`); (f) the
proposer detections (keypoints + presence) overlaid on L; (g) the M2 orientation read on the tank (the barrel axis /
[cos2θ,sin2θ]); (h) the conv-1 occupancy residual (the W3 field input). Same frame throughout. This is the
"one frame through the front-end" figure.

## FIG 2 — five-game montage (`fig_five_game_montage.png`)
One representative frame per game (pong · breakout · combat · space_invaders · pacman), each with the perceived
proposer detections + the role slots overlaid (effector vs movers), and the field/occupancy shaded where it applies
(breakout bricks, SI alien block, pacman maze+pellets). Shows one architecture across five games. Caption-data: the
NS (slot count) and what is field vs slots per game.

## FIG 3 — Pac-Man perception (the OP-1 crack) (`fig_pacman_perception.png`)
A Pac-Man maze frame with all 4 ghosts + Pac-Man detected by `proposer_pacman` (mark hits vs the eval-only
groundtruth), beside the same scene's M1 colour channels showing yellow-Pac-Man / coloured-ghosts / blue-walls
separation. Annotate ghost recall 86% / Pac-Man 99% / median err 3.5px. This is the "dense maze + 4 identical ghosts,
solved by distinct sprites + colour" figure.

## FIG 4 — BFO validation, all 5 games (`fig_bfo_continuant.png`, `fig_bfo_rollout_junction.png`)
- Continuant: per game, a scatter of decoded vs true entity position (px) from the frozen latent, annotated with R²
  (effector + movers). Five small panels.
- Dynamics: per game, a grouped bar of rollout error vs CV error **at junctions** (the discriminating test), lower
  = better, from `world_model_eval` (pong 3.9/17.4 · breakout 4.7/13.7 · combat 9.6/37.7 · SI 21.0/60.1 · pacman
  8.1/12.9). Also emit these to the CSV.

## FIG 5 — slot health / un-collapse (`fig_slot_std.png`)
Per-game slot-std bar: the forked/collapsed baseline (0.07 reference line) vs the unified model (pong 0.24 · breakout
1.94 · combat 1.22 · SI 1.14 · pacman 0.11), with a "healthy" band. Shows the field module keeps slots from
collapsing (and pacman's compact-but-decodable 0.11).

## FIG 6 — controller scorecard (`fig_controller_winrate.png`)
Grouped bar per game: oracle WIN% · perceived WIN% · random, from the final scorecard (oracle 100/100/58/75/22 [note
the pacman oracle high-variance dip], perceived 0/100/29/62/58, random 0/17/25/17/29 [use the actual per-game random
each controller was scored against]). Mark the two perception-precision gaps (pong, combat) and Pac-Man's
high-variance caveat.

## FIG 7 — Pac-Man competence, the robust metric (`fig_pacman_score.png`)
Because win=clear-all is stringent/noisy, plot the trustworthy signal: distribution (box/violin) of **episode score
(pellets eaten) + survival time**, perceived controller vs random (median 290 vs 185). Confirm across ≥3 seeds and
report the per-seed medians in the CSV — this is what backs "competent above random."

## MEASUREMENTS.csv
One tidy CSV: rows = (game, metric, value, n, seed, provenance-script). Include: BFO verdict, continuant R²
(effector/movers), slot-std, rollout@junction (model/CV), oracle WIN% + random, perceived WIN% + random, Pac-Man
proposer recall/precision/err, Pac-Man median score (perceived/random, per seed). This CSV is the single source of
truth for every number in the paper + the architecture doc's tables.

## Persist
Save all PNGs to `full_architecture/results/figures/` + the CSV to `full_architecture/results/`. Print the filename
list + a one-line note per figure (what frame/seed/game). Do NOT edit the paper or the .tex — the reviewer folds
these in. Flag any number that comes out different from the scorecard (e.g. if a re-run shifts pong/pacman variance).
