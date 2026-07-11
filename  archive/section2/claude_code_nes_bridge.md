# Claude Code — S2.0: the NES→dataset bridge (Super Mario Bros)

Build the emulator bridge that turns Super Mario Bros (NES) into an **offline, labelled dataset** in the schema
the architecture trains on. This is the foundation of Section 2. Read `section2/NES_SETUP.md` first (options,
decision, RAM map, ego-motion rationale). Work in `section2/` (self-contained; Section 1 stays put).

## Primary path: stable-retro (fits our Python 3.10 Torch stack)
`gym-super-mario-bros` now hard-requires Python ≥3.13, so it does NOT fit our stack — use it only as an optional
side generator (below). Primary = **stable-retro** (Python 3.10–3.14, MIT, deterministic, `.bk2` movies).
- `pip install stable-retro`; NES uses the FCEUmm core.
- Import a **user-supplied** SMB `.nes` ROM by SHA-1 (`python -m retro.import .`). **Do NOT commit the ROM.**
- Author the one-time SMB integration (`data.json` + `scenario.json`) from the RAM map in `NES_SETUP.md`:
  `data.json` = variables by address (absolute-X `= $006D×256+$0086`, score BCD `$07DE`, lives `$075A`, timer,
  world/stage, enemy slots `$0016–$001A`/`$0087–$008B`/`$00CF–$00D3`, scroll `$071C`); `scenario.json` reward =
  `Δ(absoluteX) + Δscore − time − death`, done on life-loss/flag.

## Deliverable: the offline dataset + a decode sanity check
Produce, per frame, this schema and save shardable `.npz`/`.pkl` episodes under `section2/data/`:
```
frame       : uint8 (240, 256, 3)          # RGB — a MODEL INPUT
buttons     : uint8 (8,)  A,B,select,start,up,down,left,right   # the ACTION — a MODEL INPUT (decode/document the order)
reward      : float                        # from RAM (permitted) — a MODEL INPUT (reward only)
# ---- EVAL-ONLY ground truth (perception-only invariant: NOT model inputs) ----
mario_xy    : float (2,)   score/lives/world/stage
enemies     : (5, [type, x, y, active])
scroll_off  : float                        # RAM ScreenEdge — the FREE ego-motion label
lag_flag    : bool                         # game did not poll input this frame
```
Generate two ways so the SAME extractor serves both:
1. **agent/heuristic rollouts** (headless) — a scripted or random policy stepping the env, dumping the schema;
2. **`.bk2` replay** — record a movie, then replay via `retro.Movie` + `movie.get_key(...)` and dump the schema.

**Sanity check (the record→decode pipe, must pass):** take a recorded `.bk2`, decode it two ways — (a) parse the
movie's Input Log directly into a `(frames, 8)` button array, and (b) step the env under `movie.get_key` — and
assert the two button streams and the regenerated frames are **identical** (deterministic replay). Report the
match. Handle **lag frames** explicitly: record `lag_flag`, and state your policy (keep vs mask) — default: keep
the pressed input, flag it, let downstream decide.

## Discipline
- **Perception-only invariant carries into Section 2:** the model may consume ONLY `frame`, `buttons`, `reward`.
  `mario_xy`, `enemies`, `scroll_off`, `lag_flag` are **eval-only** ground-truth for BFO scorecards and the
  ego-motion validation — never model inputs. Put them in a separate `groundtruth/` field, not the obs.
- **Determinism/reproducibility:** fixed core + savestate + seed → byte-identical frames; archive movies + a small
  regenerator, not raw pixel dumps, where practical.
- **Headless**, no display needed.

## Optional fast side-generator (if you want frames before authoring the integration)
In a **separate Python-3.13 venv**: `pip install gym-super-mario-bros`; `JoypadSpace(env, SIMPLE_MOVEMENT)`; dump
`(env.screen, action, reward, info)` — `info` already carries `x_pos,y_pos,score,life,world,stage,flag_get`. Write
it into the SAME schema so downstream is identical. This decouples the emulator env from the Torch stack via the
dataset.

## Persist
`section2/` + `S2_0_REPORT.md`: the chosen path, the SMB integration (or the 3.13 generator), a first dataset
(N≥50 episodes, mixed heuristic+random for competence diversity, like the Section-1 data policies), the loader,
the decode-sanity result, and a couple of sample frames with overlaid ground-truth (Mario/enemy boxes + the
scroll arrow) to eyeball alignment. **Headline if it lands:** a reproducible SMB→dataset bridge with frame-aligned
actions, RAM-derived reward, and a free ego-motion label — Section 2's foundation, ready for the perception
front-end on real pixels (S2.1).
