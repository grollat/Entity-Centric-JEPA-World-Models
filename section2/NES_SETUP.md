# Section 2 — NES emulator bridge: options, decision, and the record→decode→dataset pipeline

**Goal.** Run the entity-centric architecture on a *real* console game: Super Mario Bros (NES). We need a bridge
that yields, per frame, **{RGB image, the 8-button action, a reward/event signal}** — plus episode reset and, for
our BFO-style validation, eval-only RAM ground truth. First target SMB because its **scrolling camera makes
ego-motion the first-class test** — the capability the efference-copy / motion-from-prediction machinery was built
for, and one no clean game (Breakout…Pac-Man) could stress.

**How Section 1 trained (and how Section 2 should start): dataset-first.** Every phase trained *offline* —
episodes → world model, value, AWR policy. So Section 2 starts the same way: generate an **offline SMB dataset**
(frames + actions + reward + RAM ground-truth + scroll offset), then run perception / world-model / BFO on it. A
live-stepping env is only needed for the final closed-loop controller eval. The **dataset is the interface**,
which also lets the emulator and the Torch training stack live in different Python environments if needed.

---

## The options (verified current, mid-2026)

| tool | what it is | fit for us | status |
|---|---|---|---|
| **stable-retro** (Farama) | maintained Gym-Retro fork; NES via the FCEUmm libretro core; RGB or RAM obs; reward/done declared in JSON from RAM; deterministic; `.bk2` record/replay | **primary** — Python **3.10–3.14** wheels (fits our Torch stack), MIT, headless, reproducible; the `.bk2` movies are the record+decode pipe natively | 1.0.1 (2026-06-25), active [PyPI](https://pypi.org/project/stable-retro/), [repo](https://github.com/Farama-Foundation/stable-retro) |
| **nes-py + gym-super-mario-bros** (Kauten) | the canonical SMB env; SMB reward + RAM `info` out of the box; `RIGHT_ONLY/SIMPLE/COMPLEX` action wrappers | **quick-start / data-gen only** — now Gymnasium-native (9.1.0, 2026-06) but **requires Python ≥3.13**, which our 3.9/3.10 stack does not meet; bundled ROM is licensing-grey | 9.x active [PyPI](https://pypi.org/project/gym-super-mario-bros/) (GitHub Releases page misleadingly still shows 2022 tag — trust PyPI) |
| **BizHawk** | TAS-grade deterministic emulator; `.bk2` movies; Lua + socket bridges (BrainHawk, `bizhook`) | **human-demo capture** — best for recording human play with a frame-synced input log | active, [rerecording](https://tasvideos.org/Bizhawk/Rerecording) |
| **Mesen (→ MesenCE) / FCEUX** | accuracy-reference / mature NES emulators with Lua | **RAM-map discovery** tools (find the addresses), not the training loop | Mesen2 archived 2026-06-04 → dev at [`nesdev-org/MesenCE`](https://github.com/nesdev-org/MesenCE); [FCEUX Lua](https://fceux.com/web/help/LuaFunctionsList.html) |
| **PufferLib** | fast Gymnasium vectorization/training layer | later — wrap whichever NES source for high-throughput headless training | 2.0, active [repo](https://github.com/PufferAI/PufferLib) |

**The deciding factor.** Our training stack is Python 3.9/3.10 (Torch). `gym-super-mario-bros` now hard-requires
**Python ≥3.13**, so it does *not* drop into our environment; `stable-retro` ships **3.10–3.14** wheels and fits.
So the primary bridge is **stable-retro**, with a one-time SMB integration (author `data.json`/`scenario.json`
from the RAM map below — stable-retro ships no SMB integration). If we just want SMB frames in an afternoon, run
`gym-super-mario-bros` in a *separate* Python-3.13 env purely as a dataset generator (the dataset decouples it).

---

## The record → decode → dataset pipeline
The property that makes this clean: **NES emulation is deterministic**, so a "recording" is just the per-frame
button log (+ a savestate if not from power-on); replaying it regenerates **byte-identical frames**. Archive the
tiny movie, not the pixels (~1000× smaller), and regenerate aligned frames on demand.

- **Movie formats are easy to decode.** FCEUX **`.fm2`** is plain text, one line/frame, buttons in fixed order
  `RLDUTSBA` (any non-`.`/space = pressed). BizHawk / stable-retro **`.bk2`** is a ZIP whose `Input Log` is text
  with a **Log Key header naming the buttons** (parse the key, don't assume order). [FM2](https://fceux.com/web/FM2.html),
  [BK2](https://tasvideos.org/Bizhawk/BK2Format)
- **Replay gives frame+action together.** stable-retro's `retro.Movie(path)` + `movie.get_key(i,p)` over
  `env.num_buttons` reproduces the exact frame *and* hands you the action vector each step;
  `stable_retro.scripts.playback_movie --npy-actions` dumps the `(frames, num_buttons)` action array and MP4.
  [retro API](https://stable-retro.farama.org/python/)
- **Human demos → same extractor.** Capture with BizHawk (`.bk2`), then replay through the *same* stepper so
  human and agent trajectories land in one schema.
- **⚠️ Lag frames — the alignment gotcha.** A lag frame is one the game did not poll the controller, so input on
  it has no effect; rerecording emulators expose a **lag counter**. Decide deliberately: keep lag-frame input
  (honest to what was pressed) or mask it (honest to what affected dynamics). Also: DMC-DMA games poll input >1×/
  frame — regenerate frames from *one* deterministic core, never hand-merge logs. [lag](https://tasvideos.org/Forum/Topics/16042)

**Per-frame record schema:** `(rgb 240×256×3 uint8, buttons[8], reward, ram_groundtruth, scroll_offset, lag_flag)`.

---

## SMB RAM map (reward + eval-only BFO ground truth)
Authoritative: [DataCrystal SMB RAM map](https://datacrystal.tcrf.net/wiki/Super_Mario_Bros./RAM_map),
cross-checked against [`gym-super-mario-bros/smb_env.py`](https://github.com/Kautenja/gym-super-mario-bros/blob/master/gym_super_mario_bros/smb_env.py).
- **Mario:** on-screen X `$0086`; absolute X `= $006D×256 + $0086`; h-speed `$0057`; Y via `$03B8`+`$00B5`.
- **Score** 6 BCD from `$07DE`; **lives** `$075A` (`0xFF`=game over); **timer** `$07F8–$07FA`; **world/stage**
  `$075F` / `$075C`, area `$0760`; **flag/clear** event.
- **Enemies (5 slots, for continuant/occurrent scorecards):** type `$0016–$001A`, X `$0087–$008B`,
  Y `$00CF–$00D3`, active flags `$000F–$0013`.
- **Reward** (mirror the classic Kauten shaping): `Δ(absolute X)` progress `+` `Δscore` `−` time-penalty `−`
  death-penalty; from RAM only, so the reward is defined without touching pixels.

---

## The ego-motion angle (why SMB, and the free label)
SMB scrolls the whole background as Mario advances, so **nearly every consecutive frame pair has near-global
optical flow** — the ego-motion vs object-motion separation problem that clean games never posed.
- **Free ground-truth ego-motion label:** the scroll offset is in RAM (`$071C` ScreenEdge X + screen page). Read
  it per frame as an **eval-only** signal (keep it *out* of model inputs — perception-only invariant) to score
  whether the front-end's learned ego/object split is correct — the BFO decode-vs-rollout check, now with a
  camera-motion label Breakout/Combat could not give.
- **It is learnable from pixels+actions:** Genie learned parallax scrolling unsupervised on 2D-platformer video;
  SAVi uses flow to bind objects but notes motion alone can't separate movers from background under a moving
  camera — exactly why our **foveation + efference-copy + motion-from-prediction** channel matters here.
  [Genie](https://arxiv.org/abs/2402.15391), [SAVi](https://slot-attention-video.github.io/)
- **Architecture stressors SMB introduces:** (i) ego-motion (above); (ii) **texture-rich real pixels** → the
  learned front-end (proposer, M1 opponency) must survive real sprites/backgrounds (the "graduation from clean
  games" — heavier de-scaffolding); (iii) **field/slot hybrid** = textured background + blocks as *field*, Mario
  + enemies + pickups as *slots*; (iv) reward is *extracted*, not defined.

---

## Recommended stack (decision)
1. **stable-retro (FCEUmm/NES)** as the primary bridge — fits Python 3.10, MIT, deterministic, `.bk2` record/
   replay, JSON reward from RAM, savestate resets, headless. One-time: author the SMB `data.json`/`scenario.json`
   from the RAM map above.
2. **BizHawk** for human demonstrations (`.bk2`), replayed through the same extractor.
3. **`gym-super-mario-bros` (Python-3.13 side env)** as an optional fast dataset generator (SMB reward + RAM
   `info` free), if we want frames before the stable-retro integration is authored.
4. **PufferLib** later, as the vectorization layer for the eventual live closed-loop controller.

## Next steps (build order)
- **S2.0 — the bridge + a first offline dataset.** Stand up stable-retro (or the 3.13 gym-super-mario-bros
  generator), import the ROM, and dump a labelled SMB dataset in the per-frame schema above (incl. the scroll
  offset as eval-only). Sanity: decode a `.bk2` back to a frame+action array and confirm alignment. Spec:
  `section2/claude_code_nes_bridge.md`.
- **S2.1 — perception front-end on real pixels** (proposer/M1 on textured frames; the first de-scaffolding test).
- **S2.2 — ego-motion split**, validated against the free RAM scroll label (the reason SMB is the venue).
- Then the world model, BFO scorecard, multi-channel value, and controller — the Section-1 ladder, on a real game.

> ROM/legal note: NES ROMs are user-supplied; stable-retro imports by SHA-1 (No-Intro). Keep ROMs out of the repo.
