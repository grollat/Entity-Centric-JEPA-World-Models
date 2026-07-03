# Section 2 — the real-game graduation (NES / Super Mario Bros)

Section 1 (phases 0–5: Breakout, Pong, Combat, Space Invaders, Pac-Man on the synthetic `sim/`) proves the
entity-centric world-model architecture on clean, hand-built games. **Section 2 graduates to a real console
emulator** — texture-rich pixels, a scrolling (ego-motion) camera, and a reward we must extract from the game
rather than define. First target: **Super Mario Bros (NES)**, because the scrolling camera makes **ego-motion**
the first-class test (the efference-copy / motion-from-prediction machinery was built for exactly this).

**Investigation done → decision (`NES_SETUP.md`).** Primary bridge = **stable-retro** (FCEUmm NES core) — it fits
our Python 3.10 Torch stack, is MIT/deterministic, and its `.bk2` movies are the record+decode pipe natively
(`gym-super-mario-bros` is now Gymnasium-native but hard-requires Python ≥3.13, so it's only an optional side
generator). Approach is **dataset-first** (offline episodes → world model / value, as in Section 1). SMB's
scrolling camera gives a **free RAM ego-motion label** — the first venue that can validate the ego-motion/
object-motion split the efference machinery was built for.

- `NES_SETUP.md` — options, decision, record→decode pipeline, SMB RAM map, ego-motion rationale (cited).
- `claude_code_nes_bridge.md` — S2.0 build spec: the NES→dataset bridge + decode sanity check.

Next step: **S2.0** — stand up the bridge and dump a first labelled SMB dataset. Then S2.1 (perception on real
pixels), S2.2 (ego-motion split vs the RAM label), then the world model / BFO / value / controller ladder.

(When Pac-Man closes, Section 1's `phase0–5/`, `paper/`, etc. move into a `section1/` folder; this `section2/`
holds the emulator bridge and the Mario work.)
