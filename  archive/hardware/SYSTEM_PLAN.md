# Full System Plan — Protocol-Droid Head with Robotic Eyes + World Model

*Hypertrail World Model · embodied perception build · 2026-06-25*

The complete plan for a standalone, 3D-printed humanoid head (protocol-droid homage, in the
C-3PO spirit) housing two actuated robotic eyes and the Design A electronics that run the Phase 0
perception stack and the JEPA world model on-device, with the ROS 2 body/simulator interface
already specified in the companion docs.

This document is the master index. It pulls together:

- `DESIGN_robotic_eyes_prototype.md` — the three hardware designs and architecture-to-hardware mapping (we build **Design A**).
- `BOM_robotic_eyes_prototype.xlsx` — the itemized bill of materials and costs.
- `SIMULATOR_BRIDGE_design.md` + `sim_bridge/body_sim_mujoco.py` — plugging the head into a macOS MuJoCo body simulator.
- `cad/generate_head.py` — the parametric source that generates every printable part.
- `cad/stl/*.stl` — the eight ready-to-slice meshes.
- `cad/preview/*.png` — renders of each part (and `_contact_sheet.png`).

A note on the look: this is an **original homage** design, not a screen-accurate C-3PO replica.
It captures the protocol-droid silhouette — angular gold faceplate, recessed eyes, brow ridge,
vocoder mouth — as functional, printable geometry. Cosmetics are first-revision; the engineering
(eyeballs, gimbals, screw sockets, electronics bay) is the real deliverable.

---

## 1. What the system is

A self-contained head you can bolt to any robot body (or to a desk stand) and drive over ROS 2.
Inside: two camera "eyeballs," each on a two-axis (pan + tilt) micro-servo gimbal, looking out
through the faceplate's eye sockets; a Raspberry Pi 5 + AI HAT+ on a printed electronics tray in
the skull running M1 opponency → conv proposer → spatial-softmax → foveal pose → learned
associator → JEPA rollout → predictive-residual loop; an IMU for head pose; a power board; and a
single keyed body connector at the rear. The eyes saccade, verge and foveate; the action stream
from the body (real or simulated) trains the vision module's active loop as efference copy.

The functional pipeline, power scheme, body interface and simulator bridge are all detailed in the
companion docs and not repeated here — this plan focuses on the **physical build**: the printed
parts, the hardware that joins them, and the assembly + bring-up sequence.

## 2. The printable parts

Eight parts, all watertight, all inside a 256 × 256 × 256 mm build volume. Dimensions are
outer-bounding-box (mm). Every structural joint uses **brass heat-set threaded inserts** (melted
into printed bosses) rather than self-tapping into plastic — far more durable for a part you will
open repeatedly.

| Part | File | Size (mm) | Role | Screw features |
|---|---|---|---|---|
| Eyeball — front | `eyeball_front.stl` | 44×45×27 | Front shell: lens aperture (ø10), internal camera bosses, **bottom pan-mount pad** | 4× M2 inserts (camera), 3× M2 inserts (seam), M2.5 pan-horn screw |
| Eyeball — rear | `eyeball_rear.stl` | 42×44×18 | Rear cap: cable exit; closes over the installed camera | 3× M2 seam clearance |
| Tilt frame | `tilt_frame.stl` | 95×41×27 | Carries **both pan servos** (one under each eye) + central hub to the tilt servo; the whole frame pitches up/down | 2× MG90S pockets, central horn hub (M2.5) |
| Tilt bracket | `tilt_bracket.stl` | 34×30×44 | Static; holds the **single central tilt servo**, bolts to the tray; its horn drives the frame hub | MG90S pocket, 2× M3 feet to tray |
| Head — faceplate | `head_faceplate.stl` | 150×89×200 | Front shell: eye sockets, brow, vocoder mouth | 6× M3 rim inserts |
| Head — backskull | `head_backskull.stl` | 150×89×190 | Rear shell: vents, neck hole, body-connector port, tray + rear-wall board bosses | 6× M3 rim clearance + counterbores, 4× M3 tray, 2× M2.5 board-wall inserts |
| Neck base | `neck_base.stl` | 104×104×18 | Flanged ring: head ↔ body/stand, cable passthrough | 4× M3 body bolts, 4× M3 inserts up into skull |
| Electronics tray | `electronics_tray.stl` | 90×72×10 | Mounts Pi 5 + AI HAT stack; bolts into skull | 4× M2.5 Pi standoffs, 4× M3 corner mounts |

The eye sockets are on a 62 mm inter-ocular baseline (human-like) with ø49 openings so each ø44
eyeball clears as it moves. **Eye kinematics — shared tilt + dual pan (3 servos):** each eye sits on
its own vertical **pan** servo, so the two eyes turn left/right *independently* (vergence). Both pan
servos ride a single **tilt frame** that pitches up/down, driven by **one central tilt servo** — so
the eyes tilt *together* (yoked, exactly like human vertical gaze). This is the layout that actually
fits: a direct-drive tilt servo at each eye would have to sit outboard in the thin front-corner of
the skull and would poke through the side (it needs a ~265 mm-wide head — see the check). Putting the
tilt servo central and low keeps every servo inside the shell. Edit any dimension in the `PARAMS`
dict at the top of `cad/generate_head.py` and re-run to regenerate every STL.

### Fit check (`cad/FIT_CHECK.txt` + `cad/check_servos.py`, auto-generated)

`generate_head.py` runs a quantitative cavity + interference check on **real datasheet dimensions**,
including an explicit **servo-body-vs-eyeball** and **servo-vs-servo** test (`check_servos.py` does
the same comparison standalone, and shows *why* the old outboard-tilt design failed). Current
verdict: **cavity-fit PASS, interference PASS** — both pan servos and the central tilt servo sit
fully inside the shell (8/8 corners) and clear both eyeballs and each other; the Pi 5 (85×56) + AI
HAT+ stack and the tray fit the rear cavity; the two ø44 eyeballs clear each other with an **18 mm
edge gap** in ø49 sockets (5 mm dia clearance). Two placement consequences the check surfaced and
the parts now reflect: the **PCA9685 and buck converter do not fit on the tray beside the Pi** — they
mount on short standoffs against the lower rear wall (M2.5 inserts added to the backskull); and the
**IMU mounts on the inner forehead**, not the tray, to clear the Pi and to rigidly sense head pose.

> Cooling caveat (from the dimension check): the official **Active Cooler (30 mm fins) and the AI
> HAT+ compete for the same space** above the Pi. Use a **GPIO stacking header (~8.5 mm) + 16 mm
> standoffs** to seat the HAT above the cooler (tight airflow but works), *or* swap the active cooler
> for a low-profile heatsink. A stacking header is added to the order list.

## 3. Print settings (FDM)

PLA is fine for a benchtop build; choose **PETG** if the head will ride a moving body (better heat
and impact tolerance). Suggested profile: 0.2 mm layers, 3 perimeters, 20–25 % infill for the
shells and 40 %+ for the gimbals and tray (they carry load). Print the faceplate face-down and the
backskull open-side-down, both with supports for the internal bosses and the brow overhang. The
eyeball hemispheres print flat-side-down (no supports needed for the domes; light supports for the
internal camera bosses). Gimbals and tray print as-oriented. Expect roughly a 1 kg spool for the
whole head with margin.

Tip: print one eyeball pair and one gimbal **first** as a fit test for your servos and camera
before committing to the big shell prints — servo and insert tolerances vary by printer.

## 4. Hardware (fasteners + inserts) — additions to the BOM

The electronic BOM is in the spreadsheet; the printed build adds only fasteners and inserts:

| Item | Qty | Notes |
|---|---|---|
| M3 heat-set inserts + M3 socket screws (6–10 mm) | ~24 | Rim joins, gimbal mounts, tray, neck |
| M2.5 heat-set inserts + screws | ~8 | Pi 5 standoffs, servo-horn screws |
| M2 heat-set inserts + screws / self-tap | ~16 | Camera mounts, eyeball equator, servo tabs |
| Soldering iron heat-set tip | 1 | To install brass inserts |
| Filament (PLA/PETG, 1 kg) | 1 | Already in the spreadsheet |
| 4 × 4 mm dowel pins (optional) | 4 | Extra alignment at the face/skull seam |

Budget impact is ~$20–30 on top of the Design A total (≈ $496), so the full head build lands in
the low-to-mid lean range.

## 5. Assembly sequence

Build outward from the eyes, because everything else registers to them.

First, the **eye modules**. Mount each Camera Module 3 to the four M2 bosses inside an
`eyeball_rear`, route its ribbon out the rear hole, and close the two hemispheres with three M2
screws into the equator inserts. The lens looks out the front aperture. You now have two sealed
ø44 eyeballs with a ribbon tail each.

Second, the **eye-motion mechanism** (shared tilt + dual pan). Seat the two pan servos in the
`tilt_frame` pockets (one under each eye, shafts up) and bolt each eyeball's bottom pad to its pan
horn — now each eye turns left/right independently. Seat the single tilt servo in the `tilt_bracket`,
bolt the bracket to the tray, and couple the tilt servo's horn to the frame's central hub — now the
whole frame (both eyes) pitches up/down together. Centre all three servos (write neutral PWM) before
tightening horns so the gaze range is symmetric.

Third, the **faceplate**. Bolt each pan bracket to the four M3 gimbal-mount inserts behind its eye
socket. Check the eye clears the ø49 socket through its full pan/tilt sweep; trim travel in
firmware if it kisses the rim. Mount the BNO085 IMU rigidly to an inner boss so head pose is
measured.

Fourth, the **electronics**. Stack the AI HAT+ on the Pi 5, fit the active cooler, and screw the
stack to the tray's M2.5 standoffs. Add the PCA9685 servo driver and the buck converter to the tray.
Then bolt the tray into the backskull's four M3 inserts.

Fifth, **wiring**. Camera ribbons → Pi CSI ports. The four servo signal/power leads → PCA9685
(driven over I2C from the Pi); servo power from the buck rail, logic from the Pi — keep the two
rails separate per the design doc. IMU → I2C. Body connector (rear port) → power-in to the buck and
Ethernet to the Pi. Leave service slack and tie ribbons away from the gimbals' sweep.

Finally, **close up**. Mate faceplate to backskull (6× M3 from the back, into the faceplate rim
inserts; optional dowel pins for alignment). Bolt the neck base to the skull's neck opening and run
the body harness through it. Power on; the head boots into ROS 2 and starts publishing slots.

## 6. Software + simulator bring-up (pointers)

The on-head software is the existing Phase 0 stack plus a thin ROS 2 wrapper exposing the topic
contract in `SIMULATOR_BRIDGE_design.md §5`. Bring it up in the order that doc recommends: prove
the Mac↔head link and a Zenoh round-trip, run the image-source switch in SiL against a static
MuJoCo scene, then add a minimal body + action vector and close the active loop. The headline
embodiment milestone mirrors the simulation's active-playground gate — does action-conditioned
binding (efference copy) emerge on the real head as it did in Combat — now validated in hardware.

## 7. Phased build plan

The sensible path overlaps cheap software de-risking with incremental hardware. Start on the
**tethered bring-up rig (Design C)** to lock the ROS 2 contract and the perception-on-real-cameras
path while you wait on printed parts and ordered components — no head needed yet. In parallel,
**print and fit-test one eye module + gimbal** to dial in servo and insert tolerances. Once both
are healthy, **print the full head and assemble Design A**, porting the now-proven software as a
hardware swap rather than a rewrite. Then **stand up the MuJoCo body simulator** on your Mac and
close the loop in SiL and HiL. Only move to **Design B** (Jetson, global shutter, feedback servos)
when you specifically need its capabilities for the active-loop work.

| Phase | Goal | Gate |
|---|---|---|
| 0 | Tethered rig + ROS 2 contract frozen | slots flow from live USB cameras |
| 1 | Eye + gimbal fit test | servo fits pocket, camera mounts, eye sweeps clean |
| 2 | Full head printed + assembled (Design A) | standalone boot, both eyes tracking, ROS 2 publishing on-head |
| 3 | MuJoCo body sim bridged | SiL render → slots; HiL action → perception |
| 4 | Active loop embodied | efference copy emerges on the real head |
| 5 (optional) | Design B upgrade | global-shutter + feedback-servo active loop |

## 8. Risks and v1 simplifications

These are honest first-revision caveats, not blockers.

The eye mechanism is **shared tilt + dual pan**: the two eyes tilt up/down together (yoked), which
matches human vertical gaze but means you can't aim one eye up and the other down — independent tilt
isn't needed for vision. Each eye still pans independently for vergence. The tilt frame is
**cantilevered** off the central tilt servo's horn (no idler bearing); for a light hollow-PLA eye
pair on MG90S this is fine, and the v2 upgrade if you load it heavier is an idler pivot on the far
side of the frame, or the pushrod variant. Servo-pocket and heat-set-insert
tolerances vary by printer, which is exactly why Phase 1 is a fit test before the big prints.
Cable management across two pan axes is the fiddliest part — leave slack and consider the
flex/slip-ring option from the BOM. The faceplate cosmetics are functional-first; sanding,
filling and a gold paint pass are where the C-3PO character really lands, and none of that affects
function. Finally, Design A's open-loop PWM micro-servos give a usable but noisier efference signal
than Design B's feedback servos — fine to prove the loop, worth upgrading later.

## 9. File index

```
hardware/
├── SYSTEM_PLAN.md                  ← this file (master plan)
├── DESIGN_robotic_eyes_prototype.md
├── BOM_robotic_eyes_prototype.xlsx
├── SIMULATOR_BRIDGE_design.md
├── sim_bridge/
│   └── body_sim_mujoco.py          ← macOS MuJoCo body-sim skeleton
└── cad/
    ├── generate_head.py            ← parametric source (edit PARAMS, re-run)
    ├── stl/                        ← 8 printable meshes
    └── preview/                    ← per-part PNGs + _contact_sheet.png
```

*Regenerate all CAD: `cd hardware/cad && pip install trimesh manifold3d numpy && python generate_head.py`.*
