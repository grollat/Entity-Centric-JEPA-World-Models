# Head ↔ Computer Link + Body Simulator Bridge

*Hypertrail World Model · plugging the robotic head into a macOS body simulator · 2026-06-25*

This extends `DESIGN_robotic_eyes_prototype.md`. Goal: plug the head into a computer so you can
build and iterate a **robotic body simulator** that drives the head and trains the vision module
on a custom action set — using the *same* ROS 2 contract the head exposes to a physical body, so
sim and real are interchangeable.

Locked decisions: **switchable image source** (real cameras ↔ sim-rendered frames, no perception
code change), **MuJoCo on macOS** as the simulator.

---

## 1. The core idea: the simulator is just another body

The head already publishes its perception output and subscribes to a body's action stream over
ROS 2. A body simulator on your Mac becomes a participant on that same graph and plays the body's
role. Nothing on the head changes between "real body" and "simulated body" — that symmetry is the
whole point, and it is what lets you train in sim and deploy on hardware without a rewrite.

```
        HEAD (Pi 5 / Jetson, Linux, ROS 2)              MAC (macOS, MuJoCo, Python)
  ┌───────────────────────────────────────┐       ┌──────────────────────────────────┐
  │ camera node ─┐                         │       │  MuJoCo body sim                  │
  │              ├─► perception (M1→prop→  │       │   • kinematics + dynamics         │
  │ sim-frame ───┘    assoc→JEPA→residual) │  ◄──► │   • custom action set             │
  │              ▲         │               │ link  │   • (SiL) renders eye views       │
  │   image-source switch  │ publishes     │       │   • consumes slots, sends actions │
  │                        ▼               │       │                                   │
  │   /eyes/slots /eyes/gaze /eyes/surprise│ ────► │  subscribes                       │
  │   /body/action  /eyes/gaze_cmd         │ ◄──── │  publishes                        │
  └───────────────────────────────────────┘       └──────────────────────────────────┘
              ▲ ros2dds                                      ▲ native python
              └──────────── Zenoh bridge ───────────────────┘
```

## 2. The physical plug (head ↔ Mac)

Two ways to connect, both already supported by the hardware in the BOM:

**Gigabit Ethernet — robust primary.** One RJ45 from the head to the Mac (via a USB-C-to-Ethernet
adapter on the Mac side, already in the Design C parts). Use a link-local/static subnet so it
works with no router. This is the dependable, full-bandwidth path and the one to use for sustained
training runs.

**USB-C gadget mode — convenient single cable.** The Pi 5's USB-C port supports Ethernet-over-USB
(CDC-ECM/RNDIS via the official `rpi-usb-gadget` setup); the Jetson dev kit exposes the same over
its USB-C device port. You get power *and* a network link to the Mac over one cable — ideal for
benchtop dev. Caveat: a laptop USB port may not supply enough current for the head under load and
can cause brownouts, so for anything beyond light bring-up either power the head separately or fall
back to Ethernet. Treat USB-C gadget mode as the "quick iterate at the desk" path and Ethernet as
the "leave it running" path.

Either way the head is just an IP host on the Mac's network — the transport above it is identical.

Small add to the BOM (≈ $25): a USB-C data cable (gadget mode), a short Cat6 cable, and a
USB-C-to-Gigabit-Ethernet adapter for the Mac if you don't already have one.

## 3. Crossing the ROS 2 / macOS gap

ROS 2 is awkward to run natively on macOS (no first-class binaries). You do **not** need it there.
Keep ROS 2 entirely on the head and bridge to plain Python on the Mac:

**Recommended — Zenoh.** Run `zenoh-bridge-ros2dds` on the head (it transparently exposes ROS 2
topics over Zenoh). On the Mac, `eclipse-zenoh` has native Python bindings that install cleanly
with pip — no ROS install. MuJoCo (also pure Python on macOS) publishes/subscribes Zenoh keys that
mirror the ROS 2 topics. Low latency, no Docker, Mac-native. This is the path of least resistance
for a MuJoCo-on-Mac simulator.

**Simpler fallback — rosbridge + roslibpy.** Run `rosbridge_server` on the head; the Mac talks
JSON-over-WebSocket via `roslibpy`. Easiest to stand up and debug, slightly higher latency and
overhead — fine for early iteration, less ideal for high-rate image streaming.

**If you ever want full ROS 2 on the Mac:** run it in a Linux Docker container. Workable, but
heavier than Zenoh; only worth it if you need rclpy tooling on the Mac directly.

## 4. The switchable image source

Perception must not care whether pixels come from a real sensor or the simulator. Implement one
abstraction the perception node reads from, selected at launch by a parameter:

- **`image_source: camera`** (HiL) — the on-head camera node is the publisher. The eyes see the
  real world; only the body + action set are simulated. Best for grounding efference copy on real
  optics and lenses.
- **`image_source: sim`** (SiL) — MuJoCo renders each eye's view (two cameras placed in the scene
  at the inter-ocular baseline, matched FoV/resolution) and publishes them on the same image topic
  the perception node subscribes to. Cameras bypassed. Fully reproducible; trains perception +
  world model entirely in sim.

Because both publish to the identical topic with the identical message type, switching is a
one-line config change and the proposer/associator/JEPA code never knows the difference. Two
practical notes: keep the sim camera intrinsics (FoV, resolution, and ideally a luminance-faithful
render) matched to the real sensor so the M1 magno/parvo split behaves the same in both modes; and
in SiL you can optionally run perception on the Mac for fast iteration (no head needed), then move
it back onto the head to validate the real compute path — same code, same topics.

## 5. The topic contract (sim and real, identical)

This is the integration surface a body — physical or simulated — implements.

| Topic | Dir (head's view) | Type (suggested) | Meaning |
|---|---|---|---|
| `/eyes/image_left`, `/eyes/image_right` | in (from source) | `sensor_msgs/Image` | eye views; from camera node (HiL) or MuJoCo (SiL) |
| `/eyes/slots` | out | custom `SlotArray` | structured slots `(position, orientation, presence, appearance/id)` per entity |
| `/eyes/gaze` | out | `JointState` | current eye pan/tilt + IMU head pose |
| `/eyes/surprise` | out | `sensor_msgs/Image` (1-ch) | predictive residual ε / saliency map |
| `/eyes/gaze_cmd` | in | `JointState` | look-at / saccade target for the eye servos |
| `/body/action` | in | custom `ActionVector` | the body's custom action + proprioception stream (efference copy) |
| `/body/clock` | in (SiL) | `rosgraph_msgs/Clock` | sim time, so the head runs on sim-time in SiL |

In SiL the simulator owns the clock and steps the world; the head consumes sim frames + actions
and returns slots/surprise, closing the loop. In HiL real time governs and `/body/clock` is unused.
Define `SlotArray` and `ActionVector` once and freeze them — every body integrator and every
training script depends on these two shapes.

## 6. Recommended bring-up order

Stand up the link and contract before any robot body work, because everything downstream rides on
them. First, get the Mac on the head's network (Ethernet or USB-C gadget) and prove a Zenoh
round-trip: a trivial Mac publisher → head subscriber and back. Second, wire the image-source
switch and run SiL with a *static* MuJoCo scene — confirm rendered frames flow into perception and
`/eyes/slots` come back sensible. Third, add a minimal MuJoCo body (a couple of actuated joints +
a defined action vector), publish `/body/action`, and close the active loop: the body moves, the
eyes are commanded, perception predicts the consequences. Only then grow the body model and the
custom action set. Validate the same milestone you target in pure sim — does action-conditioned
binding (efference copy) emerge — but now with the real head in the loop in HiL.

## 7. Starter stub

`sim_bridge/body_sim_mujoco.py` (in this folder) is a runnable skeleton of the Mac side: it opens
a MuJoCo model, bridges the topic contract over Zenoh, renders two eye cameras for SiL, steps the
sim, publishes `/body/action` + eye images, and consumes `/eyes/slots`. It is intentionally
minimal — the integration shape, not a finished body — so you can drop in your own MJCF model and
action set. Fill in the `TODO` markers.

---

*Files: `SIMULATOR_BRIDGE_design.md`, `sim_bridge/body_sim_mujoco.py`. Builds on
`DESIGN_robotic_eyes_prototype.md` + `BOM_robotic_eyes_prototype.xlsx`.*
