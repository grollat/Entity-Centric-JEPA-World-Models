# Robotic Eyes + World-Model Head — Prototype Design Proposal

*Hypertrail World Model · embodying the Phase 0 perception stack · 2026-06-25*

This proposes how to take the Phase 0 learned front-end (and the entity-centric JEPA world
model behind it) off the Mac and into a standalone, two-eyed robotic head you can 3D-print,
that exposes a peripheral/serial interface so any robot body can drive it and train the vision
module on a custom action set.

Locked decisions from our scoping: **actuated pan/tilt eyes**, **onboard edge compute**,
**ROS 2 over Ethernet/USB** as the body interface, **lean budget (~$300–600)**.

The companion file `BOM_robotic_eyes_prototype.xlsx` is the itemized bill of materials and cost
roll-up for all three designs below.

---

## 1. Why the hardware can be small

The single most important fact for sizing this build is that your models are tiny. The proposer
checkpoint is ~2 MB, the associator ~4 KB, and the world-model core is a compact conv stack —
not a transformer. The whole pipeline (M1 opponency → dense proposer → spatial-softmax →
foveal pose → learned associator → JEPA rollout) is dominated by a couple of small convolutions
and some cheap per-slot algebra. That means a $150 single-board computer with a small NPU runs
the perception loop in real time, and the lean budget is genuinely achievable rather than
aspirational. The expensive parts of robotics — big GPUs — are not what this architecture needs.

## 2. Mapping the Phase 0 stack onto hardware

The architecture already factors cleanly into stages, and each stage maps to a natural hardware
home. Keeping that mapping explicit is what makes the head a faithful embodiment of the model
rather than just a camera on a stick.

The **M1 opponent transform** (RGB → luminance / red-green / blue-yellow, the magno-vs-parvo
split) is the retina+LGN of the device. It is a per-pixel operation that wants to sit as close to
the sensor as possible — done on the SBC immediately on capture, or pushed onto the NPU as the
first layer. The biological signature you validated (isoluminant motion vanishes from the magno
channel, form survives in parvo) depends on luminance being computed faithfully, which is why
sensor choice and a global shutter matter for the motion channel.

The **dense proposer** (Transporter-style conv detector producing sub-pixel structured
detections) is the one genuinely conv-heavy block, so it is the natural occupant of the NPU /
edge GPU. Everything downstream — local spatial-softmax for sub-pixel position, the foveal
high-res pose crop, presence and appearance reads — is light and runs on the host CPU.

The **learned associator / re-id** (motion-primary data association across frames) and the
**JEPA rollout** are sequence operations over a handful of slots. They run comfortably on the
host CPU alongside ROS 2.

The **predictive-coding residual loop** (read ε = Φ − g(ẑ), the surprise) is where embodiment
earns its keep: on a real sensor, ε is also your motion-saliency and your "where to look next"
signal. This is what the eye actuators consume.

Finally, the **active loop / efference copy** (Stage 4: action → perception, self-caused pose)
is the reason the eyes are actuated at all. Pan/tilt servos with position feedback give the
model a real motor-command stream to bind against camera motion — the physical version of the
playground that the simulation can only approximate. This is the capability the Combat work
already identified as durable and general, now grounded in hardware.

## 3. Mechanical concept (shared across designs)

A two-eye head with a printed central housing. Each eye is a printed shell on a two-axis
(pan + tilt) gimbal: a base servo rotates the eye horizontally, a second servo nested in the
yoke tilts it vertically. The camera + lens sits at the front of the shell; the ribbon/USB
cable routes back through the pan axis (a printed cable channel, or a mini slip-ring/flex loop
for unlimited pan on the upgrade build). Inter-ocular distance is a printed parameter — leave
it adjustable in the CAD so you can experiment with the vergence baseline.

The central housing holds the compute board, the power distribution and buck converter, the
IMU (rigidly mounted so head pose is measured, not inferred), and the body connector on the
rear face. Ball bearings on the pan axes keep the gimbals smooth enough that servo feedback is
a usable efference signal rather than noise. Heat-set threaded inserts at every fastener point
make the head serviceable — you will open it often during bring-up.

Print in PETG if the head will live on a moving body (better impact and temperature tolerance);
PLA is fine for a benchtop prototype. One 1 kg spool covers two eye shells plus the housing
with margin.

## 4. Electrical + power

Two rails, deliberately separated. A clean logic rail powers the SBC (USB-C PD on the Pi, the
included supply on the Jetson). A separate 5 V / 5 A buck converter off the body battery powers
the servo rail, so motor current transients never brown out the compute. A fuse and a keyed
XT60/barrel input on the body harness protect against reversed or over-voltage body power.

Servos are addressed two ways depending on design. PWM micro servos (Design A/C) hang off a
single PCA9685 I2C driver — cheap and simple, but open-loop. Serial-bus servos (Design B,
Feetech STS3215) chain on one TTL line and report position, load and voltage back — that
feedback *is* the efference-copy signal, which is why the upgrade build is worth it once the
concept is proven.

## 5. The body interface (peripheral / serial connector)

This is the part that lets "any user connect to a robotic body and train the vision module on a
custom action set." It has two layers.

**Physical:** a single keyed circular connector on the rear of the head (an 8-pin GX16; 16 mm panel hole)
carrying everything a body needs to provide: battery power in, a Gigabit Ethernet pair (or
USB), and a couple of spare GPIO/serial lines for low-level triggers. One cable to mate the
head to a body. A GPIO breakout with screw terminals inside the head exposes the spare lines
for ad-hoc sensors during development.

**Logical (ROS 2):** the head boots as a ROS 2 node and presents a small, body-agnostic
contract over DDS:

- It **publishes** the perception output the body can act on: the structured slot set
  `(position, orientation, presence, appearance/identity)` per entity, the eye-gaze state
  (current pan/tilt + IMU head pose), and the predictive-residual / surprise map. These are the
  observations.
- It **subscribes** to two things from the body: gaze commands (look-at / saccade targets for
  the eye servos) and the body's own action/proprioception stream — the "custom set of actions"
  — which the active loop binds against perception as efference copy.

Because the contract is just ROS 2 topics, any body that can speak DDS (or bridge to it over
serial/USB via a micro-ROS agent on the ESP32 in the cheap rig) can drive the head and feed it
actions, without the head knowing anything body-specific. A body integrator implements a thin
adapter: publish your action vector, optionally publish gaze targets, consume the slots. That
adapter is the whole integration surface.

## 6. The three designs

### Design A — Lean Pi 5 onboard head  ·  *recommended*  ·  ≈ $496

A fully standalone head that fits the lean budget. Raspberry Pi 5 (8 GB) runs Ubuntu + ROS 2
and hosts M1, the spatial-softmax, the associator and the JEPA rollout; a Raspberry Pi AI HAT+
(Hailo-8L, 13 TOPS) carries the conv proposer. Two Camera Module 3 sensors on MG90S pan/tilt
gimbals driven by a PCA9685. BNO085 IMU for head pose, circular body connector, the two-rail
power scheme. This is the right first real build: it embodies the entire stack on-device, talks
ROS 2 natively, and leaves budget headroom. Its one compromise is open-loop PWM servos — fine
for saccades and gaze, weaker as an efference source than Design B.

### Design B — Jetson research head  ·  *upgrade*  ·  ≈ $731

Same mechanical concept, more capability. A Jetson Orin Nano Super (67 TOPS, PSU and cooling
included) gives ample room to run perception and world-model training on-device and to grow the
predictive loop. Global-shutter IMX296 cameras remove rolling-shutter skew, which directly
benefits the luminance/motion magno channel on fast movers. Feetech STS3215 serial-bus servos
give true position/load feedback — the efference-copy signal the active loop wants. NVMe storage
for datasets. This is the build to move to once Design A has proven the pipeline embodies
correctly; it crosses into mid-budget, which is the honest cost of closed-loop feedback plus a
global shutter.

### Design C — Tethered bring-up rig  ·  *start here this week*  ·  ≈ $202 (excl. host)

The fastest, cheapest way to get pixels-to-slots running on real moving cameras. Two USB
webcams, one or two SG90 servos on a single printed gimbal, an ESP32 bridging servo control and
GPIO to your Mac over USB (via micro-ROS or plain serial). Compute stays on the Mac you already
develop on. You lose standalone operation and the second actuated eye, but you can validate the
capture → M1 → proposer → associator path, the ROS 2 topic contract, and the basic gaze loop
before committing to the onboard build. Treat its parts as reusable into Design A.

## 7. Suggested build sequence

Start with Design C to de-risk software-on-real-cameras and lock the ROS 2 topic contract,
because that contract is what every later build and every body integrator depends on. Bring up
capture and M1 first, confirm the proposer and associator behave on live frames the way they do
on sim clips, then close the simplest gaze loop (point the eye at the peak of the residual map).
Only then print the Design A head and port the now-proven software onto it — the move from C to
A should be a hardware swap, not a software rewrite, if the ROS 2 boundary was honored. Move to
Design B when you specifically want global-shutter capture or servo feedback for the active-loop
work, not before.

A useful first integration milestone, mirroring the simulation's active-playground gate: mount
the Design A head, let it command its own eyes, and check that action-conditioned binding
(efference copy) emerges on real camera motion the way it did in Combat — i.e. the head predicts
the visual consequences of its own saccades.

## 8. Risks and honest caveats

The lean budget genuinely fits Design A, but only because we chose a Pi + NPU over a Jetson; if
you want the Jetson's headroom you are in mid-budget and that is unavoidable. Open-loop PWM
servos (A/C) limit how clean the efference-copy signal is — expect to want Design B's feedback
servos once you push the active loop. Rolling-shutter sensors (A/C) will distort fast motion in
the magno channel; for slow gaze and benchtop validation this is acceptable, for fast-mover work
it is not, which is the second reason B exists. Cable management across two pan axes is the most
fiddly mechanical detail — budget time for the slip-ring/flex routing. Finally, the BOM is
parts-only at June-2026 street prices with a 12% contingency for shipping and breakage; real
landed cost with international shipping and a printer you may still need is higher.

---

*Files: `BOM_robotic_eyes_prototype.xlsx` (itemized BOM + per-design totals). Architecture
references: `phase0/PLAN.md`, `phase0/LEARNED_FRONTEND_REPORT.md`.*
