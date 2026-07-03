# Combat front-end — techniques reference

The fused localizer + tracker (`phase2/portability/fused_seed.py`, `motion_seed.py`) turns raw pixels into
**identity-stable entity coordinates** for the position-indexed binder. It answers two questions with two
complementary detectors (the magnocellular / parvocellular split of biological vision) and a tracker that
fuses and stabilizes them:

- **Where is each entity this frame?** → motion channel ⊕ appearance channel.
- **Which detection is which entity over time?** → the tracker.

Pipeline: `frames → [motion channel] + [appearance channel] → fusion selector → tracker → slot positions → binder`.

---

## Stage 1 — Motion channel (magnocellular)

### 1.1 Optical flow (general)
A per-pixel estimate of apparent motion between two consecutive frames: a 2-D vector field `(dx, dy)`
giving, for each pixel, where its content moved to in the next frame. **Dense** flow estimates a vector at
*every* pixel (vs **sparse** flow, e.g. Lucas–Kanade, which tracks only selected feature points). We need
dense flow because we want to segment whole moving regions, not track pre-chosen points.

### 1.2 Farnebäck dense optical flow  ← the specific algorithm
Gunnar Farnebäck's method (2003), `cv2.calcOpticalFlowFarneback`. How it works:
1. **Polynomial expansion.** Each pixel's local neighbourhood in each frame is approximated by a quadratic
   polynomial in the local coordinates: `f(x) ≈ xᵀA x + bᵀx + c`. The coefficients `(A, b, c)` summarize the
   local image structure (intensity, gradient, curvature).
2. **Displacement from coefficient change.** If frame 2 is frame 1 shifted by a displacement `d`, the
   polynomials are related by that shift. Equating them lets you **solve for `d`** from how the linear
   coefficient `b` changes between frames — algebraically, `d ≈ −½ A⁻¹ Δb`.
3. **Robustness + large motion.** The estimate is averaged over a neighbourhood (assumes neighbouring
   pixels move similarly) and run **coarse-to-fine over an image pyramid**, so displacements larger than one
   pixel are caught at coarse scales and refined at fine ones.

Output: a `(H, W, 2)` flow field per frame pair (so `T` frames → `T−1` fields). In our code this is the
`farneback()` helper in `combat_rotation_probe.py`, reused by both the localizer and the curl/rotation probe.
*Why this one:* it's dense, classical (no training, no labels — game-agnostic), and robust enough on small
blobs at our scale.

### 1.3 Flow magnitude + adaptive percentile threshold (the "motion floor")
Per pixel, **magnitude** = `√(dx² + dy²)` — how fast that pixel moved, direction discarded. To separate
moving foreground from static background/noise we threshold it. The threshold is **adaptive**: the 92nd
percentile of the frame's magnitude distribution, floored at `0.5`. Adaptive (percentile) so it scales with
the scene's overall motion level rather than a fixed constant; floored so a near-static frame doesn't
threshold pure noise into spurious blobs. This is what makes the channel **clutter-immune**: static maze
walls have ~zero flow, fall below the floor, and are simply absent from the moving mask.

### 1.4 Connected-components labeling
`scipy.ndimage.label` on the thresholded binary mask: it assigns the same integer label to every maximal
set of foreground pixels that are spatially connected (orthogonal/4-neighbour adjacency by default). Each
label = one candidate moving object. This is **"common fate" (Gestalt grouping) made concrete**: pixels that
are *both moving and contiguous* become one object proposal.

### 1.5 Minimum-area filter
Components smaller than `spawn_area` (≈4 px) are discarded — removes single-pixel flicker and flow noise
that survived the threshold.

### 1.6 Motion-weighted centroid
Each surviving component is reduced to one position: the **flow-magnitude-weighted average** of its pixel
coordinates,
`pos = Σ (xᵢ · magᵢ) / Σ magᵢ`. Weighting by magnitude lets the fastest-moving pixels dominate the estimate,
which sharpens the localization of the moving part of the object. Output of Stage 1: a list of **motion
proposals** (one point per moving blob), `_proposals()` in the code.

---

## Stage 2 — Appearance channel (parvocellular)

### 2.1 Transporter keypoints
The learned appearance detector (`SeedCandidates.keypoints`, wrapping the Transporter, Kulkarni et al.
2019). The Transporter is a CNN trained **self-supervised** (no labels) to find `K` keypoints by a
reconstruction objective: it reconstructs a target frame from a source frame by "transporting" features at
keypoint locations, which forces the keypoints onto the parts of the scene that move/change. Output: `K`
keypoints per frame. *Strengths:* sub-pixel, and it works on **stationary** objects (unlike motion).
*Weakness:* in clutter it fires on the most salient *part* (a barrel, a wall corner) rather than the object
centre.

### 2.2 Spatial-softmax (how a keypoint becomes a coordinate)
Each of the `K` output channels is a heatmap `H` over spatial locations. Spatial-softmax converts a heatmap
into a single differentiable sub-pixel coordinate:
1. softmax over all spatial positions → a probability map `p` (sums to 1);
2. the keypoint = the **expected coordinate** under `p`: `(Σ p_{ij} · x_j, Σ p_{ij} · y_i)`.
Because it's an expectation, the keypoint can land between pixels (sub-pixel) and is differentiable for
end-to-end training.

---

## Stage 3 — Fusion selector (channel-consistency, *not* motion-energy)

For each tracked entity, the localizer must pick which channel to trust **this frame**. The selector is
**consistency with the track's motion prediction** (see CV model, 4.1):

- **Pass 1 — appearance-if-consistent.** Match Transporter keypoints to each track's predicted position
  within a gate. A keypoint that **agrees** with the prediction is accepted (the clean, sub-pixel read). A
  keypoint that is **inconsistent** (a barrel/wall keypoint in clutter, far from the smooth prediction)
  exceeds the gate and is **rejected**.
- **Pass 2 — motion fallback.** Tracks unmatched by pass 1 fall back to the nearest motion proposal
  (Stage 1) within a wider gate.

So: *appearance where it agrees with where the object should be; motion-coherence where appearance is
corrupted.* The track's own motion model is the arbiter.

**Why not motion-energy.** The first version selected by local motion energy ("moving → motion, still →
appearance"). It regressed the clean games, because a fast clean-game mover (a paddle) was routed to the
noisier motion read. The channels were correct; the *selector* was wrong. Consistency-selection fixes it: a
paddle's keypoint agrees with its prediction, so it keeps the sub-pixel appearance read.

### 3.1 Speed-scaled (Mahalanobis-like) gate
The acceptance gate width is **not constant** — it scales with the track's speed:
`gate = refine·patch + 0.5·|velocity|`. Rationale: a fast object's constant-velocity prediction is less
certain, so the gate widens to still admit its true keypoint; a still object keeps a tight gate so a clutter
keypoint can't sneak in. This is a cheap stand-in for a **Mahalanobis gate** (a distance normalized by the
prediction's uncertainty covariance, as a Kalman filter would use) — here approximated by making uncertainty
grow with speed. Uses only `|velocity|`, no game constant (keeps it game-general).

---

## Stage 4 — Tracker (correspondence engine + variable-count allocator)

### 4.1 Constant-velocity (CV) motion model
Each track carries a position `p` and velocity `v`, and predicts the next frame by `pred = p + v` — a
zero-acceleration, first-order extrapolation. The simplest kinematic predictor; used both to gate
associations (Stage 3) and to coast through detection loss (4.5).

### 4.2 EMA velocity update
When a track matches a detection `q`, its velocity is updated by an **exponential moving average**
(a low-pass IIR filter): `v ← α·v + (1−α)·(q − p)`, with `α = vel_alpha`. Smooths the per-frame velocity
estimate so single noisy detections don't whipsaw the prediction.

### 4.3 Data association: cost matrix + Hungarian / greedy assignment
The core tracking problem: match this frame's detections to existing tracks. Build a **cost matrix** of
Euclidean distances between each track's prediction and each detection. The optimal solution is the
**Hungarian algorithm** (the polynomial-time optimum for the linear assignment problem — minimize total
matching cost). For our tiny entity count (≤4) the code uses the **greedy equivalent**: sort all
(track, detection) pairs by cost ascending and assign in order, skipping any track or detection already
taken. Identity through a **crossing** is preserved because association is to the *predicted* position
(velocity continuity), not to the nearest current point — the track going left stays the left track.

### 4.4 Gating
Any candidate match whose cost exceeds the gate is **rejected** (left unmatched), even if it's the cheapest
available. Prevents a track from grabbing an implausibly distant detection. (Stage 3's speed-scaled gate is
the appearance-pass version of this.)

### 4.5 Track lifecycle: spawn / confirm / kill — this *is* variable count
- **Spawn:** an unmatched motion proposal, far enough from every existing track, creates a **new** track
  (a new mover — e.g. a shell fired on `FIRE`). Capped at `max_tracks`.
- **Confirm:** a new track must survive `confirm_age` frames before it is allowed to claim a binder slot —
  so transient flow noise never gets a slot.
- **Kill:** a track that misses detection for `kill_after` frames is deleted (the object despawned).
Spawn/kill = slot **allocate/free**, which is exactly the variable-entity-count mechanism (2..5 entities).

### 4.6 Coasting / persistence
When a track has no matched detection, it **coasts**: `pos ← pred`, `vel ← vel · coast_decay`. The velocity
decays, so a stopped object's coasted position converges to where it came to rest (recovering the standstill
loss that pure motion-coherence can't). Crucially, a miss only increments the kill counter **if there was
real motion energy at the predicted location** (`_energy(...) > move_thresh`) — so a genuinely *still* object
isn't killed for failing to be re-detected by the motion channel. Coasting also carries a track through a
brief crossing-merge until the blobs separate again.

---

## Stage 5 — Output: slots, normalization, carry-forward

### 5.1 Slot assignment
`seed_positions()` maps confirmed tracks to a fixed set of `n_dynamic` slots, **oldest track first**; a track
**holds its slot for life** (stable identity = stable slot), frees it on death, and a new track may then take
the freed slot.

### 5.2 Coordinate normalization
Positions are converted from 84-px pixel space to the binder's normalized frame `[−1, 1]`:
`x_norm = x / 84 · 2 − 1`. This is the coordinate convention for bilinear sampling.

### 5.3 Carry-forward fill
If a slot has no position this frame (a momentary gap), it carries forward its last known position, so the
binder never receives a NaN.

### 5.4 What consumes it: the position-indexed binder (for context)
The binder reads features by **bilinear sampling** a small (3×3) patch of the conv feature map at the
normalized coordinate — bilinear interpolation lets a sub-pixel coordinate read a smooth weighted blend of
the four surrounding feature cells. This is why localization accuracy matters to ~1 conv-patch (≈8 px): miss
by more than that and the binder reads the wrong location.

---

## Quick recap (technique → one-line definition)

| Technique | What it is |
|---|---|
| Optical flow (dense) | per-pixel motion vectors between two frames |
| Farnebäck | dense flow via local quadratic (polynomial) expansion, solved coarse-to-fine on a pyramid |
| Percentile threshold | adaptive motion floor (92nd pct, ≥0.5) separating movers from static/noise |
| Connected components | group contiguous moving pixels into object blobs ("common fate") |
| Motion-weighted centroid | flow-magnitude-weighted mean position of a blob |
| Transporter | self-supervised CNN keypoint detector (no labels) |
| Spatial-softmax | heatmap → differentiable sub-pixel coordinate via expected position |
| Channel-consistency fusion | trust appearance where it agrees with the motion prediction, else motion |
| Constant-velocity model | predict next position as `p + v` (zero-acceleration) |
| EMA velocity | low-pass smoothing of the velocity estimate |
| Hungarian / greedy assignment | optimal (or greedy) matching of detections to tracks by a cost matrix |
| Gating (Mahalanobis-like) | reject matches beyond an uncertainty-scaled distance |
| Spawn/confirm/kill | track lifecycle = variable-count slot allocation |
| Coasting / persistence | extrapolate a track through brief detection loss (stops, crossings) |
| Bilinear sampling | sub-pixel feature read at the seed coordinate (the binder's consumer) |
