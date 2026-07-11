# OPEN POINTS — known limitations / edge cases to solve later

Running list of deferred problems that are real but out of scope for the current step. Each: the problem, why it
matters, the current mitigation, and the eventual fix.

---

## OP-1 — Perception cannot easily assign/track MANY IDENTICAL objects in one scene
**Problem.** The perception front-end (Transporter keypoints + frozen-CNN features + the slot binder) localizes and
tracks objects by their **SHAPE / appearance**. When several objects in a scene are the *same shape* (and the field
clutter is also the same shape), the front-end cannot reliably (a) distinguish an object from the background/field,
nor (b) keep a **stable identity** for each of several identical objects across frames. Grayscale *value* differences
do not help — the CNN/Transporter key on shape, and the model's input is intentionally value-only-not-colour.

**Where it bit us.**
- **Pac-Man P5.0 (2026-07-02):** the first Pac-Man render drew Pac-Man, the 4 ghosts, and the maze-wall pillars all
  as identical squares. Result: the position-conditioned binder could not encode the mover's position (continuant
  decode R²≈0), the rollout lost to constant-velocity, and even a human "barely can't distinguish which is which."
- **Combat (phases 2–3):** two *identical* tanks could not be kept apart through crossings — three separate builds
  (tracker consistency 35% swap, orientation re-ID 66%, agency belief) all stalled on identical-object identity; it
  was ruled a research problem needing appearance re-ID, out of thesis scope at the time. Same root cause.

**Why it matters.** Genuinely identical, interchangeable objects (a swarm, a formation of identical units, multiple
identical enemies) are common. A general perception layer must eventually handle them without hand-assigned slots.

**Current mitigation (adopted for Pac-Man).** Give each object *type* a **distinct silhouette** (Pac-Man sprite,
ghost sprite, wall blocks, small pellet dots) so shape — not value — separates them. This makes the *types*
trackable; it does NOT solve keeping the **4 identical ghosts** individually identified through crossings (they share
the ghost silhouette) — but for the foveal-hybrid role slots we bind ghosts by ROLE (nearest/most-threatening), not
persistent identity, so per-ghost identity is not load-bearing here.

**Eventual fix.** A learned appearance/motion **re-identification** embedding per track (real MOT-style association),
so identical objects get stable identities from motion+context rather than shape alone; and/or accept role-based
(identity-free) binding wherever the objective is well-posed by role (the foveal-hybrid stance). Tracked as the
deferred "learned variable-count tracker with re-ID."

**Status:** deferred. Not blocking Pac-Man once types have distinct shapes + role-based ghost binding.

**Update (2026-07-03, FA.3).** The distinct-silhouette mitigation is now concrete and validated on the world model:
Pac-Man is a genuinely ROUND filled circle (`simulator/render.py` `_disc`, mouth facing motion) vs the dome ghosts
vs the square walls; combined with M1 colour + the dense occupancy field, the unified world model FIXED Pac-Man's
binding (continuant decode R²≈0 forked → **0.99** unified). So "distinct types by shape+colour + role-based binding"
suffices for the WORLD MODEL. The re-ID embedding remains deferred; the still-open piece is a Pac-Man PROPOSER for
the perceived-seed controller (the ghosts are still the 4-identical case for a per-frame detector).
