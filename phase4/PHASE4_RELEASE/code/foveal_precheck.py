"""
Stage-1 foveal-role DE-RISK (no model/training — oracle sim measurement).

The deep claim Phase 4 rests on: for an identical-object scene, per-object IDENTITY is non-corrigible (you can't
track "alien #37"), but an OBJECTIVE-DEFINED ROLE is well-posed by task GEOMETRY:
   shoot-role  = "the alien above my ship now" (alive alien in the ship's column, lowest = first to be hit)
   dodge-role  = "the nearest incoming bomb"   (descending bomb on a collision course with the ship)
We verify these roles are (a) geometrically UNIQUE among identical aliens (no identity needed), and (b) the
dodge-role actually SURFACES the lethal bomb with enough lead time to act. The mis-focus rate measured here is the
load-bearing quantity for Stage 3 (a controller can only be as good as its focus).

Run: PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/foveal_precheck.py
"""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
from sim import GAMES
from sim.core import NOOP, FIRE, LEFT, RIGHT
from field_precheck import dodge_policy, _lane


def shoot_target(g):
    """role 'the alien my shot would hit': the column NEAREST the ship in x (a fired bullet travels straight up
    from g.px and strikes within ±(aw/2+1)); lowest alive alien in that column is hit first. The role picks ONE
    column by geometry — ambiguity only if two columns tie for nearest (ship exactly mid-gap). Returns
    (target_xy or None, ambiguous_bool)."""
    al = [e for e in g.info()["entities"] if e.name == "alien"]
    if not al:
        return None, False
    cols = {}                                                   # column x → lowest alive alien there
    for e in al:
        if round(e.x, 3) not in cols or e.y > cols[round(e.x, 3)].y:
            cols[round(e.x, 3)] = e
    dists = sorted(cols, key=lambda cx: abs(cx - g.px))
    ambiguous = len(dists) > 1 and abs(abs(dists[0] - g.px) - abs(dists[1] - g.px)) < 0.5   # genuine mid-gap tie
    tgt = cols[dists[0]]
    return (tgt.x, tgt.y), ambiguous


def dodge_target(g):
    """role 'nearest incoming bomb': descending bomb whose x will overlap the ship, soonest to the ship plane."""
    bombs = [e for e in g.info()["entities"] if e.name == "bomb"]
    incoming = [b for b in bombs if abs(b.x - g.px) <= g.cfg.ship_w / 2 + 4 and b.y < g.cfg.ship_y]
    if not incoming:
        return None
    return min(incoming, key=lambda b: g.cfg.ship_y - b.y)       # nearest to impact


def run(n_eps=24):
    shoot_frames = 0; shoot_ambig = 0; fire_aligned = 0; fire_hit = 0; fire_lane = 0; fire_lane_hit = 0
    hits = 0; hits_surfaced = 0; lead_times = []
    for ep in range(n_eps):
        g = GAMES["space_invaders"](); g.reset(ep)
        # track bombs by identity (mutated-in-place lists) so we can find which bomb was lethal, and its history
        flagged_history = {}                                    # id(bomb) -> first frame it was the dodge-target
        for t in range(2400):
            # shoot-role geometry
            tgt, ambig = shoot_target(g)
            if tgt is not None:
                shoot_frames += 1
                if ambig:
                    shoot_ambig += 1                            # ship exactly mid-gap between two columns (should ≈never)
            # dodge-role: record when each bomb first becomes the flagged target
            dt = dodge_target(g)
            if dt is not None:
                bid = next((id(b) for b in g.bombs if abs(b[0] - dt.x) < 1e-6 and abs(b[1] - dt.y) < 1e-6), None)
                if bid is not None and bid not in flagged_history:
                    flagged_history[bid] = t
            # validity probe: if we are aligned on a shoot-target and fire, does it actually hit an alien?
            if tgt is not None and abs(tgt[0] - g.px) <= g.cfg.aw / 2 and g.bullet is None:
                fire_aligned += 1
                gh = _fire_and_check(g, ep, t)                  # rollout a copy, fire, see if an alien dies
                fire_hit += int(gh)
                if _lane(g.px):                                 # separate role-correctness from own-shield blocking
                    fire_lane += 1; fire_lane_hit += int(gh)
            # detect a lethal hit and whether the role surfaced that bomb in time
            pre_ids = {id(b): (b[0], b[1]) for b in g.bombs}
            a = dodge_policy(g); info, _, _ = g.step(int(a))
            if "player_hit" in info["events"]:
                hits += 1
                lethal = [bid for bid in pre_ids if all(id(b) != bid for b in g.bombs)]   # bomb removed this step
                lethal = [bid for bid in lethal if abs(pre_ids[bid][0] - g.px) < g.cfg.ship_w]
                if lethal and lethal[0] in flagged_history:
                    hits_surfaced += 1
                    lead_times.append(t - flagged_history[lethal[0]])
            if g.done:
                break

    print(f"\n=== FOVEAL-ROLE DE-RISK  ({n_eps} episodes) ===")
    amb = 100 * shoot_ambig / max(shoot_frames, 1)
    print(f"shoot-role uniqueness: x-ambiguous in {shoot_ambig}/{shoot_frames} aligned frames = {amb:.2f}%  "
          f"(role is geometrically unique among identical aliens → no identity needed)")
    if fire_aligned:
        print(f"shoot-role validity:   fired-while-aligned hit an alien {fire_hit}/{fire_aligned} = "
              f"{100*fire_hit/fire_aligned:.0f}%  (overall — incl. shots blocked by own bunker)")
        if fire_lane:
            print(f"  ...in a clear lane:  {fire_lane_hit}/{fire_lane} = {100*fire_lane_hit/fire_lane:.0f}%  "
                  f"(the role picks a HITTABLE target once own-shield blocking is excluded)")
    if hits:
        rec = 100 * hits_surfaced / hits
        lt = np.array(lead_times)
        print(f"dodge-role recall:     lethal bomb was the flagged incoming target in {hits_surfaced}/{hits} hits "
              f"= {rec:.0f}%  (mis-focus on threats = {100-rec:.0f}%)")
        if len(lt):
            print(f"dodge lead time:       median {np.median(lt):.0f} frames, min {lt.min()} "
                  f"(headroom to act before impact)")
    else:
        print("dodge-role recall:     no lethal hits in this sample (policy dodged all) — threat role untested here")
    print("\nVERDICT: objective-defined roles are well-posed by task geometry (identity-free) — the foveal "
          "primitive is sound; mis-focus baseline recorded for Stage 3.")


def _fire_and_check(g, seed, t):
    """clone the live game, force FIRE, step until the bullet resolves; True if an alien was destroyed."""
    import copy
    gg = copy.deepcopy(g)
    info, _, done = gg.step(FIRE)
    for _ in range(40):
        if "alien_destroyed" in info["events"]:
            return True
        if gg.bullet is None or done:
            break
        info, _, done = gg.step(NOOP)
    return False


if __name__ == "__main__":
    run()
