"""
build-11 LABEL DIAGNOSTIC (cheap, eval-only true state) — before iterating the presence head, check whether the
supervision even contains a learnable FIRE→spawn / hit→disappear signal at the sampled cadence.

We compare three signals per episode:
  • TRUE spawn onset   : true shell-count increases (from episode()'s ground-truth shell list)
  • TRUE disappearance : true shell-count decreases
  • MOT presence       : the labels the head is actually trained on (mot_to_slots presence transitions)
and cross-correlate them against the PLAYER's FIRE action to localize lag and attribution.

    python -m portability.combat_spawn_diag
"""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim import FIRE
import portability.combat_episodes as ce
from portability.combat_blob_mot import BlobMOT
from portability.combat_vc import mot_to_slots, NS


def true_counts(shells):
    return np.array([len(s) for s in shells], np.int32)


def run(n_eps=20, base=98000, K=8):
    mot = BlobMOT(max_tracks=NS)
    fire_total = 0
    # true spawn onsets binned by lag after a FIRE action
    fire_then_truespawn = np.zeros(K + 1)        # P(true count increases at t+k | FIRE at t)
    fire_frames = 0
    true_spawns = 0; true_disap = 0; n_frames = 0
    spawns_within_1_of_fire = 0                   # true spawns at t+1 attributable to player FIRE at t
    # MOT lag vs true onset
    mot_spawn_lags = []                           # for each true spawn onset, nearest MOT spawn lag (frames)
    mot_spawn_events = 0; true_spawn_events = 0
    for ep in range(n_eps):
        f, tanks, head, a, shells = ce.episode(base + ep, decorrelate=False, policy="aim")
        if len(f) < 8:
            continue
        a = np.asarray(a)
        tc = true_counts(shells)                  # true shell count per frame
        dtc = np.diff(tc)                         # +1 spawn, -1 disappear (per true step)
        n_frames += len(f)
        true_spawns += int((dtc > 0).sum()); true_disap += int((dtc < 0).sum())
        fire_idx = np.where(a == FIRE)[0]
        fire_frames += len(fire_idx)
        # lag histogram: after a FIRE at t, did true count increase at t+k?
        for t in fire_idx:
            for k in range(K + 1):
                if t + k < len(tc) - 1 and (tc[t + k + 1] - tc[t + k]) > 0:
                    fire_then_truespawn[k] += 1
            if t + 1 < len(tc) and (tc[t + 1] - tc[t]) > 0:
                spawns_within_1_of_fire += 1
        # MOT spawn onsets vs true spawn onsets
        _, pres = mot_to_slots(mot.track(f))
        mot_spawn_frames = np.where((pres[1:] > 0.5).sum(1) > (pres[:-1] > 0.5).sum(1))[0] + 1
        true_spawn_frames = np.where(dtc > 0)[0] + 1
        mot_spawn_events += len(mot_spawn_frames); true_spawn_events += len(true_spawn_frames)
        for ts in true_spawn_frames:
            if len(mot_spawn_frames):
                mot_spawn_lags.append(int(mot_spawn_frames[np.argmin(np.abs(mot_spawn_frames - ts))] - ts))
    fr = max(1, fire_frames)
    print("=" * 84)
    print(f"BUILD-11 LABEL DIAGNOSTIC — {n_eps} aim episodes, {n_frames} frames")
    print("-" * 84)
    print(f"  PLAYER FIRE frames: {fire_frames}   |   true spawn events: {true_spawns}   true disappear: {true_disap}")
    print(f"  true spawns at t+1 immediately after a player FIRE: {spawns_within_1_of_fire}/{fire_frames} "
          f"= {100*spawns_within_1_of_fire/fr:.1f}%   <-- the *clean* player-fire→spawn signal")
    frac_player = spawns_within_1_of_fire / max(1, true_spawns)
    print(f"  => player-FIRE explains only {100*frac_player:.0f}% of all spawns; "
          f"the rest ({100*(1-frac_player):.0f}%) are OPPONENT shells (uncorrelated with the player's action)")
    print("-" * 84)
    print("  P(true count increases at t+k | player FIRE at t)  — where is the spawn relative to the action?")
    for k in range(K + 1):
        bar = "#" * int(60 * fire_then_truespawn[k] / fr)
        print(f"    t+{k}: {100*fire_then_truespawn[k]/fr:5.1f}%  {bar}")
    print("-" * 84)
    lags = np.array(mot_spawn_lags)
    if len(lags):
        print(f"  MOT spawn-onset lag vs TRUE spawn-onset:  median {np.median(lags):+.0f}  "
              f"mean {lags.mean():+.1f}  |lag|<=1: {100*np.mean(np.abs(lags)<=1):.0f}%   (frames)")
    print(f"  MOT spawn events {mot_spawn_events} vs true {true_spawn_events}  "
          f"(ratio {mot_spawn_events/max(1,true_spawn_events):.2f}; >>1 ⇒ MOT id-flicker manufactures spurious spawns)")
    print("=" * 84)


if __name__ == "__main__":
    run()
