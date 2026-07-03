"""
GATE 0 — the M1 colour model's decisive test on controlled clips:
  (a) ISOLUMINANT DISSOCIATION — a box differing from the field ONLY in hue at MEASURED equal luminance is
      INVISIBLE to the magno/luminance motion channel (|ΔL|≈ background) yet DETECTED by the parvo/chroma channel.
  (b) MAGNO COLOUR-BLINDNESS — an isoluminant scene is FLAT in luminance (std(L)≈0) while chroma carries the form.
  (c) control — a LUMINANT moving box IS seen by magno (sanity the channel works).

    python gate0_color.py
"""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from softcolor import moving_box_clip
import m1_opponency as m1


def at_box(resp, cen, box=8):
    vals = []
    for t in range(len(resp)):
        cx, cy = cen[min(t, len(cen) - 1)]; a, b = int(cx - box / 2), int(cy - box / 2)
        patch = resp[t, max(0, b):b + box, max(0, a):a + box]
        if patch.size:
            vals.append(float(patch.mean()))
    return float(np.mean(vals)) if vals else 0.0


def run():
    iso, cen, Li = moving_box_clip(L_field=80, L_box=80, hue_field=0.33, hue_box=0.62)   # ISOLUMINANT
    lum, cen2, Ll = moving_box_clip(L_field=80, L_box=150, hue_field=0.33, hue_box=0.62)  # control: luminant box
    mag_iso = at_box(m1.magno(iso), cen[1:])
    mag_bg = float(m1.magno(iso).mean())
    mag_lum = at_box(m1.magno(lum), cen2[1:])
    parvo_iso = at_box(m1.parvo_chroma_motion(iso), cen[1:])
    parvo_bg = float(m1.parvo_chroma_motion(iso).mean())
    L0 = m1.opponent(iso[0])[..., 0]; chroma0 = m1.parvo(iso)[0]
    print("=" * 84)
    print("GATE 0 — M1 colour opponency (controlled clips)")
    print("-" * 84)
    print(f"  measured luminance: field {Li['L_field']:.1f}  iso-box {Li['L_box']:.1f}  "
          f"(Δ {abs(Li['L_field']-Li['L_box']):.1f} — must be ~0 for a valid isoluminant test)")
    print("-" * 84)
    print("(a) ISOLUMINANT DISSOCIATION:")
    print(f"    magno |ΔL| @ moving iso-box {mag_iso:.2f}   vs background {mag_bg:.2f}   "
          f"vs LUMINANT-box control {mag_lum:.2f}")
    print(f"    parvo chroma-motion @ iso-box {parvo_iso:.2f}   vs background {parvo_bg:.2f}")
    blind = mag_iso < 0.15 * max(mag_lum, 1e-6) and mag_iso < 1.0
    seen = parvo_iso > 5 * max(parvo_bg, 1e-3) and parvo_iso > 2.0
    print(f"    → magno BLIND to isoluminant motion? {'YES' if blind else 'NO'}   "
          f"parvo DETECTS it? {'YES' if seen else 'NO'}")
    print("(b) MAGNO COLOUR-BLINDNESS (isoluminant scene):")
    print(f"    luminance std {L0.std():.2f} (≈0 ⇒ flat to magno)   vs chroma std {chroma0.std():.2f} (carries form)")
    flat = L0.std() < 2.0 and chroma0.std() > 5 * max(L0.std(), 1e-3)
    print(f"    → luminance FLAT while chroma carries the object? {'YES' if flat else 'NO'}")
    print("(c) control: magno SEES the luminant box?",
          "YES" if mag_lum > 10 and mag_lum > 5 * mag_iso else "NO")
    ok = blind and seen and flat and mag_lum > 5 * max(mag_iso, 1e-6)
    print("-" * 84)
    print(f"  GATE 0 {'PASS' if ok else 'FAIL'} — M1 magno=luminance / parvo=chroma routing "
          f"{'is correct (isoluminant breaks magno, survives parvo)' if ok else 'leaks — fix the transform'}")
    print("=" * 84)
    return ok


if __name__ == "__main__":
    run()
