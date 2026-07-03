#!/usr/bin/env python3
"""
check_servos.py — RIGOROUS servo-vs-eyeball-vs-skull clearance check.
Compares the OLD direct-drive tilt (outboard) against the NEW shared-tilt + dual-pan
layout, in the head frame, testing each servo body for:
  (a) inside the skull inner shell  (ellipsoid corner test)
  (b) collision with either eyeball  (sphere/AABB)
  (c) collision with the other servos (AABB)
"""
import numpy as np
skull_w, skull_d, skull_h, wall = 150.0, 178.0, 200.0, 3.0
AX, AY, AZ = skull_w/2-wall, skull_d/2-wall, skull_h/2-wall
eye_r=22.0; iod, eye_cy, eye_cz = 62.0, 58.0, 18.0
MG=np.array([22.8,12.6,22.5])             # MG90S; shaft along the 22.5 (H) axis

def ell(p): return (p[0]/AX)**2+(p[1]/AY)**2+(p[2]/AZ)**2
def corners(c,e):
    h=e/2; return [c+np.array([sx*h[0],sy*h[1],sz*h[2]]) for sx in(-1,1) for sy in(-1,1) for sz in(-1,1)]
def n_in(c,e): return sum(1 for p in corners(c,e) if ell(p)<=1.0)
def hit_sphere(sc,sr,bc,be):
    h=be/2; d=np.maximum(np.abs(sc-bc)-h,0.0); return np.linalg.norm(d)<sr-0.5
def hit_box(c1,e1,c2,e2): return all(abs(c1[i]-c2[i])<(e1[i]+e2[i])/2-0.5 for i in range(3))

eyes={"eye_L":np.array([-iod/2,eye_cy,eye_cz]), "eye_R":np.array([iod/2,eye_cy,eye_cz])}

def evaluate(title, servos):
    print(f"\n{title}\n"+"-"*len(title))
    ok=True
    for nm,c,e in servos:
        ni=n_in(c,e); he=any(hit_sphere(ev,eye_r,c,e) for ev in eyes.values())
        good=(ni==8 and not he); ok&=good
        v="OK" if good else ("POKES OUT SHELL" if ni<8 else "HITS EYE")
        print(f"  {nm:11s} c={str(c.round(1)):20s} corners_in={ni}/8 hits_eye={he}  -> {v}")
    # servo-servo
    for i in range(len(servos)):
        for j in range(i+1,len(servos)):
            if hit_box(servos[i][1],servos[i][2],servos[j][1],servos[j][2]):
                print(f"  CLASH: {servos[i][0]} <-> {servos[j][0]}"); ok=False
    print(f"  VERDICT: {'PASS' if ok else 'FAIL'}")
    return ok

pan_z = eye_cz-eye_r-MG[2]/2-1
panL=("pan_L",np.array([-iod/2,eye_cy,pan_z]),np.array([MG[0],MG[1],MG[2]]))
panR=("pan_R",np.array([ iod/2,eye_cy,pan_z]),np.array([MG[0],MG[1],MG[2]]))

# OLD: direct-drive tilt, outboard, shaft along X
tiltO_L=("tilt_L",np.array([-(iod/2+eye_r+MG[2]/2+1),eye_cy,eye_cz]),np.array([MG[2],MG[1],MG[0]]))
tiltO_R=("tilt_R",np.array([ (iod/2+eye_r+MG[2]/2+1),eye_cy,eye_cz]),np.array([MG[2],MG[1],MG[0]]))

# NEW: shared tilt, central, behind+below the eyes, shaft along X
tiltN=("tilt_C",np.array([0.0,eye_cy-16,pan_z]),np.array([MG[2],MG[1],MG[0]]))

print(f"Head inner semi-axes X{AX:.0f} Y{AY:.0f} Z{AZ:.0f}  eye r{eye_r} IOD{iod}")
evaluate("OLD  direct-drive tilt (outboard)", [panL,panR,tiltO_L,tiltO_R])
evaluate("NEW  shared tilt + dual pan",       [panL,panR,tiltN])
