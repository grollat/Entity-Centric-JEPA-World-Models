#!/usr/bin/env python3
"""
make_print_ready.py — take the generated STLs and output PRINT-READY parts:
each part rotated to a good print pose, dropped onto z=0, and spaced out so they
never overlap. Exports individual oriented STLs + one combined 3MF for Bambu Studio.
Run after generate_head.py.
"""
import os, numpy as np, trimesh
HERE=os.path.dirname(os.path.abspath(__file__)); STL=os.path.join(HERE,"stl")
PR=os.path.join(STL,"print_ready"); os.makedirs(PR,exist_ok=True)
def Rx(a):
    c,s=np.cos(a),np.sin(a); m=np.eye(4); m[1,1],m[1,2],m[2,1],m[2,2]=c,-s,s,c; return m

# part -> (rotation to print pose, number of copies)
ROT={
  "eyeball_front":(np.eye(4),2),          # dome up, opening on bed
  "eyeball_rear":(Rx(np.pi),2),           # flip so rim down, dome up
  "tilt_frame":(np.eye(4),1),             # base down, pockets up
  "tilt_bracket":(np.eye(4),1),           # foot down
  "head_faceplate":(Rx(-np.pi/2),1),      # face down
  "head_backskull":(Rx(-np.pi/2),1),      # open side down
  "neck_base":(np.eye(4),1),              # flange down
  "electronics_tray":(np.eye(4),1),       # plate down, standoffs up
}
def prep(name,rot):
    m=trimesh.load(os.path.join(STL,name+".stl")); m.apply_transform(rot)
    b=m.bounds; m.apply_translation([-(b[0,0]+b[1,0])/2, -(b[0,1]+b[1,1])/2, -b[0,2]])  # centre XY, z->0
    return m

# build instances (name, mesh, footprint)
inst=[]
for name,(rot,n) in ROT.items():
    base=prep(name,rot)
    for i in range(n):
        m=base.copy(); fp=(m.bounds[1]-m.bounds[0])[:2]
        inst.append([f"{name}" if n==1 else f"{name}_{i+1}", m, fp])

# shelf-pack in XY (gap 8 mm); rows grow in +Y. Bambu 'Arrange' will repack onto plates.
GAP=8.0; ROWW=250.0
x=y=rowh=0.0; scene=trimesh.Scene()
for nm,m,fp in sorted(inst,key=lambda t:-t[2][1]):   # tallest-footprint first
    if x+fp[0]>ROWW: x=0; y+=rowh+GAP; rowh=0
    m=m.copy(); m.apply_translation([x+fp[0]/2, y+fp[1]/2, 0])
    scene.add_geometry(m, geom_name=nm)
    m.export(os.path.join(PR, nm+".stl"))
    x+=fp[0]+GAP; rowh=max(rowh,fp[1])
    print(f"  {nm:18s} footprint {fp.round(0).astype(int)} watertight={m.is_watertight}")

out=os.path.join(STL,"all_parts_print_ready.3mf"); scene.export(out)
tot=(scene.bounds[1]-scene.bounds[0])[:2]
print(f"\nprint-ready 3MF -> {out}\nlayout bbox {tot.round(0).astype(int)} mm (click Arrange in Bambu to split onto 256x256 plates)")
