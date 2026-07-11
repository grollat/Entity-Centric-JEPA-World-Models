#!/usr/bin/env python3
"""
build_manual.py — generate an illustrated step-by-step BUILD MANUAL (PDF) from the CAD.
Renders an exploded view per assembly stage (parts spread along an axis) + numbered steps,
fasteners and a wiring table, and writes one multi-page PDF (matplotlib PdfPages).
Run after generate_head.py.  pip install trimesh numpy matplotlib
"""
import os, numpy as np, trimesh
from trimesh.creation import box
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.backends.backend_pdf import PdfPages

HERE=os.path.dirname(os.path.abspath(__file__)); STL=os.path.join(HERE,"stl")
OUT=os.path.join(HERE,"..","BUILD_MANUAL.pdf")
def T(x=0,y=0,z=0): m=np.eye(4); m[:3,3]=[x,y,z]; return m
AX2Y=np.array([[1,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1]],float)
GOLD=(0.86,0.69,0.22); GREY=(0.5,0.5,0.55); BLUE=(0.3,0.42,0.55); DARK=(0.32,0.32,0.36)
def load(n): return trimesh.load(os.path.join(STL,n+".stl"))
def mock(x,y,z,col): return ("box", box(extents=[x,y,z]), col)
PARTS={n:load(n) for n in ["eyeball_front","eyeball_rear","tilt_frame","tilt_bracket",
        "head_faceplate","head_backskull","neck_base","electronics_tray"]}
def servo(): return box(extents=[22.8,12.6,22.5])
def slab(x,y,z): return box(extents=[x,y,z])

def draw(ax, items, az, el):
    bnds=[]
    for mesh,tf,col,al in items:
        m=mesh.copy(); m.apply_transform(tf); tri=m.triangles
        if len(tri)==0: continue
        n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]); nn=n/(np.linalg.norm(n,axis=1,keepdims=True)+1e-9)
        lt=np.array([0.3,-0.7,0.6]); lt/=np.linalg.norm(lt); sh=np.clip(nn@lt,0,1)*0.7+0.3
        fc=np.stack([sh*col[0],sh*col[1],sh*col[2],np.full_like(sh,al)],1)
        ax.add_collection3d(Poly3DCollection(tri,facecolors=fc,edgecolors="none")); bnds.append(m.bounds)
    b=np.vstack(bnds); ctr=(b.min(0)+b.max(0))/2; rng=(b.max(0)-b.min(0)).max()/2*1.05
    ax.set_xlim(ctr[0]-rng,ctr[0]+rng); ax.set_ylim(ctr[1]-rng,ctr[1]+rng); ax.set_zlim(ctr[2]-rng,ctr[2]+rng)
    ax.set_box_aspect((1,1,1)); ax.view_init(elev=el,azim=az); ax.set_axis_off()

def page(pdf, title, items, steps, az=40, el=18, foot=None):
    fig=plt.figure(figsize=(8.27,11.69))  # A4 portrait
    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.97, color="#1f3864")
    ax=fig.add_axes([0.02,0.40,0.96,0.52],projection="3d"); draw(ax,items,az,el)
    y=0.34
    for s in steps:
        fig.text(0.07,y,s,fontsize=10.5,va="top",ha="left",wrap=True); y-=0.035
    if foot: fig.text(0.5,0.04,foot,fontsize=8,ha="center",style="italic",color="#666")
    pdf.savefig(fig); plt.close(fig)

def cover(pdf):
    fig=plt.figure(figsize=(8.27,11.69))
    fig.text(0.5,0.74,"Protocol-Droid Head",fontsize=26,fontweight="bold",ha="center",color="#1f3864")
    fig.text(0.5,0.70,"Robotic Eyes + World-Model — Build Manual",fontsize=14,ha="center",color="#2e5496")
    fig.text(0.5,0.665,"Design A · shared-tilt + dual-pan · 3D-printed",fontsize=11,ha="center",style="italic",color="#666")
    ax=fig.add_axes([0.1,0.30,0.8,0.34],projection="3d")
    eye=AX2Y
    items=[(PARTS["head_faceplate"],np.eye(4),GOLD,0.45),(PARTS["head_backskull"],np.eye(4),GOLD,0.30),
           (PARTS["tilt_frame"],np.eye(4),GREY,0.97),(PARTS["tilt_bracket"],np.eye(4),DARK,0.97),
           (PARTS["electronics_tray"],T(0,-15,-42),BLUE,0.95),
           (PARTS["eyeball_front"],T(31,58,18)@eye,GOLD,0.97),(PARTS["eyeball_rear"],T(31,58,18)@eye,GOLD,0.97),
           (PARTS["eyeball_front"],T(-31,58,18)@eye,GOLD,0.97),(PARTS["eyeball_rear"],T(-31,58,18)@eye,GOLD,0.97)]
    draw(ax,items,az=-90,el=8)
    txt=("Contents\n"
         "  1  Before you start — tools, fasteners, printed parts\n"
         "  2  Stage 1 — Eye modules (camera + eyeball)\n"
         "  3  Stage 2 — Eye-motion mechanism (shared tilt + dual pan)\n"
         "  4  Stage 3 — Electronics tray (Pi 5 + AI HAT + power)\n"
         "  5  Stage 4 — Integrate into the skull + wiring\n"
         "  6  Stage 5 — Close the head + neck\n"
         "  7  Full exploded view + wiring map")
    fig.text(0.12,0.24,txt,fontsize=10.5,va="top",family="monospace")
    fig.text(0.5,0.04,"Generated from cad/generate_head.py · all dims mm · fit-checked (FIT_CHECK.txt)",
             fontsize=8,ha="center",style="italic",color="#888")
    pdf.savefig(fig); plt.close(fig)

def page_tools(pdf):
    fig=plt.figure(figsize=(8.27,11.69))
    fig.suptitle("1 · Before you start",fontsize=15,fontweight="bold",y=0.96,color="#1f3864")
    t=("TOOLS\n"
       "  • Soldering iron + heat-set-insert tip (to melt brass inserts into bosses)\n"
       "  • Hex drivers / small Phillips, flush cutters, tweezers\n"
       "  • A way to send servo PWM to centre servos (Pi + script, or a servo tester)\n\n"
       "FASTENERS / INSERTS  (see SYSTEM_PLAN §4)\n"
       "  • M3 heat-set inserts + M3 socket screws 6–10 mm  ........  ~24\n"
       "  • M2.5 inserts + screws (Pi standoffs, servo horns)  ......  ~8\n"
       "  • M2 inserts + screws / self-tap (camera, eyeball seam)  ..  ~16\n"
       "  • 4 mm dowel pins (optional face/skull alignment)  ........  4\n\n"
       "PRINTED PARTS  (cad/stl/)\n"
       "  eyeball_front ×2, eyeball_rear ×2, tilt_frame ×1, tilt_bracket ×1,\n"
       "  head_faceplate ×1, head_backskull ×1, neck_base ×1, electronics_tray ×1\n\n"
       "PRINT NOTES\n"
       "  • PETG (moving body) or PLA (benchtop). 0.2 mm layers, 3 perimeters.\n"
       "  • Shells 20–25 % infill; tilt_frame / tilt_bracket / tray 40 %+.\n"
       "  • Faceplate face-down + supports; backskull open-side-down + supports.\n"
       "  • TIP: print one eyeball pair + the tilt_frame first as a servo/insert fit test.\n\n"
       "INSTALLING HEAT-SET INSERTS\n"
       "  Heat the iron to ~200 °C, set the brass insert on a boss hole, press straight\n"
       "  down until flush, let cool. Do these before any screws.")
    fig.text(0.08,0.88,t,fontsize=10.5,va="top",family="monospace")
    pdf.savefig(fig); plt.close(fig)

eye=AX2Y
with PdfPages(OUT) as pdf:
    cover(pdf); page_tools(pdf)

    # Stage 1 — eye module (exploded along look axis Z, shown in part-local frame)
    cam=("c",slab(25,24,12),DARK)
    items=[(PARTS["eyeball_front"],T(0,0,0),GOLD,0.95),
           (slab(25,24,12),T(0,-14,0)@eye,DARK,0.95),     # camera mock, below(front)
           (PARTS["eyeball_rear"],T(0,-38,0),GOLD,0.95)]
    page(pdf,"2 · Stage 1 — Eye modules  (build ×2)",items,[
        "1.  Heat-set the 4× M2 inserts into the camera bosses inside eyeball_front, and the",
        "    3× M2 inserts around the seam of eyeball_rear.",
        "2.  Screw a Camera Module 3 to the four bosses, lens centred on the front aperture.",
        "3.  Feed the ribbon cable out through the rear hole; seat eyeball_rear over it.",
        "4.  Close the two halves with 3× M2 screws around the seam.",
        "5.  Heat-set the M2.5 insert into the BOTTOM pan-mount pad (used in Stage 2).",
        "6.  Repeat for the second eye. You now have two sealed ø44 eyeballs with ribbon tails.",
    ], az=35, el=12, foot="Exploded along the look axis: front shell · camera · rear cap")

    # Stage 2 — eye motion mechanism
    items=[(PARTS["tilt_frame"],T(0,0,0),GREY,0.97),
           (servo(),T(-31,58,-16.2),DARK,0.97),(servo(),T(31,58,-16.2),DARK,0.97),
           (PARTS["eyeball_front"],T(-31,58,38)@eye,GOLD,0.95),(PARTS["eyeball_rear"],T(-31,58,38)@eye,GOLD,0.95),
           (PARTS["eyeball_front"],T(31,58,38)@eye,GOLD,0.95),(PARTS["eyeball_rear"],T(31,58,38)@eye,GOLD,0.95),
           (PARTS["tilt_bracket"],T(-30,0,0),DARK,0.97),
           (trimesh.creation.box(extents=[22.5,12.6,22.8]),T(-30,42,-16.2),GREY,0.97)]
    page(pdf,"3 · Stage 2 — Eye-motion mechanism (shared tilt + dual pan)",items,[
        "1.  Drop the two PAN servos into the tilt_frame pockets (shafts up), 2× tab screws each.",
        "2.  Bolt each eyeball's bottom pad to its pan-servo horn (M2.5). Eyes now pan L/R",
        "    independently (vergence).  Centre the pan servos (neutral PWM) before tightening.",
        "3.  Seat the single TILT servo in tilt_bracket; bolt the bracket's feet to the tray (Stage 4).",
        "4.  Couple the tilt servo's horn to the frame's central hub (M2.5). The whole frame —",
        "    both eyes — now pitches up/down together (yoked, human-like). Centre it first.",
        "5.  Verify by hand: eyes sweep without touching the socket rims; 18 mm gap between eyes.",
    ], az=42, el=16, foot="Grey = pan servos & tilt servo (mock) · gold = eyeballs · exploded upward")

    # Stage 3 — electronics tray
    items=[(PARTS["electronics_tray"],T(0,0,0),BLUE,0.95),
           (slab(85,56,16),T(0,0,22),DARK,0.95),         # Pi
           (slab(65,57,8),T(0,0,40),GREY,0.95),          # AI HAT
           (slab(62.5,25,13),T(0,40,30),DARK,0.9),       # PCA9685
           (slab(43,21,12),T(0,40,8),GREY,0.9)]          # buck
    page(pdf,"4 · Stage 3 — Electronics tray (Design A)",items,[
        "1.  Heat-set 4× M2.5 inserts into the tray standoffs.",
        "2.  Stack the AI HAT+ on the Pi 5 via a GPIO stacking header + 16 mm standoffs (clears",
        "    the cooler). Screw the Pi 5 to the tray standoffs.",
        "3.  Mount the PCA9685 and the buck converter on the rear-wall standoffs (Stage 4), NOT",
        "    the tray — they don't fit beside the Pi (per FIT_CHECK).",
        "4.  Mount the BNO085 IMU on the inner forehead boss (rigid head-pose sensing).",
    ], az=40, el=22, foot="Dark = Pi 5 · grey = AI HAT+ · stacked above the tray (mock blocks)")

    # Stage 4 — integrate into skull + wiring
    items=[(PARTS["head_backskull"],T(0,0,0),GOLD,0.35),
           (PARTS["electronics_tray"],T(0,-15,-42),BLUE,0.95),
           (PARTS["tilt_bracket"],T(0,0,0),DARK,0.95),(PARTS["tilt_frame"],T(0,0,0),GREY,0.95),
           (PARTS["eyeball_front"],T(31,58,18)@eye,GOLD,0.9),(PARTS["eyeball_front"],T(-31,58,18)@eye,GOLD,0.9)]
    page(pdf,"5 · Stage 4 — Integrate into the skull + wiring",items,[
        "1.  Bolt the electronics tray into the backskull's 4× M3 floor inserts.",
        "2.  Bolt the tilt_bracket (with the eye mechanism on it) to the tray; route eye ribbons",
        "    to the Pi CSI ports, keeping slack clear of the gimbal sweep.",
        "3.  Wiring (keep the two power rails separate):",
        "      • Pan L / Pan R / Tilt servo signal → PCA9685 ch0/1/2;  PCA9685 → Pi I2C (SDA/SCL).",
        "      • Servo V+ from the buck 5 V rail;   Pi logic from USB-C PD (or buck 5 V to Pi).",
        "      • BNO085 IMU → Pi I2C (shared bus).   Body GX16 port → power-in (buck) + Ethernet (Pi).",
        "4.  Power on at the bench; confirm the Pi boots ROS 2 and the eyes respond to PWM.",
    ], az=35, el=14, foot="Backskull shown translucent; tray + mechanism + eyes installed")

    # Stage 5 — close up
    items=[(PARTS["head_faceplate"],T(0,30,0),GOLD,0.9),
           (PARTS["head_backskull"],T(0,-30,0),GOLD,0.9),
           (PARTS["neck_base"],T(0,-10,-130),DARK,0.95)]
    page(pdf,"6 · Stage 5 — Close the head + neck",items,[
        "1.  Mate faceplate to backskull: 6× M3 screws from the back into the faceplate rim",
        "    inserts (optional 4 mm dowel pins for alignment).",
        "2.  Bolt the neck_base to the skull neck opening (4× M3 up into the skull inserts).",
        "3.  Run the body harness down through the neck base; mount to your body or a desk stand.",
        "4.  Final: sand / fill / gold paint for the C-3PO finish (cosmetic only).",
    ], az=35, el=12, foot="Faceplate ↔ backskull split shown; neck base below")

    # Full exploded
    items=[(PARTS["head_faceplate"],T(0,55,0),GOLD,0.6),(PARTS["head_backskull"],T(0,-55,0),GOLD,0.5),
           (PARTS["tilt_frame"],T(0,0,30),GREY,0.97),(PARTS["tilt_bracket"],T(0,0,-10),DARK,0.97),
           (PARTS["electronics_tray"],T(0,-15,-70),BLUE,0.95),
           (PARTS["eyeball_front"],T(31,90,18)@eye,GOLD,0.95),(PARTS["eyeball_front"],T(-31,90,18)@eye,GOLD,0.95),
           (PARTS["neck_base"],T(0,-10,-150),DARK,0.95)]
    page(pdf,"7 · Full exploded view + wiring map",items,[
        "Assembly order: eye modules → eye mechanism on tray → tray into backskull → wiring →",
        "faceplate onto backskull → neck base.",
        "Wiring map:  servos→PCA9685→Pi I2C ·  IMU→Pi I2C ·  cameras→Pi CSI ·",
        "             buck 5 V→servo rail ·  USB-C PD→Pi ·  body GX16→power+Ethernet.",
        "For a clean visual wiring diagram, recreate this map in Fritzing (hobby standard) or KiCad.",
    ], az=40, el=18, foot="All eight printed parts + servos, exploded")

print("wrote", os.path.abspath(OUT))
