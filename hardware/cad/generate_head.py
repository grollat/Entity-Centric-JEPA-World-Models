#!/usr/bin/env python3
"""
generate_head.py — parametric printable CAD: protocol-droid head + robotic eyes.
v3 mechanism: SHARED TILT + DUAL PAN (verified to fit by check_servos.py).
  - each eye sits on its own vertical PAN servo (look left/right, independent vergence)
  - both pan servos ride a TILT FRAME pivoted by ONE central tilt servo (look up/down, yoked)
This keeps every servo out of the thin front-corners of the shell.

Single source of truth — edit PARAMS, re-run. Units: mm.
Outputs: cad/stl/*.stl, cad/stl/assembly_REFERENCE.stl, cad/preview/*, cad/FIT_CHECK.txt
Run: pip install trimesh manifold3d numpy scipy matplotlib && python generate_head.py
"""
import os, numpy as np, trimesh
from trimesh.creation import box, cylinder, icosphere
HERE=os.path.dirname(os.path.abspath(__file__)); STL=os.path.join(HERE,"stl"); PREV=os.path.join(HERE,"preview")
os.makedirs(STL,exist_ok=True); os.makedirs(PREV,exist_ok=True)

P=dict(
    bed=256.0, wall=3.0,
    eye_d=44.0, eye_wall=2.5, lens_aperture=10.0, split_z=-6.0,
    cam_bx=12.5, cam_by=21.0,
    insert_m2=1.7, insert_m2_5=2.1, insert_m3=4.0, clr_m3=3.4, head_m3=6.2, boss_od=7.0,
    pad_d=22.0, horn_d=21.0, horn_recess=2.0,
    servo_l=22.8, servo_w=12.6, servo_h=22.5, servo_screw=2.2, servo_screw_span=28.0,
    iod=62.0, eye_cz=18.0, eye_cy=58.0,
    skull_w=150.0, skull_d=178.0, skull_h=200.0, eye_socket_clear=49.0, rim_bosses=6,
    pi_hole_x=58.0, pi_hole_y=49.0, pi_board_x=85.0, pi_board_y=56.0,
    standoff_h=6.0, standoff_od=7.0, tray_t=4.0, tray_x=90.0, tray_y=72.0, tray_cz=-42.0,
    port_hole_d=16.0,                # body connector panel hole (GX16 = 16 mm)
)
AX,AY,AZ=P["skull_w"]/2-P["wall"], P["skull_d"]/2-P["wall"], P["skull_h"]/2-P["wall"]
PAN_Z=P["eye_cz"]-P["eye_d"]/2-P["servo_h"]/2-1            # pan servo centre height
TILT_C=np.array([0.0, P["eye_cy"]-16, PAN_Z])             # central tilt servo centre

def T(x=0,y=0,z=0):
    m=np.eye(4); m[:3,3]=[x,y,z]; return m
def Rx(a):
    c,s=np.cos(a),np.sin(a); m=np.eye(4); m[1,1],m[1,2],m[2,1],m[2,2]=c,-s,s,c; return m
def bx(x,y,z,t=None): return box(extents=[x,y,z],transform=t if t is not None else np.eye(4))
def cyl(r,h,t=None,sec=64):
    c=cylinder(radius=r,height=h,sections=sec)
    if t is not None: c.apply_transform(t)
    return c
def ellipsoid(ax,ay,az,sub=4):
    s=icosphere(subdivisions=sub,radius=1.0); s.apply_scale([ax,ay,az]); return s
def U(*p):  return trimesh.boolean.union(list(p),engine="manifold")
def D(a,*b):return trimesh.boolean.difference([a,*b],engine="manifold")
def I(*p):  return trimesh.boolean.intersection(list(p),engine="manifold")
def mirrorX(m): m=m.copy(); m.apply_scale([-1,1,1]); m.fix_normals(); return m
AX2Y=np.array([[1,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1]],float)   # +Z -> +Y
AX2X=np.array([[0,0,1,0],[0,1,0,0],[-1,0,0,0],[0,0,0,1]],float)   # +Z -> +X
def boss(insert_hole,od=None,h=10.0,t=None):
    od=od or P["boss_od"]; b=D(cyl(od/2,h,T(0,0,h/2)),cyl(insert_hole/2,h,T(0,0,h/2+0.5)))
    if t is not None: b.apply_transform(t)
    return b
def servo_cradle():
    sl,sw,sh=P["servo_l"],P["servo_w"],P["servo_h"]
    body=U(bx(sl+8,sw+8,3,T(0,0,-sh/2-1.5)), bx(3,sw+8,sh+3,T(sl/2+2.5,0,0)), bx(3,sw+8,sh+3,T(-sl/2-2.5,0,0)))
    body=D(body,bx(sl+0.6,sw+0.6,sh+6,T(0,0,3)))
    for sx in(-1,1): body=D(body,cyl(P["servo_screw"]/2,40,T(sx*P["servo_screw_span"]/2,0,0)))
    return body
def export(m,name):
    p=os.path.join(STL,name+".stl"); m.export(p); s=(m.bounds[1]-m.bounds[0]).round(1)
    print(f"  {name:22s} size={str(s):20s} watertight={m.is_watertight} fits256={all(s<=P['bed']+1e-6)}"); return p

# ---------------- EYEBALL (bottom pan-mount pad) ----------------
def eyeball_halves():
    r=P["eye_d"]/2; ri=r-P["eye_wall"]; sz=P["split_z"]
    shell=D(icosphere(4,r),icosphere(4,ri))
    cb=[boss(P["insert_m2"],od=5,h=7,t=T(sx*P["cam_bx"]/2,sy*P["cam_by"]/2,sz+2))
        for sx in(-1,1) for sy in(-1,1)]
    body=U(shell,*cb)
    body=D(body, cyl(P["lens_aperture"]/2,30,T(0,0,r-5)), cyl(7,30,T(0,0,-(r-2))))
    # bottom pan pad on local +Y (-> head bottom after placement)
    body=U(body, cyl(P["pad_d"]/2,4,T(0,r-1,0)@AX2Y))
    body=D(body,
           cyl(P["horn_d"]/2,P["horn_recess"],T(0,r+1-P["horn_recess"]/2,0)@AX2Y),
           cyl(P["insert_m2_5"]/2,12,T(0,r+2,0)@AX2Y),
           cyl(1.3,12,T(7,r+2,0)@AX2Y), cyl(1.3,12,T(-7,r+2,0)@AX2Y))
    front=I(body,bx(120,120,120,T(0,0,60+sz))); rear=I(body,bx(120,120,120,T(0,0,-60+sz)))
    for k in range(3):
        a=np.deg2rad(90+k*120); x,y=(ri-3)*np.cos(a),(ri-3)*np.sin(a)
        rear=U(rear,boss(P["insert_m2"],od=5,h=6,t=T(x,y,sz-3))); front=D(front,cyl(1.3,12,T(x,y,sz+3)))
    return front,rear

# ---------------- TILT FRAME (carries 2 pan servos + central hub) -----------
def tilt_frame():
    cx=P["iod"]/2; cy=P["eye_cy"]; sl,sw,sh=P["servo_l"],P["servo_w"],P["servo_h"]
    base_z=PAN_Z-sh/2-1                                   # bottom of pan cradles
    base=bx(P["iod"]+sl+10, sw+12, 4, T(0,cy,base_z+2))
    panL=servo_cradle(); panL.apply_transform(T(-cx,cy,PAN_Z))
    panR=servo_cradle(); panR.apply_transform(T( cx,cy,PAN_Z))
    rear=bx(22,30,4,T(0,cy-14,base_z+2))                  # arm back to hub
    hub=bx(22,16,18,T(0,TILT_C[1],TILT_C[2]+1))
    body=U(base,panL,panR,rear,hub)
    # horn coupling on the hub -X face (to the central tilt servo)
    body=D(body,
           cyl(P["horn_d"]/2,P["horn_recess"],T(-11+P["horn_recess"]/2,TILT_C[1],TILT_C[2])@AX2X),
           cyl(P["insert_m2_5"]/2,14,T(-11,TILT_C[1],TILT_C[2])@AX2X),
           cyl(1.3,14,T(-11,TILT_C[1],TILT_C[2]+7)@AX2X), cyl(1.3,14,T(-11,TILT_C[1],TILT_C[2]-7)@AX2X))
    return body

# ---------------- TILT BRACKET (static; holds central tilt servo) -----------
def tilt_bracket():
    cr=servo_cradle(); cr.apply_transform(T(-11-P["servo_h"]/2, TILT_C[1], TILT_C[2])@AX2X)  # shaft +X to hub
    post=bx(20,20,abs(TILT_C[2]-P["tray_cz"])+6, T(-22, TILT_C[1], (TILT_C[2]+P["tray_cz"])/2))
    foot=bx(34,30,4,T(-22,TILT_C[1],P["tray_cz"]+2))
    body=U(cr,post,foot)
    for sx in(-1,1): body=D(body,cyl(P["clr_m3"]/2,12,T(-22+sx*11,TILT_C[1],P["tray_cz"]+2)))
    return body

# ---------------- HEAD SHELLS ----------------
def _skull():
    o=ellipsoid(P["skull_w"]/2,P["skull_d"]/2,P["skull_h"]/2); i=ellipsoid(AX,AY,AZ); return D(o,i),o,i
def _rim():
    rw,rh=P["skull_w"]/2-6,P["skull_h"]/2-10
    return [(rw*np.cos(np.deg2rad(360*k/P["rim_bosses"])),rh*np.sin(np.deg2rad(360*k/P["rim_bosses"]))) for k in range(P["rim_bosses"])]
def faceplate():
    shell,o,i=_skull(); face=I(shell,bx(300,P["skull_d"],300,T(0,P["skull_d"]/2,0)))
    face=U(face, I(bx(110,18,16,T(0,P["skull_d"]/2-12,P["eye_cz"]+30)),o))
    for sx in(-1,1): face=D(face,cyl(P["eye_socket_clear"]/2,P["skull_d"],T(sx*P["iod"]/2,0,P["eye_cz"])@Rx(np.pi/2)))
    for r_ in range(5): face=D(face,bx(70-r_*4,P["skull_d"],3,T(0,0,-45-r_*7)))
    for (x,z) in _rim():
        face=U(face,I(boss(P["insert_m3"],h=12,t=T(x,6,z)@Rx(-np.pi/2)),o))
        face=D(face,cyl(P["insert_m3"]/2,13,T(x,6.5,z)@Rx(np.pi/2)))
    return face
def backskull():
    shell,o,i=_skull(); back=I(shell,bx(300,P["skull_d"],300,T(0,-P["skull_d"]/2,0)))
    back=D(back,cyl(34,60,T(0,-10,-P["skull_h"]/2+10)))
    for r_ in range(4): back=D(back,bx(60,P["skull_d"],4,T(0,-P["skull_d"]/2+1.5,20-r_*10)))
    back=D(back,cyl(P["port_hole_d"]/2,30,T(35,-P["skull_d"]/2+5,-P["skull_h"]/2+45)@Rx(np.pi/2)))  # GX16 body port
    for (x,z) in _rim():
        back=D(back,cyl(P["clr_m3"]/2,40,T(x,0,z)@Rx(np.pi/2)),cyl(P["head_m3"]/2,8,T(x,-P["skull_d"]/2+4,z)@Rx(np.pi/2)))
    for sx in(-1,1): back=U(back,boss(P["insert_m3"],h=12,t=T(sx*38,-22,P["tray_cz"]-2)))
    for sx in(-1,1): back=U(back,I(boss(P["insert_m2_5"],od=6,h=10,t=T(sx*28,-AY+4,-30)@Rx(-np.pi/2)),o))
    return back
def neck_base():
    body=U(D(cyl(40,18,T(0,0,9)),cyl(30,30,T(0,0,9))),D(cyl(52,5,T(0,0,2.5)),cyl(30,12,T(0,0,2.5))))
    for k in range(4):
        a=np.deg2rad(45+90*k); body=D(body,cyl(P["clr_m3"]/2,12,T(46*np.cos(a),46*np.sin(a),2.5)))
    for k in range(4):
        a=np.deg2rad(90*k); body=U(body,boss(P["insert_m3"],h=10,t=T(35*np.cos(a),35*np.sin(a),8)))
    return body
def electronics_tray():
    tx,ty,tt=P["tray_x"],P["tray_y"],P["tray_t"]; tray=bx(tx,ty,tt,T(0,0,tt/2)); so=[]
    for sx in(-1,1):
        for sy in(-1,1):
            b=D(cyl(P["standoff_od"]/2,P["standoff_h"],T(0,0,P["standoff_h"]/2+tt)),cyl(P["insert_m2_5"]/2,P["standoff_h"]+1,T(0,0,P["standoff_h"]/2+tt+0.5)))
            b.apply_transform(T(sx*P["pi_hole_x"]/2,sy*P["pi_hole_y"]/2,0)); so.append(b)
    body=U(tray,*so)
    for sx in(-1,1): body=D(body,cyl(P["clr_m3"]/2,12,T(sx*38,-22,0)))
    return body

# ---------------- FIT CHECK ----------------
def _corners(c,d): h=d/2; return [c+np.array([sx*h[0],sy*h[1],sz*h[2]]) for sx in(-1,1) for sy in(-1,1) for sz in(-1,1)]
def in_ell(p): return (p[0]/AX)**2+(p[1]/AY)**2+(p[2]/AZ)**2<=1.0
def overlap(a,b): return all(abs(a['c'][i]-b['c'][i])<(a['d'][i]+b['d'][i])/2 for i in range(3))
def aabb(n,c,d,zone="rear"): return dict(name=n,c=np.array(c,float),d=np.array(d,float),zone=zone)
def fits(b):
    if b['zone']=='front': return True
    if b['zone']=='wall':
        c,d=b['c'],b['d']/2; sgn=-np.sign(c[1])
        return all(in_ell(c+np.array([sx*d[0],sgn*d[1],sz*d[2]])) for sx in(-1,1) for sz in(-1,1))
    return all(in_ell(p) for p in _corners(b['c'],b['d']))
def fit_check():
    MG=[P['servo_l'],P['servo_w'],P['servo_h']]
    comps=[
        aabb("Pi 5 board",[0,-15,-28],[85,56,16]),
        aabb("AI HAT+ (stacked)",[0,-15,-12],[65,57,16]),
        aabb("PCA9685 (rear standoffs)",[0,-62,-8],[62.5,12,25.4]),
        aabb("Buck 5V/5A (rear standoffs)",[0,-62,-34],[43,12,21]),
        aabb("BNO085 IMU (forehead)",[0,56,52],[26,6,23]),
        aabb("PAN servo L",[-P['iod']/2,P['eye_cy'],PAN_Z],[MG[0],MG[1],MG[2]]),
        aabb("PAN servo R",[ P['iod']/2,P['eye_cy'],PAN_Z],[MG[0],MG[1],MG[2]]),
        aabb("TILT servo (central)",list(TILT_C),[MG[2],MG[1],MG[0]]),
        aabb("Eyeball L",[-P['iod']/2,P['eye_cy'],P['eye_cz']],[44,44,44],"front"),
        aabb("Eyeball R",[ P['iod']/2,P['eye_cy'],P['eye_cz']],[44,44,44],"front"),
        aabb("Electronics tray",[0,-15,P['tray_cz']+2],[P['tray_x']-4,P['tray_y']-4,4]),
    ]
    L=["ELECTRONICS / MECHANICS FIT CHECK (shared-tilt + dual-pan)",
       f"cavity inner semi-axes X{AX:.0f} Y{AY:.0f} Z{AZ:.0f} mm; eye baseline {P['iod']:.0f} mm; MG90S body {MG}","="*76]
    ok=True
    for b in comps:
        f=fits(b); ok&=f
        L.append(f"  {b['name']:27s} {str(b['d'].astype(int)):14s} zone={b['zone']:5s} fits={'YES' if f else 'NO'}")
    L.append("-"*76+"\n  Servo vs eyeball (sphere) + servo vs servo:")
    eyes={"Eyeball L":comps[8],"Eyeball R":comps[9]}; clash=False
    def sphere_hit(eye,b):
        h=b['d']/2; d=np.maximum(np.abs(eye['c']-b['c'])-h,0); return np.linalg.norm(d)<22-0.5
    for nm in ("PAN servo L","PAN servo R","TILT servo (central)"):
        sb=next(c for c in comps if c['name']==nm)
        for en,eb in eyes.items():
            if sphere_hit(eb,sb): clash=True; L.append(f"    CLASH: {nm} <-> {en}")
    servonames=["PAN servo L","PAN servo R","TILT servo (central)"]
    for i in range(len(servonames)):
        for j in range(i+1,len(servonames)):
            a=next(c for c in comps if c['name']==servonames[i]); b=next(c for c in comps if c['name']==servonames[j])
            if overlap(a,b): clash=True; L.append(f"    CLASH: {servonames[i]} <-> {servonames[j]}")
    if not clash: L.append("    none — every servo clears both eyeballs and the other servos")
    L.append(f"  eye-to-eye edge gap = {P['iod']-P['eye_d']:.0f} mm; socket clearance = {P['eye_socket_clear']-P['eye_d']:.0f} mm dia")
    L.append("="*76+f"\nVERDICT: cavity-fit={'PASS' if ok else 'FAIL'}   interference={'PASS' if not clash else 'FAIL'}")
    txt="\n".join(L); open(os.path.join(HERE,"FIT_CHECK.txt"),"w").write(txt+"\n"); print(txt)

# ---------------- ASSEMBLY RENDER ----------------
def placements(parts):
    cy,cz=P["eye_cy"],P["eye_cz"]; hx=P["iod"]/2; eye=AX2Y
    Pl=[("head_faceplate",parts["head_faceplate"],np.eye(4),(0.83,0.68,0.21)),
        ("head_backskull",parts["head_backskull"],np.eye(4),(0.7,0.58,0.2)),
        ("tilt_frame",parts["tilt_frame"],np.eye(4),(0.5,0.5,0.55)),
        ("tilt_bracket",parts["tilt_bracket"],np.eye(4),(0.45,0.45,0.5)),
        ("tray",parts["electronics_tray"],T(0,-15,P["tray_cz"]),(0.3,0.4,0.5))]
    for s,nm in ((1,"R"),(-1,"L")):
        Pl.append((f"eye_front_{nm}",parts["eyeball_front"],T(s*hx,cy,cz)@eye,(0.95,0.8,0.25)))
        Pl.append((f"eye_rear_{nm}", parts["eyeball_rear"], T(s*hx,cy,cz)@eye,(0.9,0.75,0.22)))
    return Pl
def render_assembly(parts):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    pl=placements(parts)
    for vname,(az,el) in {"front":(-90,8),"side":(0,6),"iso":(40,20)}.items():
        fig=plt.figure(figsize=(5,5.5)); ax=fig.add_subplot(111,projection="3d"); bnds=[]
        for nm,mesh,tf,col in pl:
            m=mesh.copy(); m.apply_transform(tf); tri=m.triangles
            if "backskull" in nm: tri=tri[tri[:,:,1].mean(1)<-25]
            if "faceplate" in nm and vname!="front": tri=tri[tri[:,:,0].mean(1)<0]
            if len(tri)==0: continue
            n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]); nn=n/(np.linalg.norm(n,axis=1,keepdims=True)+1e-9)
            lt=np.array([0.3,-0.7,0.6]); lt/=np.linalg.norm(lt); sh=np.clip(nn@lt,0,1)*0.7+0.3
            al=0.45 if "skull" in nm or "faceplate" in nm else 0.97
            fc=np.stack([sh*col[0],sh*col[1],sh*col[2],np.full_like(sh,al)],1)
            ax.add_collection3d(Poly3DCollection(tri,facecolors=fc,edgecolors="none")); bnds.append(m.bounds)
        b=np.vstack(bnds); ctr=(b.min(0)+b.max(0))/2; rng=(b.max(0)-b.min(0)).max()/2*1.05
        ax.set_xlim(ctr[0]-rng,ctr[0]+rng); ax.set_ylim(ctr[1]-rng,ctr[1]+rng); ax.set_zlim(ctr[2]-rng,ctr[2]+rng)
        ax.set_box_aspect((1,1,1)); ax.view_init(elev=el,azim=az); ax.set_axis_off()
        ax.set_title(f"Head assembly — {vname} (shells cut away)",fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(PREV,f"_assembly_{vname}.png"),dpi=120,transparent=True); plt.close(fig); print("view",vname)
    trimesh.util.concatenate([m.copy().apply_transform(tf) for _,m,tf,_ in pl]).export(os.path.join(STL,"assembly_REFERENCE.stl"))

def main():
    print("Generating parts (shared-tilt mechanism)...")
    ef,er=eyeball_halves()
    parts={"eyeball_front":ef,"eyeball_rear":er,"tilt_frame":tilt_frame(),"tilt_bracket":tilt_bracket(),
           "head_faceplate":faceplate(),"head_backskull":backskull(),"neck_base":neck_base(),"electronics_tray":electronics_tray()}
    for nm,m in parts.items(): export(m,nm)
    print("\nFit check:"); fit_check()
    print("\nAssembly:"); render_assembly(parts); print("Done.")
if __name__=="__main__": main()
