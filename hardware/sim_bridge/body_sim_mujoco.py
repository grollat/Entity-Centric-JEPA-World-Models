#!/usr/bin/env python3
"""
body_sim_mujoco.py — macOS body-simulator side of the robotic-eyes head.

Runnable SKELETON, not a finished body. It implements the head<->sim contract
(see ../SIMULATOR_BRIDGE_design.md) over Zenoh so it talks to the head's ROS 2
graph without a native ROS 2 install on macOS.

  Head side (Linux SBC):  ros2 run ...                # perception + servos
                          zenoh-bridge-ros2dds         # exposes ROS 2 topics over Zenoh
  Mac side (this file):   python body_sim_mujoco.py    # MuJoCo body + eye render

Modes:
  --image-source sim    SiL: MuJoCo renders the two eye views and publishes them.
  --image-source camera HiL: real on-head cameras are the source; we don't render.

Install (macOS):  pip install mujoco eclipse-zenoh numpy
Fill in every TODO before expecting real behaviour.
"""
import argparse, time, struct, json
import numpy as np

try:
    import mujoco
except ImportError:
    mujoco = None
try:
    import zenoh
except ImportError:
    zenoh = None

# ---- Topic keys: mirror the ROS 2 topic names 1:1 (see design doc §5) --------
K_IMG_L   = "eyes/image_left"
K_IMG_R   = "eyes/image_right"
K_SLOTS   = "eyes/slots"        # head -> us
K_GAZE    = "eyes/gaze"         # head -> us
K_SURPR   = "eyes/surprise"     # head -> us
K_GAZECMD = "eyes/gaze_cmd"     # us -> head
K_ACTION  = "body/action"       # us -> head (the custom action set / efference copy)
K_CLOCK   = "body/clock"        # us -> head (SiL only)


# ---- Minimal (de)serialization ----------------------------------------------
# Keep it simple and language-agnostic: JSON for small structured msgs, raw
# bytes for images. Swap to CDR/protobuf later if you want true ROS 2 typing.
def pack_image(rgb: np.ndarray) -> bytes:
    h, w = rgb.shape[:2]
    return struct.pack("<III", w, h, 3) + rgb.astype(np.uint8).tobytes()

def pack_json(obj) -> bytes:
    return json.dumps(obj).encode("utf-8")

def unpack_json(payload: bytes):
    return json.loads(bytes(payload).decode("utf-8"))


class BodySim:
    def __init__(self, model_path: str, image_source: str, eye_res=(160, 120), hz=30):
        self.image_source = image_source
        self.eye_res = eye_res
        self.dt = 1.0 / hz
        self.latest_slots = None          # last perception result from the head
        self.sim_time = 0.0

        # --- MuJoCo model -----------------------------------------------------
        if mujoco is None:
            raise SystemExit("pip install mujoco")
        # TODO: point this at your own MJCF body model with two eye cameras
        #       named 'eye_left' / 'eye_right' at the inter-ocular baseline.
        self.m = mujoco.MjModel.from_xml_path(model_path)
        self.d = mujoco.MjData(self.m)
        self.renderer = None
        if image_source == "sim":
            self.renderer = mujoco.Renderer(self.m, height=eye_res[1], width=eye_res[0])

        # --- Zenoh session ----------------------------------------------------
        if zenoh is None:
            raise SystemExit("pip install eclipse-zenoh")
        self.z = zenoh.open(zenoh.Config())
        self.pub_imgL = self.z.declare_publisher(K_IMG_L)
        self.pub_imgR = self.z.declare_publisher(K_IMG_R)
        self.pub_act  = self.z.declare_publisher(K_ACTION)
        self.pub_clk  = self.z.declare_publisher(K_CLOCK)
        self.pub_gaze = self.z.declare_publisher(K_GAZECMD)
        self.z.declare_subscriber(K_SLOTS, self._on_slots)
        # TODO: also subscribe to K_GAZE / K_SURPR if your body policy uses them.

    def _on_slots(self, sample):
        try:
            self.latest_slots = unpack_json(sample.payload)
        except Exception as e:
            print("slots decode error:", e)

    # --- the custom action set -----------------------------------------------
    def compute_action(self):
        """Return the body's action vector for this step.
        TODO: replace with your real policy / teleop / scripted curriculum.
        This is the 'custom set of actions' the vision module trains against."""
        return {"t": self.sim_time, "u": [0.0] * self.m.nu}

    def compute_gaze_cmd(self):
        """Optional look-at target for the eye servos.
        TODO: e.g. saccade toward the head's reported surprise peak, or track a
        body-relevant point. Return None to let the head control its own gaze."""
        return None

    def render_eyes(self):
        imgs = {}
        for cam, key, pub in (("eye_left", K_IMG_L, self.pub_imgL),
                              ("eye_right", K_IMG_R, self.pub_imgR)):
            self.renderer.update_scene(self.d, camera=cam)
            rgb = self.renderer.render()  # HxWx3 uint8
            imgs[key] = (rgb, pub)
        return imgs

    def step(self):
        # 1) apply action to the body
        act = self.compute_action()
        self.d.ctrl[:] = np.asarray(act["u"], dtype=float)[: self.m.nu]
        mujoco.mj_step(self.m, self.d)
        self.sim_time += self.dt

        # 2) SiL: render + publish eye views (HiL: head's cameras do this)
        if self.image_source == "sim":
            for key, (rgb, pub) in self.render_eyes().items():
                pub.put(pack_image(rgb))
            self.pub_clk.put(pack_json({"sim_time": self.sim_time}))

        # 3) publish the action stream (efference copy) + optional gaze cmd
        self.pub_act.put(pack_json(act))
        g = self.compute_gaze_cmd()
        if g is not None:
            self.pub_gaze.put(pack_json(g))

        # 4) consume the head's perception (slots) -> drive next policy step
        if self.latest_slots is not None:
            # TODO: feed self.latest_slots into your world-model / policy / reward.
            pass

    def run(self):
        print(f"[body_sim] running, image_source={self.image_source}, nu={self.m.nu}")
        try:
            while True:
                t0 = time.time()
                self.step()
                time.sleep(max(0.0, self.dt - (time.time() - t0)))
        except KeyboardInterrupt:
            print("\n[body_sim] stopping")
        finally:
            self.z.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="body.xml", help="path to your MJCF body model")
    p.add_argument("--image-source", choices=["sim", "camera"], default="sim")
    p.add_argument("--hz", type=float, default=30.0)
    a = p.parse_args()
    BodySim(a.model, a.image_source, hz=a.hz).run()
