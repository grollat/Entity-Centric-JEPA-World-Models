#!/usr/bin/env python3
"""
center_servos.py — centre / test the eye servos on the Pi via the PCA9685.

WHY: run this BEFORE bolting on the servo horns so each eye's pan/tilt range is
symmetric. Centre = mid-travel (~90 deg / 1500 us). Attach the horn while centred.

WIRING (Design A):
  Pi 3V3 -> PCA9685 VCC (logic) | Pi GND -> PCA9685 GND | Pi SDA->SDA  Pi SCL->SCL
  Buck 5V -> PCA9685 V+ (servo power, NOT the Pi 5V)  | common ground Pi<->buck
  Channel 0 = PAN left   ch1 = PAN right   ch2 = TILT (shared)

SETUP (on the Pi, once):
  sudo raspi-config  -> Interface Options -> I2C -> Enable     (then reboot)
  pip install adafruit-circuitpython-servokit
  i2cdetect -y 1     # should show the PCA9685 at 0x40

USAGE:
  python3 center_servos.py            # centre all three servos (do this for assembly)
  python3 center_servos.py sweep      # gently sweep each to check direction/range
  python3 center_servos.py set 0 60   # set channel 0 to 60 deg (manual trim)
"""
import sys, time

CH = {"pan_left": 0, "pan_right": 1, "tilt": 2}
CENTER = 90                     # degrees (mid-travel)
PULSE_MIN, PULSE_MAX = 500, 2500   # MG90S full-travel pulse range (us)
SWEEP_LO, SWEEP_HI = 60, 120    # gentle test range so nothing slams the eye sockets

def make_kit():
    from adafruit_servokit import ServoKit
    kit = ServoKit(channels=16)
    for ch in CH.values():
        kit.servo[ch].set_pulse_width_range(PULSE_MIN, PULSE_MAX)
    return kit

def center(kit):
    for name, ch in CH.items():
        kit.servo[ch].angle = CENTER
        print(f"  {name:10s} (ch{ch}) -> {CENTER} deg")
    print("Centred. Attach/adjust horns now so travel is symmetric.")

def sweep(kit):
    for name, ch in CH.items():
        print(f"sweeping {name} (ch{ch})")
        for a in list(range(SWEEP_LO, SWEEP_HI+1, 5)) + list(range(SWEEP_HI, SWEEP_LO-1, -5)):
            kit.servo[ch].angle = a; time.sleep(0.03)
        kit.servo[ch].angle = CENTER; time.sleep(0.3)
    print("Sweep done; all back to centre.")

def main():
    try:
        kit = make_kit()
    except Exception as e:
        print("Could not init PCA9685:", e)
        print("Check I2C is enabled, the library is installed, and `i2cdetect -y 1` shows 0x40.")
        sys.exit(1)
    a = sys.argv[1:] or ["center"]
    if a[0] == "center":
        center(kit)
    elif a[0] == "sweep":
        sweep(kit)
    elif a[0] == "set" and len(a) == 3:
        ch, deg = int(a[1]), float(a[2]); kit.servo[ch].angle = deg
        print(f"channel {ch} -> {deg} deg")
    else:
        print(__doc__)

if __name__ == "__main__":
    main()
