# Ordering Guide — Design A Electronics (+ small parts)

The whole Design A build can be bought in **three carts**. The Pi-ecosystem parts come from one
Raspberry Pi reseller (cheapest + reliable), the two I²C breakouts from Adafruit, and the commodity
hardware from Amazon. Prices are June-2026 street (USD), parts only.

## Cart 1 — Raspberry Pi reseller (PiShop.us / The Pi Hut / CanaKit / Adafruit)
These resellers carry the entire Pi line and usually let you add the camera, cooler and PSU to one
order. Several sell a Pi 5 "AI kit" bundle (Pi 5 + AI HAT) — grab that if available.

| Item | Qty | ~$ |
|---|---|---|
| Raspberry Pi 5 — 8 GB | 1 | 80 |
| Raspberry Pi AI HAT+ (Hailo-8L, 13 TOPS) | 1 | 70 |
| Raspberry Pi Camera Module 3 (standard) | 2 | 50 |
| Camera FPC cable, 22-pin (Pi 5) ↔ 15-pin, ~300 mm | 2 | 10 |
| GPIO stacking header (2×20, ~8.5 mm) — to seat HAT over the cooler | 1 | 3 |
| Active Cooler **or** low-profile heatsink | 1 | 6 |
| Official 27 W USB-C PD power supply | 1 | 14 |
| microSD 64 GB (A2) | 1 | 12 |

## Cart 2 — Adafruit (I²C breakouts + STEMMA cables)
| Item | Qty | ~$ |
|---|---|---|
| PCA9685 16-ch PWM/servo driver | 1 | 15 |
| BNO085 9-DOF IMU | 1 | 20 |
| STEMMA-QT / Qwiic + Dupont jumper assortment | 1 | 8 |

## Cart 3 — Amazon (commodity hardware)
| Item | Qty | ~$ |
|---|---|---|
| MG90S metal-gear micro servo (buy a 5–10 pack; uses 3: 2 pan + 1 tilt) | 3 | 15 |
| Buck converter 5 V / 5 A (adjustable, e.g. with display) | 1 | 8 |
| GX16 8-pin aviation connector, 5-pair pack (body/data port; needs 16mm hole) | 1 | 11 |
| Cat6 cable + USB-C-to-Gigabit-Ethernet adapter | 1 | 21 |
| **Heat-set insert kit** (M2 / M2.5 / M3) + soldering-iron tip | 1 | 18 |
| M2 / M2.5 / M3 socket-screw assortment | 1 | 12 |
| M2.5 nylon standoff kit (PCA/buck wall mounts) | 1 | 8 |
| PETG or PLA filament, 1 kg | 1 | 25 |
| Proto board + silicone hookup wire assortment | 1 | 18 |

**Rough total:** ~$510 in parts (matches the BOM's Design A line within the contingency). The
single biggest convenience win is buying a Pi 5 + AI HAT **bundle** from one reseller so Cart 1 is
basically one click.

## Even easier
- **One-vendor option:** Amazon lists almost everything (including the Pi 5 and AI HAT+ via
  third-party sellers), so you *can* do it in a single cart — but official Pi resellers are cheaper
  and more reliable for the Pi-specific parts, so two carts is the sweet spot.
- **Want me to make it click-to-buy?** I can fetch current product links for each line and drop them
  into the BOM spreadsheet as a "Buy" column, or assemble per-vendor link lists you can run down in
  one sitting. Say the word and I'll add live URLs.

*Note: this is Design A. Swap to the Design B parts (Jetson, IMX296 global-shutter cameras, Feetech
STS3215 serial servos + bus driver) from the same three vendors when you upgrade.*
