# 4-camera rig: what to buy and why

The planner can run **camera-only**: `Session.perception = "cameras"` is the default, and the live view has a *Perception* toggle.
In that mode it only knows about objects that one of these four cameras could detect. Detection depends on:

- **Field of view:** the object has to be inside the camera's angle.
- **Pixel size:** the object has to span enough pixels at that distance.
- **Occlusion:** nothing solid can block the line of sight.

The model lives in `sim/sensors.py`, and the same numbers drive the simulation.

## The rig

| Camera | Mount (from vehicle centre) | Sensor (example part) | Resolution | Lens HFOV | Detection range: car / pedestrian |
|---|---|---|---|---|---|
| **Front** | windshield behind the mirror, +0.6 m forward, ~1.4 m high | Sony **IMX728** 8.3 MP HDR | 3840×2160 | **120°** | **165 m / 92 m** |
| **Rear** | above the plate, -2.3 m, ~1.0 m high | Sony **IMX490** 5.4 MP HDR | 2880×1860 | **100°** | **149 m / 83 m** |
| **Left blind-spot** | under the left mirror, aimed 95° left | Sony **IMX623** 3 MP HDR | 1920×1536 | **190–195° fisheye** | **52 m / 29 m** |
| **Right blind-spot** | under the right mirror, aimed 95° right | Sony **IMX623** 3 MP HDR | 1920×1536 | **190–195° fisheye** | **52 m / 29 m** |

**How range is calculated.** A modern detector needs about 20 px across a 1.8 m-wide car, or about 10 px across a 0.5 m pedestrian.

    range ≈ object_width / (min_pixels × HFOV_radians / horizontal_pixels)

For example, the front camera's angular resolution is 120° ÷ 3840 px = 0.55 mrad/px. A car then reaches 20 px at 1.8 / (20 × 0.000545) ≈ 165 m.

**Coverage.**
- The front camera covers ±60°.
- Each side fisheye covers about 0–190° on its own side, so together they cover 360°, with overlaps at the front corners and behind.
- The rear camera adds long range behind the car. That matters for lane changes at highway speed: a car closing at 10 m/s needs about 60–80 m of rear visibility.

## Why these choices (and the trade-offs with only 4 cameras)

- **Front camera: 120° at 8 MP.** One camera has to see both a pedestrian stepping off the curb at the corner and a stopped car 150 m ahead at 65 mph. 120° is the widest lens that still reaches about 165 m at 8 MP.
  - Tesla uses three front cameras (narrow, main and wide).
  - With one camera we lose roughly 100 m of very-long-range detection, and that's the main compromise.
  - If the budget allows a 5th camera later, add a narrow 30–35° front camera (another IMX728) for about 450 m.
- **Rear camera: 100° at 5.4 MP.** It gives enough range to judge fast cars coming up behind before a lane change, while staying wide enough for reversing.
- **Side cameras: fisheyes.** They are the blind-spot cameras the setup asked for. They also cover cross-traffic at intersections and cyclists alongside.
  - Their range is short (about 50 m for a car), and that's fine for blind spots.
  - For merges, the rear camera covers the longer range.
- **HDR (≥120 dB) and LED-flicker mitigation are required on all four.** These Sony automotive sensors support both. Without them, sun glare, tunnels and flickering LED traffic lights break perception.
- **Global vs rolling shutter.** All of these are rolling-shutter sensors. That is fine at road speeds, provided we correct for motion in calibration.

## Example modules (GMSL2, IP67/69K, automotive temperature range)

Check part numbers, driver support for your JetPack version, and the serializer type with each vendor before buying.

- **Front:** Leopard Imaging LI-IMX728 GMSL2 modules in 70H and 120H variants (the 120° HFOV is the one we want). The 70° version is listed at about $529. ([LI-IMX728-9295-120H](https://leopardimaging.com/product/automotive-cameras/cameras-by-interface/adi-gmsl2-cameras/li-imx728-9295/li-imx728-9295-120h/), [LI-IMX728-GM2B-070H](https://leopardimaging.com/product/automotive-cameras/cameras-by-interface/adi-gmsl2-cameras/li-imx728-gm2b/li-imx728-gm2b-070h-ss-aa/))
  - Alternative: the Otobrite oToCAM271ISP-N120M, an IMX728 module with a 120° lens. ([listing](https://www.vision-systems.com/directory/cameras/cmos-cameras/product/55267446/otobrite-electronics-inc-imx728_gmsl2tm-otocam271isp-n120m-8mp-camera))
- **Rear:** an IMX490 GMSL2 module with an H100 lens (100° × 57°), e.g. SENSING JV5-IMX490C-5300-GMSL2 H100Y or 7Starlake VC490T. Leopard Imaging's IMX490 line comes in 30–120° variants. ([SENSING datasheet](https://nnz-ipc.ru/files/documentation/sensing/jv5-imx490c-5300-gmsl2.pdf), [7Starlake VC490T](https://7starlake.com/sites/default/files/2025-01/7STARLAKE_Datasheet%20_GMSL%20Camera-VC490T_20250116.pdf), [Leopard IMX490](https://www.mouser.com/datasheet/2/233/LI_IMX490_GMSL2_xxxH_Datasheet_V1_4-2888702.pdf))
- **Sides:** Leopard Imaging LI-VENUS-IMX623-GMSL2-195H (195° fisheye, IP69K, about $469). ([datasheet](https://www.mouser.com/datasheet/3/902/1/LI-VENUS-IMX623-GMSL2-xxxH_Datasheet.pdf))
  - A cheaper alternative is a 3 MP Sony ISX031 190–197° GMSL2 fisheye from Waveshare or Seeed/SENSING. Its 1920×1536 resolution matches the sim numbers. ([Waveshare ISX031 H190](https://www.waveshare.com/isx031-gmsl-camera-h100.htm?sku=33903), [Seeed SG3S-ISX031C-GMSL2F](https://openelab.io/products/seeed-studio-sensing-sg3s-isx031c-gmsl2f-3mp-gmsl2-camera))

## Compute and wiring (Phase 5 plug-in device, for reference)

- **Compute:** NVIDIA Jetson AGX Orin (or Orin NX for a cheaper build) with a 4-channel GMSL2 deserializer board. All four cameras run at 30 fps, synchronized by an external trigger.
  - The models we train are exported to ONNX and then TensorRT for this board. They are a perception network, the trajectory predictor and, later, a learned planner.
  - The rule-based safety layer runs as plain code next to them.
- **Wiring:** FAKRA coax cables carry power, data and trigger over one cable per camera.
- **Mounting:** keep the cameras rigid, and redo the intrinsic and extrinsic calibration after any mounting change.
- **Vehicle interface:** a CAN interface to the car (our own hardware, with comma.ai's opendbc as the reference for message definitions).

## What the sim does *not* model yet

- **Weather and lighting:** night, rain, fog and glare. The range figures above are for daytime.
- **Detection errors:** no detection noise, false positives or missed detections. Every object inside the camera's field of view and range with a clear line of sight is detected.
- **Height:** objects are 2D footprints. Peds and debris don't block the view, while every vehicle blocks it fully, even a low car in front of a tall truck.
- **Tracking:** the tracker coasts through 1 s gaps using ground-truth positions.
- **Latency:** none. Camera-to-control latency in a real system is about 80–120 ms.

These are next on the list. A noise and latency model will feed both the scenario gate and the learned-perception training.
