# Shadow mode

Our planner rides along on a drive a human made, and we write down what it would have done. It never touches the car: there is
no code in `hardware/` or `control/` that can build or send a CAN message, open a socket or talk to a device, and
`tests/test_shadow_mode.py` reads the source to keep it that way.

    python -m control.shadow                      # every recorded minute in datasets/comma2k19
    python -m control.shadow <segment> --out runs/shadow

Writes `report.md`, `summary.json` (per drive, with every disagreement and its video frame) and `ticks.jsonl`.

## Parts

| File | Does |
|---|---|
| `hardware/calibration.py`, `hardware/cars/*.json` | where the four cameras sit, where they point, their lenses; camera pixel <-> place around the car |
| `hardware/can_log.py` | reads speed, steering angle, throttle and brake out of a recorded CAN log with opendbc's signal tables |
| `control/frame.py` | turns a real car's state and the cars around it into the message the brain gets |
| `control/intent.py` | what the planner's answer would be at the steering wheel of this car |
| `control/shadow.py` | the ride-along and the report |
| `safety/checks.py` `MinimalRisk` | what happens when there is no plan: stop in our lane, as gently as the road ahead allows, hazard lights on |

## Adding your car

1. Copy `hardware/cars/generic_sedan.json` and fill in length, width, wheelbase and steering ratio.
2. Per camera: position in metres from the centre of the car (x forward, y left, z up), aim in degrees (yaw left, pitch down, roll),
   picture size, and the lens. Get the lens numbers from a checkerboard calibration (OpenCV `calibrateCamera`, or
   `fisheye.calibrate` for a fisheye). `CarCalibration.check()` complains about gaps in the view and impossible values.
3. Check the aim: put a cone at a measured spot 10–20 m away and compare `Camera.ground_point(u, v)` with the tape measure.
4. If the CAN signals are not in a profile yet, add one to `PROFILES` in `hardware/can_log.py`: the DBC name, the bus, and which
   signal is speed, steering angle, throttle and brake.
5. Record a drive with a **listen-only** CAN interface. Do not wire anything that can transmit.
6. Fit the steering formula on a few drives with bends in them (`control/intent.py` `Steering.fit`).

## Reading the report

Every tick starts from what the human had. "Planner brakes, human does not" with a short gap usually means the human followed closer
than our planner is willing to. "Nothing ahead on radar" usually means a red light or stop sign: the recording does not say.

Not shown: how a drive under our control would have gone, the lanes beside us, traffic lights, and anything to the side or behind.
