# Shadow mode: our planner next to a human driver

46 recorded minutes (39 min scored) of a real car's CAN bus, radar and position. Nothing was sent to any car.

| | |
|---|---|
| Acceleration, rms difference | 0.86 m/s² |
| Within 1 m/s² of the human | 76% of the time |
| Steering wheel, rms difference (above 8 m/s) | 3.0° |
| Sideways distance after 1 / 2 / 3 s, rms | 0.06 / 0.08 / 0.09 m |
| Ticks the planner called an emergency | 0 of 23175 |
| Ticks without a usable plan | 0 |

## Disagreements

More than 1.5 m/s² apart, or 0.8 m/s² sideways, for at least 0.5 s.

| What | Times | Per 10 min |
|---|---:|---:|
| planner brakes, human does not | 62 | 16.1 |
| human brakes, planner does not (nothing ahead on radar) | 21 | 5.4 |
| planner holds back | 11 | 2.8 |
| planner steers more to the right | 8 | 2.1 |
| planner steers more to the left | 8 | 2.1 |
| planner would go faster (nothing ahead on radar) | 8 | 2.1 |
| human brakes, planner does not | 4 | 1.0 |
| planner brakes harder | 2 | 0.5 |
| planner would go faster | 1 | 0.3 |

## Largest differences in speed control

| Drive | Time | Speed | Human | Planner | Gap ahead | Planner's reason |
|---|---|---:|---:|---:|---:|---|
| 2018-07-29--12-02-42/28 | 3.5–4.0 s | 3.6 m/s | -1.6 | -5.0 | 8.0 m | Slowing: could not stop in time for car #148 afterwards |
| 2018-07-30--13-44-30/6 | 22.0–27.6 s | 26.8 m/s | 0.9 | -2.5 | 26.0 m | Slowing: could not stop in time for car #105 afterwards |
| 2018-07-30--13-44-30/11 | 13.7–18.4 s | 29.1 m/s | 0.6 | -2.5 | 10.1 m | Slowing: could not stop in time for car #113 afterwards |
| 2018-07-30--13-44-30/8 | 48.0–49.9 s | 28.5 m/s | 0.3 | -2.5 | 31.6 m | Slowing: could not stop in time for car #135 afterwards |
| 2018-07-27--06-03-57/3 | 11.4–13.9 s | 17.5 m/s | 1.1 | -1.6 | 15.0 m | Slowing: could not stop in time for car #166 afterwards |
| 2018-07-29--12-02-42/29 | 29.7–32.4 s | 7.1 m/s | 0.2 | -2.5 | 7.2 m | Slowing: collision risk with car #212 in 2.2s |
| 2018-07-30--13-44-30/10 | 21.1–29.4 s | 33.2 m/s | 0.2 | -2.5 | 19.9 m | Slowing: could not stop in time for car #116 afterwards |
| 2018-07-29--12-02-42/27 | 5.1–7.1 s | 29.0 m/s | 0.1 | -2.5 | 11.8 m | Slowing: could not stop in time for car #125 afterwards |
| 2018-07-27--06-50-48/7 | 14.0–16.0 s | 25.4 m/s | 0.9 | -1.6 | 25.5 m | Slowing: could not stop in time for car #101 afterwards |
| 2018-07-29--12-02-42/27 | 16.9–18.3 s | 27.4 m/s | 0.9 | -1.6 | 20.3 m | Slowing: could not stop in time for car #125 afterwards |
| 2018-07-29--12-02-42/28 | 1.4–2.3 s | 6.3 m/s | 0.0 | -2.5 | 15.2 m | Slowing: could not stop in time for car #148 afterwards |
| 2018-07-30--13-44-30/11 | 34.9–37.4 s | 29.0 m/s | 0.9 | -1.6 | 30.3 m | Slowing: could not stop in time for car #113 afterwards |
| 2018-07-30--13-44-30/12 | 16.4–17.8 s | 15.6 m/s | -2.5 | 0.0 | 24.8 m | Following car #175 (25 m, 1.6 s) |
| 2018-07-27--06-03-57/11 | 47.8–49.4 s | 25.1 m/s | 0.8 | -1.6 | 40.3 m | Slowing: could not stop in time for car #128 afterwards |
| 2018-07-27--06-03-57/7 | 53.0–53.6 s | 23.8 m/s | 0.8 | -1.6 | 20.2 m | Slowing: could not stop in time for car #135 afterwards |
| 2018-07-27--06-50-48/8 | 31.0–32.7 s | 31.1 m/s | -0.1 | -2.5 | – | Slowing: collision risk with car #151 in 2.6s |
| 2018-07-29--12-02-42/29 | 41.7–42.3 s | 0.4 m/s | -0.9 | 1.5 | – | Pulling away |
| 2018-07-29--12-02-42/30 | 25.0–27.2 s | 0.4 m/s | -0.9 | 1.5 | – | Pulling away |
| 2018-07-27--06-03-57/11 | 53.0–53.9 s | 26.9 m/s | 0.7 | -1.6 | 40.2 m | Slowing: could not stop in time for car #128 afterwards |
| 2018-07-29--11-17-20/3 | 3.0–4.4 s | 8.5 m/s | -1.7 | 0.6 | – | Cruising at 19 mph (limit 25) |
| 2018-07-29--12-02-42/30 | 44.0–46.2 s | 0.4 m/s | -0.8 | 1.5 | – | Pulling away |
| 2018-07-30--13-44-30/10 | 45.2–47.7 s | 30.0 m/s | 0.7 | -1.6 | 31.7 m | Slowing: could not stop in time for car #142 afterwards |
| 2018-07-30--13-44-30/6 | 29.9–40.5 s | 28.2 m/s | 0.7 | -1.6 | 22.6 m | Slowing: could not stop in time for car #105 afterwards |
| 2018-07-30--13-44-30/9 | 43.9–45.2 s | 30.9 m/s | -0.2 | -2.5 | 36.5 m | Slowing: could not stop in time for car #120 afterwards |
| 2018-07-27--06-03-57/4 | 42.4–44.0 s | 0.3 m/s | -0.7 | 1.5 | – | Pulling away |

## What this does not show

- The lane is the human's own track with short wander taken out, so steering differences are smaller than against a surveyed lane.
- The other cars come from the car's radar, not from our cameras. The radar sees only ahead.
- Traffic lights and stop signs are unknown to the planner here: "nothing ahead on radar" often means the human stopped for one.
- The planner may not change lanes here, because the recording does not say which lanes exist.
- Every tick starts from the human's state. It shows different choices, not where they would have led.
