# What each learned part is worth

5 seed blocks of 24 unseen drives, 1.5 minutes each, the same drives for every setting. Mean and 95% interval (bootstrap over blocks, then drives).

| Setting | crashes per 100 drives | at-fault crashes per 100 drives | near misses per 100 drives | law violations per 100 drives | average speed (km/h) | practice cost per drive (lower is better) |
|---|---:|---:|---:|---:|---:|---:|
| everything on | 29.2 [19.2, 40.0] | 10.0 [5.0, 15.8] | 35.0 [22.5, 48.3] | 7.5 [1.7, 15.0] | 13.5 [10.8, 17.0] | 17.9 [11.3, 25.1] |
| no beliefs | 29.2 [19.2, 40.0] | 10.0 [5.0, 15.8] | 35.0 [22.5, 48.3] | 7.5 [1.7, 15.0] | 13.5 [10.8, 17.1] | 17.9 [11.3, 25.0] |
| no surprise model | 33.3 [22.5, 45.0] | 11.7 [5.8, 19.2] | 35.8 [21.7, 50.8] | 5.8 [0.8, 11.7] | 13.8 [11.0, 17.5] | 20.3 [12.9, 28.6] |
| no motion forecaster | 34.2 [23.3, 45.0] | 12.5 [5.8, 20.0] | 35.8 [24.2, 48.3] | 8.3 [2.5, 15.8] | 13.7 [11.0, 17.3] | 21.5 [14.4, 29.0] |
| no practice (tuned.json) | 29.2 [19.2, 40.0] | 10.8 [5.0, 17.5] | 35.8 [22.5, 49.2] | 5.8 [0.8, 11.7] | 13.2 [10.4, 16.8] | 18.3 [11.5, 26.0] |
| nothing learned | 36.7 [25.0, 48.4] | 12.5 [6.7, 19.2] | 35.8 [22.5, 49.2] | 6.7 [0.8, 14.2] | 13.8 [10.9, 17.5] | 22.4 [14.9, 30.6] |

Difference to *everything on*, on the same drives. An interval that contains 0 means the difference was not measurable.

| Setting | crashes per 100 drives | at-fault crashes per 100 drives | near misses per 100 drives | law violations per 100 drives | average speed (km/h) | practice cost per drive (lower is better) |
|---|---:|---:|---:|---:|---:|---:|
| no beliefs | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.1 [+0.0, +0.3] | -0.0 [-0.1, +0.0] |
| no surprise model | +4.2 [+0.0, +9.2] | +1.7 [-3.3, +7.5] | +0.8 [-5.8, +7.5] | -1.7 [-5.0, +0.0] | +0.3 [-1.1, +1.2] | +2.4 [-1.5, +7.3] |
| no motion forecaster | **+5.0 [+0.8, +10.8]** | +2.5 [-2.5, +8.4] | +0.8 [-4.2, +6.7] | +0.8 [+0.0, +3.3] | +0.3 [-0.1, +0.9] | +3.6 [-0.5, +9.4] |
| no practice (tuned.json) | +0.0 [-3.3, +3.3] | +0.8 [-3.3, +5.0] | +0.8 [-2.5, +5.0] | -1.7 [-6.7, +0.0] | **-0.3 [-0.9, -0.0]** | +0.4 [-2.2, +3.8] |
| nothing learned | **+7.5 [+2.5, +13.3]** | +2.5 [-2.5, +8.3] | +0.8 [-5.0, +8.3] | -0.8 [-3.3, +0.0] | +0.3 [-1.2, +1.3] | **+4.5 [+0.2, +9.5]** |
