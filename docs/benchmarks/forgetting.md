# Learning B after A: is A forgotten?

## Unseen drives of A (city, dry)


| Setting | crashes per 100 drives | at-fault crashes per 100 drives | near misses per 100 drives | law violations per 100 drives | average speed (km/h) | practice cost per drive (lower is better) |
|---|---:|---:|---:|---:|---:|---:|
| K0: nothing learned | 38.3 [23.3, 55.0] | 5.0 [0.0, 11.7] | 40.0 [23.3, 56.7] | 10.0 [3.3, 18.3] | 11.0 [9.2, 12.8] | 20.0 [12.1, 28.4] |
| KA: after A | 38.3 [23.3, 55.0] | 5.0 [0.0, 11.7] | 40.0 [23.3, 56.7] | 8.3 [1.7, 18.3] | 11.0 [9.3, 12.8] | 19.8 [12.0, 28.2] |
| KAB: after A, then B | 41.7 [28.3, 56.7] | 10.0 [0.0, 23.3] | 41.7 [26.7, 58.3] | 8.3 [1.7, 18.3] | 11.0 [9.2, 12.9] | 24.1 [15.3, 34.6] |

Difference to *K0: nothing learned*, on the same drives. An interval that contains 0 means the difference was not measurable.

| Setting | crashes per 100 drives | at-fault crashes per 100 drives | near misses per 100 drives | law violations per 100 drives | average speed (km/h) | practice cost per drive (lower is better) |
|---|---:|---:|---:|---:|---:|---:|
| KA: after A | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | -1.7 [-6.7, +0.0] | +0.1 [+0.0, +0.3] | -0.2 [-0.7, +0.0] |
| KAB: after A, then B | +3.3 [+0.0, +10.0] | +5.0 [+0.0, +15.0] | +1.7 [+0.0, +6.7] | -1.7 [-6.7, +0.0] | +0.1 [-0.1, +0.4] | +4.1 [-0.6, +12.0] |

Forgotten of A (KAB - KA): crashes per 100 drives +3.3 [+0.0, +10.0]; near misses per 100 drives +1.7 [+0.0, +6.7]; practice cost per drive (lower is better) +4.3 [-0.0, +12.0].

## Unseen drives of B (motorway, bad weather)


| Setting | crashes per 100 drives | at-fault crashes per 100 drives | near misses per 100 drives | law violations per 100 drives | average speed (km/h) | practice cost per drive (lower is better) |
|---|---:|---:|---:|---:|---:|---:|
| K0: nothing learned | 40.0 [26.7, 53.3] | 15.0 [5.0, 26.7] | 50.0 [33.3, 68.3] | 3.3 [0.0, 10.0] | 31.8 [26.0, 37.6] | 20.1 [11.0, 30.2] |
| KA: after A | 40.0 [28.3, 53.3] | 15.0 [5.0, 26.7] | 48.3 [33.3, 66.7] | 3.3 [0.0, 10.0] | 31.5 [25.7, 37.3] | 20.1 [11.1, 30.2] |
| KAB: after A, then B | 41.7 [28.3, 55.0] | 16.7 [6.7, 28.3] | 51.7 [33.3, 73.3] | 3.3 [0.0, 10.0] | 31.4 [25.6, 37.3] | 21.9 [12.3, 32.7] |

Difference to *K0: nothing learned*, on the same drives. An interval that contains 0 means the difference was not measurable.

| Setting | crashes per 100 drives | at-fault crashes per 100 drives | near misses per 100 drives | law violations per 100 drives | average speed (km/h) | practice cost per drive (lower is better) |
|---|---:|---:|---:|---:|---:|---:|
| KA: after A | +0.0 [-6.7, +6.7] | +0.0 [+0.0, +0.0] | -1.7 [-6.7, +0.0] | +0.0 [+0.0, +0.0] | -0.3 [-1.1, +0.0] | +0.0 [-2.9, +3.0] |
| KAB: after A, then B | +1.7 [-6.7, +10.0] | +1.7 [+0.0, +6.7] | +1.7 [-10.0, +13.3] | +0.0 [+0.0, +0.0] | -0.4 [-1.3, +0.3] | +1.8 [-3.0, +8.5] |

Learned from B (KAB - KA): crashes per 100 drives +1.7 [-3.3, +8.3]; near misses per 100 drives +3.3 [-5.0, +13.3]; practice cost per drive (lower is better) +1.8 [-1.6, +8.0].

The motion forecaster and the surprise model are trained offline and frozen on the car, so they can not forget between drives; they are the same in all three states.
