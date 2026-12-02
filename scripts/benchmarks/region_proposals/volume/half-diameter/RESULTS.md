# 3D window proposal benchmark results with 32 × 32 × 4 objects

The same seeded positions, IDs and counts as in the [original experiment](../RESULTS.md) are paired with voxel radii 16 × 16 × 2. Halving all three diameters reduces the volume per object eightfold. Original face-touching objects have moved inward relative to the faces by 16 voxels in XY or two voxels in Z as their extents shrink. Patches remain 256 × 256 × 32 and each volume has 50 slices.

420 independent volume fixtures, 20 seeds per configuration, 15 variants and 6,300 measured plans. Windows AMD64, Intel(R) Core(TM) i5-7200U CPU @ 2.50GHz, Azul Systems, Inc. JDK 25.0.5.0.3. Each variant ran in its own warmed JVM with a single planning thread, serial GC and a 32–256 MiB heap. Five extra seeds warmed three fixture families. All candidate layouts ran to completion.

## Certified counts and usable validation

The 320 known-answer volumes have proven optima from 14 through 21. Exactly 240 permit validation, including 40 with exactly 16 windows. For the 20 uniform volumes, finding 169 reaches the geometric upper bound.

| Variant | Exact / 320 | Total windows missed | Missed holdouts / 240 | Missed at 16 / 40 | Uniform at 169 / 20 |
| --- | --- | --- | --- | --- | --- |
| F-greedy | 0 | 3862 | 240 | 40 | 3 |
| A-greedy | 0 | 800 | 100 | 40 | 19 |
| A-swap | 0 | 800 | 100 | 40 | 19 |
| E-greedy | 160 | 160 | 20 | 20 | 19 |
| E-swap | 160 | 160 | 20 | 20 | 19 |
| B-greedy | 160 | 160 | 20 | 20 | 19 |
| B-swap | 160 | 160 | 20 | 20 | 19 |
| C-greedy | 160 | 160 | 20 | 20 | 19 |
| C-swap | 160 | 160 | 20 | 20 | 19 |
| D-greedy | 160 | 160 | 20 | 20 | 19 |
| D-swap | 160 | 160 | 20 | 20 | 19 |
| K-greedy | 160 | 160 | 20 | 20 | 19 |
| K-swap | 160 | 160 | 20 | 20 | 19 |
| H-greedy | 160 | 160 | 20 | 20 | 19 |
| H-swap | 320 | 0 | 0 | 0 | 19 |

## Selected windows and planning time

Each cell gives the mean number of independent windows and the median total planning time in milliseconds over 20 volumes. Each volume has 50 slices. The large fields are 512 × 512 × 32 and the small fields are 256 × 256 × 16.

| Variant | 4K, 10 large | 4K, 30 small | 10K, 10 large | 10K, 30 small | 4K, uniform |
| --- | --- | --- | --- | --- | --- |
| F-greedy | 70.35 / 0.26 | 58.15 / 0.20 | 77.30 / 0.45 | 68.45 / 0.33 | 167.45 / 0.73 |
| A-greedy | 96.50 / 1.93 | 90.75 / 1.33 | 139.50 / 3.48 | 137.80 / 2.75 | 168.90 / 4.06 |
| A-swap | 100.20 / 4.68 | 98.75 / 5.15 | 143.55 / 5.74 | 155.00 / 10.73 | 168.90 / 5.97 |
| E-greedy | 98.75 / 2.23 | 92.35 / 1.53 | 139.75 / 3.84 | 138.05 / 3.07 | 168.95 / 4.41 |
| E-swap | 102.50 / 5.52 | 100.35 / 5.94 | 143.85 / 5.57 | 155.20 / 9.33 | 168.95 / 6.45 |
| B-greedy | 97.40 / 2.79 | 90.80 / 2.05 | 139.35 / 4.92 | 137.55 / 3.72 | 168.90 / 7.06 |
| B-swap | 101.60 / 9.48 | 99.40 / 10.41 | 143.55 / 9.94 | 154.85 / 15.96 | 168.90 / 15.61 |
| C-greedy | 97.30 / 3.21 | 90.55 / 2.05 | 139.35 / 4.46 | 137.40 / 3.51 | 168.90 / 9.62 |
| C-swap | 101.60 / 12.91 | 99.15 / 14.01 | 143.50 / 11.69 | 154.80 / 20.66 | 168.90 / 25.30 |
| D-greedy | 97.30 / 4.50 | 90.55 / 2.58 | 139.35 / 5.88 | 137.40 / 3.57 | 168.90 / 13.14 |
| D-swap | 101.60 / 17.57 | 99.10 / 16.20 | 143.35 / 16.43 | 154.80 / 23.84 | 168.90 / 29.81 |
| K-greedy | 98.45 / 3.00 | 91.40 / 1.97 | 139.40 / 4.36 | 137.55 / 3.23 | 168.95 / 7.35 |
| K-swap | 102.65 / 10.63 | 100.15 / 10.70 | 143.60 / 10.63 | 154.85 / 16.85 | 168.95 / 16.25 |
| H-greedy | 97.50 / 7.51 | 90.90 / 5.37 | 138.70 / 10.07 | 137.05 / 5.62 | 168.95 / 32.56 |
| H-swap | 104.30 / 48.42 | 102.95 / 46.58 | 149.40 / 62.92 | 175.70 / 112.75 | 168.95 / 83.40 |

## Paired deficits

Each cell gives the mean and worst number of windows below the best layout found on the same volume. On clustered inputs these deficits are lower bounds on the number missed. The unrestricted optimum is unknown.

| Variant | 4K, 10 large | 4K, 30 small | 10K, 10 large | 10K, 30 small | 4K, uniform |
| --- | --- | --- | --- | --- | --- |
| F-greedy | 34.00 / 47 | 44.85 / 53 | 72.10 / 83 | 107.25 / 122 | 1.50 / 4 |
| A-greedy | 7.85 / 11 | 12.25 / 18 | 9.90 / 16 | 37.90 / 49 | 0.05 / 1 |
| A-swap | 4.15 / 8 | 4.25 / 9 | 5.85 / 11 | 20.70 / 28 | 0.05 / 1 |
| E-greedy | 5.60 / 9 | 10.65 / 15 | 9.65 / 16 | 37.65 / 49 | 0.00 / 0 |
| E-swap | 1.85 / 5 | 2.65 / 6 | 5.55 / 11 | 20.50 / 28 | 0.00 / 0 |
| B-greedy | 6.95 / 10 | 12.20 / 17 | 10.05 / 17 | 38.15 / 49 | 0.05 / 1 |
| B-swap | 2.75 / 5 | 3.60 / 8 | 5.85 / 12 | 20.85 / 28 | 0.05 / 1 |
| C-greedy | 7.05 / 10 | 12.45 / 17 | 10.05 / 17 | 38.30 / 49 | 0.05 / 1 |
| C-swap | 2.75 / 5 | 3.85 / 8 | 5.90 / 12 | 20.90 / 28 | 0.05 / 1 |
| D-greedy | 7.05 / 10 | 12.45 / 17 | 10.05 / 17 | 38.30 / 49 | 0.05 / 1 |
| D-swap | 2.75 / 5 | 3.90 / 8 | 6.05 / 12 | 20.90 / 28 | 0.05 / 1 |
| K-greedy | 5.90 / 10 | 11.60 / 16 | 10.00 / 17 | 38.15 / 49 | 0.00 / 0 |
| K-swap | 1.70 / 4 | 2.85 / 5 | 5.80 / 12 | 20.85 / 28 | 0.00 / 0 |
| H-greedy | 6.85 / 10 | 12.10 / 16 | 10.70 / 18 | 38.65 / 49 | 0.00 / 0 |
| H-swap | 0.05 / 1 | 0.05 / 1 | 0.00 / 0 | 0.00 / 0 | 0.00 / 0 |

## Sparse windows within individual volumes

For H with exchanges, each numerator counts windows containing one complete scattered annotation with no other annotation intersecting the window. Denominators sum the corresponding training or validation windows over 20 independently split volumes. Unmarked objects were not simulated.

| Volume | Training | Validation |
| --- | --- | --- |
| 4K, 10 large | 687 / 1,679 (40.9%) | 158 / 407 (38.8%) |
| 4K, 30 small | 650 / 1,656 (39.3%) | 165 / 403 (40.9%) |
| 10K, 10 large | 1,466 / 2,399 (61.1%) | 381 / 589 (64.7%) |
| 10K, 30 small | 1,492 / 2,819 (52.9%) | 349 / 695 (50.2%) |

## Raw measurements

[Per-volume counts, allocations and timings](results/runs.csv), [median, P95 and maximum timing and coverage](results/timings.csv), and [per-variant JVM heap-pool peaks](results/memory.csv). Heap-pool peaks are summed over the run and include the harness. The planning time excludes fixture generation, independent verification, voxel IO and model training.
