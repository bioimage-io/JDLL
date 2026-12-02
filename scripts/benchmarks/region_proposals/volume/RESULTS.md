# 3D window proposal benchmark results

420 independent volume fixtures, 20 seeds per configuration, 15 variants and 6,300 measured plans. Windows AMD64, Intel(R) Core(TM) i5-7200U CPU @ 2.50GHz, Azul Systems, Inc. JDK 25.0.5.0.3. Each variant ran in its own warmed JVM with a single planning thread, serial GC and a 32–256 MiB heap. Five extra seeds warmed three fixture families. All candidate layouts ran to completion.

## Certified counts and usable validation

The 320 known-answer volumes have proven optima from 14 through 21. Exactly 240 permit validation, including 40 with exactly 16 windows. For the 20 uniform volumes, finding 169 reaches the geometric upper bound.

| Variant | Exact / 320 | Total windows missed | Missed holdouts / 240 | Missed at 16 / 40 | Uniform at 169 / 20 |
| --- | --- | --- | --- | --- | --- |
| F-greedy | 0 | 4431 | 240 | 40 | 0 |
| A-greedy | 0 | 864 | 108 | 40 | 4 |
| A-swap | 0 | 864 | 108 | 40 | 6 |
| E-greedy | 96 | 224 | 28 | 28 | 4 |
| E-swap | 96 | 224 | 28 | 28 | 6 |
| B-greedy | 96 | 224 | 28 | 28 | 4 |
| B-swap | 96 | 224 | 28 | 28 | 6 |
| C-greedy | 96 | 224 | 28 | 28 | 4 |
| C-swap | 96 | 224 | 28 | 28 | 6 |
| D-greedy | 96 | 224 | 28 | 28 | 4 |
| D-swap | 96 | 224 | 28 | 28 | 6 |
| K-greedy | 96 | 224 | 28 | 28 | 4 |
| K-swap | 96 | 224 | 28 | 28 | 6 |
| H-greedy | 96 | 224 | 28 | 28 | 3 |
| H-swap | 320 | 0 | 0 | 0 | 7 |

## Selected windows and planning time

Each cell gives the mean number of independent windows and the median total planning time in milliseconds over 20 volumes. Each volume has 50 slices. The large fields are 512 × 512 × 32 and the small fields are 256 × 256 × 16.

| Variant | 4K, 10 large | 4K, 30 small | 10K, 10 large | 10K, 30 small | 4K, uniform |
| --- | --- | --- | --- | --- | --- |
| F-greedy | 58.80 / 0.26 | 43.60 / 0.28 | 62.35 / 0.42 | 48.80 / 0.41 | 161.35 / 0.74 |
| A-greedy | 90.80 / 1.96 | 83.75 / 1.48 | 134.05 / 3.86 | 130.15 / 3.75 | 167.85 / 5.36 |
| A-swap | 94.00 / 5.54 | 91.35 / 5.24 | 136.50 / 5.61 | 140.70 / 7.00 | 168.00 / 8.41 |
| E-greedy | 93.70 / 1.98 | 86.00 / 1.45 | 134.70 / 3.51 | 130.65 / 2.83 | 167.95 / 4.92 |
| E-swap | 96.65 / 5.21 | 93.45 / 4.76 | 137.15 / 5.24 | 141.20 / 6.29 | 168.10 / 7.14 |
| B-greedy | 91.95 / 2.94 | 83.45 / 1.67 | 134.05 / 4.03 | 129.75 / 3.79 | 167.85 / 8.00 |
| B-swap | 95.75 / 8.51 | 92.15 / 9.15 | 136.85 / 8.25 | 140.90 / 11.48 | 168.00 / 19.36 |
| C-greedy | 91.65 / 3.41 | 82.90 / 2.49 | 134.00 / 4.71 | 129.60 / 3.45 | 167.85 / 10.27 |
| C-swap | 95.80 / 10.06 | 92.10 / 11.40 | 136.85 / 9.69 | 140.90 / 13.58 | 168.00 / 19.77 |
| D-greedy | 91.65 / 4.36 | 82.60 / 2.69 | 134.00 / 5.51 | 129.65 / 3.75 | 167.85 / 12.95 |
| D-swap | 95.75 / 14.20 | 92.10 / 15.37 | 136.85 / 12.01 | 140.90 / 17.94 | 168.00 / 26.68 |
| K-greedy | 93.10 / 2.80 | 84.20 / 2.15 | 134.20 / 4.25 | 129.75 / 3.21 | 167.95 / 8.53 |
| K-swap | 96.85 / 9.50 | 93.10 / 9.44 | 136.95 / 7.76 | 140.90 / 11.14 | 168.10 / 18.33 |
| H-greedy | 92.40 / 7.71 | 83.65 / 4.27 | 134.50 / 8.93 | 130.85 / 4.80 | 167.90 / 33.48 |
| H-swap | 99.05 / 47.18 | 96.80 / 47.62 | 142.75 / 52.96 | 162.90 / 89.47 | 168.15 / 90.39 |

## Paired deficits

Each cell gives the mean and worst number of windows below the best layout found on the same volume. On clustered inputs these deficits are lower bounds on the number missed. The unrestricted optimum is unknown.

| Variant | 4K, 10 large | 4K, 30 small | 10K, 10 large | 10K, 30 small | 4K, uniform |
| --- | --- | --- | --- | --- | --- |
| F-greedy | 40.30 / 48 | 53.20 / 64 | 80.40 / 89 | 114.10 / 127 | 6.80 / 12 |
| A-greedy | 8.30 / 14 | 13.05 / 17 | 8.70 / 14 | 32.75 / 41 | 0.30 / 1 |
| A-swap | 5.10 / 10 | 5.45 / 11 | 6.25 / 11 | 22.20 / 29 | 0.15 / 1 |
| E-greedy | 5.40 / 9 | 10.80 / 15 | 8.05 / 13 | 32.25 / 41 | 0.20 / 1 |
| E-swap | 2.45 / 5 | 3.35 / 9 | 5.60 / 10 | 21.70 / 29 | 0.05 / 1 |
| B-greedy | 7.15 / 10 | 13.35 / 18 | 8.70 / 14 | 33.15 / 42 | 0.30 / 1 |
| B-swap | 3.35 / 7 | 4.65 / 9 | 5.90 / 11 | 22.00 / 29 | 0.15 / 1 |
| C-greedy | 7.45 / 12 | 13.90 / 20 | 8.75 / 14 | 33.30 / 42 | 0.30 / 1 |
| C-swap | 3.30 / 7 | 4.70 / 9 | 5.90 / 11 | 22.00 / 29 | 0.15 / 1 |
| D-greedy | 7.45 / 12 | 14.20 / 21 | 8.75 / 14 | 33.25 / 42 | 0.30 / 1 |
| D-swap | 3.35 / 7 | 4.70 / 9 | 5.90 / 11 | 22.00 / 29 | 0.15 / 1 |
| K-greedy | 6.00 / 9 | 12.60 / 17 | 8.55 / 14 | 33.15 / 42 | 0.20 / 1 |
| K-swap | 2.25 / 5 | 3.70 / 9 | 5.80 / 11 | 22.00 / 29 | 0.05 / 1 |
| H-greedy | 6.70 / 9 | 13.15 / 19 | 8.25 / 13 | 32.05 / 40 | 0.25 / 1 |
| H-swap | 0.05 / 1 | 0.00 / 0 | 0.00 / 0 | 0.00 / 0 | 0.00 / 0 |

## Sparse windows within individual volumes

For H with exchanges, each numerator counts windows containing one complete scattered annotation with no other annotation intersecting the window. Denominators sum the corresponding training or validation windows over 20 independently split volumes. Unmarked objects were not simulated.

| Volume | Training | Validation |
| --- | --- | --- |
| 4K, 10 large | 608 / 1,594 (38.1%) | 131 / 387 (33.9%) |
| 4K, 30 small | 601 / 1,556 (38.6%) | 128 / 380 (33.7%) |
| 10K, 10 large | 1,458 / 2,291 (63.6%) | 354 / 564 (62.8%) |
| 10K, 30 small | 1,430 / 2,613 (54.7%) | 362 / 645 (56.1%) |

## Raw measurements

[Per-volume counts, allocations and timings](results/runs.csv), [median, P95 and maximum timing and coverage](results/timings.csv), and [per-variant JVM heap-pool peaks](results/memory.csv). Heap-pool peaks are summed over the run and include the harness. The planning time excludes fixture generation, independent verification, voxel IO and model training.
