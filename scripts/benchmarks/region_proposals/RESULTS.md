# Region proposal benchmark results

Each of the 15 variants saw the same 420 slides (6,300 timed plans). Each used its own JVM with a single planning thread on Windows AMD64, Intel(R) Core(TM) i5-7200U CPU @ 2.50GHz, Azul Systems, Inc. JDK 25.0.5.0.3, serial GC, 32–256 MiB heap. Five seeds in each of three families warmed the JVM before measurement. Each reported timing sample is one plan on one placement. P95 uses nearest rank. The four-source allocation was checked separately. Its bookkeeping is outside the slide timings.

## Certified answers

There are 320 known-answer slides, 160 of each size. Of these, 240 permit validation and 40 sit exactly at 15 + 1. The uniform control has 20 additional slides. An eligible layout with 169 windows on a 4096² slide certifies the geometric maximum.

| Variant | Exact / 320 | Total windows missed | Missed holdouts / 240 | Missed at 16 / 40 | Uniform exact / 20 |
| --- | --- | --- | --- | --- | --- |
| F-greedy | 0 | 3559 | 240 | 40 | 20 |
| A-greedy | 0 | 864 | 108 | 40 | 20 |
| A-swap | 0 | 864 | 108 | 40 | 20 |
| E-greedy | 96 | 224 | 28 | 28 | 20 |
| E-swap | 96 | 224 | 28 | 28 | 20 |
| B-greedy | 96 | 224 | 28 | 28 | 20 |
| B-swap | 96 | 224 | 28 | 28 | 20 |
| C-greedy | 96 | 224 | 28 | 28 | 20 |
| C-swap | 96 | 224 | 28 | 28 | 20 |
| D-greedy | 96 | 224 | 28 | 28 | 20 |
| D-swap | 96 | 224 | 28 | 28 | 20 |
| K-greedy | 96 | 224 | 28 | 28 | 20 |
| K-swap | 96 | 224 | 28 | 28 | 20 |
| H-greedy | 96 | 224 | 28 | 28 | 20 |
| H-swap | 320 | 0 | 0 | 0 | 20 |

## Window count and runtime

Each entry gives **mean selected windows / median milliseconds** across 20 placements. Counts are means so small paired differences remain visible.

| Variant | 4K, 10 large | 4K, 30 small | 10K, 10 large | 10K, 30 small | 4K, uniform |
| --- | --- | --- | --- | --- | --- |
| F-greedy | 78.00 / 0.25 | 79.50 / 0.23 | 83.30 / 0.35 | 88.85 / 0.38 | 169.00 / 0.66 |
| A-greedy | 93.85 / 0.84 | 94.45 / 1.00 | 137.45 / 1.37 | 140.85 / 1.37 | 169.00 / 1.74 |
| A-swap | 96.65 / 1.77 | 101.35 / 2.66 | 139.20 / 1.95 | 156.45 / 4.13 | 169.00 / 2.92 |
| E-greedy | 96.90 / 1.12 | 96.95 / 1.11 | 138.05 / 1.88 | 141.85 / 1.83 | 169.00 / 2.37 |
| E-swap | 99.85 / 2.12 | 103.60 / 3.06 | 139.80 / 1.98 | 157.50 / 4.53 | 169.00 / 3.22 |
| B-greedy | 95.40 / 1.46 | 95.55 / 1.27 | 137.60 / 2.11 | 141.45 / 1.98 | 169.00 / 3.80 |
| B-swap | 98.50 / 4.15 | 102.30 / 6.27 | 139.75 / 3.12 | 157.20 / 8.66 | 169.00 / 9.13 |
| C-greedy | 95.30 / 2.00 | 95.45 / 1.93 | 137.55 / 2.64 | 141.45 / 2.46 | 169.00 / 3.95 |
| C-swap | 98.55 / 6.30 | 102.10 / 7.88 | 140.35 / 4.65 | 157.15 / 10.94 | 169.00 / 10.12 |
| D-greedy | 95.30 / 4.80 | 95.45 / 2.63 | 137.55 / 4.38 | 141.45 / 2.99 | 169.00 / 9.01 |
| D-swap | 98.55 / 11.57 | 102.15 / 12.75 | 139.90 / 8.16 | 157.15 / 18.89 | 169.00 / 14.90 |
| K-greedy | 96.70 / 1.38 | 96.65 / 1.32 | 137.70 / 2.02 | 141.45 / 1.87 | 169.00 / 3.92 |
| K-swap | 99.85 / 4.79 | 103.50 / 7.73 | 139.75 / 4.09 | 157.20 / 12.38 | 169.00 / 11.32 |
| H-greedy | 96.85 / 3.09 | 96.75 / 3.14 | 138.35 / 3.24 | 141.85 / 2.88 | 169.00 / 9.88 |
| H-swap | 101.60 / 10.36 | 106.15 / 14.44 | 147.20 / 10.74 | 188.30 / 42.40 | 169.00 / 19.90 |

## How many windows did each method leave on the table?

For each clustered slide subtract the method's count from the best observed count on that same slide. Each entry is **mean deficit / largest deficit**. Unlike the certified tests, the optimum here can exceed the best solution found by all methods.

| Variant | 4K, 10 large | 4K, 30 small | 10K, 10 large | 10K, 30 small |
| --- | --- | --- | --- | --- |
| F-greedy | 23.60 / 33 | 26.65 / 35 | 63.90 / 77 | 99.45 / 116 |
| A-greedy | 7.75 / 12 | 11.70 / 17 | 9.75 / 20 | 47.45 / 59 |
| A-swap | 4.95 / 8 | 4.80 / 9 | 8.00 / 18 | 31.85 / 44 |
| E-greedy | 4.70 / 10 | 9.20 / 13 | 9.15 / 20 | 46.45 / 59 |
| E-swap | 1.75 / 5 | 2.55 / 7 | 7.40 / 18 | 30.80 / 44 |
| B-greedy | 6.20 / 11 | 10.60 / 16 | 9.60 / 20 | 46.85 / 59 |
| B-swap | 3.10 / 7 | 3.85 / 10 | 7.45 / 18 | 31.10 / 44 |
| C-greedy | 6.30 / 11 | 10.70 / 16 | 9.65 / 20 | 46.85 / 59 |
| C-swap | 3.05 / 7 | 4.05 / 10 | 6.85 / 18 | 31.15 / 44 |
| D-greedy | 6.30 / 11 | 10.70 / 16 | 9.65 / 20 | 46.85 / 59 |
| D-swap | 3.05 / 7 | 4.00 / 9 | 7.30 / 18 | 31.15 / 44 |
| K-greedy | 4.90 / 10 | 9.50 / 14 | 9.50 / 20 | 46.85 / 59 |
| K-swap | 1.75 / 6 | 2.65 / 8 | 7.45 / 18 | 31.10 / 44 |
| H-greedy | 4.75 / 9 | 9.40 / 14 | 8.85 / 19 | 46.45 / 59 |
| H-swap | 0.00 / 0 | 0.00 / 0 | 0.00 / 0 | 0.00 / 0 |

## The uniformly annotated control

All 2,000 objects participate in scoring. Coverage is the mean number fully contained in the selected windows. Objects in the buffer or crossing a core boundary do not contribute to this count.

| Variant | Complete objects covered | Median eligible candidates | Median generation ms | Median selection and split ms |
| --- | --- | --- | --- | --- |
| F-greedy | 773.6 | 169 | 0.36 | 0.31 |
| A-greedy | 773.6 | 625 | 0.75 | 0.90 |
| A-swap | 773.6 | 625 | 0.75 | 2.14 |
| E-greedy | 773.6 | 676 | 0.81 | 1.38 |
| E-swap | 773.6 | 676 | 0.82 | 2.33 |
| B-greedy | 773.6 | 1349 | 1.79 | 1.87 |
| B-swap | 773.6 | 1349 | 1.55 | 7.41 |
| C-greedy | 773.6 | 1422 | 2.06 | 1.70 |
| C-swap | 773.6 | 1422 | 2.04 | 7.76 |
| D-greedy | 773.6 | 2810 | 5.07 | 3.84 |
| D-swap | 773.6 | 2810 | 3.59 | 11.05 |
| K-greedy | 773.6 | 1397 | 1.68 | 2.01 |
| K-swap | 773.6 | 1397 | 1.78 | 9.42 |
| H-greedy | 773.6 | 4276 | 4.73 | 4.70 |
| H-swap | 773.6 | 4276 | 3.61 | 15.91 |

## Sparse windows when each image supplies its own split

For H-swap, each slide was planned and split independently. Each row sums counts across 20 independent slides. A window qualifies if it contains one full scattered annotation and no other annotation intersects it.

| Slide layout | Isolated / training windows | Isolated / validation windows |
| --- | --- | --- |
| 4K, 10 large | 541 / 1,631 (33.2%) | 119 / 401 (29.7%) |
| 4K, 30 small | 463 / 1,706 (27.1%) | 93 / 417 (22.3%) |
| 10K, 10 large | 1,464 / 2,363 (62.0%) | 358 / 581 (61.6%) |
| 10K, 30 small | 1,405 / 3,021 (46.5%) | 364 / 745 (48.9%) |

## Supplementary check with one whole validation image out of four

All 20 four-image datasets per variant admitted a whole validation image. The table counts windows with exactly one complete scattered annotation, as a percentage of the windows on that side pooled across runs. The stricter last columns also require that no other annotated disk intersects the window. Unannotated cells were not simulated. These figures cannot measure false negatives.

| Variant | Mean train + val | Train, one complete | Val, one complete | Train, fully isolated | Val, fully isolated |
| --- | --- | --- | --- | --- | --- |
| F-greedy | 254.2 + 75.5 | 40.1% | 33.6% | 31.4% | 18.5% |
| A-greedy | 373.8 + 92.8 | 58.2% | 42.9% | 50.8% | 25.0% |
| A-swap | 396.8 + 96.9 | 56.4% | 45.7% | 49.3% | 28.0% |
| E-greedy | 378.6 + 95.2 | 58.5% | 44.3% | 51.1% | 26.8% |
| E-swap | 401.1 + 99.6 | 56.3% | 48.1% | 49.3% | 30.2% |
| B-greedy | 375.9 + 94.2 | 58.1% | 44.3% | 50.9% | 26.8% |
| B-swap | 399.3 + 98.5 | 56.4% | 46.5% | 49.6% | 29.1% |
| C-greedy | 375.8 + 94.0 | 57.9% | 43.9% | 50.8% | 26.9% |
| C-swap | 399.8 + 98.4 | 56.3% | 45.2% | 49.7% | 28.2% |
| D-greedy | 375.8 + 94.0 | 57.9% | 43.9% | 50.8% | 26.9% |
| D-swap | 399.4 + 98.4 | 56.4% | 45.1% | 49.8% | 28.2% |
| K-greedy | 377.6 + 95.0 | 58.4% | 43.8% | 51.2% | 26.4% |
| K-swap | 400.7 + 99.6 | 56.2% | 48.0% | 49.4% | 30.5% |
| H-greedy | 379.0 + 94.8 | 57.7% | 43.1% | 51.0% | 26.4% |
| H-swap | 436.9 + 106.3 | 53.0% | 43.2% | 48.4% | 27.3% |

## Files and checks

Raw [per-slide measurements](results/runs.csv), [four-image allocations](results/four-image-splits.csv), [timing distributions](results/timings.csv) and [heap-pool peaks](results/memory.csv). The timing distributions also give median/P95/maximum candidate counts, coverage and thread-allocated bytes.

Independent full scans of the annotations checked containment counts, boundary intersections and instance isolation across splits. Every selected pair was checked for buffered overlap. The generator checked disk separation, known-answer witnesses and bounds. A three-window regression case checks that a blocked greedy solution can exchange one middle window for two outer windows.

All slides use disks at one reference scale. Cluster interiors use randomly occupied lattice slots. The known-answer suite deliberately includes two difficult far borders per slide. Runtime excludes IO and training. These numbers characterize this planning prototype on the stated CPU.
