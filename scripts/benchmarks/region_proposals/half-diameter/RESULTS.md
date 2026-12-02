# Region proposal benchmark results with 32-pixel disks

The original object centers, IDs, 64-pixel lattice, counts and placement seeds are paired with the [64-pixel-diameter results](../RESULTS.md). Only the disk diameter used for planning and scoring changes, from 64 to 32. The main annotated regions have 17.2% disk area coverage, down from 68.7%. Former edge-touching disks now sit 16 pixels inward. Each certified group can still supply at most one independent window.

Each of the 15 variants saw the same 420 slides (6,300 timed plans). Each used its own JVM with a single planning thread on Windows AMD64, Intel(R) Core(TM) i5-7200U CPU @ 2.50GHz, Azul Systems, Inc. JDK 25.0.5.0.3, serial GC, 32–256 MiB heap. Five seeds in each of three families warmed the JVM before measurement. Each reported timing sample is one plan on one placement. P95 uses nearest rank. The four-source allocation was checked separately. Its bookkeeping is outside the slide timings.

## Certified answers

There are 320 known-answer slides, 160 of each size. Of these, 240 permit validation and 40 sit exactly at 15 + 1. The uniform control has 20 additional slides. An eligible layout with 169 windows on a 4096² slide certifies the geometric maximum.

| Variant | Exact / 320 | Total windows missed | Missed holdouts / 240 | Missed at 16 / 40 | Uniform exact / 20 |
| --- | --- | --- | --- | --- | --- |
| F-greedy | 0 | 2804 | 240 | 40 | 20 |
| A-greedy | 0 | 800 | 100 | 40 | 20 |
| A-swap | 0 | 800 | 100 | 40 | 20 |
| E-greedy | 160 | 160 | 20 | 20 | 20 |
| E-swap | 160 | 160 | 20 | 20 | 20 |
| B-greedy | 160 | 160 | 20 | 20 | 20 |
| B-swap | 160 | 160 | 20 | 20 | 20 |
| C-greedy | 160 | 160 | 20 | 20 | 20 |
| C-swap | 160 | 160 | 20 | 20 | 20 |
| D-greedy | 160 | 160 | 20 | 20 | 20 |
| D-swap | 160 | 160 | 20 | 20 | 20 |
| K-greedy | 160 | 160 | 20 | 20 | 20 |
| K-swap | 160 | 160 | 20 | 20 | 20 |
| H-greedy | 160 | 160 | 20 | 20 | 20 |
| H-swap | 320 | 0 | 0 | 0 | 20 |

## Window count and runtime

Each entry gives **mean selected windows / median milliseconds** across 20 placements. Counts are means so small paired differences remain visible.

| Variant | 4K, 10 large | 4K, 30 small | 10K, 10 large | 10K, 30 small | 4K, uniform |
| --- | --- | --- | --- | --- | --- |
| F-greedy | 90.25 / 0.31 | 93.60 / 0.42 | 101.10 / 0.53 | 108.75 / 0.61 | 169.00 / 1.30 |
| A-greedy | 101.25 / 0.88 | 102.40 / 0.89 | 144.50 / 1.51 | 151.10 / 1.46 | 169.00 / 1.67 |
| A-swap | 104.45 / 2.27 | 109.70 / 3.30 | 148.15 / 2.13 | 175.85 / 7.76 | 169.00 / 3.14 |
| E-greedy | 103.75 / 0.92 | 104.80 / 1.03 | 144.95 / 1.46 | 151.80 / 1.46 | 169.00 / 1.94 |
| E-swap | 106.80 / 2.43 | 112.05 / 3.81 | 148.60 / 2.75 | 176.55 / 8.25 | 169.00 / 3.51 |
| B-greedy | 102.30 / 1.64 | 103.50 / 1.49 | 144.80 / 2.35 | 151.50 / 2.36 | 169.00 / 3.63 |
| B-swap | 105.70 / 3.89 | 110.70 / 6.14 | 148.60 / 4.81 | 176.20 / 15.88 | 169.00 / 9.21 |
| C-greedy | 102.30 / 1.87 | 103.50 / 1.87 | 144.80 / 2.52 | 151.45 / 2.40 | 169.00 / 4.96 |
| C-swap | 105.65 / 6.69 | 110.70 / 8.22 | 148.85 / 6.10 | 176.20 / 18.57 | 169.00 / 10.36 |
| D-greedy | 102.30 / 4.63 | 103.45 / 3.07 | 144.80 / 4.57 | 151.45 / 3.38 | 169.00 / 11.37 |
| D-swap | 105.60 / 12.33 | 110.70 / 16.57 | 148.50 / 11.43 | 176.20 / 28.83 | 169.00 / 23.74 |
| K-greedy | 103.65 / 1.57 | 104.80 / 1.37 | 144.90 / 2.30 | 151.50 / 2.26 | 169.00 / 3.87 |
| K-swap | 106.75 / 4.49 | 112.15 / 7.23 | 148.60 / 4.17 | 176.20 / 14.02 | 169.00 / 9.73 |
| H-greedy | 103.40 / 2.88 | 104.80 / 2.76 | 144.60 / 3.50 | 151.20 / 3.47 | 169.00 / 8.30 |
| H-swap | 108.20 / 11.25 | 113.25 / 16.68 | 153.60 / 14.46 | 195.15 / 50.95 | 169.00 / 19.94 |

## How many windows did each method leave on the table?

For each clustered slide subtract the method's count from the best observed count on that same slide. Each entry is **mean deficit / largest deficit**. Unlike the certified tests, the optimum here can exceed the best solution found by all methods.

| Variant | 4K, 10 large | 4K, 30 small | 10K, 10 large | 10K, 30 small |
| --- | --- | --- | --- | --- |
| F-greedy | 17.95 / 26 | 19.85 / 29 | 52.55 / 62 | 86.40 / 101 |
| A-greedy | 6.95 / 12 | 11.05 / 16 | 9.15 / 13 | 44.05 / 52 |
| A-swap | 3.75 / 7 | 3.75 / 6 | 5.50 / 12 | 19.30 / 25 |
| E-greedy | 4.45 / 9 | 8.65 / 11 | 8.70 / 13 | 43.35 / 52 |
| E-swap | 1.40 / 4 | 1.40 / 6 | 5.05 / 9 | 18.60 / 25 |
| B-greedy | 5.90 / 10 | 9.95 / 13 | 8.85 / 13 | 43.65 / 52 |
| B-swap | 2.50 / 6 | 2.75 / 6 | 5.05 / 9 | 18.95 / 25 |
| C-greedy | 5.90 / 10 | 9.95 / 13 | 8.85 / 13 | 43.70 / 52 |
| C-swap | 2.55 / 6 | 2.75 / 6 | 4.80 / 9 | 18.95 / 25 |
| D-greedy | 5.90 / 10 | 10.00 / 13 | 8.85 / 13 | 43.70 / 52 |
| D-swap | 2.60 / 6 | 2.75 / 6 | 5.15 / 9 | 18.95 / 25 |
| K-greedy | 4.55 / 9 | 8.65 / 11 | 8.75 / 13 | 43.65 / 52 |
| K-swap | 1.45 / 5 | 1.30 / 5 | 5.05 / 9 | 18.95 / 25 |
| H-greedy | 4.80 / 10 | 8.65 / 11 | 9.05 / 13 | 43.95 / 52 |
| H-swap | 0.00 / 0 | 0.20 / 1 | 0.05 / 1 | 0.00 / 0 |

## The uniformly annotated control

All 2,000 objects participate in scoring. Coverage is the mean number fully contained in the selected windows. Objects in the buffer or crossing a core boundary do not contribute to this count.

| Variant | Complete objects covered | Median eligible candidates | Median generation ms | Median selection and split ms |
| --- | --- | --- | --- | --- |
| F-greedy | 1037.0 | 169 | 0.54 | 0.53 |
| A-greedy | 1037.0 | 625 | 0.71 | 0.94 |
| A-swap | 1037.0 | 625 | 0.73 | 2.38 |
| E-greedy | 1037.0 | 676 | 0.79 | 1.05 |
| E-swap | 1037.0 | 676 | 0.76 | 2.75 |
| B-greedy | 1037.0 | 1349 | 1.64 | 1.83 |
| B-swap | 1037.0 | 1349 | 1.48 | 7.63 |
| C-greedy | 1037.0 | 1738 | 2.32 | 2.32 |
| C-swap | 1037.0 | 1738 | 1.96 | 8.20 |
| D-greedy | 1037.0 | 3683 | 6.03 | 5.65 |
| D-swap | 1037.0 | 3683 | 5.18 | 17.19 |
| K-greedy | 1037.0 | 1397 | 1.54 | 2.24 |
| K-swap | 1037.0 | 1397 | 1.47 | 8.05 |
| H-greedy | 1037.0 | 4279 | 3.96 | 3.80 |
| H-swap | 1037.0 | 4279 | 2.71 | 17.20 |

## Sparse windows when each image supplies its own split

For H-swap, each slide was planned and split independently. Each row sums counts across 20 independent slides. A window qualifies if it contains one full scattered annotation and no other annotation intersects it.

| Slide layout | Isolated / training windows | Isolated / validation windows |
| --- | --- | --- |
| 4K, 10 large | 668 / 1,739 (38.4%) | 142 / 425 (33.4%) |
| 4K, 30 small | 547 / 1,821 (30.0%) | 139 / 444 (31.3%) |
| 10K, 10 large | 1,489 / 2,465 (60.4%) | 371 / 607 (61.1%) |
| 10K, 30 small | 1,468 / 3,131 (46.9%) | 350 / 772 (45.3%) |

## Supplementary check with one whole validation image out of four

All 20 four-image datasets per variant admitted a whole validation image. The table counts windows with exactly one complete scattered annotation, as a percentage of the windows on that side pooled across runs. The stricter last columns also require that no other annotated disk intersects the window. Unannotated cells were not simulated. These figures cannot measure false negatives.

| Variant | Mean train + val | Train, one complete | Val, one complete | Train, fully isolated | Val, fully isolated |
| --- | --- | --- | --- | --- | --- |
| F-greedy | 304.7 + 89.0 | 42.0% | 36.1% | 37.4% | 27.9% |
| A-greedy | 399.4 + 99.9 | 54.5% | 40.7% | 50.9% | 32.0% |
| A-swap | 430.9 + 107.3 | 52.2% | 40.9% | 49.1% | 31.9% |
| E-greedy | 403.6 + 101.8 | 55.0% | 41.1% | 51.5% | 32.1% |
| E-swap | 435.4 + 108.5 | 52.3% | 42.3% | 49.0% | 34.1% |
| B-greedy | 401.4 + 100.7 | 54.6% | 41.3% | 51.0% | 32.8% |
| B-swap | 433.4 + 107.8 | 52.0% | 42.4% | 48.9% | 33.2% |
| C-greedy | 401.4 + 100.7 | 54.5% | 41.2% | 50.9% | 32.8% |
| C-swap | 433.4 + 108.0 | 51.8% | 42.9% | 48.7% | 33.8% |
| D-greedy | 401.4 + 100.6 | 54.5% | 41.2% | 50.9% | 32.8% |
| D-swap | 433.1 + 107.8 | 52.0% | 42.2% | 48.9% | 33.2% |
| K-greedy | 403.2 + 101.7 | 54.9% | 41.0% | 51.4% | 32.1% |
| K-swap | 436.6 + 107.1 | 51.9% | 43.9% | 48.7% | 35.2% |
| H-greedy | 402.5 + 101.5 | 54.3% | 40.3% | 50.9% | 31.5% |
| H-swap | 457.2 + 113.0 | 51.0% | 40.6% | 48.6% | 32.1% |

## Files and checks

Raw [per-slide measurements](results/runs.csv), [four-image allocations](results/four-image-splits.csv), [timing distributions](results/timings.csv) and [heap-pool peaks](results/memory.csv). The timing distributions also give median/P95/maximum candidate counts, coverage and thread-allocated bytes.

Independent full scans of the annotations checked containment counts, boundary intersections and instance isolation across splits. Every selected pair was checked for buffered overlap. The generator checked disk separation, known-answer witnesses and bounds. A three-window regression case checks that a blocked greedy solution can exchange one middle window for two outer windows.

All slides use disks at one reference scale. Cluster interiors use randomly occupied lattice slots. The known-answer suite deliberately includes two difficult far borders per slide. Runtime excludes IO and training. These numbers characterize this planning prototype on the stated CPU.
