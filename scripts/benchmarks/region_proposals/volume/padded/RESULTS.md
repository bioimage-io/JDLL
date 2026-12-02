# Cells outside the selected 3D cores

All 37,800 plans completed. The results below use the full method with corner placements and local exchanges (H-swap). The runner repeated all 15 variants at both diameters. Earlier window counts, full-object coverage and split sizes were checked against all 12,600 archived plans.

## Completely outside before augmentation

Each input group uses 20 placement seeds. Each number is a unique cell ID within a volume. Diameter is the XY diameter in voxels. The Z diameters are 8 and 4, respectively.

| Diameter | Inputs | Cells | Earlier, 10% | 3%, in bounds | 3%, padded |
| --- | --- | --- | --- | --- | --- |
| 64 | 80 clustered volumes | 41,600 | 6,197 (14.90%) | 3,987 (9.58%) | 1,800 (4.33%) |
| 64 | 20 uniform volumes | 40,000 | 11,516 (28.79%) | 9,402 (23.50%) | 952 (2.38%) |
| 64 | 320 certificate fixtures | 7,754 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 64 | All 420 volumes | 89,354 | 17,713 (19.82%) | 13,389 (14.98%) | 2,752 (3.08%) |
| 32 | 80 clustered volumes | 41,600 | 11,120 (26.73%) | 6,100 (14.66%) | 2,481 (5.96%) |
| 32 | 20 uniform volumes | 40,000 | 16,681 (41.70%) | 11,421 (28.55%) | 611 (1.53%) |
| 32 | 320 certificate fixtures | 7,754 | 0 (0.00%) | 0 (0.00%) | 1 (0.01%) |
| 32 | All 420 volumes | 89,354 | 27,801 (31.11%) | 17,521 (19.61%) | 3,093 (3.46%) |

### Mean cells per individual volume

Recovered counts cells entirely outside the earlier cores that now intersect a core. Lost counts cells that were visible earlier and are completely outside now. The net decrease is recovered minus lost.

| Diameter | Layout | Cells | Earlier outside | 3% only outside | 3% + padding outside | Recovered | Lost | Seeds improved/equal/worse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | 4K, 10 large | 695 | 115.45 | 81.10 | 29.10 | 111.05 | 24.70 | 20/0/0 |
| 64 | 4K, 30 small | 345 | 57.30 | 28.95 | 15.55 | 54.75 | 13.00 | 20/0/0 |
| 64 | 10K, 10 large | 695 | 96.95 | 70.45 | 28.45 | 91.55 | 23.05 | 20/0/0 |
| 64 | 10K, 30 small | 345 | 40.15 | 18.85 | 16.90 | 34.50 | 11.25 | 20/0/0 |
| 64 | 4K, 2,000 random | 2000 | 575.80 | 470.10 | 47.60 | 558.65 | 30.45 | 20/0/0 |
| 32 | 4K, 10 large | 695 | 208.95 | 116.65 | 25.40 | 201.20 | 17.65 | 20/0/0 |
| 32 | 4K, 30 small | 345 | 88.85 | 43.90 | 22.05 | 82.45 | 15.65 | 20/0/0 |
| 32 | 10K, 10 large | 695 | 185.50 | 111.40 | 39.65 | 172.25 | 26.40 | 20/0/0 |
| 32 | 10K, 30 small | 345 | 72.70 | 33.05 | 36.95 | 57.20 | 21.45 | 20/0/0 |
| 32 | 4K, 2,000 random | 2000 | 834.05 | 571.05 | 30.55 | 820.25 | 16.75 | 20/0/0 |

## Fully and partially covered

Means per volume. Arrows run from the earlier layout to the padded 3% layout. Partially covered cells intersect at least one core but are never wholly inside a single core.

| Diameter | Layout | Whole | Partial only | Outside | Independent cores |
| --- | --- | --- | --- | --- | --- |
| 64 | 4K, 10 large | 234.15 → 290.10 | 345.40 → 375.80 | 115.45 → 29.10 | 99.05 → 165.60 |
| 64 | 4K, 30 small | 166.25 → 199.90 | 121.45 → 129.55 | 57.30 → 15.55 | 96.80 → 146.80 |
| 64 | 10K, 10 large | 313.55 → 310.00 | 284.50 → 356.55 | 96.95 → 28.45 | 142.75 → 191.45 |
| 64 | 10K, 30 small | 208.50 → 233.20 | 96.35 → 94.90 | 40.15 → 16.90 | 162.90 → 193.20 |
| 64 | 4K, 2,000 random | 476.60 → 830.10 | 947.60 → 1122.30 | 575.80 → 47.60 | 168.15 → 433.80 |
| 32 | 4K, 10 large | 303.80 → 417.60 | 182.25 → 252.00 | 208.95 → 25.40 | 104.30 → 189.90 |
| 32 | 4K, 30 small | 185.80 → 241.40 | 70.35 → 81.55 | 88.85 → 22.05 | 102.95 → 164.30 |
| 32 | 10K, 10 large | 351.85 → 430.10 | 157.65 → 225.25 | 185.50 → 39.65 | 149.40 → 214.85 |
| 32 | 10K, 30 small | 230.80 → 262.05 | 41.50 → 46.00 | 72.70 → 36.95 | 175.70 → 210.50 |
| 32 | 4K, 2,000 random | 664.45 → 1223.30 | 501.50 → 746.15 | 834.05 → 30.55 | 168.95 → 468.95 |

### If all 15 variant outputs are retained

This supplementary comparison retains the largest layout for each independent input across all tested variants, then prefers a feasible holdout and full-object coverage. H-swap wins exact ties. The outside count is measured after selection and is never an optimization criterion.

| Diameter | Layout | Outside, earlier | Outside, padded | Padded windows | Other variant won / 20 |
| --- | --- | --- | --- | --- | --- |
| 64 | 4K, 10 large | 115.25 | 29.10 | 165.60 | 0 |
| 64 | 4K, 30 small | 57.30 | 15.55 | 146.80 | 0 |
| 64 | 10K, 10 large | 96.95 | 28.45 | 191.45 | 0 |
| 64 | 10K, 30 small | 40.15 | 16.90 | 193.20 | 0 |
| 64 | 4K, 2,000 random | 575.80 | 47.55 | 433.85 | 2 |
| 32 | 4K, 10 large | 209.00 | 25.85 | 190.10 | 3 |
| 32 | 4K, 30 small | 88.70 | 21.70 | 164.35 | 3 |
| 32 | 10K, 10 large | 183.30 | 37.45 | 215.25 | 5 |
| 32 | 10K, 30 small | 72.70 | 36.95 | 210.50 | 0 |
| 32 | 4K, 2,000 random | 834.05 | 31.60 | 469.05 | 2 |

## Translation after choosing cores

Twenty sampled translations per training window, at most ±51 XY and ±6 Z. Validation windows stay fixed. The first column counts initially outside cells that become at least partially visible on an accepted training draw. The last column counts cells still untouched by either the original selected cores or the sampled training translations. These are sample means for this schedule.

| Diameter | Layout | Recovered by translation, earlier → padded | Still untouched, earlier → padded |
| --- | --- | --- | --- |
| 64 | 4K, 10 large | 73.95 → 23.85 | 41.50 → 5.25 |
| 64 | 4K, 30 small | 38.95 → 13.55 | 18.35 → 2.00 |
| 64 | 10K, 10 large | 71.45 → 22.80 | 25.50 → 5.65 |
| 64 | 10K, 30 small | 32.90 → 15.70 | 7.25 → 1.20 |
| 64 | 4K, 2,000 random | 259.90 → 44.70 | 315.90 → 2.90 |
| 32 | 4K, 10 large | 136.35 → 22.35 | 72.60 → 3.05 |
| 32 | 4K, 30 small | 59.55 → 19.00 | 29.30 → 3.05 |
| 32 | 10K, 10 large | 133.65 → 33.10 | 51.85 → 6.55 |
| 32 | 10K, 30 small | 56.60 → 31.65 | 16.10 → 5.30 |
| 32 | 4K, 2,000 random | 394.20 → 26.65 | 439.85 → 3.90 |

## The constructed fixtures

These totals cover 320 volumes per diameter. The original 14–21 window certificates remain valid upper bounds at full diameter: the largest within-group XY separation of legal origins is 256 < 272 and all members of a group share one Z center. At half diameter the XY separation can reach 288. The old count then remains a feasible lower bound for the new geometry, not a proven maximum. No outside cell is imputed from the window count.

| Diameter | Geometry | Whole | Partial | Outside | With validation | At old count | Above old count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | earlier | 7754 | 0 | 0 | 240 | 320 | 0 |
| 64 | margin | 7754 | 0 | 0 | 240 | 320 | 0 |
| 64 | padded | 7754 | 0 | 0 | 240 | 320 | 0 |
| 32 | earlier | 7754 | 0 | 0 | 240 | 320 | 0 |
| 32 | margin | 7754 | 0 | 0 | 298 | 15 | 305 |
| 32 | padded | 7753 | 0 | 1 | 307 | 7 | 313 |

## Runtime and source support

Median milliseconds per independent volume on this machine. The clock covers candidate generation, all starts, local exchanges and split assignment. Cell audits, translation sampling, fixtures and file writes are outside the timed interval. The last two columns give means for the padded layout. A Z-separated pair overlaps in buffered XY but is independent in Z.

| Diameter | Layout | Earlier ms | 3% only ms | Padded ms | Val windows, earlier → padded | Windows using padding | Z-separated pairs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | 4K, 10 large | 48.6 | 67.2 | 291.9 | 19.35 → 32.70 | 147.4 | 61.1 |
| 64 | 4K, 30 small | 45.5 | 74.4 | 189.0 | 19.00 → 28.90 | 122.7 | 47.8 |
| 64 | 10K, 10 large | 50.7 | 79.9 | 247.6 | 28.20 → 37.85 | 155.9 | 43.9 |
| 64 | 10K, 30 small | 88.5 | 154.9 | 231.6 | 32.25 → 38.20 | 128.2 | 11.9 |
| 64 | 4K, 2,000 random | 86.1 | 110.0 | 2799.0 | 33.00 → 37.85 | 432.2 | 209.3 |
| 32 | 4K, 10 large | 49.7 | 80.2 | 396.7 | 20.35 → 37.60 | 179.9 | 76.0 |
| 32 | 4K, 30 small | 46.4 | 81.1 | 250.0 | 20.15 → 32.45 | 149.9 | 60.6 |
| 32 | 10K, 10 large | 61.0 | 92.9 | 339.5 | 29.45 → 42.60 | 178.2 | 59.2 |
| 32 | 10K, 30 small | 113.4 | 191.7 | 309.0 | 34.75 → 41.70 | 158.7 | 17.6 |
| 32 | 4K, 2,000 random | 81.2 | 98.2 | 3160.4 | 33.00 → 93.40 | 468.8 | 227.5 |

The validation target depends on the selected count. Keeping every intersected instance on a single side can force a different validation count. Below are the numbers of seeds attaining the exact target out of 20.

| Diameter | Layout | Earlier | 3% only | Padded |
| --- | --- | --- | --- | --- |
| 64 | 4K, 10 large | 20 | 20 | 20 |
| 64 | 4K, 30 small | 20 | 20 | 20 |
| 64 | 10K, 10 large | 20 | 20 | 20 |
| 64 | 10K, 30 small | 20 | 20 | 20 |
| 64 | 4K, 2,000 random | 20 | 0 | 0 |
| 32 | 4K, 10 large | 20 | 20 | 20 |
| 32 | 4K, 30 small | 20 | 20 | 20 |
| 32 | 10K, 10 large | 20 | 20 | 20 |
| 32 | 10K, 30 small | 20 | 20 | 20 |
| 32 | 4K, 2,000 random | 20 | 20 | 20 |

[Protocol and reproduction](README.md) · [Per-variant summary CSV](summary.csv) · [All paired counts and timings, compressed CSV](runs.csv.gz)
