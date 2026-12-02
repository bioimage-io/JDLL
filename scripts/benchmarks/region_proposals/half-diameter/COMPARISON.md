# Halving annotation diameter at fixed object centers

Each of 420 2D and 420 3D inputs was rerun with all 15 variants and the original 20 placement seeds. The full method is H with local exchanges. Every layout was explored to completion. The half-diameter reports and raw data are linked below.

## What changed

The XY diameter went from 64 to 32. The Z diameter went from 8 to 4 in 3D. Object counts, centers and their identities are identical across each pair. A 2D main region consequently has 17.2% area coverage, down from 68.7%. A 3D main field has 1.43% volume coverage, down from 11.45%. The fixed 64-pixel lattice still has 14 of 16 sites occupied in a 256² field. Original border objects also shrink inward. Timing comparisons use separate warmed runs on the same machine.

## Ground truth and best observed counts

| Full method | Exact / 320 certified | Found 15 + 1 / 40 | Matched highest observed / 80 clustered | Largest clustered deficit |
| --- | --- | --- | --- | --- |
| 2D | 320 | 40 | 75 | 1 |
| 3D | 320 | 40 | 78 | 1 |

The known-answer optima remain valid. The largest possible separation of legal core origins around a single group at the smaller diameter is 288 pixels on either XY axis, below the 308-pixel independence requirement. In 3D the 50-slice stack is too shallow to supply an additional independent Z layer. Absolute optima for the clustered cases are unknown.

## Full method on paired inputs

Window and fully contained object counts are means across 20 independent inputs per row. Times are medians in milliseconds per image or volume. Arrows run from original to half diameter.

| Input | Layout | Original windows | Half-diameter windows | Change | Complete objects covered | Planning ms |
| --- | --- | --- | --- | --- | --- | --- |
| 2D | 4096, 10 large | 101.60 | 108.20 | +6.60 | 297.2 → 386.6 | 10.36 → 11.25 |
| 2D | 4096, 30 small | 106.15 | 113.25 | +7.10 | 238.2 → 303.9 | 14.44 → 16.68 |
| 2D | 10000, 10 large | 147.20 | 153.60 | +6.40 | 409.0 → 414.1 | 10.74 → 14.46 |
| 2D | 10000, 30 small | 188.30 | 195.15 | +6.85 | 311.4 → 336.9 | 42.40 → 50.95 |
| 2D | 4096, 2,000 random | 169.00 | 169.00 | +0.00 | 773.6 → 1037.0 | 19.90 → 19.94 |
| 3D | 4096, 10 large | 99.05 | 104.30 | +5.25 | 234.2 → 303.8 | 47.18 → 48.42 |
| 3D | 4096, 30 small | 96.80 | 102.95 | +6.15 | 166.2 → 185.8 | 47.62 → 46.58 |
| 3D | 10000, 10 large | 142.75 | 149.40 | +6.65 | 313.6 → 351.9 | 52.96 → 62.92 |
| 3D | 10000, 30 small | 162.90 | 175.70 | +12.80 | 208.5 → 230.8 | 89.47 → 112.75 |
| 3D | 4096, 2,000 random | 168.15 | 168.95 | +0.80 | 476.6 → 664.5 | 90.39 → 83.40 |

## Uniform 4K control

| Input | Method | Mean windows | Reached bound of 169 / 20 |
| --- | --- | --- | --- |
| 2D | F-greedy | 169.00 → 169.00 | 20 → 20 |
| 2D | H-swap | 169.00 → 169.00 | 20 → 20 |
| 3D | F-greedy | 161.35 → 167.45 | 0 → 3 |
| 3D | H-swap | 168.15 → 168.95 | 7 → 19 |

## Isolated scattered annotations

Each percentage pools train or validation windows from 20 independent single-input splits. An isolated window contains one complete scattered annotation and intersects no other annotated object. These fixtures contain no hidden labels for estimating false negatives.

| Input | Layout | Training, original → half | Validation, original → half |
| --- | --- | --- | --- |
| 2D | 4096, 10 large | 33.2% → 38.4% | 29.7% → 33.4% |
| 2D | 4096, 30 small | 27.1% → 30.0% | 22.3% → 31.3% |
| 2D | 10000, 10 large | 62.0% → 60.4% | 61.6% → 61.1% |
| 2D | 10000, 30 small | 46.5% → 46.9% | 48.9% → 45.3% |
| 3D | 4096, 10 large | 38.1% → 40.9% | 33.9% → 38.8% |
| 3D | 4096, 30 small | 38.6% → 39.3% | 33.7% → 40.9% |
| 3D | 10000, 10 large | 63.6% → 61.1% | 62.8% → 64.7% |
| 3D | 10000, 30 small | 54.7% → 52.9% | 56.1% → 50.2% |

Detailed reports with all 15 variants, timing distributions and individual observations are available for [2D](RESULTS.md) and [3D](../volume/half-diameter/RESULTS.md).
