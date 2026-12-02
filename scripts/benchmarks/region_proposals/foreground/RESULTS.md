# Foreground per patch in the low-image-count simulation

The experiment evaluated 37,800 plans on 2,520 image/profile combinations. The full method contributed 3,322,640 translated training observations. Each table reports P5 / median / P95 across individual patches. The percentages use the real supervised area or volume after clipping padding and excluding held-out coordinates. Accepted empty draws are included.

## Effect of radius on translated training crops

| Dim. | Image width and object layout | XY radius 32 (%) | XY radius 16 (%) | XY radius uniform 8–16 (%) |
|---|---|---:|---:|---:|
| 2D | 4,096, 10 × 512 regions | 0.49 / 7.22 / 66.73 | 0.33 / 2.47 / 17.25 | 0.24 / 1.44 / 9.89 |
| 2D | 4,096, 30 × 256 regions | 0.56 / 7.98 / 44.80 | 0.33 / 2.48 / 11.15 | 0.23 / 1.42 / 6.66 |
| 2D | 10,000, 10 × 512 regions | 0.16 / 4.69 / 60.52 | 0.16 / 1.24 / 16.20 | 0.13 / 0.94 / 9.28 |
| 2D | 10,000, 30 × 256 regions | 0.17 / 4.84 / 34.54 | 0.14 / 1.24 / 8.39 | 0.12 / 0.94 / 4.88 |
| 2D | 4,096, 2,000 random objects | 27.54 / 38.18 / 46.66 | 6.72 / 9.62 / 12.02 | 3.44 / 5.53 / 7.54 |
| 2D | 14–21 separated groups, both sizes | 0.0854 / 2.80 / 8.89 | 0.0336 / 1.18 / 2.48 | 0.0234 / 0.57 / 1.53 |
| **2D** | **All clustered layouts** | 0.23 / 4.93 / 51.70 | 0.20 / 1.39 / 13.63 | 0.16 / 1.09 / 8.03 |
| 3D | 4,096, 10 × 512 regions | 0.0262 / 1.10 / 9.04 | 0.0154 / 0.18 / 1.19 | 0.0088 / 0.0965 / 0.58 |
| 3D | 4,096, 30 × 256 regions | 0.0179 / 0.91 / 4.44 | 0.0103 / 0.14 / 0.58 | 0.0061 / 0.0707 / 0.29 |
| 3D | 10,000, 10 × 512 regions | 0.0093 / 0.69 / 7.47 | 0.0064 / 0.12 / 1.07 | 0.0049 / 0.0729 / 0.53 |
| 3D | 10,000, 30 × 256 regions | 0.0078 / 0.63 / 3.18 | 0.0056 / 0.12 / 0.41 | 0.0038 / 0.0533 / 0.21 |
| 3D | 4,096, 2,000 random objects | 1.12 / 3.96 / 7.08 | 0.16 / 0.50 / 0.91 | 0.0515 / 0.22 / 0.48 |
| 3D | 14–21 separated groups, both sizes | 0.0052 / 0.40 / 1.65 | 0.0021 / 0.10 / 0.24 | 0.001 / 0.0348 / 0.14 |
| **3D** | **All clustered layouts** | 0.012 / 0.81 / 6.23 | 0.0081 / 0.14 / 0.86 | 0.0055 / 0.0705 / 0.43 |

## Absolute foreground and the lower tail for the variable-radius simulation

Counts are pixels in 2D and voxels in 3D. Each percentage in the last four columns uses all accepted training draws as its denominator. The three positive low-foreground columns exclude empty draws and overlap with one another.

| Dim. | Width and layout | Training draws | Count P5 / median / P95 | Empty | 1–10 pixels or voxels | Positive, <0.1% | Positive, <1% |
|---|---|---:|---:|---:|---:|---:|---:|
| 2D | 4,096, 10 × 512 regions | 49,560 | 146 / 824 / 6,384 | 0.44% | 0.64% | 2.35% | 37.85% |
| 2D | 4,096, 30 × 256 regions | 53,100 | 138 / 820 / 4,218 | 0.44% | 0.56% | 2.33% | 37.46% |
| 2D | 10,000, 10 × 512 regions | 62,340 | 84 / 610 / 5,988.05 | 0.71% | 0.86% | 3.49% | 52.54% |
| 2D | 10,000, 30 × 256 regions | 72,960 | 76 / 616 / 3,144 | 0.74% | 0.95% | 3.69% | 52.17% |
| 2D | 4,096, 2,000 random objects | 82,000 | 1,088 / 3,406 / 4,785 | 0.00% | 0.00% | 0.00% | 0.06% |
| 2D | 14–21 separated groups, both sizes | 118,800 | 14 / 340 / 810 | 2.02% | 2.58% | 9.47% | 77.89% |
| 3D | 4,096, 10 × 512 regions | 71,440 | 132 / 1,480 / 9,062.1 | 0.80% | 0.35% | 50.37% | 99.03% |
| 3D | 4,096, 30 × 256 regions | 63,460 | 92 / 1,072 / 4,424.1 | 1.04% | 0.46% | 62.12% | 98.96% |
| 3D | 10,000, 10 × 512 regions | 81,100 | 84 / 1,252 / 8,460.1 | 1.15% | 0.46% | 59.79% | 98.64% |
| 3D | 10,000, 30 × 256 regions | 77,280 | 60 / 844 / 3,388 | 1.32% | 0.50% | 72.76% | 98.68% |
| 3D | 4,096, 2,000 random objects | 159,240 | 512 / 3,080 / 7,156 | 0.11% | 0.07% | 14.20% | 99.88% |
| 3D | 14–21 separated groups, both sizes | 118,820 | 16 / 586 / 2,052 | 2.60% | 1.09% | 85.05% | 97.40% |

## Before and after translation for the variable-radius simulation

| Dim. | Width and layout | Fixed training cores (%) | Fixed validation cores (%) | Translated training crops (%) |
|---|---|---:|---:|---:|
| 2D | 4,096, 10 × 512 regions | 0.23 / 1.37 / 9.98 | 0.14 / 1.23 / 10.16 | 0.24 / 1.44 / 9.89 |
| 2D | 4,096, 30 × 256 regions | 0.17 / 1.46 / 6.55 | 0.20 / 1.45 / 5.93 | 0.23 / 1.42 / 6.66 |
| 2D | 10,000, 10 × 512 regions | 0.0787 / 0.90 / 9.25 | 0.058 / 0.82 / 9.60 | 0.13 / 0.94 / 9.28 |
| 2D | 10,000, 30 × 256 regions | 0.0763 / 0.94 / 4.50 | 0.0891 / 0.95 / 4.82 | 0.12 / 0.94 / 4.88 |
| 2D | 4,096, 2,000 random objects | 3.49 / 5.53 / 7.55 | 3.34 / 5.50 / 7.57 | 3.44 / 5.53 / 7.54 |
| 2D | 14–21 separated groups, both sizes | 0.058 / 0.70 / 1.64 | 0.0781 / 0.71 / 1.69 | 0.0234 / 0.57 / 1.53 |
| 3D | 4,096, 10 × 512 regions | 0.0076 / 0.0946 / 0.57 | 0.0096 / 0.0985 / 0.59 | 0.0088 / 0.0965 / 0.58 |
| 3D | 4,096, 30 × 256 regions | 0.0047 / 0.0651 / 0.28 | 0.0064 / 0.0676 / 0.30 | 0.0061 / 0.0707 / 0.29 |
| 3D | 10,000, 10 × 512 regions | 0.0046 / 0.0682 / 0.54 | 0.0046 / 0.0622 / 0.50 | 0.0049 / 0.0729 / 0.53 |
| 3D | 10,000, 30 × 256 regions | 0.0043 / 0.0501 / 0.20 | 0.0043 / 0.0489 / 0.18 | 0.0038 / 0.0533 / 0.21 |
| 3D | 4,096, 2,000 random objects | 0.0542 / 0.23 / 0.48 | 0.0574 / 0.23 / 0.47 | 0.0515 / 0.22 / 0.48 |
| 3D | 14–21 separated groups, both sizes | 0.0038 / 0.045 / 0.14 | 0.0048 / 0.0468 / 0.15 | 0.001 / 0.0348 / 0.14 |

The constructed layouts are reported separately because they deliberately isolate small groups. A crop containing one whole, small cell can have little foreground, particularly in 3D. Patch foreground fraction measures the amount of target presented to the trainer. Object-level completeness and errors from missing annotations are different measurements.

## Which low-foreground crops still contain a whole cell?

For variable-radius images, every positive translated crop below 0.1% was checked against its instance geometry. A whole cell has every annotated pixel or voxel inside the supervised crop. Each per-image count of low-foreground draws was independently matched to the primary run.

| Dim. | Width and layout | Positive crops below 0.1% | Of these, containing a whole cell | Fraction |
|---|---|---:|---:|---:|
| 2D | 4,096, 10 × 512 regions | 1,166 | 0 | 0.00% |
| 2D | 4,096, 30 × 256 regions | 1,239 | 0 | 0.00% |
| 2D | 10,000, 10 × 512 regions | 2,175 | 0 | 0.00% |
| 2D | 10,000, 30 × 256 regions | 2,689 | 0 | 0.00% |
| 2D | 4,096, 2,000 random objects | 2 | 0 | 0.00% |
| 2D | 14–21 separated groups, both sizes | 11,248 | 0 | 0.00% |
| **2D** | **All clustered layouts** | **7,269** | **0** | **0.00%** |
| 3D | 4,096, 10 × 512 regions | 35,986 | 21,621 | 60.08% |
| 3D | 4,096, 30 × 256 regions | 39,419 | 23,336 | 59.20% |
| 3D | 10,000, 10 × 512 regions | 48,489 | 27,683 | 57.09% |
| 3D | 10,000, 30 × 256 regions | 56,228 | 32,505 | 57.81% |
| 3D | 4,096, 2,000 random objects | 22,606 | 16,371 | 72.42% |
| 3D | 14–21 separated groups, both sizes | 101,055 | 45,786 | 45.31% |
| **3D** | **All clustered layouts** | **180,122** | **105,145** | **58.37%** |

Per-image counts for this check are in [whole_cells.csv](whole_cells.csv).

### Reproduction and data

The protocol and reproduction command are in [README.md](README.md). [percentiles.csv](percentiles.csv) gives pooled percentiles and lower-tail counts by planner, geometry, radius and stage. The extra rows named all_clustered and all_constructed pool the underlying patch observations across their respective layouts. [Per-image percentiles](per_input_percentiles.csv.gz) cover the full method. [Per-plan counts and timings](plans.csv.gz) cover all methods. Planner milliseconds exclude raster measurements, fixture generation and training translations.
