# Cells outside selected 3D windows

This comparison reuses the 420 volume fixtures and 15 variants in the [original experiment](../README.md), at both object diameters. Every comparison uses the same object IDs and centers. Every input is split independently. The primary metric is the number of unique annotated instances with **zero positive-volume intersection with any selected training or validation core**, before augmentation. Each instance counts once, including instances intersecting several cores. The other categories are fully inside at least one core and visible in part only.

## Three layouts

1. **Earlier:** the published 10% margin and wholly in-bounds cores. The runner reproduces the original counts against the archived measurements.
2. **3%, in bounds:** use eight XY pixels and one Z slice of margin per side, giving buffered strides of 272 × 272 × 34. Keep cores inside the source.
3. **3%, padded:** use the same real margins and allow core origins outside the image. For each axis, center the smallest regular row of buffered cores reaching both source ends. With a 50-slice stack this gives two 32-slice inputs, with real slices 1–24 and 27–50; slices 25 and 26 are the real facing margins. Padding never contributes annotation or supervision. Also include the gap-free outer-padded tiling at core stride (25 + 25 real slices) in the multi-placement candidate pool. Its individual placements compete under the same buffered compatibility rule; the entire touching grid is not automatically counted as independent.

For length L, core P and buffered stride S, the regular grid has ceil((L + S − P)/S) positions. Center its span P + (n−1)S over the real image. The candidate origin bounds accommodate both this grid and the gap-free tiling. The edge-aware variants include real and padded boundaries. For all multi-placement variants try all eight half-stride phases and an empty start. Greedy one-for-two exchanges examine all three axes and run until no improving exchange remains. Retain the greatest window count found, breaking ties by holdout feasibility and full-object coverage. Each counted window contains at least one complete real instance. Margin objects may receive partial supervision and impose no requirement to rerun the selector.

## Coverage checks

The raw output records full, partial-only and wholly outside counts plus the individual transitions between the old and new selected cores. Coverage is measured over the **selected layout**, including validation, rather than over the union of all candidates. Training and validation never share an intersected instance. A separate translation-only probe for H with exchanges counts how many initially outside cells enter a training crop over 20 deterministic augmented visits per training window. It uses up to 20% translation per axis, the 10% validation-contact ceiling over real voxels, and the existing held-out instance assignment. This is a geometric simulation of translation, not a measure of network learning, rotations or elastic warps.

The probe tries up to 16 offsets per visit. One in 20 visits can accept a locally empty crop; otherwise at least one training annotation must intersect it. On exhaustion it falls back to the original anchor. Each ID is counted only once, regardless of how often it is reached.

## Reproduce

Run `python run.py` from this directory with a JDK in `JAVA_HOME` and Python 3.9 or newer. The runner compiles into a temporary directory, runs the geometries sequentially on each fixture, verifies the historical baseline against the checked-in CSVs, and writes the [results](RESULTS.md), per-variant summary and compressed raw CSV here. The JVM uses a 256 MiB heap limit. The benchmark allocates no image intensity or label volume.
