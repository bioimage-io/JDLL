# Finding training-sized windows in annotated slides

This benchmark measures the time between receiving prepared 2D instance annotations and producing fixed training and validation window assignments. Its main question is whether individual object centers or local changes to a greedy selection find additional independent annotated windows. The implementation is a standalone CPU prototype.

The [3D experiment](volume/README.md) repeats the comparison on 50-slice volumes with anisotropic object radii.

The [half-diameter rerun](half-diameter/RESULTS.md) uses 32-pixel disks at the original centers. Pass `-HalfDiameter` to the same runner. The 256² regions still contain 14 disks and the 512² regions contain 56. This reduces the area covered in each main region from 68.7% to 17.2%. The 64-pixel lattice, the locations of scattered objects and all patch and buffer dimensions stay fixed. In the certified fixtures the maximum separation between centers within one group is 64 pixels. The greatest separation possible between two core origins that use that group is 256 − 32 + 64 = 288 pixels on either axis, below the required 308. This preserves the ground-truth counts when the disks shrink.

## What goes into a run

The [paired diameter comparison](half-diameter/COMPARISON.md) collects the original and smaller-object results for both dimensions.

Coordinates are already in training pixels. The core is 256 × 256. The 2D JDLL U-Net reference target is 0.25 of the shorter patch dimension, so each synthetic object is a 64-pixel-diameter disk. This ratio is configurable in the trainer. The benchmark fixes it to make comparisons meaningful. The input consists of object IDs, centers and disk extents. Image intensities, TIFF decoding, resizing, augmentation and network training are outside the timed interval.

| Input family | Construction per seed | Purpose |
|---|---|---|
| Known optimum | Both 4096² and 10000² slides, with each group count from 14 through 21. Include border objects, random positions within separated sites, and a close pair whose middle crop can block two outer crops. | Check missed windows and, specifically, missed 15 + 1 splits against a proven answer. |
| Ten large annotated regions | Both image sizes, ten disjoint 512 × 512 regions with 56 disks each. | Concentrated annotation effort. |
| Thirty smaller annotated regions | Both image sizes, thirty disjoint 256 × 256 regions with 14 disks each. | The same **local density** of 14 objects per 256². The large regions contain 560 objects altogether and the smaller ones contain 420. |
| Scattered annotations | A separate 4096² slide with 2,000 random, non-overlapping disks. | Test the hypothesis that a single fixed grid already finds all possible windows. |

Use **20 independent placement seeds** per family. For each seed the four combinations of slide size and clustered layout form one four-image dataset. Each clustered image also contains three or four auxiliary regions of ten disks each and exactly 100 isolated-source annotations placed at random outside the marked regions. These 100 can be close to one another by chance. Their origin is recorded for analysis and is invisible to the planner. Within the main regions, randomly occupy slots on a 64-pixel lattice to fit the requested number of full-size disks without overlaps. Region positions and occupied slots vary between repetitions. For the 2,000-object case, sample continuous-field integer positions uniformly and reject overlapping disks. The centers therefore have a minimum separation of 64 pixels.

## When two windows count as separate

A window is eligible if its core contains at least one **complete** disk. Record every instance that intersects the core, including partially visible ones. Each core has a 26-pixel margin on all four sides (10% rounded up). Two windows can coexist if their buffered rectangles have zero overlap area. Equivalently, their core origins differ by at least 308 pixels in X or Y. Touching is allowed. At image borders only the buffer may extend outside the slide. Cores are clamped to the last legal origin. Border clipping has no effect on the pairwise test for in-bounds cores.

For square slides of width W the geometric upper bound is `(1 + floor((W − 256) / 308))²`. To see why, put each legal core origin in a 308 × 308 bin. Two origins in the same bin conflict. The origin-aligned grid attains the bound on an unannotated rectangle. This yields 169 slots at 4096 and 1024 at 10000. Both also pass the design's separate 30-full-footprint capacity gate.

## Algorithms to compare

| Code | Candidate origins |
|---|---|
| F, fixed grid | Start at (0, 0), step 308 along each axis and keep eligible windows. |
| A, four grids | Combine F and the grids shifted by (154, 0), (0, 154) and (154, 154). Stop each grid at its last legal origin. |
| E, four grids with border placements | A follow-up control. Use A and try cores flush against the far right and bottom edges at every existing grid coordinate, including the bottom-right corner. These are additional candidates, since forcing a core to the edge can create a conflict with its neighbor. |
| B, binned instance seeds | Start with A. Divide the slide into 154 × 154 bins. In every occupied bin choose the object center nearest the bin center, breaking ties by object ID. Add one core centered on that object. |
| C, binned seeds and groups | Start with B. In the first core around each seed, find all objects whose centers lie inside. If their combined bounding box fits in a core, try one additional core centered on that box. Deduplicate identical origins before scoring. |
| D, every instance and its group | Apply the same individual and group placements to every object in addition to A. This tests the cost of limiting seeds to one per occupied bin. D still samples a finite set of origins. |
| K, edge-aware grids and binned centers | E plus the individual seed placements from B. This isolates what binned centers add once the grid covers the far borders. |
| H, edge-aware grids, binned centers and corners | Start with K. For each representative disk, add up to four placements. Put its bounding box flush with the top-left, top-right, bottom-left or bottom-right corner of the core. Clamp to image bounds and deduplicate. These placements let adjacent groups occupy opposite ends of two separate patches. |

A spatial index limits object queries to nearby bins. The final score counts **all** complete objects in the core. Candidate generation time includes index construction, recentering, deduplication and scoring. Fixed-grid F is also the elementary timing baseline.

**Worked example.** Suppose two disks have X centers 512 and 672 and the same Y center. Centering a patch on each gives X origins 384 and 544. They are 160 pixels apart, so their buffers overlap. Put the first disk against the right edge of a core starting at 288 and the second against the left edge of a core starting at 640. Each disk still fits in full. Now the origins are 352 pixels apart, exceeding the required 308. A proposal centered between the disks can contain both, but choosing it would yield only one location. This is the geometry tested by H and the local exchange.

### Two ways to select from identical candidates

1. **Greedy suppression.** Try an empty start and a start from each eligible shifted grid. Complete each layout by considering candidates in descending complete-object count, with ties in Y, X order. Accept a candidate if it fits next to all accepted windows. This is non-maximum suppression with a strict positive-buffer-intersection test. Seeding the search with the fixed grid ensures that a dense middle window alone cannot destroy a better grid solution.
2. **Greedy suppression plus local exchanges.** From each greedy layout, look for candidates blocked by exactly one selected window. Two alternatives with the same sole blocker can replace that window if they fit next to each other. For equal-sized windows, compare the extreme X and Y origins of those alternatives to find such a pair. Make the exchange, refill gaps greedily and repeat until no improving pair remains. The original candidate pool stays available throughout.

Prefer a layout that permits a valid holdout when the counts qualify, then the greater number of independent locations, then the greater number of complete instances covered. Ties follow deterministic traversal order. Record generation and selection separately because suppression cannot recover time already spent generating candidates.

## From windows to training and validation

For a single slide, keep all intersected object IDs on the same side of the split. Join selected windows linked by a common instance and allocate these groups together. Keep at least 15 windows in training. For 16–20 windows the validation target is the excess over 15, for 21–25 it is five, and above 25 it is one fifth of the total rounded down. Use the closest feasible positive count that respects the training minimum. Validation stays fixed. For the four-image datasets first try a whole validation source, use every eligible window on it, and prefer the eligible count closest to the target. Report the resulting split separately from the timing for individual slides.

## What constitutes a missed window

On the known-answer slides the generator supplies one witness window per group. Each group is either one disk or two neighboring disks close enough that all origins which can fully contain either object differ by less than 308 along both axes. Hence two independent windows cannot both use that group. The witness windows establish the lower bound and the group count establishes the matching upper bound. Verify the witnesses independently of the proposer. Two single-object groups are only 160 pixels apart. Translate this pair together across the half-stride grid phases over the 20 seeds. The middle crop sees both, although two outlying crops can each retain one. The planner receives only the disks. On the uniform slides, 169 selected windows certify optimality, even if a different layout covers more objects. On other slides compare algorithms with the best count observed on the **same input**. A deficit there is a lower bound on the number missed.

## Measurements and reproducibility

- For every seed and variant, record eligible candidates, selected windows, train/validation counts, complete-object coverage and selected train/validation windows containing exactly one complete object originating in the scattered set. Also record whether such a window intersects any additional annotated object. The generator provides no hidden ground truth for unannotated tissue, so these counts measure sparse support.
- Record wall-clock milliseconds for preparation and for selection plus assignment. Report median, 95th percentile and maximum over the 20 placements. Use one warmed JVM per variant with the same heap settings, one planning thread and the same inputs for paired comparisons. Exclude fixture generation and independent correctness checks from timing.
- Record allocated bytes for the planning thread and JVM heap-pool peak usage over the batch. Heap-pool peaks include the harness and garbage-collector behavior. They provide a batch-level memory comparison.
- Check bounds, complete-object eligibility, independent buffers, unique input objects and split isolation. Report exact misses and lost validation opportunities on certified inputs. Inspect comparisons between grids, extra seeds and exchanges before recommending a production algorithm.

## Run it

From this directory on Windows, with JDK 17 or newer and Python 3.9 or newer, run the following in PowerShell. The Python report uses only the standard library. The script creates temporary compiler and measurement files, verifies the runs, and writes the four CSV tables and [results report](RESULTS.md) beside the README.

```powershell
.\run.ps1 -JavaHomePath $env:JAVA_HOME -PythonPath "$env:USERPROFILE/.local/share/appose/jdll-win-x86-no-cuda/.pixi/envs/default/python.exe"
```

On other platforms compile `ProposalBenchmark.java` with `javac -d CLASSES`, and run `java -Xms32m -Xmx256m -XX:+UseSerialGC -cp CLASSES ProposalBenchmark METHOD SELECTOR RAW_DIR` once for each table variant. F uses only `greedy`. Every other method uses both `greedy` and `swap`. Run `python3 report.py RAW_DIR results --machine "OS, processor and JDK"` to reproduce the tables.

## What the measurements suggest

Run the full H proposal and local exchange procedure independently for each image. Keep the fixed grid as a candidate layout through the final comparison. Its reaching the geometric upper bound settles the window count, but an equal-count layout can still improve complete-object coverage or permit a better split. On the uniformly annotated control, all 20 fixed grids reached 169 and the other methods covered the same number of complete objects. For clustered annotations, H with local exchanges found the largest observed count on all 80 slides and the proven optimum on all 320 known-answer slides. On the most expensive clustered case its median was 42.4 ms per 10K slide. This is a one-time planning cost.

The experiments support keeping a single representative per occupied bin and giving that object several possible positions inside its patch. Recentring on the local group or trying every object as a center still missed the valid 15 + 1 split in 28 of the 40 threshold cases. The corner placements supplied the missing alternatives. Local exchanges let the selector take advantage of them. The 80 clustered slides have no certified optimum, and these measurements cover single-class 2D instances at the stated scale.
