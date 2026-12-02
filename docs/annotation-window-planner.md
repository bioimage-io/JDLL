# Finding training and validation windows in sparsely annotated images

Design agreed for DeepIcy and JDLL, 2026-12-01. The planner answers two questions. Where can the model see usable annotations at its training scale? Which of those locations can we count separately when assigning training and validation? Its output is a set of fixed locations in each source, followed by a dataset-wide assignment. A training location is an anchor for later augmentation. A validation location stays fixed.

The reference implementation for 2D and 3D instance masks is the **full method**, called **H-swap** in the experiments. This document gives its construction and the rules that surround it. The benchmark ran separately on each image. Whole-image allocation across a dataset, semantic class constraints and workflow-specific loss masking are production requirements. The final section identifies the parts for which we have design guidance but no equivalent benchmark.

## 1. Decide whether to use the planner

Count original annotated sources. Slices of a volume, crops, multiple annotation files and augmented views of the same acquisition count together. Track explicitly negative examples separately from missing annotations and from sources containing usable foreground.

1. Honor an explicit train/validation split.
2. With four or five small sources, all containing usable foreground, first try a 3 + 1 or 4 + 1 whole-image split. In 2D, every native X and Y extent must be at most 1,024 pixels and every rescaled extent at most twice its corresponding model patch extent. Evaluate each axis on each image. For instances or detection require at least five whole objects on the candidate validation image. For semantics require foreground there and retain every observed foreground class in training. Prefer the eligible semantic image covering the most classes. Resolve equal choices reproducibly from stable relative paths and a fixed seed. On this shortcut up to 5% of training draws may sample anywhere in the training images.
3. Use annotation windows for other automatically split datasets with one through five annotated sources, including a failed small-image shortcut. With more than five, use ordinary workflow splitting and sampling.

Estimate object size and resolve each source’s nominal training scale **before** planning. Use the actual model input patch, axis order and workflow resize policy. All coordinates below live on that nominal training grid. Store the source geometry and its mapping to this grid so a reader can fetch the corresponding original pixels. A change to the eventual scale or patch geometry requires validating the plan against that geometry. A model reading adjacent slices as context still has to identify which slices it supervises.

For a candidate split whose scale depends on its training sources, evaluate the procedure below at that candidate's resolved geometry. A validation view can use a different factor or patch. Verify the final counts and exclusions in original source coordinates. Reuse per-source proposals when their geometry matches. [Workflow scale and training specification](workflow-scale-and-training.md)

## 2. Define a location and count geometric capacity

Use integer, zero-based, half-open intervals. On each spatial axis let `L` be the rescaled length, `P` the core length, `m = ceil(0.03 × P)` the margin on **each** side, and `S = P + 2m` the buffered stride. A core at origin `o` covers `[o, o+P)`. Its buffered interval is `[o−m, o+P+m)`. Two same-source candidates conflict if `abs(o1−o2) < S` on **every** planned axis. Touching buffer faces are compatible. Windows in different sources are independent.

| Benchmark model input | Planner margin per side | Buffered stride | Translation tested in simulation |
|---|---|---|---|
| 256 × 256 | 8 × 8 | 272 × 272 | 51 × 51 |
| 256 × 256 × 32 | 8 × 8 × 1 | 272 × 272 × 34 | 51 × 51 × 6 |

Use the agreed **30-full-footprint gate** for deciding whether to seek validation on this route. Per source, multiply `floor(L / S)` over the supervised spatial axes. Sum the products over sources. This conservative measure counts buffered footprints that fit entirely in real image space. A 1,024 × 1,024 rescaled image with a 256² patch contributes nine. The gate and the number of selected padded locations are separate counts. Always run the full proposal search, including when capacity is below 30. A failed gate assigns the resulting locations to training.

## 3. Generate one candidate pool per source

Use the following geometry independently along X, Y and, for volumetric patches, Z. It is enough to store coordinates. Padding is virtual and has zero supervision.

```text
coverCount = ceil(L / P)
coverExtra = coverCount × P − L
coverStart = −floor(coverExtra / 2)

gridCount = ceil((L + S − P) / S)
gridExtra = P + (gridCount − 1) × S − L
gridStart = −floor(gridExtra / 2)

extra = max(coverExtra, gridExtra)
lo = −floor(extra / 2)
hi = L − P + ceil(extra / 2)
clipOrigin(x) = clamp(x, lo, hi)
```

For 50 slices and a 32-slice core, the covering grid starts at −7 and 25. Clipped to the real stack, its two cores cover slices 0–24 and 25–49 inclusive. The buffered grid has origins −8 and 26 and covers real slices 0–23 and 26–49. These latter cores can both count when both have annotations, even though neither contains 32 real slices. Slices 24 and 25 form their facing margins. The covering grid supplies candidates across every source coordinate. The selected independent subset can leave a margin or cut through a cell.

Generate candidates in this order. A candidate is identified by its complete origin tuple. Retain the first occurrence and score it once.

1. **Shifted buffered grids.** For each axis choose shift 0 or `floor(S/2)`. Start at `min(hi, gridStart + shift)` and step by `S` while the origin is at most `hi`. Take the Cartesian products. This gives four phases in 2D and eight in 3D. For the reference ordering, X is the low phase bit, Y the next, Z the next. Enumerate increasing coordinates with X innermost. Remember the phase that introduced each origin.
2. **Cover the remainder.** Add each Cartesian product of `coverStart + kP` for `0 ≤ k < coverCount`. These core-stride candidates ensure that every real pixel has a possible core covering it before scoring and selection. Apply the same buffer conflict rule when selecting them.
3. **Include real and padded edges.** On each axis form a sorted set from `gridStart, gridStart + floor(S/2), … ≤ hi`, together with `lo, hi, 0, L−P`. Offer products where at least one coordinate equals a real or padded edge (`0, L−P, lo, hi`). In the benchmark these edge origins are legal for the tested dimensions. For a production source smaller than a core on an axis, constrain flush-edge suggestions to the legal padded interval, deduplicate them and require real target support. The working patch can contain padded pixels.
4. **Seed from annotations.** Partition the training grid into bins of width `floor(S/2)` per axis, anchored at zero. This is 136 × 136 or 136 × 136 × 17 in the reference cases. Assign each object to the bin containing its center. Choose **one representative per occupied bin**, nearest to the integer bin center using squared distances normalized by the bin widths. Break ties by stable object order. For the reference fixtures this is input object ID order. Other objects remain available to every content query. The bound is on the number of seeds.
5. **Center and corner placements for each representative.** Offer a core centered at the representative, using origin `center − floor(P/2)` on each axis. Also offer each combination of lower/upper corner alignments. For a half-open object bounding box `[a,b)` on one axis, the two candidate origins are `a` and `b−P`. Take all sign combinations across axes and clamp origins into the legal padded interval. For the benchmark’s symmetric masks this matches its center-offset formula exactly. Use the bounding box of the rasterized foreground, including its true Z extent. There are at most **five** proposals per occupied bin in 2D and **nine** in 3D before deduplication. Opposite corner placements let two nearby cells sit at the facing edges of separate windows. There is no group-recentering step in H.

All sources use a single pool that survives the whole search. The fixed grid, every-object seeding and local-group recentering were comparison variants. Running all 15 benchmark variants is unnecessary for the production method.

## 4. Score candidates against real annotations

Query an index of object bounds, row runs or raster blocks for the core’s in-bounds portion. Check the actual mask support before counting intersections. Bounding-box overlap alone can miss a hole or count an empty corner. Content in the buffer does not qualify a core. The synthetic reference counts pixels/voxels at their centers and compares those counts with explicit rasterization.

For ROI-derived RLE, reuse the patch reader's row lookup and horizontal bounds search. For each candidate, visit the intersecting runs and accumulate the required object IDs or pixel counts directly. For semantic coverage, count the union of same-class runs. For overlap-capable instance targets, retain each object's membership. The existing regional statistics method scans the source run table and should not be called for every candidate. When the nominal grid downsamples labels, check eligibility on the same sampling grid as the dense label reader. One surviving supervised foreground pixel or voxel qualifies for segmentation. These rules apply whether the run arrays are in memory or file-backed.

| Task | Eligibility and information to keep |
|---|---|
| Instance segmentation | Any real, usable part of one annotated object qualifies. Keep intersecting instance IDs and the subset wholly inside the core. Preserve distinct IDs for overlapping objects in workflows that support them. |
| Semantic or binary segmentation | Any supervised foreground pixel qualifies. Record labeled pixel counts by class and the classes present. Grids can supply many independent windows within a single large tissue polygon. |
| Detection | Require a visible box that survives the workflow’s actual target clipping and validity checks. Retain its identity, class and clipped geometry. A segmentation pixel test cannot establish detection eligibility. |

Drop a proposed core with no usable foreground. Keep source annotations extending beyond or completely outside selected cores available to the loader. Later augmentation can bring them into a training crop. A cell can contribute on both sides of a spatial split through different pixels. Grouping cores by shared instance ID would incorrectly forbid that case. Apply no ROI-density cutoff, minimum foreground percentage, or 10–20-pixel cutoff.

## 5. Find the largest independent layout the search can reach

For the measured instance algorithm, sort candidates by descending number of fully contained objects, then increasing **Y, X, Z** (omit Z in 2D). A candidate containing only part of an object is eligible and has a whole-object score of zero. The primary objective for a finished layout is **number of independent usable locations**. A high individual score affects greedy order but cannot override a larger finished layout.

Try an empty start, each buffered grid phase in generation order, and a covering-grid start. This is **six starts in 2D** and **ten in 3D**. For a phase start, visit its surviving candidates in the sorted order and accept compatible ones. For the covering start, use coordinate membership in the covering grid even if the same origin was first emitted by another phase. Scan the entire sorted pool and add every compatible candidate.

Improve each layout with a deterministic one-for-two exchange. Keep the candidate pool intact even when candidates are temporarily blocked.

```text
for every start:
    seed the layout, then greedily fill it
    repeat:
        clear the per-blocker coordinate extremes
        scan unselected candidates in sorted order
        for candidate u with exactly one selected blocker b:
            compare u with the running min/max-origin candidates for b on each axis
            if a prior candidate v and u are mutually compatible:
                replace b with u and v
                greedily refill and restart the scan
            otherwise update the extremes for b
        stop improving this start when a full scan finds no exchange
    compare the completed layout with the best so far
return the best after all starts have finished
```

For exact reference ordering, visit extremes as min-X, max-X, min-Y, max-Y, then min-Z, max-Z. Keep the earlier candidate on equal coordinates. The two replacements must each conflict with the same single selected blocker and be compatible with each other. Each exchange gains at least one window. For equal-size axis-aligned buffers, two candidates are compatible as soon as their origins are far enough apart on any one axis. Storing both extremes per axis finds such a partner without comparing every pair. A stride-sized spatial bin holds at most one selected origin, so the blocker search can use neighboring bins. The indexed benchmark gives the same selections as its reference blocker search on the checked fixtures.

For example, consider 256-pixel cores at X origins 100, 240 and 380 with the same Y origin. The middle core conflicts with both neighbors because each separation is 140, below the 272-pixel stride. The outer two are 280 apart and compatible. If the middle core contains eight whole cells and each outer core contains six, the greedy pass can select the middle. An exchange then replaces that one location with the two outer ones, provided they have no other blockers.

Prefer more selected locations. At equal count the reference implementation prefers a layout admitting validation, then greater whole-object coverage, then the earliest start. With the new single-image instance rule, equal counts have the same numerical split feasibility. For semantic data preserve training class coverage during allocation and use class coverage and foreground area as content evidence. The exact semantic tie order for competing equally large layouts was not benchmarked. Always finish all starts and all exchanges, even after reaching 16 locations. This is a finite heuristic, with no global optimality guarantee.

## 6. Assign train and validation after planning all sources

If capacity reaches 30, let `N` be the total number of selected usable locations. The target number of validation locations is

```text
V = min(max(0, N − 15), max(5, floor(N / 5)))
```

Thus 15 locations give 15/0 train/validation, 16 give 15/1, 19 give 15/4, 20 give 15/5, 25 give 20/5, 29 give 24/5 and 30 give 24/6. A zero target means training only.

1. Prefer one whole validation source with at least `min(5,V)` usable windows and at least 15 left elsewhere for training. Use **all** its eligible windows. Preserve all observed semantic foreground classes in the actual training subset. Prefer validation coverage of more classes, then a size closest to target among otherwise equally suitable choices. Resolve ties reproducibly using a fixed seed and stable paths.
2. If a single source cannot qualify, check combinations of whole sources before splitting any source. With up to five there are at most 32 subsets. If necessary, fill the target one source at a time, taking the remainder from part of one source where feasible. Exhaust alternatives preserving training class coverage before falling back to training only. Prefer fixed, seeded choices within the shared source. A source split over both roles remains one original image for provenance.
3. Example allocations are 18 + 7 → train on 18 and hold out all 7, and 14 + 3 + 2 + 1 → hold out the 3 and the 2. With 12 + 12 and a five-window target, take all five validation windows from one source. In the single-image instance benchmark the exact held-out subset uses a partial Fisher–Yates shuffle of the sorted selected list, with Java `Random(0x5EED + placementSeed)`. Each image in that benchmark is independent.
4. Freeze validation coordinates and record the assignment for continuation. A validation window can share a cell with training. The spatial exclusions below apply regardless of the ID. If the gates or allocation fail, train on all usable annotated locations. With validation, use the usual score, preview, best and last checkpoints, including for a one-window holdout. Without validation, show a training preview and training loss and export the last usable checkpoint. Record which observed semantic classes validation actually covers.

## 7. Draw training crops from anchors and protect validation

1. Select the source location from the training anchors. Apply the workflow's ordinary configured augmentations relative to that location. A workflow with zero translation keeps zero translation. For a transform that draws additional images, select each contributing source patch from eligible training anchors and carry its ownership through composition. Training draws may overlap each other across epochs. Validation stays fixed. Determine the source pixels needed from the actual transform, interpolation support and context. The 3% margin controls independent location counting. The ±20% translation in the benchmark is an experimental setting; production uses the workflow's own settings.
2. Intersect the actual draw with the source. Of its **real, in-bounds** area or volume, at least 90% must come from outside the union of held-out cores of this source. Accept exactly 10% contact. Redraw if it is greater. Padding has zero supervision and is excluded from the denominator.
3. For an accepted overlap the trainer may use held-out intensities as context. Exclude every held-out pixel or target location from the training loss. Transform the validity mask with the labels, respect each target head’s spatial resolution, and normalize by valid support. If a backend cannot apply that exclusion, redraw a zero-contact transform. A precomputed flow, distance or ray target at an allowed location may reflect geometry outside the crop. This residual dependence is accepted. Partial supervision of a margin object when it enters an allowed crop is intentional.
   For detection, inspect the intersection of the visible object, the source footprint of this draw and the validation core. If any of the object's visible annotation comes from validation, omit its positive box and ignore its entire visible extent for this draw, including its training-side portion. With box-only annotations use the annotated rectangle as the available geometry. If the draw contains only the training-side portion, the visible clipped box remains eligible under the ordinary detection filters. Ignore validation regions and padding even where they contain no object. The additional area ignored around a shared detection does not count as extra validation contact for the 90% rule.
4. Evaluate the final target **after** augmentation, exclusions and the trainer’s target-validity filters. Any trainable foreground qualifies. A draw with real supervision and zero foreground may be kept on at most **5%** of draws. A wholly unsupervised draw must be redrawn. In both train-only and shared-source validation modes, even the empty-allowed draw starts from an annotation-derived training anchor. It must never choose a fresh random location elsewhere in the source.
5. The reproducible translation probe makes 20 visits per anchor. It draws integer offsets uniformly within `±floor(0.20 × P)` per axis, with Java `Random(381413 + placementSeed)`. Visit `j` at training anchor `i` permits empty foreground if `(i+j) mod 20 = 19` (zero-based). Try up to 16 times, then use the unshifted, eligible anchor. Twenty visits is the simulation budget. Training can revisit anchors over the user’s requested epoch budget. A production fallback must still pass the same supervision and validation rules. Actual empty-crop rates can vary with the workflow's augmentations.

## 8. Persist and verify the result

Capture source and annotation identity, source geometry and axes, nominal training scale and patch dimensions, fixed core origins, source/region roles, the seed and planner version in the run’s automatic split record. Margins and real intersections can be derived from geometry. Preserve enough information to verify a compatible split on continuation. Check a changed validation set using the project’s existing fingerprint and baseline rules. This contract does not require saving the image pixels of every planned crop.

Useful acceptance cases include a core with one real foreground pixel, a large polygon covering many windows, a cell crossing a validation edge with only its training-side pixels supervised, a Z stack fitting two partially padded cores, one central candidate blocking two compatible outer candidates, a failed 30-capacity gate with usable training anchors, and the 15/16-window change in checkpoint behavior. Verify that empty-allowed draws stay local, wholly padded draws are rejected, and a transform with 10% real validation contact passes while one just above it is redrawn.

The simulations cover disks and ellipsoids on native 2D and 3D patch grids, per-image packing, pixel-exact foreground, padded geometry and translated crops. The 3D example uses 50 real slices. For reproducing the fixtures, radius profiles, seed counts, measurements and checks, use the [foreground experiment](../scripts/benchmarks/region_proposals/foreground/README.md) and its [results](../scripts/benchmarks/region_proposals/foreground/RESULTS.md). The earlier benchmarks used whole-object eligibility and a different split rule. Their certified maxima belong to those experiments.

The runnable reference divides the method across three files. The foreground benchmark implements exact mask intersections, seeded corners, spatial assignment and the translated-draw checks. The padded benchmark supplies the grid extents, search starts and exchanges. The volume benchmark supplies the representative-per-bin loop. [ForegroundBenchmark.java](../scripts/benchmarks/region_proposals/foreground/ForegroundBenchmark.java) · [PaddedBenchmark.java](../scripts/benchmarks/region_proposals/volume/padded/PaddedBenchmark.java) · [VolumeBenchmark.java](../scripts/benchmarks/region_proposals/volume/VolumeBenchmark.java)

For irregular real instances, use source mask bounds and a reproducible representative center. The precise center convention for nonconvex objects and tie ordering for semantic regions have not been compared experimentally. True 3D uses per-axis geometry above. The small-volume shortcut and how a 2.5D workflow counts context versus supervised planes have not been finalized. Full affine/elastic transforms and each trainer’s target filters and losses still need integration tests. These are implementation boundaries of the measurements. The [low-data training policy](low-data-training.md) records the surrounding application and continuation behavior.
