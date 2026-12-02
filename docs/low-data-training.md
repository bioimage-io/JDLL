# Training and validation with few annotated images

Design record for JDLL and DeepIcy, updated 2026-12-02. The split and window policies below describe the intended implementation. The [annotation-window planner](annotation-window-planner.md) specifies how to reconstruct the final candidate pool, packing search, assignment and crop sampling.

For scratch and fine-tuning scale, validation hints, ordinary datasets, physical calibration, storage and backend integration, use the [workflow scale and training specification](workflow-scale-and-training.md). The source-count threshold below controls splitting and sampling.

## Scope and original behavior

The policy applies to training from scratch and fine-tuning with U-Net, StarDist, Cellpose, Cross-GOOSE and YOLO. It covers raster labels, host annotations such as Icy XML, GeoJSON and mixed datasets. Keep the existing annotation priority, task detection, backend dimensionality limits and instance-overlap rules. Denoising is outside this policy. Users continue to choose their dataset through the existing training interface.

Typical uses are correcting a pretrained Cellpose model on one field and training on several annotated parts of a histopathology slide before predicting over the rest of that slide. Both should be possible when there is insufficient material for validation.

Before this change, a single annotated source generally triggered an attempt to split it into two disjoint regions. Training could fail when no suitable cut was available. The managed workflows now use the rules below for automatic low-data splits. Explicit numeric quotas retain their existing semantics. [Implementation and verification](training-pipeline-verification.md) · [Training formats](image-formats.md) · [Continuation](training-continuation.md)

## Choosing the route

Count original annotated source images or volumes. Patches, Z slices of one volume, augmented copies and multiple annotation files for the same image all belong to the same source. Distinguish a missing annotation, an explicitly negative example and a source with usable foreground. Only the last contributes to the positive source count.

| Dataset | Intended behavior |
|---|---|
| Valid, explicitly supplied training and validation sets | Honor the user's split and apply existing checks for unusable data. |
| Four or five small source images, all with usable foreground | Try holding out one whole image for a 3 + 1 or 4 + 1 split. This shortcut has its own eligibility rules below. If no image is eligible, try the annotation-window route. |
| Any other automatic dataset with one through five annotated sources | Use the annotation-window route. This includes one to three small images, mixed image sizes, and four or five images of which any one is large. |
| More than five annotated sources | Use the ordinary dataset split and workflow sampling logic. |

### Working definition of a small field

For 2D, require **both** of the following for **every** image in the whole-image shortcut:

- Native width and height are each at most **1024 pixels**, inclusive. A 4096 × 256 strip fails even though it has the same area as a 1024 × 1024 field.
- At nominal training scale, width is at most **twice the model input patch width**, and height is at most **twice its height**. With a 256 × 256 patch that is at most 512 × 512 after rescaling. Use the patch the workflow will actually train with, independent of batch size.

The native limit describes a field size that is practical to review. It cannot tell us what the user actually labeled. A 512 × 512 field with six outlined nuclei in one corner may still contain unmarked nuclei elsewhere. The scaled limit captures how much of the field the model sees in one crop. Evaluate each source independently; averaging sizes would allow one large slide to pass unnoticed.

For volumes, keep the original volume together as a source. The volumetric window planner applies the same per-axis capacity, padding and 3% margin formulas in Z. Extending the small-image shortcut to true 3D and distinguishing 2.5D context from supervised planes remain workflow-specific design details.

### Eligibility for the small whole-image shortcut

- **Instance segmentation and detection.** Each source contains annotations. The candidate validation image has at least **five whole annotated objects**.
- **Semantic segmentation.** The validation image contains foreground. Every foreground class observed in the supplied annotations must still occur in the training subset. Prefer the eligible image covering the most distinct foreground classes. Classes listed in a mapping but absent everywhere contribute no evidence to this decision.
- **Reproducibility.** Resolve ties using a fixed seed and stable dataset-relative image paths, independently of filesystem traversal order. Save the assignment.
- **Partial class coverage.** A validation field can cover a subset of the observed classes. Report, for example, “Validation covers 2 of 4 foreground classes.” Name the covered and missing classes. A class with no positive validation examples has no measurable recall. Identify which classes contribute to the reported average.

For example, suppose A and B each contain tumor and stroma, C alone contains necrosis, and D alone contains vessel. A or B can be held out. C and D must remain in training. If each image contains a class unique to that image, try the annotation-window route. Its training allocation must also preserve all observed foreground classes.

## The annotation-window route

### Count capacity, then count annotation-containing locations

1. Resolve the actual input patch dimensions and **nominal training scale first**. Use the workflow's object-size estimate and its normal resizing policy. For a workflow without object-size normalization, use its actual source-to-input crop scale. Use source-coordinate calculations where possible so counting capacity does not require resizing a slide. Per-draw augmentation jitter does not change the nominal count.
2. A proposed location has a **core** the size of the model input and a **margin of 3% of the patch length on each side**, rounded up per axis. A 256 × 256 × 32 core has margins of 8 × 8 × 1 and a buffered footprint of 272 × 272 × 34. Cores supply labels and image content. The outer footprints determine whether two proposed locations count as separate under the buffered packing rule.
3. Require capacity for **at least 30 non-overlapping buffered locations in total**. Count whole locations per image at training scale and add the counts. Two images can contribute 15 each, or five differently sized images can contribute 22 + 2 + 2 + 2 + 2. In 2D a rectangular grid gives the straightforward full-footprint capacity count by multiplying the integer counts along X and Y.
4. Count usable, mutually compatible, annotation-containing locations. Validation can begin with **15 training locations and one held-out location**. A huge slide with annotations in a single corner can pass the geometric gate and still have too few annotated locations to split. A 2048 × 2048 image downscaled by half has room for only 3 × 3 full 272-pixel footprints, even though its native dimensions would fit 7 × 7.
5. If either gate or the allocation constraints fail, **train on all usable annotated locations**. The capacity gate controls whether to seek validation. Failing it must still allow generation of training locations. A source smaller than a nominal crop remains subject to its workflow's existing padding and input-eligibility rules.

### Outer padding for a grid that covers the source

The requested baseline grid must include every real voxel, including the remainder on each axis. A proposed construction virtually pads each axis to a multiple of the core length, distributes padding between both ends and tiles at the core stride. Padding carries zero supervision. For a 50-slice stack and a 32-slice core, seven padding slices at each end give two cores with 25 real slices apiece. Their real support is disjoint and covers slices 1–50.

Two padded cores can both count when each has usable real annotations and their placement respects the 3% margins. For example, slices 1–24 and 27–50 leave slices 25 and 26 as the two facing Z margins.

Run the proposal search to completion and keep the selected layout even if some cells still fall in a margin or cross a core edge. Retain their annotations in source coordinates. When an allowed augmentation brings part of such a cell into a training crop, supervise the visible portion according to the existing train/validation assignment. Complete coverage of every cell is not a split requirement.

### Allocate validation with as little sharing between sources as possible

When the scale depends on which sources contribute to training, evaluate each candidate split at its own scale. Fit the scale using its training sources, then check training and validation windows at their respective scales. Reuse source annotations across candidates and reuse window plans whenever the source, annotations, patch and rescaled geometry match. Visit each candidate assignment once. If the search exhausts the eligible assignments, use all usable annotations for training.

- The target depends on the number of usable locations. Through 15, use all for training. From 16 through 20, keep 15 in training and add each new location to validation. From 21 through 25, keep five in validation. Thereafter use one validation location per five total, rounded down. Thus 29 targets 24 + 5 and 30 targets 24 + 6.
- First try **one whole source**. It must supply at least the smaller of five and the target validation count and leave at least 15 usable training locations elsewhere. Use **all eligible validation locations** in that source. Apply the semantic class constraints above. Among otherwise equally suitable sources prefer the count closest to the target, with reproducible ties.
- If no single source qualifies, try combinations of whole sources first. With at most five sources, every combination is cheap to enumerate. If a partial source is needed, fill the target **source by source** and take the remainder from one source where feasible. Choose locations reproducibly within that source.
- For instance tasks, retain the identity of a cell crossing a window edge. Its training-side portion may contribute to training and its validation-side portion to validation. Apply the exclusion at held-out coordinates during training. For semantic tasks, different spatial portions of the same tissue class can occur on both sides. The **actual training windows** must retain every observed foreground class. If no qualifying allocation exists, use all locations for training.
- Freeze validation locations across epochs. For a shared source, describe the result as **same-image validation on annotated patches**. A score from a held-out patch on one slide addresses prediction elsewhere on that slide. A held-out whole image measures performance on a separate field.

| Usable locations per source, assuming the geometric gate passed | Expected decision |
|---|---|
| 15 total | Train on all 15. |
| 16 on one image | Train on 15 and validate on one fixed location if allocation is feasible. |
| 19 on one image | Train on 15 and validate on four if allocation is feasible. |
| 20 on one image | Train on 15 and validate on 5 if allocation is feasible. |
| 18 + 7 | Hold out the whole 7-location image and train on 18. |
| 14 + 3 + 2 + 1 | Hold out the 3- and 2-location images. Train on 14 + 1. |
| 12 + 12 | Train on 19 and validate on five. Take the five from one image, leaving the other entirely in training. |

## Which training crops can be empty

The **5% is an allowance on draws**, never a requirement to find an empty patch. In a crowded image, all draws may contain foreground. The allowance changes which draws may be accepted; it does not expand the training territory.

| Route | Where training crops originate | Empty crop behavior |
|---|---|---|
| Small-image 3 + 1 or 4 + 1 | The training images. The entire validation image stays held out. | Up to 5% of draws may sample anywhere in a training image and accept an entirely unmarked crop. |
| Annotation windows with validation | Training windows and their permitted augmentation offsets. | Up to 5% of draws can keep a locally empty result after augmentation. On the remaining draws retry the offset or augmentation if all foreground is lost. |
| Annotation windows, all used for training | All usable annotation-derived windows and their permitted offsets. | Exactly the same local allowance. Having too few windows for validation never authorizes drawing negatives from a distant unmarked part of the slide. |

Training windows are **anchors**. The trainer can revisit them, use its ordinary configured augmentation ranges around them and overlap its own previous training crops across epochs. The simulations used translations up to 20% of the core dimension per axis. The production range comes from the workflow. A locally empty result is possible when a cell near the edge of an anchor leaves the augmented crop. Check the final usable target after augmentation, masking and workflow filters. A single supervised foreground pixel or voxel qualifies for segmentation. A wholly unsupervised crop must be redrawn.

Keep the existing interpretation of ordinary labels inside an accepted patch. Six outlined nuclei establish six positives; other nuclei in the same patch could still be missing from the labels. A correct prediction for an unmarked nucleus can be scored as a false positive. The user accepts this limitation for human-in-the-loop training. No field-drawing tool or density-based claim of annotation completeness is part of this design.

## Empty validation windows

For ordinary validation on held-out images or volumes, including the small 3 + 1 and 4 + 1 shortcut, evaluate the whole field or a fixed representative sample of its tiles. Keep naturally empty tiles so predictions there can count as false positives. A tile uses its source image's scale. Skip sources lacking annotations. The proportion of empty validation tiles follows the selected fields, with no percentage quota.

On the annotation-window route, evaluate the fixed windows selected for their usable annotations, including when those windows all come from one held-out source. Score the background within each window. Leave distant unmarked areas outside the validation set.

## Augmentation at the validation boundary

The **90% rule concerns contact with validation pixels**. At least 90% of the augmented crop's **real, in-bounds image area** must originate outside the fixed validation cores. Exclude padding from the denominator. Compute the union of contacts if several validation cores are nearby. With 10,000 real pixels, 1,000 pixels of contact is allowed and 1,001 requires a redraw.

The 3% margin on both windows gives a 16-pixel gap between 256-pixel cores when their outer footprints just touch. A 51-pixel translation toward a face-adjacent validation core can cross that gap by 35 pixels. Determine contact from the source coordinates the augmentation actually uses, including rotation, scale and extra context.

For an accepted overlap, the intended behavior is to keep the image as context and exclude validation pixels or points from supervision. Carry the mask through the same spatial transform as the labels, normalize losses by valid support, and apply the foreground/empty rule on that support. If a backend cannot honor the exclusion for its targets and losses, redraw the transform. Existing validity masks are a starting point. Future user-defined unsupervised regions may further reduce supervision but count toward validation contact **only** where they actually overlap a validation core.

A precomputed target can still carry information from object geometry outside the crop. For example, a StarDist ray from x=120 to a boundary at x=140 includes geometry beyond a validation edge at x=128. The loss at x=120 remains supervised. This residual dependence is accepted for same-image human-in-the-loop use.

## Run outputs, feedback and continuation

- When the automatic split search begins, log `Finding a suitable training and validation split…` once for the run, before evaluating the first candidate.
- Log the chosen route, source and usable-window counts, and why the run has a whole-image holdout, a shared-image holdout or training only. Display semantic class coverage when applicable. Keep these automatic decisions out of the main GUI controls.
- With validation, use the workflow's existing log messages, score display, previews and checkpoint selection for every holdout size, including a single window. Keep held-out inputs fixed across epochs and keep the validation-best and last checkpoints separately.
- Without validation, report training loss and label any preview **Training preview**. Run to the requested budget or normal stop/cancellation. Export the last usable checkpoint for inference and later fine-tuning. Validation scores, validation-based checkpoint selection, early stopping and validation-only calibration need an explicit train-only path in backends that depend on them.
- Persist automatic source roles and pixel regions in the run. Extend the existing split record as needed to identify the original image/annotation, scale and fixed locations reproducibly. Reuse a compatible assignment on continuation. If annotations, geometry or validation membership change, apply existing validation fingerprint and baseline rules. An explicit split keeps precedence. Train-only runs have no validation baseline to compare. [Continuation contract](training-continuation.md)

## Region proposal and implementation checks

The [annotation-window planner](annotation-window-planner.md) gives the measured full method and its constants. It specifies the scored candidate pool, center and corner placements, every deterministic search start and the one-for-two exchanges. It also distinguishes benchmarked behavior from workflow details that need integration tests. Use the allocation examples above to test dataset-wide splitting independently of the proposer. Test the actual readers, target transforms, losses, validation, continuation and train-only export through each workflow’s training entry point.
