# YOLO detection on annotation windows

Implementation draft for the [low-data training policy](low-data-training.md) and [annotation-window planner](annotation-window-planner.md). The existing trainer already creates a JDLL dataset, trainer and validator in [yolo_data.py](../src/main/resources/python/yolo_data.py). The design below targets the installed Ultralytics 8.4.40 detection trainer. Ordinary datasets and explicit train/validation splits continue through the existing adapter.

The 15% overview and native-source close-up rules apply to scratch training and fine-tuning at any dataset size. The planned-window sampler and masked criterion below apply when the selected route supplies planned windows. [Workflow scale and training specification](workflow-scale-and-training.md)

## Plan the scale and the views

1. For each original image, measure the shorter side of each valid native annotation box. For input side `P` and median shorter side `m`, the overview scale in network pixels per native pixel is `min(1, 0.15 * P / m)`. A 640 input has a 96-pixel target. The agreed overview target is 15%, with downsampling only. Use original annotation geometry for proposals, including boxes too small to supervise at overview scale.
2. Plan independent windows and allocate training and validation in source coordinates. Keep the native rectangle and scale for every view. An overview spanning 1,280 native pixels at scale 0.5 and a close-up spanning 640 native pixels at scale 1 both yield 640 network pixels.
3. Inspect the original boxes in the proposed locations. Reuse JDLL's 8-pixel shorter-side threshold to request a close-up, the 12-pixel target when sizing that view, and the 4-pixel threshold for retaining a box in a generated view. The current [YOLO preparer](../src/main/java/io/bioimage/modelrunner/gui/custom/yolo/YoloDatasetPreparer.java) also has a size-outlier filter. Running it before this inspection could remove the annotation that warrants a close-up. Distinguish invalid source geometry from a valid object that is small at the current scale.
4. Read each close-up from native source pixels. Several nearby boxes can share one close-up. Inherit spatial ownership from the split and apply its exclusions even if the close-up extends beyond its parent window. A close-up adds a training view, never an independent validation location. For evaluation at multiple scales, map detections to source coordinates and merge duplicates before scoring each annotated object once.

## Build a planned training sample

The planned dataset supplies the image, boxes, source and instance identifiers, and geometry for real pixels and held-out pixels. The identifiers follow each visible copy through augmentation. Two placements of the same source in a mosaic can show different parts of the same cell.

Use the configured Mosaic probability and schedule. Draw every contributor from permitted training anchors. Carry ownership through tile placement, clipping, flips, perspective and the final resize. Apply the same geometry to any validity raster using categorical sampling. Track which source pixels the transform reads when testing contact, including interpolation support at a boundary. If multi-scale batch resizing is enabled, resize the validity raster along with the batch images.

Apply the planner's 10% contact limit to each contributing draw. A tile with excessive contact cannot be diluted by neighboring tiles. Check the visible composition too if final cropping changes the fraction. Virtual padding is outside both the numerator and the denominator. The 10% limit belongs to the shared-image split across workflows.

For each visible object in a placement, intersect its visible annotation with held-out pixels from that same source. If the intersection is nonempty, omit its positive target and mark the entire visible object as ignored, including its training-side pixels. Use the annotated rectangle when only a box is available. If only a training-side portion enters the sample, clip its box and apply the ordinary target filters. Mark all held-out pixels and virtual padding ignored regardless of object presence. The extra ignored part of a shared object is excluded from the contact calculation. Real supervised background stays eligible. Apply the planner's 5% empty-draw allowance after target filtering. Redraw if there is no supervised detector location.

## Connect the mask to the detector

Use the existing JDLL trainer to install a training-time criterion when a window plan is active. Initialize it once model arguments, class weights and device are ready. Keep the native detection model type. For a standard detection head, wrap `v8DetectionLoss`. For an end-to-end head, use `E2ELoss(model, loss_fn=WindowDetectionLoss)` so both assignment branches use the adapter and Ultralytics owns their weighting and schedule. Ensure validation through the exponential moving average model uses the correct criterion. Preserve native predictor and checkpoint compatibility, including rebuilding the criterion and restoring its schedule on continuation.

The change belongs in the assignment and reduction inside `get_assigned_targets_and_loss`. The unmasked path delegates to the installed criterion. On the masked path:

1. Stack the augmented validity maps during collation. Generate all detector centers from the native feature maps and strides. Look up validity at each center in final input coordinates. The result is one boolean per image and detector location, shared across classes.
2. For each affected image, gather eligible centers, scores and decoded boxes, invoke the native task-aligned assigner, and scatter its targets and positive mask into the original location order. Initialize ignored locations with zero scores and no positives. This reuses native ranking, collision resolution and target weights. Preserve both native top-k settings. If fewer eligible centers remain than a branch requests, bound its top-k settings by that count on a separate assigner with identical parameters. Empty ground truth with eligible centers is a valid background example.
3. Compute native classification BCE with its class weights over eligible locations. Use the native denominator, the sum of assigned target scores floored at one. Use the scattered positives and the same denominator for the native box and distribution losses when active. Preserve the criterion's return shape, scaling and logging.

```python
# Schematic inside the detection criterion, after native decoding and target preprocessing
centers_px = anchor_points * stride_tensor
eligible = validity_at_centers(batch.valid_pixels, centers_px)
targets = assign_eligible_and_scatter(native_assigner, eligible, predictions, ground_truth)
denom = targets.scores.sum().clamp_min(1)
cls = weighted_native_bce(logits[eligible], targets.scores[eligible]).sum() / denom
box, dfl = native_box_terms(predictions, targets, targets.positive, denom)
```

In the fixed validation views, evaluate only within held-out real image support. Apply the same coordinate transforms to predictions and ground truth for preview and metrics. Keep the original annotations and fixed locations for all epochs.

## Acceptance tests

- Compare native and adapted losses, gradients and positive assignments for an all-valid batch for both standard detection and YOLO26.
- Place the highest-ranked candidate for a box on a held-out pixel. The next eligible candidate can become positive. Changing only ignored output scores or box distributions must leave the loss unchanged.
- Test a shared cell with and without its validation-side portion visible. Include a second valid object nearby, a tiny object visible only in a native-source close-up, and a crop with genuine background.
- Test four-tile Mosaic with repeated sources, final clipping, padding, perspective and multi-scale resizing. Check contact at and just above 10%, and a crop with zero eligible detector centers.
- Compare ordinary dataset results, load an exported detector for inference in stock Ultralytics, and round-trip a planned run through checkpoint continuation.
