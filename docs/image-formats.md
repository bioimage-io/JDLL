# Images and NumPy Arrays

## YOLO Training

YOLO training accepts its existing image layouts and annotations, plus numeric
`.npy` images and instance masks. Image sources are read-only. Generated NumPy or
floating-point image crops are references into their original sources, not
converted copies. Keep those sources available while training.
Keep the generated `jdll_samples.json` alongside `data.yaml`: JDLL's YOLO
adapter uses it to resolve image references and crops. Numeric validation
sources receive small PNG display assets, not converted training-image copies.

NumPy images support XY, XYC, XYCZ, XYCZT and their reverse conventions YX, CYX,
ZCYX, TZCYX. Both candidate spatial dimensions must exceed 100 pixels and their
aspect ratio must be less than 3. The largest qualifying spatial pair is used;
ties prefer trailing YX. Grayscale volumes need an explicit singleton channel
axis. Three-channel arrays use RGB channel order. YOLO training requires
individual 2D samples; non-singleton Z/T axes must be exported as separately
annotated images. Masks may omit channels and are
matched against their image geometry. Only their first channel is used.

Image arrays may use uint8, uint16, float32 or float64. Object/pickled arrays and
structured records are unsupported. Masks must contain finite, nonnegative
integer instance IDs fitting int32. An invalid mask stops preparation and names
the offending file; fix it before retrying.

Keep `cache=False`. Existing NumPy files are never overwritten as Ultralytics
image caches. If a conventional image and a NumPy array share a stem in the
same image directory, the conventional image takes precedence, avoiding stale
Ultralytics cache files being mistaken for additional training images.

YOLO floating-point images are scaled using the minimum and maximum of the
training images only, then clipped to byte range before augmentation. The saved
`config.json` records these parameters; validation and inference reuse them.
Constant training intensities map to zero. NaN/Inf are rejected. Uint16 images
use the upper eight bits, following current Ultralytics image loading. Source
files and host images are never modified. Legacy/pretrained models without
float statistics use the current input image's range, resolved before tiling.

## Dense Segmentation Training

U-Net and Cross-GOOSE default to `empty_patch_fraction: "auto"`. In ordinary
training runs, one draw in twenty samples a random crop that may contain only
background. A crowded field can still supply foreground on that draw. The
automatic allowance is disabled for a shared-image spatial holdout. Validation
uses its own sampling plan. An explicit numeric fraction retains the existing
quota behavior, including zero to disable the quota.

StarDist, UNet and Cross-GOOSE accept `.npy` images and label masks in the same
paired folder layouts as their raster inputs. NumPy and TIFF/PNG can be mixed
within a dataset or an image/mask pair. Layout normalization links source files;
it does not convert or rewrite their pixels.
Raster images take precedence over same-stem NumPy caches in the same image
folder. This does not discard or resolve competing mask files; the existing
mask-pairing rules still apply.

The axis convention above also applies here. For grayscale volumes, use
`Z,1,Y,X` or `X,Y,1,Z`; masks can omit C (`Z,Y,X` or `X,Y,Z`) because the paired
image guides their geometry. UNet supports these sources for 2D, Fast 3D and
True 3D according to its existing dataset-eligibility rules. StarDist supports
2D or 3D datasets; Cross-GOOSE remains 2D. Singleton Z/T axes are supported;
non-singleton T must be split into separately annotated time points.

Sources are mapped read-only, including Fortran-ordered and big-endian arrays.
StarDist and UNet read patches from those mappings and retain their bounded
caches and existing normalization. Unlike YOLO, dense workflows do not convert
images to uint8. Label precision is retained; Java checks that IDs fit int32.
Only the first mask channel is used. Invalid NumPy masks stop preparation at
the first offending file, with a path and documentation link.

JDLL ships the Python training readers inside its JAR. Pixi installs the
bundled versions when it prepares the training environment.

## Filesystem Inference

Opening NumPy files for inference remains the responsibility of the host
application (Icy, Fiji, etc.). Training does not require host NumPy support. If
the host cannot open your array, convert it to a supported TIFF or open it using
a suitable host importer first. Consumers can provide application-specific
guidance through `getImageFormatDocumentationUrl()`.

## Training with ROI annotations

The image folder can mix annotation formats. For each image, JDLL first asks the host for compatible annotations, then uses an existing raster mask or YOLO label file, then checks for pixel-coordinate GeoJSON. For `field.tif`, DeepIcy looks for `field.xml` and JDLL looks for `field.geojson`. A sidecar may be adjacent to the image or at the matching relative path in a recognized annotation directory, such as `labels/train` for `images/train`. A recognized empty sidecar supplies a negative example when the other sources supply no targets. An image without an annotation source is skipped.

For segmentation, DeepIcy reads closed area ROIs, including polygons and ellipses. It includes rectangles when the same XML also contains an eligible area. YOLO accepts closed ROIs, including rectangles, and uses their bounds. Points and open paths are skipped. Z positions follow Icy, including a 2D ROI assigned to all slices. GeoJSON supports Polygon and MultiPolygon geometries in pixel coordinates with a top-left origin, including holes. Slice features with the same `object_id` describe one object.

U-Net uses the training masks to identify the task in a mixed dataset. For mixed multiclass raster and ROI labels, place `classes.json` at the dataset root, alongside the train and validation directories. An explicit class map also selects semantic training for an ROI-only dataset. Use the raster IDs as keys and ROI class names as values, for example:

```json
{"0": "background", "3": "no tumor", "7": "tumor"}
```

For ROI-only training without a class map, U-Net recognizes numbered object names and recurring class names. Semantic inference from names requires two names that each occur in multiple training images and together cover at least 80% of training ROIs. If every nonempty image has just one distinct name, U-Net selects binary segmentation when at least 60% of those images contain a single ROI. With a single nonempty training image bearing one name, five or more ROIs select instance segmentation. The training log records the decision.

Cross-GOOSE retains overlapping instances. Workflows that need an exclusive pixel label report conflicting overlaps during preparation. YOLO uses numeric ROI class IDs and class names declared in its dataset YAML. A dataset with only display names, such as `Cell 17`, trains one detection class.
