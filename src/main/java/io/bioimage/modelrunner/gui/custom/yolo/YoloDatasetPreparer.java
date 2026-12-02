/*-
 * #%L
 * Use deep learning frameworks from Java in an agnostic and isolated way.
 * %%
 * Copyright (C) 2022 - 2026 Institut Pasteur and BioImage.IO developers.
 * %%
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * 
 *      http://www.apache.org/licenses/LICENSE-2.0
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * #L%
 */
package io.bioimage.modelrunner.gui.custom.yolo;

import io.bioimage.modelrunner.gui.custom.training.RoiAnnotations;
import io.bioimage.modelrunner.gui.custom.training.SegmentationDatasetPreparer;
import io.bioimage.modelrunner.gui.custom.training.SegmentationDatasetPreparer.AnnotationSource;
import io.bioimage.modelrunner.gui.custom.training.TrainingAnnotations;

import java.util.Arrays;
import io.bioimage.modelrunner.gui.custom.training.TrainingSplit;
import java.awt.Rectangle;
import java.awt.image.BufferedImage;
import java.awt.image.Raster;
import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.text.DecimalFormat;
import java.text.DecimalFormatSymbols;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.function.Consumer;
import java.util.stream.Stream;

import javax.imageio.ImageIO;
import javax.imageio.ImageReader;
import javax.imageio.stream.ImageInputStream;

import com.google.gson.Gson;
import com.google.gson.reflect.TypeToken;
import io.bioimage.modelrunner.numpy.NpyImageFile;

final class YoloDatasetPreparer {

    private static final long SPLIT_SEED = 5489L;
    private static final double TRAIN_FRACTION = 0.8;
    private static final double TINY_OBJECT_IMAGE_AREA_RATIO = 0.00005;
    private static final double TINY_OBJECT_REFERENCE_FACTOR = 3.0;
    private static final double MIN_LABEL_RESIZED_SIDE_PX = 4.0;
    private static final double CRITICAL_OBJECT_RESIZED_SIDE_PX = 8.0;
    private static final double PREFERRED_CROP_RESIZED_SIDE_PX = 12.0;
    private static final double MIN_OBJECT_CROP_OVERLAP_RATIO = 0.3;
    private static final double MAX_OBJECT_CROP_AREA_RATIO = 0.9;
    private static final double BORDER_OBJECT_MARGIN_PX = 2.0;
    private static final int MAX_OBJECTS_PER_DENSITY_SAMPLE = 300;
    private static final double DENSITY_TILE_FRACTION = 0.6;
    private static final int MIN_RESOLUTION_AWARE_CROP_SIDE_PX = 64;
    private static final int MIN_DENSITY_TILE_SIDE_PX = 64;
    private static final String DEFAULT_CLASS_NAME = "object";
    private static final String GENERATED_YAML_NAME = "data.yaml";
    private static final String SAMPLES_MANIFEST = "jdll_samples.json";

    private static final Set<String> IMAGE_EXTENSIONS = new HashSet<String>();
    private static final Set<String> IMAGE_SUFFIXES = new HashSet<String>();
    private static final Set<String> MASK_SUFFIXES = new HashSet<String>();
    static {
        Collections.addAll(IMAGE_EXTENSIONS, ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".npy");
        Collections.addAll(IMAGE_SUFFIXES, "_img", "_image", "_sample", "_images", "_imgs", "_samples");
        Collections.addAll(MASK_SUFFIXES, "_mask", "_masks", "_label", "_labels");
    }

    private YoloDatasetPreparer() {}

    static File prepare(String datasetPath, String modelName, String modelsDir, Consumer<String> logConsumer)
            throws IOException {
        return prepare(datasetPath, modelName, modelsDir, YoloTrainingConfig.DEFAULT_IMAGE_SIZE, logConsumer);
    }

    static Map<String, Object> parameterSnapshot(int imageSize) {
        Map<String, Object> params = new LinkedHashMap<String, Object>();
        params.put("split_seed", SPLIT_SEED);
        params.put("train_fraction", TRAIN_FRACTION);
        params.put("image_size", imageSize);
        params.put("tiny_object_image_area_ratio", TINY_OBJECT_IMAGE_AREA_RATIO);
        params.put("tiny_object_reference_factor", TINY_OBJECT_REFERENCE_FACTOR);
        params.put("min_label_resized_side_px", MIN_LABEL_RESIZED_SIDE_PX);
        params.put("critical_object_resized_side_px", CRITICAL_OBJECT_RESIZED_SIDE_PX);
        params.put("preferred_crop_resized_side_px", PREFERRED_CROP_RESIZED_SIDE_PX);
        params.put("min_object_crop_overlap_ratio", MIN_OBJECT_CROP_OVERLAP_RATIO);
        params.put("max_object_crop_area_ratio", MAX_OBJECT_CROP_AREA_RATIO);
        params.put("border_object_margin_px", BORDER_OBJECT_MARGIN_PX);
        params.put("max_objects_per_density_sample", MAX_OBJECTS_PER_DENSITY_SAMPLE);
        params.put("density_tile_fraction", DENSITY_TILE_FRACTION);
        params.put("min_resolution_aware_crop_side_px", MIN_RESOLUTION_AWARE_CROP_SIDE_PX);
        params.put("min_density_tile_side_px", MIN_DENSITY_TILE_SIDE_PX);
        params.put("default_class_name", DEFAULT_CLASS_NAME);
        params.put("generated_yaml_name", GENERATED_YAML_NAME);
        return params;
    }

    static File prepare(String datasetPath, String modelName, String modelsDir, int imageSize,
            Consumer<String> logConsumer)
            throws IOException {
        return prepareDetailed(datasetPath, modelName, modelsDir, imageSize, logConsumer).getYaml();
    }

    static YoloDatasetPreparationResult prepareDetailed(String datasetPath, String modelName,
            String modelsDir, int imageSize, Consumer<String> logConsumer) throws IOException {
        return prepareDetailed(datasetPath, modelName, modelsDir, imageSize, logConsumer, null);
    }

    static YoloDatasetPreparationResult prepareDetailed(String datasetPath, String modelName,
            String modelsDir, int imageSize, Consumer<String> logConsumer, TrainingSplit assignment)
            throws IOException {
        if (datasetPath == null || datasetPath.trim().isEmpty()) {
            throw new IllegalArgumentException("Please provide a YOLO training dataset path.");
        }
        File input = new File(datasetPath.trim()).getAbsoluteFile();
        if (!input.exists()) {
            throw new IllegalArgumentException("The training dataset path does not exist: " + input);
        }
        log(logConsumer, "Analyzing dataset at: " + input.getAbsolutePath());

        File yaml = input.isFile() && isYaml(input) ? input : findDatasetYaml(input);
        YoloDatasetPreparationResult annotated =
                prepareAnnotations(
                        input, yaml, modelName, modelsDir, imageSize, assignment, logConsumer);
        if (annotated != null) return annotated;
        if (yaml != null) {
            YamlDataset dataset = readYamlDataset(yaml);
            if (assignment != null && (dataset.hasTrainOnly() || dataset.hasTrainAndVal())) {
                List<YoloSample> training = new ArrayList<>(dataset.train.samples);
                List<YoloSample> validation = dataset.hasTrainAndVal() ? new ArrayList<>(dataset.val.samples) : new ArrayList<>();
                return prepareBoxSources(input, modelName, modelsDir, dataset.namesOrInferred(), training,
                        validation, imageSize, assignment, logConsumer);
            }
            if (dataset.hasTrainAndVal()) {
                log(logConsumer, "Found YOLO train/validation splits. Using YAML: " + yaml.getAbsolutePath());
                Map<String, Object> summary = logYoloDatasetSummary(logConsumer, "reused existing YOLO YAML",
                        yaml.getAbsoluteFile(),
                        dataset.train.samples, dataset.val.samples,
                        skippedImageCount(dataset.train), skippedImageCount(dataset.val), 0, 0);
                return new YoloDatasetPreparationResult(yaml, summary);
            }
            if (dataset.hasTrainOnly()) {
                log(logConsumer, "YOLO validation split is missing; creating train/validation split.");
                YoloDatasetPreparationResult generated = createGeneratedYoloDataset(dataset.sourceName(), modelName,
                        modelsDir,
                        dataset.namesOrInferred(), dataset.train.samples, Collections.<YoloSample>emptyList(),
                        true, logConsumer);
                log(logConsumer, "Generated train/validation YOLO dataset: "
                        + generated.getYaml().getAbsolutePath());
                return generated;
            }
            throw new IllegalArgumentException("The YOLO YAML must define at least a valid train split: " + yaml);
        }

        if (!input.isDirectory()) {
            throw new IllegalArgumentException("The training dataset must be a YAML file or a dataset folder: " + input);
        }

        SplitData trainSplit = findYoloSplit(input, "train");
        SplitData valSplit = firstNonNull(findYoloSplit(input, "val"),
                findYoloSplit(input, "validation"),
                findYoloSplit(input, "valid"));
        if (assignment != null && trainSplit != null && !trainSplit.samples.isEmpty()) {
            List<YoloSample> training = new ArrayList<>(trainSplit.samples);
            List<YoloSample> validation = valSplit == null ? new ArrayList<>() : new ArrayList<>(valSplit.samples);
            return prepareBoxSources(input, modelName, modelsDir, inferNamesFromLabelFiles(training, validation),
                    training, validation, imageSize, assignment, logConsumer);
        }
        if (trainSplit != null && !trainSplit.samples.isEmpty()
                && valSplit != null && !valSplit.samples.isEmpty()) {
            File generatedYaml = writeFolderYaml(input, trainSplit, valSplit);
            log(logConsumer, "Found YOLO folder dataset with " + trainSplit.samples.size()
                    + " training and " + valSplit.samples.size() + " validation images.");
            log(logConsumer, "Created YOLO dataset YAML: " + generatedYaml.getAbsolutePath());
            Map<String, Object> summary = logYoloDatasetSummary(logConsumer,
                    "reused YOLO folder dataset; generated YAML wrapper",
                    generatedYaml, trainSplit.samples, valSplit.samples,
                    skippedImageCount(trainSplit), skippedImageCount(valSplit), 0, 0);
            return new YoloDatasetPreparationResult(generatedYaml, summary);
        }
        if (trainSplit != null && !trainSplit.samples.isEmpty()) {
            log(logConsumer, "YOLO validation split is missing; creating train/validation split from "
                    + trainSplit.samples.size() + " training images.");
            YoloDatasetPreparationResult generated = createGeneratedYoloDataset(input.getName(), modelName, modelsDir,
                    inferNamesFromLabelFiles(trainSplit.samples), trainSplit.samples, Collections.<YoloSample>emptyList(),
                    true, logConsumer);
            log(logConsumer, "Generated train/validation YOLO dataset: "
                    + generated.getYaml().getAbsolutePath());
            return generated;
        }

        List<MaskSample> trainMasks = findMaskSamples(input, "train");
        if (trainMasks.isEmpty()) trainMasks = findMaskSamples(input, "");
        List<MaskSample> valMasks = firstNonEmpty(findMaskSamples(input, "val"),
                findMaskSamples(input, "validation"),
                findMaskSamples(input, "valid"));
        if (!trainMasks.isEmpty()) {
            if (assignment != null) {
                if (valMasks.isEmpty() && trainMasks.stream().filter(p -> !p.boxes.isEmpty()).count() <= 5)
                    return windowSources(input, modelName, modelsDir, Collections.singletonList(DEFAULT_CLASS_NAME), trainMasks, logConsumer);
                trainMasks = new ArrayList<>(trainMasks);
                valMasks = new ArrayList<>(valMasks);
                assignment.assignDetections(trainMasks, valMasks, p -> p.image, p -> p.mask, p -> !p.boxes.isEmpty(),
                        1 - TRAIN_FRACTION, SPLIT_SEED, (p, region) -> containsBox(p.boxes, region));
                return windowSources(input, modelName, modelsDir, Collections.singletonList(DEFAULT_CLASS_NAME),
                        trainMasks, valMasks, logConsumer);
            }
            boolean splitTrain = valMasks.isEmpty();
            log(logConsumer, "Dataset is not directly YOLO-compatible; converting instance masks to YOLO labels.");
            log(logConsumer, "Found " + trainMasks.size() + " training mask image(s)"
                    + (valMasks.isEmpty() ? " and no validation masks." : " and "
                            + valMasks.size() + " validation mask image(s)."));
            YoloDatasetPreparationResult generated = createGeneratedMaskDataset(input.getName(), modelName, modelsDir,
                    trainMasks, valMasks, splitTrain, imageSize, logConsumer);
            log(logConsumer, "Generated YOLO dataset from instance masks: "
                    + generated.getYaml().getAbsolutePath());
            return generated;
        }

        throw new IllegalArgumentException("Could not recognize a YOLO dataset or an instance-mask dataset in: "
                + input.getAbsolutePath());
    }

    private static final class AnnotatedDetection {
        final File image, source;
        final TrainingAnnotations.Match match;
        final MaskSample nativeSample;

        AnnotatedDetection(
                File image, File source, TrainingAnnotations.Match match, MaskSample nativeSample) {
            this.image = image;
            this.source = source;
            this.match = match;
            this.nativeSample = nativeSample;
        }
    }

    private static List<AnnotationSource> yamlAnnotationSources(File root, Object value)
            throws IOException {
        List<AnnotationSource> items = new ArrayList<>();
        if (value instanceof List<?>) {
            for (Object entry : (List<?>) value) items.addAll(yamlAnnotationSources(root, entry));
            return items;
        }
        File path = resolvePath(root, value == null ? null : value.toString());
        if (path == null || !path.exists()) return items;
        if (path.isFile()) {
            for (String line : Files.readAllLines(path.toPath(), StandardCharsets.UTF_8)) {
                line = line.trim();
                if (line.isEmpty() || line.startsWith("#")) continue;
                File image = resolvePath(path.getParentFile(), line);
                if (image != null && image.isFile()) {
                    File label = labelForImagePath(image);
                    items.add(
                            new AnnotationSource(
                                    image,
                                    label == null ? image.getParentFile() : label.getParentFile(),
                                    null));
                }
            }
        } else {
            SplitLayout split = inferSplitLayout(path);
            File images =
                    split != null
                            ? split.imageRoot
                            : new File(path, "images").isDirectory()
                                    ? new File(path, "images")
                                    : path;
            File labels =
                    split != null
                            ? split.labelRoot
                            : replacePathSegment(images, "images", "labels");
            for (File image : collectImages(images)) {
                File directory = labels == null ? null : new File(labels,
                        images.toPath().relativize(image.getParentFile().toPath()).toString());
                items.add(new AnnotationSource(image, directory, null));
            }
        }
        return items;
    }

    private static List<String> annotationClassNames(Object value, File yaml) throws IOException {
        List<String> names = new ArrayList<>();
        if (value == null) return names;
        if (value instanceof List<?>) {
            for (Object name : (List<?>) value) names.add(String.valueOf(name));
        } else if (value instanceof Map<?, ?>) {
            Map<?, ?> map = (Map<?, ?>) value;
            for (int id = 0; id < map.size(); id++) {
                Object name = map.get(id);
                if (name == null) name = map.get(String.valueOf(id));
                if (name == null) throw new IOException("Missing YOLO class " + id + " in " + yaml);
                names.add(name.toString());
            }
        } else throw new IOException("Expected a YOLO class list or ID-to-name mapping in " + yaml);
        return names;
    }

    private static int detectionClass(RoiAnnotations.Region roi, List<String> names) {
        if (roi.classId != null) return roi.classId;
        if (names.size() == 1) return 0;
        for (int i = 0; i < names.size(); i++)
            if (names.get(i).equalsIgnoreCase(roi.name)) return i;
        // A display name can identify a single object. Only a declared class name gives it a class.
        int generic = names.indexOf(DEFAULT_CLASS_NAME);
        if (generic >= 0) return generic;
        names.add(DEFAULT_CLASS_NAME);
        return names.size() - 1;
    }

    private static YoloDatasetPreparationResult prepareAnnotations(
            File input,
            File yaml,
            String model,
            String modelsDir,
            int size,
            TrainingSplit split,
            Consumer<String> log)
            throws IOException {
        Map<String, List<AnnotationSource>> groups;
        List<String> names = new ArrayList<>();
        Object yamlNames = null;
        if (yaml == null) {
            if (!input.isDirectory()) return null;
            groups = SegmentationDatasetPreparer.detectionSources(input);
        } else {
            Object document;
            try (BufferedReader reader = Files.newBufferedReader(yaml.toPath(), StandardCharsets.UTF_8)) {
                document = new org.yaml.snakeyaml.Yaml(new org.yaml.snakeyaml.constructor.SafeConstructor(
                        new org.yaml.snakeyaml.LoaderOptions())).load(reader);
            }
            if (!(document instanceof Map<?, ?>)) throw new IOException("Expected a YOLO dataset mapping in " + yaml);
            Map<?, ?> keys = (Map<?, ?>) document;
            File root = yaml.getParentFile(), specified = resolvePath(root, java.util.Objects.toString(keys.get("path"), null));
            if (specified != null && specified.isDirectory()) root = specified;
            groups = new LinkedHashMap<>();
            groups.put("train", yamlAnnotationSources(root, keys.get("train")));
            groups.put(
                    "val",
                    yamlAnnotationSources(root, keys.containsKey("val") ? keys.get("val") : keys.get("validation")));
            yamlNames = keys.get("names");
        }
        Map<File, List<File>> directories = new HashMap<>();
        Map<File, Map<File, File>> rasters = new HashMap<>();
        boolean hasAnnotations = false;
        for (List<AnnotationSource> group : groups.values()) for (AnnotationSource p : group) {
            File folder = p.image.getParentFile();
            List<File> dirs = directories.computeIfAbsent(folder,
                    f -> SegmentationDatasetPreparer.annotationDirectories(f, p.annotationDirectory));
            if (hasAnnotations) continue;
            hasAnnotations = TrainingAnnotations.hasCandidateInDirectories(p.image, dirs)
                    || split != null && p.raster != null;
            if (!hasAnnotations && split != null && yaml != null) {
                File boxLabels = labelForImagePath(p.image);
                if (boxLabels == null || !boxLabels.isFile()) {
                    if (!rasters.containsKey(folder))
                        rasters.put(folder, SegmentationDatasetPreparer.pairedRasterMasks(folder, dirs));
                    hasAnnotations = rasters.get(folder).containsKey(p.image);
                }
            }
        }
        if (!hasAnnotations) return null;
        if (yaml != null) names.addAll(annotationClassNames(yamlNames, yaml));
        Map<String, List<AnnotatedDetection>> sources = new LinkedHashMap<>();
        int maxId = -1;
        // Numeric IDs share the vocabulary of the existing YOLO labels.
        for (Map.Entry<String, List<AnnotationSource>> group : groups.entrySet()) {
            List<AnnotatedDetection> found = new ArrayList<>();
            sources.put(group.getKey(), found);
            for (AnnotationSource p : group.getValue()) {
                File image = p.image, nativeFile = null;
                File raster = p.raster;
                List<File> dirs = directories.get(image.getParentFile());
                List<File> candidates =
                        new ArrayList<>(
                                TrainingAnnotations.sameStem(image, p.annotationDirectory, ".txt"));
                File parallel = labelForImagePath(image);
                if (parallel != null) candidates.add(parallel);
                for (File f : candidates)
                    if (f.isFile()) {
                        nativeFile = f;
                        break;
                    }
                if (yaml != null && nativeFile == null) {
                    File folder = image.getParentFile();
                    if (!rasters.containsKey(folder))
                        rasters.put(folder, SegmentationDatasetPreparer.pairedRasterMasks(folder, dirs));
                    raster = rasters.get(folder).get(image);
                }
                TrainingAnnotations.Match match =
                        TrainingAnnotations.resolveInDirectories(image, dirs, nativeFile != null || raster != null, true);
                if (match != null) {
                    if (match.annotations.depth != 1)
                        throw new IOException("Detection training requires a 2D image: " + image);
                    for (RoiAnnotations.Region r : match.annotations.eligible(true)) {
                        if (r.classId != null) {
                            if (r.classId < 0 || r.classId > 65535)
                                throw new IOException(
                                        "Invalid detection class "
                                                + r.classId
                                                + " in "
                                                + match.file);
                            maxId = Math.max(maxId, r.classId);
                        }
                    }
                    found.add(new AnnotatedDetection(image, match.file, match, null));
                } else {
                    MaskSample existing = null;
                    if (nativeFile != null) {
                        ImageSize geometry = readImageSize(image);
                        if (geometry == null)
                            throw new IOException("Unreadable detection image " + image);
                        existing =
                                new MaskSample(
                                        image,
                                        nativeFile,
                                        geometry.width,
                                        geometry.height,
                                        readYoloBoxes(nativeFile, geometry.width, geometry.height));
                    } else if (raster != null) existing = readMaskSample(image, raster);
                    if (existing != null) {
                        for (Box b : existing.boxes) maxId = Math.max(maxId, b.classId);
                        found.add(new AnnotatedDetection(image, existing.mask, null, existing));
                    }
                }
            }
        }
        while (names.size() <= maxId)
            names.add(names.isEmpty() ? DEFAULT_CLASS_NAME : "class_" + names.size());
        // With no class metadata, all closed ROIs are examples of the same detection class.
        if (names.isEmpty()) names.add(DEFAULT_CLASS_NAME);
        List<MaskSample> train = new ArrayList<>(), val = new ArrayList<>();
        for (Map.Entry<String, List<AnnotatedDetection>> group : sources.entrySet())
            for (AnnotatedDetection item : group.getValue()) {
                List<MaskSample> dest = group.getKey().equals("train") ? train : val;
                if (item.match == null) {
                    dest.add(item.nativeSample);
                    continue;
                }
                RoiAnnotations a = item.match.annotations;
                List<Box> boxes = new ArrayList<>();
                for (RoiAnnotations.Region r : a.eligible(true)) {
                    java.awt.geom.Rectangle2D b = r.detectionBounds();
                    int id = detectionClass(r, names);
                    boxes.add(
                            new Box(
                                    id,
                                    b.getMinX(),
                                    b.getMinY(),
                                    b.getMaxX(),
                                    b.getMaxY(),
                                    boxes.size()));
                }
                MaskSample sample = new MaskSample(item.image, item.source, a.width, a.height, boxes);
                sample.rois = a;
                dest.add(sample);
            }
        if (train.isEmpty()) throw new IOException("No annotated training images in " + input);
        if (split != null) {
            if (val.isEmpty() && train.stream().filter(p -> !p.boxes.isEmpty()).count() <= 5) {
                List<MaskSample> shapes = new ArrayList<>();
                for (MaskSample sample : train)
                    if (sample.rois != null && sample.rois.eligible(true).stream().anyMatch(r -> !r.rectangle))
                        shapes.add(sample);
                if (shapes.isEmpty()) return windowSources(input, model, modelsDir, names, train, log);
                io.bioimage.modelrunner.gui.custom.training.AnnotationCache cache =
                        new io.bioimage.modelrunner.gui.custom.training.AnnotationCache(split.annotationCache());
                try {
                    for (MaskSample sample : shapes) sample.geometry = sample.rois.writeDetectionGeometry(cache, sample.mask);
                    YoloDatasetPreparationResult result = windowSources(input, model, modelsDir, names, train, log);
                    result.annotations = cache;
                    return result;
                } catch (IOException | RuntimeException | Error failure) {
                    cache.close();
                    throw failure;
                }
            }
            split.assignDetections(
                    train,
                    val,
                    p -> p.image,
                    p -> p.mask,
                    p -> !p.boxes.isEmpty(),
                    1 - TRAIN_FRACTION,
                    SPLIT_SEED,
                    (p, region) -> containsBox(p.boxes, region));
            return windowSources(input, model, modelsDir, names, train, val, log);
        }
        GenerationStats ts = new GenerationStats(), vs = new GenerationStats();
        return writeGeneratedDataset(
                createUniqueGeneratedRoot(input.getName(), model, modelsDir),
                names,
                toGeneratedSamplesFromMasks(train, size, log, "training", ts),
                toGeneratedSamplesFromMasks(val, size, log, "validation", vs),
                val.isEmpty(),
                size,
                log,
                ts,
                vs);
    }

    /** Supply native box coordinates before any size filtering. The Python trainer resolves its actual input side. */
    private static YoloDatasetPreparationResult windowSources(File input, String model, String modelsDir,
            List<String> names, List<MaskSample> samples, Consumer<String> log) throws IOException {
        return windowSources(input,model,modelsDir,names,samples,null,log);
    }

    private static YoloDatasetPreparationResult windowSources(File input, String model, String modelsDir,
            List<String> names, List<MaskSample> training, List<MaskSample> validation, Consumer<String> log) throws IOException {
        File root = createUniqueGeneratedRoot(input.getName(), model, modelsDir);
        Files.createDirectories(new File(root, "images/train").toPath());
        Files.createDirectories(new File(root, "images/val").toPath());
        Path base = (input.isDirectory() ? input : input.getParentFile()).toPath().toAbsolutePath();
        Map<String, Object> sources = new LinkedHashMap<>();
        List<MaskSample> samples = new ArrayList<>(training);
        if (validation != null) samples.addAll(validation);
        Set<MaskSample> held = validation == null ? Collections.emptySet() : new HashSet<>(validation);
        for (MaskSample sample : samples) {
            Map<String, Object> source = new LinkedHashMap<>();
            if (validation != null) source.put("role",held.contains(sample) ? "val" : "train");
            if (held.contains(sample) && sample.boxes.isEmpty() && sample.rois == null)
                source.put("reviewed_negative", true);
            source.put("image", sample.image.getAbsolutePath());
            source.put("annotation", sample.mask.getAbsolutePath());
            if (sample.geometry != null) source.put("roi_index", sample.geometry.toString());
            if (validation == null && sample.maskIds != null) source.put("mask_ids",sample.maskIds);
            source.put("shape", new int[]{sample.height, sample.width});
            List<double[]> objects = new ArrayList<>();
            for (Box b : sample.boxes) if (b.isValid())
                objects.add(new double[]{b.classId, b.x1, b.y1, b.x2, b.y2});
            source.put("boxes", objects);
            sources.put(pathRelativeTo(base.toFile(),sample.image).replace(File.separatorChar, '/'), source);
        }
        try (java.io.Writer writer = Files.newBufferedWriter(root.toPath().resolve("jdll_detection_sources.json"), StandardCharsets.UTF_8)) {
            new Gson().toJson(sources, writer);
        }
        File yaml = new File(root, GENERATED_YAML_NAME);
        writeYaml(yaml, root, "images/train", "images/val", names);
        if (validation == null) log(log, "Finding a suitable training and validation split…");
        Map<String, Object> summary = new LinkedHashMap<>();
        summary.put("source_images", sources.size());
        return new YoloDatasetPreparationResult(yaml, summary);
    }

    private static YoloDatasetPreparationResult prepareBoxSources(File input, String model, String modelsDir,
            List<String> names, List<YoloSample> train, List<YoloSample> val, int imageSize,
            TrainingSplit split, Consumer<String> log) throws IOException {
        List<MaskSample> training = boxSources(train), validation = boxSources(val);
        boolean keepRegions = validation.isEmpty() && split.hasSavedSpatialSplit();
        if (validation.isEmpty() && !keepRegions && training.stream().filter(s -> !s.boxes.isEmpty()).count() <= 5)
            return windowSources(input, model, modelsDir, names, training, log);
        split.assignDetections(training, validation, s -> s.image, s -> s.mask, s -> !s.boxes.isEmpty(),
                1 - TRAIN_FRACTION, SPLIT_SEED, (s, region) -> containsBox(s.boxes, region));
        if (keepRegions && java.util.stream.Stream.concat(training.stream(), validation.stream())
                .anyMatch(s -> split.previouslySpatial(s.image)))
            return spatialDataset(input.getName(), model, modelsDir, names, training, validation, imageSize, split, log);
        return windowSources(input, model, modelsDir, names, training, validation, log);
    }

    private static List<MaskSample> boxSources(List<YoloSample> samples) throws IOException {
        List<MaskSample> result = new ArrayList<>();
        for (YoloSample sample : samples) {
            ImageSize size = readImageSize(sample.image);
            if (size == null) throw new IOException("Cannot read detection image " + sample.image);
            result.add(new MaskSample(sample.image, sample.label, size.width, size.height,
                    readYoloBoxes(sample.label, size.width, size.height)));
        }
        return result;
    }

    private static YoloDatasetPreparationResult spatialDataset(String sourceName, String modelName, String modelsDir,
            List<String> names, List<MaskSample> train, List<MaskSample> val, int imageSize, TrainingSplit assignment,
            Consumer<String> log) throws IOException {
        List<GeneratedSample> training = new ArrayList<>(), validation = new ArrayList<>();
        GenerationStats trainStats = new GenerationStats(), valStats = new GenerationStats();
        for (List<MaskSample> group : Arrays.asList(train,val)) for (MaskSample sample : group) {
                if (train.size()+val.size() != 1 && !assignment.previouslySpatial(sample.image)) {
                    (group == train ? training : validation).addAll(buildGeneratedSamples(sample.image, sample.width, sample.height,
                            sample.boxes, imageSize, group == train ? trainStats : valStats));
                    continue;
                }
                Rectangle trainRegion = rectangle(assignment.retainedBounds(sample.image, "train"));
                Rectangle valRegion = rectangle(assignment.retainedBounds(sample.image, "val"));
                Rectangle field = new Rectangle(0, 0, sample.width, sample.height);
                boolean keep = trainRegion != null && valRegion != null && !trainRegion.intersects(valRegion)
                        && field.contains(trainRegion) && field.contains(valRegion)
                        && trainRegion.union(valRegion).equals(field)
                        && sample.boxes.stream().allMatch(box -> box.fullyInside(trainRegion) || box.fullyInside(valRegion));
                Rectangle[] regions = keep ? new Rectangle[]{trainRegion, valRegion} : disjointRegions(sample);
                for (int i=0; i<2; i++) {
                    List<Box> boxes = new ArrayList<>();
                    for (Box box : sample.boxes) if (box.fullyInside(regions[i])) boxes.add(box.relativeTo(regions[i]));
                    (i == 0 ? training : validation).add(GeneratedSample.crop(sample.image,regions[i],boxes));
                }
                assignment.recordSpatial(sample.image,sample.mask,bounds(regions[0]),bounds(regions[1]));
                log(log, "Using disjoint training and validation regions of " + sample.image.getName() + ".");
            }
        return writeGeneratedDataset(createUniqueGeneratedRoot(sourceName,modelName,modelsDir),names,training,validation,
                false,imageSize,log,trainStats,valStats);
    }

    private static int[][] bounds(Rectangle r) {
        return new int[][]{{r.y,r.y+r.height},{r.x,r.x+r.width}};
    }

    private static Rectangle rectangle(int[][] bounds) {
        if (bounds == null || bounds.length != 2 || bounds[0].length != 2 || bounds[1].length != 2) return null;
        return new Rectangle(bounds[1][0], bounds[0][0], bounds[1][1]-bounds[1][0], bounds[0][1]-bounds[0][0]);
    }

    private static boolean containsBox(List<Box> boxes, int[][] bounds) {
        Rectangle region = rectangle(bounds);
        return region != null && boxes.stream().anyMatch(box -> box.fullyInside(region));
    }

    private static Rectangle[] disjointRegions(MaskSample sample) throws IOException {
        Rectangle[] best = null;
        double distance = Double.POSITIVE_INFINITY;
        for (boolean horizontal : new boolean[]{true,false}) {
            int length = horizontal ? sample.width : sample.height;
            // Candidate boundaries only change when a bounding box starts or ends.
            Set<Integer> cuts = new java.util.TreeSet<>();
            cuts.add((int)Math.round(length * TRAIN_FRACTION));
            for (Box b : sample.boxes) {
                cuts.add((int)Math.floor(horizontal ? b.x1 : b.y1));
                cuts.add((int)Math.ceil(horizontal ? b.x2 : b.y2));
            }
            for (int cut : cuts) {
                if (cut < 2 || length-cut < 2) continue;
                double delta = Math.abs(cut/(double)length - TRAIN_FRACTION);
                if (delta >= distance) continue;
                Rectangle first = new Rectangle(0,0,horizontal ? cut : sample.width,horizontal ? sample.height : cut);
                Rectangle second = new Rectangle(horizontal ? cut : 0,horizontal ? 0 : cut,
                        horizontal ? length-cut : sample.width,horizontal ? sample.height : length-cut);
                if (sample.boxes.stream().allMatch(b -> b.fullyInside(first) || b.fullyInside(second))
                        && sample.boxes.stream().anyMatch(b -> b.fullyInside(first))
                        && sample.boxes.stream().anyMatch(b -> b.fullyInside(second))) {
                    best = new Rectangle[]{first,second};
                    distance = delta;
                }
            }
        }
        if (best == null) throw new IOException("No disjoint holdout containing complete objects on both sides in "
                + sample.image + ". Supply another annotated image.");
        return best;
    }

    private static boolean assign(TrainingSplit assignment, List<YoloSample> training, List<YoloSample> validation) throws IOException {
        Set<File> annotated = new HashSet<>();
        for (List<YoloSample> sources : Arrays.asList(training, validation))
            for (YoloSample sample : sources)
                if (sample.label != null && sample.label.isFile() && !readYoloBoxes(sample.label,1,1).isEmpty())
                    annotated.add(sample.image);
        return assignment.assignDetections(training, validation, p -> p.image, p -> p.label, p -> annotated.contains(p.image),
                1 - TRAIN_FRACTION, SPLIT_SEED, (p, bounds) -> {
                    ImageSize size = readImageSize(p.image);
                    if (size == null) throw new IOException("Cannot read detection image " + p.image);
                    return containsBox(readYoloBoxes(p.label, size.width, size.height), bounds);
                });
    }

    private static File findDatasetYaml(File input) throws IOException {
        if (input == null || !input.isDirectory()) {
            return null;
        }
        for (String name : new String[] {"data.yaml", "data.yml", "dataset.yaml", "dataset.yml"}) {
            File candidate = new File(input, name);
            if (candidate.isFile() && looksLikeYoloYaml(candidate)) {
                return candidate;
            }
        }
        try (Stream<Path> stream = Files.walk(input.toPath(), 3)) {
            return stream
                    .filter(Files::isRegularFile)
                    .map(Path::toFile)
                    .filter(YoloDatasetPreparer::isYaml)
                    .filter(YoloDatasetPreparer::looksLikeYoloYaml)
                    .findFirst()
                    .orElse(null);
        }
    }

    private static boolean looksLikeYoloYaml(File file) {
        try {
            return readYamlKeys(file).containsKey("train");
        } catch (IOException e) {
            return false;
        }
    }

    private static YamlDataset readYamlDataset(File yaml) throws IOException {
        LinkedHashMap<String, String> keys = readYamlKeys(yaml);
        File yamlDir = yaml.getParentFile() == null ? new File(".") : yaml.getParentFile();
        File root = yamlDir;
        String pathValue = keys.get("path");
        if (pathValue != null && !pathValue.trim().isEmpty() && resolvePath(yamlDir, pathValue).exists()) {
            root = resolvePath(yamlDir, pathValue);
        }
        SplitData train = collectYoloSplit("train", resolvePath(root, keys.get("train")), false);
        String valValue = keys.containsKey("val") ? keys.get("val") : keys.get("validation");
        SplitData val = collectYoloSplit("val", resolvePath(root, valValue), false);
        return new YamlDataset(yaml, keys, train, val, parseNames(keys.get("names")));
    }

    private static LinkedHashMap<String, String> readYamlKeys(File yaml) throws IOException {
        LinkedHashMap<String, String> keys = new LinkedHashMap<String, String>();
        try (BufferedReader reader = Files.newBufferedReader(yaml.toPath(), StandardCharsets.UTF_8)) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.trim().isEmpty() || line.trim().startsWith("#")) {
                    continue;
                }
                if (Character.isWhitespace(line.charAt(0))) {
                    continue;
                }
                int colon = line.indexOf(':');
                if (colon <= 0) {
                    continue;
                }
                String key = line.substring(0, colon).trim().toLowerCase(Locale.ROOT);
                String value = stripYamlComment(line.substring(colon + 1).trim());
                keys.put(key, stripQuotes(value));
            }
        }
        return keys;
    }

    private static String stripYamlComment(String value) {
        boolean single = false;
        boolean dbl = false;
        for (int i = 0; i < value.length(); i++) {
            char c = value.charAt(i);
            if (c == '\'' && !dbl) {
                single = !single;
            } else if (c == '"' && !single) {
                dbl = !dbl;
            } else if (c == '#' && !single && !dbl) {
                return value.substring(0, i).trim();
            }
        }
        return value.trim();
    }

    private static String stripQuotes(String value) {
        if (value == null) {
            return null;
        }
        String clean = value.trim();
        if (clean.length() >= 2
                && ((clean.startsWith("\"") && clean.endsWith("\""))
                        || (clean.startsWith("'") && clean.endsWith("'")))) {
            return clean.substring(1, clean.length() - 1);
        }
        return clean;
    }

    private static List<String> parseNames(String namesValue) {
        if (namesValue == null || namesValue.trim().isEmpty()) {
            return Collections.emptyList();
        }
        String value = namesValue.trim();
        if (value.startsWith("[") && value.endsWith("]")) {
            value = value.substring(1, value.length() - 1);
            List<String> names = new ArrayList<String>();
            for (String part : value.split(",")) {
                String name = stripQuotes(part.trim());
                if (!name.isEmpty()) {
                    names.add(name);
                }
            }
            return names;
        }
        return Collections.emptyList();
    }

    private static File resolvePath(File base, String value) {
        if (value == null || value.trim().isEmpty()) {
            return null;
        }
        String clean = stripQuotes(value.trim());
        if (clean.startsWith("[") || clean.startsWith("{")) {
            return null;
        }
        File file = new File(clean);
        return file.isAbsolute() ? file : new File(base, clean);
    }

    private static SplitData collectYoloSplit(String name, File splitPath, boolean parseBoxes) throws IOException {
        if (splitPath == null || !splitPath.exists()) {
            return null;
        }
        if (splitPath.isFile()) {
            return collectYoloSplitFromList(name, splitPath, parseBoxes);
        }
        SplitLayout layout = inferSplitLayout(splitPath);
        if (layout == null) {
            return null;
        }
        return collectYoloSplit(name, layout.imageRoot, layout.labelRoot, parseBoxes);
    }

    private static SplitData collectYoloSplitFromList(String name, File listFile, boolean parseBoxes) throws IOException {
        List<YoloSample> samples = new ArrayList<YoloSample>();
        File base = listFile.getParentFile() == null ? new File(".") : listFile.getParentFile();
        try (BufferedReader reader = Files.newBufferedReader(listFile.toPath(), StandardCharsets.UTF_8)) {
            String line;
            while ((line = reader.readLine()) != null) {
                String clean = line.trim();
                if (clean.isEmpty() || clean.startsWith("#")) {
                    continue;
                }
                File image = resolvePath(base, clean);
                File label = labelForImagePath(image);
                if (image.isFile() && label != null && label.isFile()) {
                    YoloSample sample = readYoloSample(image, label, parseBoxes);
                    if (sample != null) {
                        samples.add(sample);
                    }
                }
            }
        }
        return samples.isEmpty() ? null : new SplitData(name, null, null, samples);
    }

    private static SplitLayout inferSplitLayout(File splitPath) {
        File imagesChild = new File(splitPath, "images");
        File labelsChild = new File(splitPath, "labels");
        if (imagesChild.isDirectory() && labelsChild.isDirectory()) {
            return new SplitLayout(imagesChild, labelsChild);
        }
        File labelsBySegment = replacePathSegment(splitPath, "images", "labels");
        if (labelsBySegment != null && labelsBySegment.isDirectory()) {
            return new SplitLayout(splitPath, labelsBySegment);
        }
        File parent = splitPath.getParentFile();
        if (parent != null) {
            File labelsSibling = new File(new File(parent, "labels"), splitPath.getName());
            if (labelsSibling.isDirectory()) {
                return new SplitLayout(splitPath, labelsSibling);
            }
        }
        if (labelsChild.isDirectory()) {
            return new SplitLayout(splitPath, labelsChild);
        }
        return null;
    }

    private static File replacePathSegment(File path, String from, String to) {
        Path absolute = path.toPath().toAbsolutePath();
        Path rebuilt = absolute.getRoot();
        boolean replaced = false;
        for (Path segment : absolute) {
            String name = segment.toString();
            if (!replaced && from.equals(name)) {
                name = to;
                replaced = true;
            }
            rebuilt = rebuilt == null ? new File(name).toPath() : rebuilt.resolve(name);
        }
        return replaced ? rebuilt.toFile() : null;
    }

    private static File labelForImagePath(File image) {
        Path path = image.toPath().toAbsolutePath();
        Path rebuilt = path.getRoot();
        boolean replaced = false;
        for (Path segment : path) {
            String name = segment.toString();
            if (!replaced && "images".equals(name)) {
                name = "labels";
                replaced = true;
            }
            rebuilt = rebuilt == null ? new File(name).toPath() : rebuilt.resolve(name);
        }
        if (!replaced) {
            return null;
        }
        File candidate = rebuilt.toFile();
        return new File(candidate.getParentFile(), removeExtension(candidate.getName()) + ".txt");
    }

    private static SplitData findYoloSplit(File root, String splitName) throws IOException {
        for (SplitLayout layout : candidateSplitLayouts(root, splitName)) {
            SplitData split = collectYoloSplit(splitName, layout.imageRoot, layout.labelRoot, false);
            if (split != null && !split.samples.isEmpty()) {
                return split;
            }
        }
        return null;
    }

    private static List<SplitLayout> candidateSplitLayouts(File root, String splitName) {
        List<SplitLayout> layouts = new ArrayList<SplitLayout>();
        layouts.add(new SplitLayout(new File(root, "images/" + splitName), new File(root, "labels/" + splitName)));
        layouts.add(new SplitLayout(new File(root, splitName + "/images"), new File(root, splitName + "/labels")));
        layouts.add(new SplitLayout(new File(root, splitName), new File(root, "labels/" + splitName)));
        layouts.add(new SplitLayout(new File(root, splitName), new File(root, splitName + "/labels")));
        if ("train".equals(splitName)) {
            layouts.add(new SplitLayout(new File(root, "images"), new File(root, "labels")));
        }
        return layouts;
    }

    private static SplitData collectYoloSplit(String name, File imageRoot, File labelRoot, boolean parseBoxes)
            throws IOException {
        if (imageRoot == null || labelRoot == null || !imageRoot.isDirectory() || !labelRoot.isDirectory()) {
            return null;
        }
        List<File> imageFiles = collectImages(imageRoot);
        List<YoloSample> samples = new ArrayList<YoloSample>();
        for (File image : imageFiles) {
            Path rel = imageRoot.toPath().toAbsolutePath().relativize(image.toPath().toAbsolutePath());
            File label = new File(labelRoot, replaceExtension(rel.toString(), ".txt"));
            if (!label.isFile()) {
                continue;
            }
            YoloSample sample = readYoloSample(image, label, parseBoxes);
            if (sample != null) {
                samples.add(sample);
            }
        }
        return samples.isEmpty() ? null : new SplitData(name, imageRoot, labelRoot, samples);
    }

    private static YoloSample readYoloSample(File image, File label, boolean parseBoxes) throws IOException {
        if (!parseBoxes) {
            return new YoloSample(image, label, -1, -1, Collections.<Box>emptyList());
        }
        ImageSize size = readImageSize(image);
        if (size == null) {
            return null;
        }
        List<Box> boxes = readYoloBoxes(label, size.width, size.height);
        return boxes.isEmpty() ? null : new YoloSample(image, label, size.width, size.height, boxes);
    }

    private static List<Box> readYoloBoxes(File label, int imageWidth, int imageHeight) throws IOException {
        List<Box> boxes = new ArrayList<Box>();
        try (BufferedReader reader = Files.newBufferedReader(label.toPath(), StandardCharsets.UTF_8)) {
            String line;
            int objectIndex = 0;
            while ((line = reader.readLine()) != null) {
                String clean = line.trim();
                if (clean.isEmpty() || clean.startsWith("#")) {
                    continue;
                }
                String[] parts = clean.split("\\s+");
                if (parts.length < 5) {
                    continue;
                }
                try {
                    int cls = Integer.parseInt(parts[0]);
                    double cx = Double.parseDouble(parts[1]) * imageWidth;
                    double cy = Double.parseDouble(parts[2]) * imageHeight;
                    double bw = Double.parseDouble(parts[3]) * imageWidth;
                    double bh = Double.parseDouble(parts[4]) * imageHeight;
                    Box box = new Box(cls, cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0,
                            objectIndex++);
                    if (box.isValid()) {
                        boxes.add(box.clamped(imageWidth, imageHeight));
                    }
                } catch (NumberFormatException e) {
                    // Ignore malformed label rows; they should not block usable samples.
                }
            }
        }
        return boxes;
    }

    private static File writeFolderYaml(File root, SplitData train, SplitData val) throws IOException {
        File yaml = uniqueYamlFile(root);
        List<String> names = inferNamesFromLabelFiles(train.samples, val.samples);
        writeYaml(yaml, root, pathRelativeTo(root, train.imageRoot), pathRelativeTo(root, val.imageRoot), names);
        return yaml;
    }

    private static File uniqueYamlFile(File root) {
        File yaml = new File(root, GENERATED_YAML_NAME);
        if (!yaml.exists()) {
            return yaml;
        }
        for (int i = 1; ; i++) {
            File candidate = new File(root, "data-" + i + ".yaml");
            if (!candidate.exists()) {
                return candidate;
            }
        }
    }

    private static YoloDatasetPreparationResult createGeneratedYoloDataset(
            String sourceName, String modelName, String modelsDir,
            List<String> names, List<YoloSample> trainSamples, List<YoloSample> valSamples,
            boolean splitTrainSamples, Consumer<String> logConsumer) throws IOException {
        File root = createUniqueGeneratedRoot(sourceName, modelName, modelsDir);
        return writeLinkedYoloDataset(root,
                names == null || names.isEmpty() ? inferNamesFromLabelFiles(trainSamples, valSamples) : names,
                trainSamples, valSamples, splitTrainSamples, logConsumer);
    }

    private static YoloDatasetPreparationResult writeLinkedYoloDataset(File root, List<String> names,
            List<YoloSample> trainSamples, List<YoloSample> valSamples,
            boolean splitTrainSamples, Consumer<String> logConsumer) throws IOException {
        if (splitTrainSamples) {
            log(logConsumer, "Validation split is missing; creating an automatic "
                    + Math.round((1.0 - TRAIN_FRACTION) * 100.0) + "% validation split.");
            List<YoloSample> all = new ArrayList<YoloSample>(trainSamples);
            Collections.shuffle(all, new Random(SPLIT_SEED));
            int trainCount = splitIndex(all.size());
            trainSamples = new ArrayList<YoloSample>(all.subList(0, trainCount));
            valSamples = new ArrayList<YoloSample>(all.subList(trainCount, all.size()));
        }
        if (trainSamples.isEmpty() || valSamples.isEmpty()) {
            throw new IllegalArgumentException("Could not create non-empty train and validation splits.");
        }

        File trainImages = new File(root, "images/train");
        File valImages = new File(root, "images/val");
        File trainLabels = new File(root, "labels/train");
        File valLabels = new File(root, "labels/val");
        Files.createDirectories(trainImages.toPath());
        Files.createDirectories(valImages.toPath());
        Files.createDirectories(trainLabels.toPath());
        Files.createDirectories(valLabels.toPath());

        sortYoloSamples(trainSamples);
        sortYoloSamples(valSamples);
        Map<String, Map<String, Object>> references = new LinkedHashMap<>();
        writeLinkedSamples(trainSamples, trainImages, trainLabels, references);
        writeLinkedSamples(valSamples, valImages, valLabels, references);
        writeReferences(root, references);
        File yaml = new File(root, GENERATED_YAML_NAME);
        writeYaml(yaml, root, "images/train", "images/val", names);
        log(logConsumer, "Prepared " + trainSamples.size() + " training and " + valSamples.size()
                + " validation YOLO samples.");
        Map<String, Object> summary = logYoloDatasetSummary(logConsumer,
                "generated YOLO dataset from existing labels",
                yaml, trainSamples, valSamples, 0, 0, 0, 0);
        return new YoloDatasetPreparationResult(yaml, summary);
    }

    private static void sortYoloSamples(List<YoloSample> samples) {
        Collections.sort(samples, Comparator.comparing(sample -> sample.image.getAbsolutePath()));
    }

    private static void writeLinkedSamples(List<YoloSample> samples, File imageDir, File labelDir,
            Map<String, Map<String, Object>> references)
            throws IOException {
        int index = 0;
        for (YoloSample sample : samples) {
            String stem = safeFileName(removeExtension(sample.image.getName())) + "_" + String.format("%05d", index++);
            File imageOut = new File(imageDir, stem + extensionOrDefault(sample.image, ".png"));
            File labelOut = new File(labelDir, stem + ".txt");
            if (needsRuntimeReader(sample.image)) {
                ImageSize size = readImageSize(sample.image);
                reference(references, imageOut, sample.image, null, size.width, size.height);
            } else {
                linkOrCopy(sample.image.toPath(), imageOut.toPath());
            }
            linkOrCopy(sample.label.toPath(), labelOut.toPath());
        }
    }

    private static YoloDatasetPreparationResult createGeneratedMaskDataset(
            String sourceName, String modelName, String modelsDir,
            List<MaskSample> trainMasks, List<MaskSample> valMasks, boolean splitTrainSamples,
            int imageSize, Consumer<String> logConsumer) throws IOException {
        File root = createUniqueGeneratedRoot(sourceName, modelName, modelsDir);
        GenerationStats trainStats = new GenerationStats();
        GenerationStats valStats = new GenerationStats();
        List<GeneratedSample> trainGenerated = toGeneratedSamplesFromMasks(trainMasks, imageSize,
                logConsumer, "training", trainStats);
        List<GeneratedSample> valGenerated = toGeneratedSamplesFromMasks(valMasks, imageSize,
                logConsumer, "validation", valStats);
        return writeGeneratedDataset(root, Collections.singletonList(DEFAULT_CLASS_NAME),
                trainGenerated, valGenerated,
                splitTrainSamples, imageSize, logConsumer, trainStats, valStats);
    }

    private static YoloDatasetPreparationResult writeGeneratedDataset(File root, List<String> names,
            List<GeneratedSample> trainGenerated, List<GeneratedSample> valGenerated,
            boolean splitTrainSamples, int imageSize, Consumer<String> logConsumer,
            GenerationStats trainStats, GenerationStats valStats) throws IOException {
        if (splitTrainSamples) {
            log(logConsumer, "Validation split is missing; creating an automatic "
                    + Math.round((1.0 - TRAIN_FRACTION) * 100.0) + "% validation split.");
            List<File> sources = new ArrayList<>();
            for (GeneratedSample sample : trainGenerated)
                if (!sources.contains(sample.sourceImage)) sources.add(sample.sourceImage);
            if (sources.size() > 1) {
                Collections.shuffle(sources, new Random(SPLIT_SEED));
                Set<File> trainSources = new HashSet<>(sources.subList(0, splitIndex(sources.size())));
                List<GeneratedSample> training = new ArrayList<>(), validation = new ArrayList<>();
                for (GeneratedSample sample : trainGenerated)
                    (trainSources.contains(sample.sourceImage) ? training : validation).add(sample);
                trainGenerated = training;
                valGenerated = validation;
            } else {
                List<GeneratedSample> all = new ArrayList<>(trainGenerated);
                Collections.shuffle(all, new Random(SPLIT_SEED));
                int trainCount = splitIndex(all.size());
                trainGenerated = new ArrayList<>(all.subList(0, trainCount));
                valGenerated = new ArrayList<>(all.subList(trainCount, all.size()));
                log(logConsumer, "Single-source dataset: generated crops are split for validation; overlapping content may make validation optimistic.");
            }
        }
        if (trainGenerated.isEmpty() || valGenerated.isEmpty()) {
            throw new IllegalArgumentException("Could not create non-empty train and validation splits.");
        }
        trainGenerated = refineDenseGeneratedSamples(trainGenerated, imageSize);
        valGenerated = refineDenseGeneratedSamples(valGenerated, imageSize);

        File trainImages = new File(root, "images/train");
        File valImages = new File(root, "images/val");
        File trainLabels = new File(root, "labels/train");
        File valLabels = new File(root, "labels/val");
        Files.createDirectories(trainImages.toPath());
        Files.createDirectories(valImages.toPath());
        Files.createDirectories(trainLabels.toPath());
        Files.createDirectories(valLabels.toPath());

        sortBySource(trainGenerated);
        sortBySource(valGenerated);
        Map<String, Map<String, Object>> references = new LinkedHashMap<>();
        writeSamples(trainGenerated, trainImages, trainLabels, logConsumer, "training", references);
        writeSamples(valGenerated, valImages, valLabels, logConsumer, "validation", references);
        writeReferences(root, references);
        File yaml = new File(root, GENERATED_YAML_NAME);
        writeYaml(yaml, root, "images/train", "images/val", names);
        log(logConsumer, "Prepared " + trainGenerated.size() + " training and " + valGenerated.size()
                + " validation YOLO samples.");
        Map<String, Object> summary = logGeneratedDatasetSummary(logConsumer, yaml,
                trainGenerated, valGenerated, trainStats, valStats);
        return new YoloDatasetPreparationResult(yaml, summary);
    }

    private static void sortBySource(List<GeneratedSample> samples) {
        Collections.sort(samples, Comparator
                .comparing((GeneratedSample sample) -> sample.sourceImage.getAbsolutePath())
                .thenComparing(sample -> sample.crop == null ? "" : sample.crop.toString()));
    }

    private static int splitIndex(int size) {
        if (size < 2) {
            return size;
        }
        int trainCount = (int) Math.round(size * TRAIN_FRACTION);
        trainCount = Math.max(1, trainCount);
        trainCount = Math.min(size - 1, trainCount);
        return trainCount;
    }

    private static List<GeneratedSample> toGeneratedSamplesFromMasks(List<MaskSample> samples, int imageSize,
            Consumer<String> logConsumer, String splitName, GenerationStats stats) {
        List<GeneratedSample> generated = new ArrayList<GeneratedSample>();
        int total = samples == null ? 0 : samples.size();
        int every = progressInterval(total);
        for (int i = 0; i < total; i++) {
            MaskSample sample = samples.get(i);
            stats.sourceImages++;
            List<GeneratedSample> sampleGenerated = buildGeneratedSamples(sample.image, sample.width, sample.height,
                    sample.boxes, imageSize, stats);
            if (sampleGenerated.isEmpty()) {
                stats.skippedImages++;
            }
            generated.addAll(sampleGenerated);
            if ((i + 1) == total || (i + 1) % every == 0) {
                log(logConsumer, "Converted " + (i + 1) + "/" + total + " " + splitName
                        + " mask image(s) into YOLO samples.");
            }
        }
        return generated;
    }

    private static List<GeneratedSample> buildGeneratedSamples(
            File image, int width, int height, List<Box> boxes, int imageSize, GenerationStats stats) {
        List<GeneratedSample> generated = new ArrayList<GeneratedSample>();
        if (boxes != null && boxes.isEmpty()) {
            generated.add(GeneratedSample.full(image, width, height, boxes));
            return generated;
        }
        if (boxes == null) {
            return generated;
        }
        int yoloImageSize = Math.max(1, imageSize);
        int fullSampleSide = Math.max(width, height);
        double imageArea = Math.max(1.0, width * (double) height);
        double tinyObjectAreaReference = tinyObjectAreaReference(boxes);
        List<Box> validBoxes = new ArrayList<Box>();
        List<Box> fullBoxes = new ArrayList<Box>();
        List<Box> criticalBoxes = new ArrayList<Box>();
        for (Box box : boxes) {
            if (!box.isValid()) {
                stats.ignoredObjects++;
                continue;
            }
            if (shouldIgnoreTinyObject(box, imageArea, tinyObjectAreaReference)) {
                stats.ignoredObjects++;
                continue;
            }
            validBoxes.add(box);
            if (resizedMinSide(box, fullSampleSide, yoloImageSize) >= MIN_LABEL_RESIZED_SIDE_PX) {
                fullBoxes.add(box);
            }
            if (!touchesImageBorder(box, width, height)
                    && resizedMinSide(box, fullSampleSide, yoloImageSize) < CRITICAL_OBJECT_RESIZED_SIDE_PX) {
                criticalBoxes.add(box);
            }
        }
        if (hasBoxWithResizedMinSide(validBoxes, fullSampleSide, yoloImageSize, CRITICAL_OBJECT_RESIZED_SIDE_PX)
                && !fullBoxes.isEmpty()) {
            generated.add(GeneratedSample.full(image, width, height, fullBoxes));
        }

        List<Box> uncovered = new ArrayList<Box>(criticalBoxes);
        while (!uncovered.isEmpty()) {
            CropCandidate best = null;
            for (Box target : uncovered) {
                Rectangle crop = cropAround(target, width, height, yoloImageSize);
                CropCandidate candidate = cropCandidate(crop, validBoxes, uncovered, yoloImageSize);
                if (candidate.coveredCriticalBoxes.isEmpty()) {
                    continue;
                }
                if (best == null || candidate.compareTo(best) > 0) {
                    best = candidate;
                }
            }
            if (best == null) {
                break;
            }
            generated.add(GeneratedSample.crop(image, best.crop, best.labelBoxes));
            removeCovered(uncovered, best.coveredCriticalBoxes);
        }
        stats.ignoredObjects += ignoredValidObjectCount(validBoxes, generated);
        return generated;
    }

    private static List<GeneratedSample> refineDenseGeneratedSamples(List<GeneratedSample> samples, int imageSize) {
        List<GeneratedSample> refined = new ArrayList<GeneratedSample>();
        for (GeneratedSample sample : samples) {
            refineDenseGeneratedSample(sample, Math.max(1, imageSize), refined);
        }
        return refined;
    }

    private static void refineDenseGeneratedSample(GeneratedSample sample, int imageSize, List<GeneratedSample> refined) {
        if (sample.boxes.size() <= MAX_OBJECTS_PER_DENSITY_SAMPLE) {
            refined.add(sample);
            return;
        }
        List<Rectangle> tiles = densityTiles(sample.width, sample.height);
        if (tiles.isEmpty()) {
            refined.add(sample);
            return;
        }
        int before = refined.size();
        for (Rectangle tile : tiles) {
            List<Box> boxes = densityTileBoxes(sample.boxes, tile, imageSize);
            if (!boxes.isEmpty()) {
                refineDenseGeneratedSample(sample.densityTile(tile, boxes), imageSize, refined);
            }
        }
        if (refined.size() == before) {
            refined.add(sample);
        }
    }

    private static List<Rectangle> densityTiles(int width, int height) {
        List<Rectangle> tiles = new ArrayList<Rectangle>();
        List<int[]> xSegments = densitySegments(width);
        List<int[]> ySegments = densitySegments(height);
        if (!xSegments.isEmpty() && !ySegments.isEmpty()) {
            for (int[] y : ySegments) {
                for (int[] x : xSegments) {
                    tiles.add(new Rectangle(x[0], y[0], x[1] - x[0], y[1] - y[0]));
                }
            }
        } else if (!xSegments.isEmpty() && height >= MIN_DENSITY_TILE_SIDE_PX) {
            for (int[] x : xSegments) {
                tiles.add(new Rectangle(x[0], 0, x[1] - x[0], height));
            }
        } else if (!ySegments.isEmpty() && width >= MIN_DENSITY_TILE_SIDE_PX) {
            for (int[] y : ySegments) {
                tiles.add(new Rectangle(0, y[0], width, y[1] - y[0]));
            }
        }
        return tiles;
    }

    private static List<int[]> densitySegments(int size) {
        List<int[]> segments = new ArrayList<int[]>();
        int firstEnd = (int) Math.ceil(size * DENSITY_TILE_FRACTION);
        int secondStart = (int) Math.floor(size * (1.0 - DENSITY_TILE_FRACTION));
        if (firstEnd < MIN_DENSITY_TILE_SIDE_PX || size - secondStart < MIN_DENSITY_TILE_SIDE_PX) {
            return segments;
        }
        segments.add(new int[] {0, firstEnd});
        segments.add(new int[] {secondStart, size});
        return segments;
    }

    private static List<Box> densityTileBoxes(List<Box> boxes, Rectangle tile, int imageSize) {
        List<Box> tileBoxes = new ArrayList<Box>();
        for (Box box : boxes) {
            Box relative = box.relativeTo(tile);
            if (relative.isValid()
                    && resizedMinSide(relative, Math.max(tile.width, tile.height), imageSize)
                            >= MIN_LABEL_RESIZED_SIDE_PX) {
                tileBoxes.add(relative);
            }
        }
        return tileBoxes;
    }

    private static boolean hasBoxWithResizedMinSide(
            List<Box> boxes, int sampleSide, int imageSize, double threshold) {
        for (Box box : boxes) {
            if (box.isValid() && resizedMinSide(box, sampleSide, imageSize) >= threshold) {
                return true;
            }
        }
        return false;
    }

    private static boolean touchesImageBorder(Box box, int width, int height) {
        return box.x1 <= BORDER_OBJECT_MARGIN_PX
                || box.y1 <= BORDER_OBJECT_MARGIN_PX
                || box.x2 >= width - BORDER_OBJECT_MARGIN_PX
                || box.y2 >= height - BORDER_OBJECT_MARGIN_PX;
    }

    private static boolean shouldIgnoreTinyObject(Box box, double imageArea, double tinyObjectAreaReference) {
        return tinyObjectAreaReference >= 0.0
                && box.objectArea() / imageArea < TINY_OBJECT_IMAGE_AREA_RATIO
                && box.objectArea() < tinyObjectAreaReference;
    }

    private static double tinyObjectAreaReference(List<Box> boxes) {
        if (boxes == null || boxes.size() < 2) {
            return -1.0;
        }
        List<Double> areas = new ArrayList<Double>();
        for (Box box : boxes) {
            areas.add(box.objectArea());
        }
        Collections.sort(areas);
        if (areas.size() == 2) {
            return areas.get(1).doubleValue() / TINY_OBJECT_REFERENCE_FACTOR;
        }
        return percentile(areas, 3.0) / TINY_OBJECT_REFERENCE_FACTOR;
    }

    private static double percentile(List<Double> sortedValues, double percentile) {
        if (sortedValues == null || sortedValues.isEmpty()) {
            return Double.NaN;
        }
        if (sortedValues.size() == 1) {
            return sortedValues.get(0).doubleValue();
        }
        double position = Math.max(0.0, Math.min(100.0, percentile)) / 100.0
                * (sortedValues.size() - 1);
        int lower = (int) Math.floor(position);
        int upper = (int) Math.ceil(position);
        if (lower == upper) {
            return sortedValues.get(lower).doubleValue();
        }
        double fraction = position - lower;
        return sortedValues.get(lower).doubleValue() * (1.0 - fraction)
                + sortedValues.get(upper).doubleValue() * fraction;
    }

    private static CropCandidate cropCandidate(
            Rectangle crop, List<Box> boxes, List<Box> uncoveredCriticalBoxes, int imageSize) {
        List<Box> labelBoxes = new ArrayList<Box>();
        for (Box box : boxes) {
            Box relative = box.relativeTo(crop);
            if (!relative.isValid()
                    || resizedMinSide(relative, Math.max(crop.width, crop.height), imageSize)
                            < MIN_LABEL_RESIZED_SIDE_PX) {
                continue;
            }
            if (uncoveredCriticalBoxes.contains(box)) {
                labelBoxes.add(relative);
            } else if (box.areaInside(crop) >= MIN_OBJECT_CROP_OVERLAP_RATIO * box.area()
                    && box.area() < MAX_OBJECT_CROP_AREA_RATIO * crop.width * (double) crop.height) {
                labelBoxes.add(relative);
            }
        }

        List<Box> coveredCriticalBoxes = new ArrayList<Box>();
        int sampleSide = Math.max(crop.width, crop.height);
        for (Box box : uncoveredCriticalBoxes) {
            if (box.fullyInside(crop)
                    && resizedMinSide(box, sampleSide, imageSize) >= CRITICAL_OBJECT_RESIZED_SIDE_PX) {
                coveredCriticalBoxes.add(box);
            }
        }
        return new CropCandidate(crop, labelBoxes, coveredCriticalBoxes);
    }

    private static void removeCovered(List<Box> uncovered, List<Box> covered) {
        Set<Integer> coveredIndices = new HashSet<Integer>();
        for (Box box : covered) {
            coveredIndices.add(box.objectIndex);
        }
        for (Iterator<Box> iterator = uncovered.iterator(); iterator.hasNext();) {
            if (coveredIndices.contains(iterator.next().objectIndex)) {
                iterator.remove();
            }
        }
    }

    private static double resizedMinSide(Box box, int sampleSide, int imageSize) {
        if (sampleSide <= 0) {
            return 0.0;
        }
        return Math.min(box.width(), box.height()) * imageSize / sampleSide;
    }

    private static Rectangle cropAround(
            Box box,
            int imageWidth,
            int imageHeight,
            int imageSize
    ) {
        double minSide = Math.max(1.0, Math.min(box.width(), box.height()));
        int side = (int) Math.ceil(minSide * imageSize / PREFERRED_CROP_RESIZED_SIDE_PX);
        side = Math.max(side, MIN_RESOLUTION_AWARE_CROP_SIDE_PX);
        side = Math.max(side, (int) Math.ceil(Math.max(box.width(), box.height())));
        side = Math.max(1, Math.min(side, Math.min(imageWidth, imageHeight)));
        int cropW = side;
        int cropH = side;
        int x = centeredCropStart((box.x1 + box.x2) / 2.0, cropW, imageWidth);
        int y = centeredCropStart((box.y1 + box.y2) / 2.0, cropH, imageHeight);
        return new Rectangle(x, y, cropW, cropH);
    }

    private static int centeredCropStart(double center, int cropSize, int imageSize) {
        int max = Math.max(0, imageSize - cropSize);
        int start = (int) Math.round(center - cropSize / 2.0);
        return Math.max(0, Math.min(max, start));
    }

    private static void writeSamples(List<GeneratedSample> samples, File imageDir, File labelDir,
            Consumer<String> logConsumer, String splitName, Map<String, Map<String, Object>> references)
            throws IOException {
        int index = 0;
        File cachedSource = null;
        BufferedImage cachedImage = null;
        int total = samples == null ? 0 : samples.size();
        int every = progressInterval(total);
        for (GeneratedSample sample : samples) {
            String stem = safeFileName(removeExtension(sample.sourceImage.getName())) + "_" + String.format("%05d", index++);
            File imageOut;
            if (needsRuntimeReader(sample.sourceImage)) {
                imageOut = new File(imageDir, stem + extensionOrDefault(sample.sourceImage, ".npy"));
                reference(references, imageOut, sample.sourceImage, sample.crop, sample.width, sample.height);
            } else if (sample.crop == null) {
                imageOut = new File(imageDir, stem + extensionOrDefault(sample.sourceImage, ".png"));
                linkOrCopy(sample.sourceImage.toPath(), imageOut.toPath());
            } else {
                imageOut = new File(imageDir, stem + ".png");
                if (!sample.sourceImage.equals(cachedSource)) {
                    cachedImage = ImageIO.read(sample.sourceImage);
                    cachedSource = sample.sourceImage;
                }
                writeCrop(sample.sourceImage, cachedImage, sample.crop, imageOut);
            }
            writeLabel(new File(labelDir, stem + ".txt"), sample.boxes, sample.width, sample.height);
            if (index == total || index % every == 0) {
                log(logConsumer, "Wrote " + index + "/" + total + " " + splitName + " YOLO sample(s).");
            }
        }
    }

    private static int progressInterval(int total) {
        return Math.max(1, total / 20);
    }

    private static int ignoredValidObjectCount(List<Box> sourceBoxes, List<GeneratedSample> generated) {
        Set<Integer> labeled = new HashSet<Integer>();
        for (GeneratedSample sample : generated) {
            for (Box box : sample.boxes) {
                labeled.add(box.objectIndex);
            }
        }
        int ignored = 0;
        for (Box box : sourceBoxes) {
            if (!labeled.contains(box.objectIndex)) {
                ignored++;
            }
        }
        return ignored;
    }

    private static Map<String, Object> logYoloDatasetSummary(Consumer<String> logConsumer, String source,
            File yaml, List<YoloSample> trainSamples, List<YoloSample> valSamples,
            int skippedTrainImages, int skippedValImages, int cropCount, int denseTileCount) throws IOException {
        int trainLabels = labelFileCount(trainSamples);
        int valLabels = labelFileCount(valSamples);
        int trainObjects = yoloObjectCount(trainSamples);
        int valObjects = yoloObjectCount(valSamples);
        log(logConsumer, "Dataset source: " + source + ".");
        log(logConsumer, "Final dataset YAML path: " + yaml.getAbsolutePath());
        log(logConsumer, "Training split: images=" + trainSamples.size()
                + ", label_files=" + trainLabels
                + ", objects=" + trainObjects
                + ", skipped_images=" + skippedTrainImages + ".");
        log(logConsumer, "Validation split: images=" + valSamples.size()
                + ", label_files=" + valLabels
                + ", objects=" + valObjects
                + ", skipped_images=" + skippedValImages + ".");
        log(logConsumer, "Generated samples: crops=" + cropCount
                + ", dense_tiles=" + denseTileCount
                + ", ignored_objects=0.");
        return summaryMap(source, source.startsWith("reused"), trainSamples.size(), valSamples.size(),
                trainLabels, valLabels, trainObjects, valObjects,
                skippedTrainImages + skippedValImages, 0, cropCount, denseTileCount);
    }

    private static Map<String, Object> logGeneratedDatasetSummary(Consumer<String> logConsumer, File yaml,
            List<GeneratedSample> trainGenerated, List<GeneratedSample> valGenerated,
            GenerationStats trainStats, GenerationStats valStats) {
        int ignoredObjects = trainStats.ignoredObjects + valStats.ignoredObjects;
        log(logConsumer, "Dataset source: generated from instance masks.");
        log(logConsumer, "Final dataset YAML path: " + yaml.getAbsolutePath());
        log(logConsumer, "Training split: source_images=" + distinctSourceImageCount(trainGenerated)
                + ", yolo_samples=" + trainGenerated.size()
                + ", objects=" + generatedObjectCount(trainGenerated)
                + ", skipped_images=" + trainStats.skippedImages
                + ", crops=" + generatedCropCount(trainGenerated)
                + ", dense_tiles=" + generatedDensityTileCount(trainGenerated) + ".");
        log(logConsumer, "Validation split: source_images=" + distinctSourceImageCount(valGenerated)
                + ", yolo_samples=" + valGenerated.size()
                + ", objects=" + generatedObjectCount(valGenerated)
                + ", skipped_images=" + valStats.skippedImages
                + ", crops=" + generatedCropCount(valGenerated)
                + ", dense_tiles=" + generatedDensityTileCount(valGenerated) + ".");
        log(logConsumer, "Ignored objects during mask conversion: " + ignoredObjects + ".");
        return summaryMap("generated from instance masks", false,
                trainGenerated.size(), valGenerated.size(), trainGenerated.size(), valGenerated.size(),
                generatedObjectCount(trainGenerated), generatedObjectCount(valGenerated),
                trainStats.skippedImages + valStats.skippedImages, ignoredObjects,
                generatedCropCount(trainGenerated) + generatedCropCount(valGenerated),
                generatedDensityTileCount(trainGenerated) + generatedDensityTileCount(valGenerated));
    }

    private static Map<String, Object> summaryMap(String source, boolean reused,
            int trainImages, int valImages, int trainLabels, int valLabels,
            int trainObjects, int valObjects, int skippedImages, int ignoredObjects,
            int crops, int denseTiles) {
        Map<String, Object> summary = new LinkedHashMap<String, Object>();
        summary.put("source", source);
        summary.put("reused", Boolean.valueOf(reused));
        summary.put("train_images", Integer.valueOf(trainImages));
        summary.put("validation_images", Integer.valueOf(valImages));
        summary.put("train_label_files", Integer.valueOf(trainLabels));
        summary.put("validation_label_files", Integer.valueOf(valLabels));
        summary.put("train_objects", Integer.valueOf(trainObjects));
        summary.put("validation_objects", Integer.valueOf(valObjects));
        summary.put("skipped_images", Integer.valueOf(skippedImages));
        summary.put("ignored_objects", Integer.valueOf(ignoredObjects));
        summary.put("generated_crops", Integer.valueOf(crops));
        summary.put("generated_dense_tiles", Integer.valueOf(denseTiles));
        return summary;
    }

    private static int skippedImageCount(SplitData split) throws IOException {
        if (split == null || split.imageRoot == null || !split.imageRoot.isDirectory()) {
            return 0;
        }
        return Math.max(0, collectImages(split.imageRoot).size() - split.samples.size());
    }

    private static int labelFileCount(List<YoloSample> samples) {
        int count = 0;
        for (YoloSample sample : samples) {
            if (sample.label != null && sample.label.isFile()) {
                count++;
            }
        }
        return count;
    }

    private static int yoloObjectCount(List<YoloSample> samples) throws IOException {
        int count = 0;
        for (YoloSample sample : samples) {
            count += labelRowCount(sample.label);
        }
        return count;
    }

    private static int labelRowCount(File label) throws IOException {
        if (label == null || !label.isFile()) {
            return 0;
        }
        int count = 0;
        try (BufferedReader reader = Files.newBufferedReader(label.toPath(), StandardCharsets.UTF_8)) {
            String line;
            while ((line = reader.readLine()) != null) {
                String clean = line.trim();
                if (clean.isEmpty() || clean.startsWith("#")) {
                    continue;
                }
                if (clean.split("\\s+").length >= 5) {
                    count++;
                }
            }
        }
        return count;
    }

    private static int generatedObjectCount(List<GeneratedSample> samples) {
        int count = 0;
        for (GeneratedSample sample : samples) {
            count += sample.boxes.size();
        }
        return count;
    }

    private static int generatedCropCount(List<GeneratedSample> samples) {
        int count = 0;
        for (GeneratedSample sample : samples) {
            if (sample.crop != null && !sample.densityTile) {
                count++;
            }
        }
        return count;
    }

    private static int generatedDensityTileCount(List<GeneratedSample> samples) {
        int count = 0;
        for (GeneratedSample sample : samples) {
            if (sample.densityTile) {
                count++;
            }
        }
        return count;
    }

    private static int distinctSourceImageCount(List<GeneratedSample> samples) {
        Set<String> images = new HashSet<String>();
        for (GeneratedSample sample : samples) {
            images.add(sample.sourceImage.getAbsolutePath());
        }
        return images.size();
    }

    private static void writeCrop(File source, BufferedImage image, Rectangle crop, File output) throws IOException {
        if (image == null) {
            throw new IOException("Could not read image for crop: " + source);
        }
        BufferedImage cropped = image.getSubimage(crop.x, crop.y, crop.width, crop.height);
        Files.createDirectories(output.getParentFile().toPath());
        if (!ImageIO.write(cropped, "png", output)) {
            throw new IOException("Could not write cropped image: " + output);
        }
    }

    private static void writeLabel(File label, List<Box> boxes, int imageWidth, int imageHeight) throws IOException {
        Files.createDirectories(label.getParentFile().toPath());
        DecimalFormat df = new DecimalFormat("0.########", DecimalFormatSymbols.getInstance(Locale.US));
        try (BufferedWriter writer = Files.newBufferedWriter(label.toPath(), StandardCharsets.UTF_8)) {
            for (Box box : boxes) {
                Box clean = box.clamped(imageWidth, imageHeight);
                if (!clean.isValid()) {
                    continue;
                }
                double cx = ((clean.x1 + clean.x2) / 2.0) / imageWidth;
                double cy = ((clean.y1 + clean.y2) / 2.0) / imageHeight;
                double w = clean.width() / imageWidth;
                double h = clean.height() / imageHeight;
                writer.write(clean.classId + " " + df.format(cx) + " " + df.format(cy)
                        + " " + df.format(w) + " " + df.format(h));
                writer.newLine();
            }
        }
    }

    private static void linkOrCopy(Path source, Path target) throws IOException {
        Files.createDirectories(target.getParent());
        try {
            Files.createSymbolicLink(target, source.toAbsolutePath());
            return;
        } catch (UnsupportedOperationException | SecurityException | IOException e) {
            // Fall through to hard link/copy. Symlinks are not always available, especially on Windows.
        }
        try {
            Files.createLink(target, source.toAbsolutePath());
            return;
        } catch (UnsupportedOperationException | SecurityException | IOException e) {
            // Fall through to copy.
        }
        try {
            Files.copy(source, target, StandardCopyOption.REPLACE_EXISTING);
        } catch (FileAlreadyExistsException e) {
            Files.delete(target);
            Files.copy(source, target);
        }
    }

    private static List<MaskSample> findMaskSamples(File root, String splitName) throws IOException {
        File splitDir = new File(root, splitName);
        for (SplitLayout layout : candidateMaskLayouts(root, splitName)) {
            List<MaskPair> pairs = findMaskPairs(layout.imageRoot, layout.labelRoot);
            if (!pairs.isEmpty()) {
                return readMaskSamples(pairs);
            }
        }
        if (!splitDir.isDirectory()) {
            return Collections.emptyList();
        }
        List<MaskPair> pairs = findMaskPairs(splitDir);
        return readMaskSamples(pairs);
    }

    private static List<SplitLayout> candidateMaskLayouts(File root, String splitName) {
        List<SplitLayout> layouts = new ArrayList<SplitLayout>();
        if (splitName == null || splitName.isEmpty()) {
            layouts.add(new SplitLayout(new File(root, "images"), new File(root, "labels")));
            return layouts;
        }
        layouts.add(new SplitLayout(new File(root, "images/" + splitName), new File(root, "labels/" + splitName)));
        layouts.add(new SplitLayout(new File(root, splitName + "/images"), new File(root, splitName + "/labels")));
        layouts.add(new SplitLayout(new File(root, splitName), new File(root, "labels/" + splitName)));
        layouts.add(new SplitLayout(new File(root, splitName), new File(root, splitName + "/labels")));
        return layouts;
    }

    private static List<MaskSample> readMaskSamples(List<MaskPair> pairs) throws IOException {
        List<MaskSample> samples = new ArrayList<MaskSample>();
        for (MaskPair pair : pairs) {
            MaskSample sample = readMaskSample(pair.image, pair.mask);
            if (sample != null && !sample.boxes.isEmpty()) {
                samples.add(sample);
            }
        }
        return samples;
    }

    private static List<MaskPair> findMaskPairs(File splitDir) throws IOException {
        List<File> files = collectImages(splitDir);
        Map<String, File> images = new HashMap<String, File>();
        Map<String, File> masks = new HashMap<String, File>();
        for (File file : files) {
            if (!file.getParentFile().equals(splitDir)) continue;
            String stem = removeExtension(file.getName());
            String core = maskCore(stem);
            if (core == null) {
                images.put(normalizeImageCore(stem), file);
            } else {
                masks.put(core, file);
            }
        }
        List<MaskPair> pairs = new ArrayList<MaskPair>();
        for (Map.Entry<String, File> entry : masks.entrySet()) {
            File image = images.get(entry.getKey());
            if (image != null) {
                pairs.add(new MaskPair(image, entry.getValue()));
            }
        }
        Collections.sort(pairs, Comparator.comparing(pair -> pair.image.getAbsolutePath()));
        return pairs;
    }

    private static List<MaskPair> findMaskPairs(File imageRoot, File maskRoot) throws IOException {
        if (imageRoot == null || maskRoot == null || !imageRoot.isDirectory() || !maskRoot.isDirectory()) {
            return Collections.emptyList();
        }
        Map<String, File> images = new HashMap<String, File>();
        for (File file : collectImages(imageRoot)) {
            images.put(normalizeImageCore(relativeStem(imageRoot, file)), file);
        }
        Map<String, File> masks = new HashMap<String, File>();
        for (File file : collectImages(maskRoot)) {
            String stem = relativeStem(maskRoot, file);
            String core = maskCore(stem);
            masks.put(core == null ? stem : core, file);
        }
        List<MaskPair> pairs = new ArrayList<MaskPair>();
        for (Map.Entry<String, File> entry : masks.entrySet()) {
            File image = images.get(entry.getKey());
            if (image != null) {
                pairs.add(new MaskPair(image, entry.getValue()));
            }
        }
        Collections.sort(pairs, Comparator.comparing(pair -> pair.image.getAbsolutePath()));
        return pairs;
    }

    private static String relativeStem(File root, File file) {
        Path rel = root.toPath().toAbsolutePath().relativize(file.toPath().toAbsolutePath());
        return removeExtension(rel.toString()).replace(File.separatorChar, '/');
    }

    private static String normalizeImageCore(String stem) {
        for (String suffix : IMAGE_SUFFIXES) {
            if (stem.endsWith(suffix)) {
                return stem.substring(0, stem.length() - suffix.length());
            }
        }
        return stem;
    }

    private static String maskCore(String stem) {
        for (String suffix : MASK_SUFFIXES) {
            if (stem.endsWith(suffix)) {
                return stem.substring(0, stem.length() - suffix.length());
            }
        }
        return null;
    }

    private static MaskSample readMaskSample(File imageFile, File maskFile) throws IOException {
        ImageSize size = readImageSize(imageFile);
        try (NpyImageFile numpy = NpyImageFile.isNpy(maskFile) ? new NpyImageFile(maskFile) : null) {
            BufferedImage mask = numpy == null ? ImageIO.read(maskFile) : null;
            if (size == null || numpy == null && mask == null) throw invalidMask(maskFile, "Cannot read image/mask pair");
            if (numpy != null) numpy.resolve(size.width, size.height);
            Raster raster = mask == null ? null : mask.getRaster();
            if (mask != null && (mask.getWidth() != size.width || mask.getHeight() != size.height))
                throw invalidMask(maskFile, "Image and mask sizes differ");
            Map<Integer, int[]> bounds = new HashMap<Integer, int[]>();
            Map<Integer, Integer> pixelAreas = new HashMap<Integer, Integer>();
            int width = size.width;
            int height = size.height;
            for (int y = 0; y < height; y++) {
                for (int x = 0; x < width; x++) {
                    double raw = numpy == null ? raster.getSampleDouble(x, y, 0) : numpy.value(x, y, 0);
                    if (!Double.isFinite(raw) || raw != Math.rint(raw) || raw < 0 || raw > Integer.MAX_VALUE)
                        throw invalidMask(maskFile, "Masks must contain nonnegative integer instance IDs fitting int32");
                    int value = (int) raw;
                    if (value <= 0) continue;
                    pixelAreas.put(value, pixelAreas.getOrDefault(value, 0) + 1);
                    int[] b = bounds.get(value);
                    if (b == null) {
                        b = new int[] {x, y, x, y};
                        bounds.put(value, b);
                    } else {
                        b[0] = Math.min(b[0], x);
                        b[1] = Math.min(b[1], y);
                        b[2] = Math.max(b[2], x);
                        b[3] = Math.max(b[3], y);
                    }
                }
            }
            List<Box> boxes = new ArrayList<Box>();
            List<Integer> maskIds = new ArrayList<>();
            int objectIndex = 0;
            for (Map.Entry<Integer, int[]> entry : bounds.entrySet()) {
                int[] b = entry.getValue();
                int pixelArea = pixelAreas.getOrDefault(entry.getKey(), 0);
                Box box = new Box(0, b[0], b[1], b[2] + 1.0, b[3] + 1.0, objectIndex++, pixelArea);
                if (box.isValid()) {
                    boxes.add(box);
                    maskIds.add(entry.getKey());
                }
            }
            MaskSample sample = new MaskSample(imageFile, maskFile, size.width, size.height, boxes);
            sample.maskIds = maskIds;
            return sample;
        } catch (IOException e) {
            if (String.valueOf(e.getMessage()).contains(NpyImageFile.DOCUMENTATION_URL)) throw e;
            throw invalidMask(maskFile, "Cannot read mask: " + e.getMessage());
        }
    }

    private static IOException invalidMask(File file, String message) {
        return new IOException(message + ": " + file.getAbsolutePath() + ". See " + NpyImageFile.DOCUMENTATION_URL);
    }

    private static List<File> collectImages(File root) throws IOException {
        if (root == null || !root.isDirectory()) {
            return Collections.emptyList();
        }
        List<File> images = new ArrayList<File>();
        try (Stream<Path> stream = Files.walk(root.toPath())) {
            stream.filter(Files::isRegularFile)
                    .map(Path::toFile)
                    .filter(YoloDatasetPreparer::isImage)
                    .forEach(images::add);
        }
        for (String path : readReferences(root).keySet()) {
            File image = new File(path);
            if (image.toPath().startsWith(root.toPath().toAbsolutePath()) && !images.contains(image)) images.add(image);
        }
        Set<String> ordinary = new HashSet<>();
        for (File image : images) if (!NpyImageFile.isNpy(image)) ordinary.add(removeExtension(image.getAbsolutePath()));
        images.removeIf(image -> NpyImageFile.isNpy(image) && ordinary.contains(removeExtension(image.getAbsolutePath())));
        Collections.sort(images, Comparator.comparing(File::getAbsolutePath));
        return images;
    }

    private static ImageSize readImageSize(File imageFile) throws IOException {
        if (!imageFile.isFile()) {
            Map<String, Object> reference = readReferences(imageFile.getParentFile()).get(imageFile.getAbsolutePath());
            if (reference != null) return new ImageSize(((Number) reference.get("width")).intValue(), ((Number) reference.get("height")).intValue());
        }
        if (NpyImageFile.isNpy(imageFile)) {
            try (NpyImageFile numpy = new NpyImageFile(imageFile)) {
                numpy.resolve(0, 0);
                if (numpy.channels() != 1 && numpy.channels() != 3)
                    throw invalidMask(imageFile, "YOLO images require one or three channels");
                return new ImageSize(numpy.width(), numpy.height());
            }
        }
        try (ImageInputStream input = ImageIO.createImageInputStream(imageFile)) {
            if (input == null) {
                return null;
            }
            Iterator<ImageReader> readers = ImageIO.getImageReaders(input);
            if (!readers.hasNext()) {
                return null;
            }
            ImageReader reader = readers.next();
            try {
                reader.setInput(input);
                return new ImageSize(reader.getWidth(0), reader.getHeight(0));
            } finally {
                reader.dispose();
            }
        }
    }

    private static boolean needsRuntimeReader(File image) throws IOException {
        if (NpyImageFile.isNpy(image) || !image.isFile()) return true;
        try (ImageInputStream input = ImageIO.createImageInputStream(image)) {
            if (input == null) return false;
            Iterator<ImageReader> readers = ImageIO.getImageReaders(input);
            if (!readers.hasNext()) return false;
            ImageReader reader = readers.next();
            try {
                reader.setInput(input);
                javax.imageio.ImageTypeSpecifier type = reader.getRawImageType(0);
                if (type == null) return false;
                int dtype = type.getSampleModel().getDataType();
                return dtype == java.awt.image.DataBuffer.TYPE_FLOAT || dtype == java.awt.image.DataBuffer.TYPE_DOUBLE;
            } finally { reader.dispose(); }
        }
    }

    private static void reference(Map<String, Map<String, Object>> entries, File target, File source,
            Rectangle crop, int width, int height) throws IOException {
        Map<String, Object> entry = new LinkedHashMap<>();
        Map<String, Object> existing = source.isFile() ? null : readReferences(source.getParentFile()).get(source.getAbsolutePath());
        entry.put("source", existing == null ? source.getAbsolutePath() : existing.get("source"));
        entry.put("width", width);
        entry.put("height", height);
        if (existing != null && existing.get("crop") instanceof List) {
            List<?> parent = (List<?>) existing.get("crop");
            int x = ((Number) parent.get(0)).intValue(), y = ((Number) parent.get(1)).intValue();
            crop = crop == null ? new Rectangle(x, y, width, height)
                    : new Rectangle(x + crop.x, y + crop.y, crop.width, crop.height);
        }
        if (crop != null) entry.put("crop", new int[] {crop.x, crop.y, crop.width, crop.height});
        entries.put(target.getAbsolutePath(), entry);
    }

    private static void writeReferences(File root, Map<String, Map<String, Object>> entries) throws IOException {
        if (!entries.isEmpty()) try (java.io.Writer writer = Files.newBufferedWriter(new File(root, SAMPLES_MANIFEST).toPath(), StandardCharsets.UTF_8)) {
                new Gson().toJson(entries, writer);
            }
    }

    private static Map<String, Map<String, Object>> readReferences(File directory) throws IOException {
        for (File parent = directory; parent != null; parent = parent.getParentFile()) {
            File manifest = new File(parent, SAMPLES_MANIFEST);
            if (manifest.isFile()) try (java.io.Reader reader = Files.newBufferedReader(manifest.toPath(), StandardCharsets.UTF_8)) {
                    return new Gson().fromJson(reader, new TypeToken<Map<String, Map<String, Object>>>() {}.getType());
                }
        }
        return Collections.emptyMap();
    }

    private static File createUniqueGeneratedRoot(String sourceName, String modelName, String modelsDir)
            throws IOException {
        File models = modelsDir == null ? new File("models") : new File(modelsDir);
        File softwareRoot = models.getParentFile() == null ? new File(".") : models.getParentFile();
        File datasetsRoot = new File(softwareRoot, "datasets");
        Files.createDirectories(datasetsRoot.toPath());
        String baseName = safeFileName(sourceName) + "-" + safeFileName(modelName);
        File root = new File(datasetsRoot, baseName);
        int suffix = 1;
        while (root.exists()) {
            root = new File(datasetsRoot, baseName + "-" + suffix++);
        }
        Files.createDirectories(root.toPath());
        return root;
    }

    private static void writeYaml(File yaml, File root, String trainPath, String valPath, List<String> names)
            throws IOException {
        Files.createDirectories(yaml.getParentFile().toPath());
        List<String> safeNames = names == null || names.isEmpty() ? Collections.singletonList(DEFAULT_CLASS_NAME) : names;
        try (BufferedWriter writer = Files.newBufferedWriter(yaml.toPath(), StandardCharsets.UTF_8)) {
            writer.write("path: " + root.getAbsolutePath());
            writer.newLine();
            writer.write("train: " + trainPath.replace(File.separatorChar, '/'));
            writer.newLine();
            writer.write("val: " + valPath.replace(File.separatorChar, '/'));
            writer.newLine();
            writer.write("names:");
            writer.newLine();
            for (int i = 0; i < safeNames.size(); i++) {
                writer.write("  " + i + ": " + safeYamlValue(safeNames.get(i)));
                writer.newLine();
            }
        }
    }

    @SafeVarargs
    private static <T> T firstNonNull(T... values) {
        for (T value : values) {
            if (value != null) {
                return value;
            }
        }
        return null;
    }

    @SafeVarargs
    private static <T> List<T> firstNonEmpty(List<T>... lists) {
        for (List<T> list : lists) {
            if (list != null && !list.isEmpty()) {
                return list;
            }
        }
        return Collections.emptyList();
    }

    @SafeVarargs
    private static List<String> inferNamesFromLabelFiles(List<YoloSample>... sampleLists) {
        int maxClass = -1;
        for (List<YoloSample> samples : sampleLists) {
            if (samples == null) {
                continue;
            }
            for (YoloSample sample : samples) {
                maxClass = Math.max(maxClass, maxClassId(sample.label));
            }
        }
        if (maxClass < 0) {
            return Collections.singletonList(DEFAULT_CLASS_NAME);
        }
        List<String> names = new ArrayList<String>();
        for (int i = 0; i <= maxClass; i++) {
            names.add("class_" + i);
        }
        return names;
    }

    private static int maxClassId(File labelFile) {
        if (labelFile == null || !labelFile.isFile()) {
            return -1;
        }
        int maxClass = -1;
        try (BufferedReader reader = Files.newBufferedReader(labelFile.toPath(), StandardCharsets.UTF_8)) {
            String line;
            while ((line = reader.readLine()) != null) {
                String clean = line.trim();
                if (clean.isEmpty() || clean.startsWith("#")) {
                    continue;
                }
                String[] parts = clean.split("\\s+");
                if (parts.length == 0) {
                    continue;
                }
                try {
                    maxClass = Math.max(maxClass, Integer.parseInt(parts[0]));
                } catch (NumberFormatException e) {
                    // Ignore malformed label rows.
                }
            }
        } catch (IOException e) {
            return maxClass;
        }
        return maxClass;
    }

    private static String pathRelativeTo(File root, File child) {
        try {
            return root.toPath().toAbsolutePath().relativize(child.toPath().toAbsolutePath()).toString();
        } catch (Exception e) {
            return child.getAbsolutePath();
        }
    }

    private static String safeYamlValue(String value) {
        if (value == null || value.trim().isEmpty()) {
            return DEFAULT_CLASS_NAME;
        }
        String clean = value.trim().replace("'", "''");
        return "'" + clean + "'";
    }

    private static String safeFileName(String name) {
        String clean = name == null ? "" : name.trim();
        if (clean.toLowerCase(Locale.ROOT).endsWith(YoloModelRegistry.YOLO_WEIGHTS_EXTENSION)) {
            clean = clean.substring(0, clean.length() - YoloModelRegistry.YOLO_WEIGHTS_EXTENSION.length());
        }
        clean = clean.replaceAll("[^A-Za-z0-9._-]+", "_");
        clean = clean.replaceAll("_+", "_");
        if (clean.isEmpty() || ".".equals(clean) || "..".equals(clean)) {
            return "dataset";
        }
        return clean;
    }

    private static boolean isYaml(File file) {
        String name = file.getName().toLowerCase(Locale.ROOT);
        return file.isFile() && (name.endsWith(".yaml") || name.endsWith(".yml"));
    }

    private static boolean isImage(File file) {
        String name = file.getName().toLowerCase(Locale.ROOT);
        for (String ext : IMAGE_EXTENSIONS) {
            if (name.endsWith(ext)) {
                return true;
            }
        }
        return false;
    }

    private static String extensionOrDefault(File file, String defaultExtension) {
        String name = file.getName();
        int dot = name.lastIndexOf('.');
        return dot < 0 ? defaultExtension : name.substring(dot);
    }

    private static String removeExtension(String name) {
        int dot = name.lastIndexOf('.');
        return dot < 0 ? name : name.substring(0, dot);
    }

    private static String replaceExtension(String path, String extension) {
        int dot = path.lastIndexOf('.');
        return (dot < 0 ? path : path.substring(0, dot)) + extension;
    }

    private static void log(Consumer<String> logConsumer, String message) {
        if (logConsumer != null) {
            logConsumer.accept(message);
        }
    }

    private static final class YamlDataset {
        private final File yaml;
        private final LinkedHashMap<String, String> keys;
        private final SplitData train;
        private final SplitData val;
        private final List<String> names;

        private YamlDataset(File yaml, LinkedHashMap<String, String> keys,
                SplitData train, SplitData val, List<String> names) {
            this.yaml = yaml;
            this.keys = keys;
            this.train = train;
            this.val = val;
            this.names = names;
        }

        private boolean hasTrainAndVal() {
            return train != null && !train.samples.isEmpty() && val != null && !val.samples.isEmpty();
        }

        private boolean hasTrainOnly() {
            return train != null && !train.samples.isEmpty() && (val == null || val.samples.isEmpty());
        }

        private List<String> namesOrInferred() {
            return names == null || names.isEmpty() ? inferNamesFromLabelFiles(train.samples) : names;
        }

        private String sourceName() {
            File parent = yaml.getParentFile();
            if (parent != null && parent.getName() != null && !parent.getName().trim().isEmpty()) {
                return parent.getName();
            }
            String value = keys.get("path");
            return value == null || value.trim().isEmpty() ? removeExtension(yaml.getName()) : new File(value).getName();
        }
    }

    private static final class SplitData {
        private final File imageRoot;
        private final List<YoloSample> samples;

        private SplitData(String name, File imageRoot, File labelRoot, List<YoloSample> samples) {
            this.imageRoot = imageRoot;
            this.samples = samples;
        }
    }

    private static final class SplitLayout {
        private final File imageRoot;
        private final File labelRoot;

        private SplitLayout(File imageRoot, File labelRoot) {
            this.imageRoot = imageRoot;
            this.labelRoot = labelRoot;
        }
    }

    private static final class YoloSample {
        private final File image;
        private final File label;

        private YoloSample(File image, File label, int width, int height, List<Box> boxes) {
            this.image = image;
            this.label = label;
        }
    }

    private static final class MaskPair {
        private final File image;
        private final File mask;

        private MaskPair(File image, File mask) {
            this.image = image;
            this.mask = mask;
        }
    }

    private static final class MaskSample {
        private RoiAnnotations rois;
        private Path geometry;
        private List<Integer> maskIds;
        private final File image;
        private final int width;
        private final int height;
        private final List<Box> boxes;

        private final File mask;

        private MaskSample(File image, File mask, int width, int height, List<Box> boxes) {
            this.image = image;
            this.mask = mask;
            this.width = width;
            this.height = height;
            this.boxes = boxes;
        }
    }

    private static final class GeneratedSample {
        private final File sourceImage;
        private final Rectangle crop;
        private final int width;
        private final int height;
        private final List<Box> boxes;
        private final boolean densityTile;

        private GeneratedSample(File sourceImage, Rectangle crop, int width, int height,
                List<Box> boxes, boolean densityTile) {
            this.sourceImage = sourceImage;
            this.crop = crop;
            this.width = width;
            this.height = height;
            this.boxes = boxes;
            this.densityTile = densityTile;
        }

        private static GeneratedSample full(File sourceImage, int width, int height, List<Box> boxes) {
            return new GeneratedSample(sourceImage, null, width, height, new ArrayList<Box>(boxes), false);
        }

        private static GeneratedSample crop(File sourceImage, Rectangle crop, List<Box> boxes) {
            return new GeneratedSample(sourceImage, crop, crop.width, crop.height, new ArrayList<Box>(boxes), false);
        }

        private GeneratedSample densityTile(Rectangle tile, List<Box> boxes) {
            Rectangle sourceCrop = crop == null
                    ? new Rectangle(tile)
                    : new Rectangle(crop.x + tile.x, crop.y + tile.y, tile.width, tile.height);
            return new GeneratedSample(sourceImage, sourceCrop, sourceCrop.width, sourceCrop.height,
                    new ArrayList<Box>(boxes), true);
        }
    }

    private static final class GenerationStats {
        private int sourceImages;
        private int skippedImages;
        private int ignoredObjects;
    }

    private static final class CropCandidate implements Comparable<CropCandidate> {
        private final Rectangle crop;
        private final List<Box> labelBoxes;
        private final List<Box> coveredCriticalBoxes;

        private CropCandidate(Rectangle crop, List<Box> labelBoxes, List<Box> coveredCriticalBoxes) {
            this.crop = crop;
            this.labelBoxes = labelBoxes;
            this.coveredCriticalBoxes = coveredCriticalBoxes;
        }

        @Override
        public int compareTo(CropCandidate other) {
            int covered = Integer.compare(coveredCriticalBoxes.size(), other.coveredCriticalBoxes.size());
            if (covered != 0) {
                return covered;
            }
            int labels = Integer.compare(labelBoxes.size(), other.labelBoxes.size());
            if (labels != 0) {
                return labels;
            }
            return Integer.compare(Math.max(other.crop.width, other.crop.height), Math.max(crop.width, crop.height));
        }
    }

    private static final class Box {
        private final int classId;
        private final double x1;
        private final double y1;
        private final double x2;
        private final double y2;
        private final int objectIndex;
        private final int objectArea;

        private Box(int classId, double x1, double y1, double x2, double y2, int objectIndex) {
            this(classId, x1, y1, x2, y2, objectIndex, -1);
        }

        private Box(int classId, double x1, double y1, double x2, double y2, int objectIndex, int objectArea) {
            this.classId = classId;
            this.x1 = x1;
            this.y1 = y1;
            this.x2 = x2;
            this.y2 = y2;
            this.objectIndex = objectIndex;
            this.objectArea = objectArea;
        }

        private double width() {
            return Math.max(0.0, x2 - x1);
        }

        private double height() {
            return Math.max(0.0, y2 - y1);
        }

        private double area() {
            return width() * height();
        }

        private double objectArea() {
            return objectArea > 0 ? objectArea : area();
        }

        private boolean isValid() {
            return width() > 0.0 && height() > 0.0;
        }

        private boolean fullyInside(Rectangle rectangle) {
            return x1 >= rectangle.x && y1 >= rectangle.y
                    && x2 <= rectangle.x + rectangle.width
                    && y2 <= rectangle.y + rectangle.height;
        }

        private double areaInside(Rectangle rectangle) {
            double overlapX1 = Math.max(x1, rectangle.x);
            double overlapY1 = Math.max(y1, rectangle.y);
            double overlapX2 = Math.min(x2, rectangle.x + rectangle.width);
            double overlapY2 = Math.min(y2, rectangle.y + rectangle.height);
            double overlapWidth = Math.max(0.0, overlapX2 - overlapX1);
            double overlapHeight = Math.max(0.0, overlapY2 - overlapY1);
            return overlapWidth * overlapHeight;
        }

        private Box relativeTo(Rectangle rectangle) {
            return new Box(classId, x1 - rectangle.x, y1 - rectangle.y,
                    x2 - rectangle.x, y2 - rectangle.y, objectIndex, objectArea)
                    .clamped(rectangle.width, rectangle.height);
        }

        private Box clamped(int width, int height) {
            return new Box(classId,
                    Math.max(0.0, Math.min(width, x1)),
                    Math.max(0.0, Math.min(height, y1)),
                    Math.max(0.0, Math.min(width, x2)),
                    Math.max(0.0, Math.min(height, y2)),
                    objectIndex,
                    objectArea);
        }
    }

    private static final class ImageSize {
        private final int width;
        private final int height;

        private ImageSize(int width, int height) {
            this.width = width;
            this.height = height;
        }
    }
}
