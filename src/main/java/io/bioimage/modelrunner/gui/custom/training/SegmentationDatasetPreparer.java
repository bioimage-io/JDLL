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
package io.bioimage.modelrunner.gui.custom.training;

import java.awt.image.BufferedImage;
import java.awt.image.BandedSampleModel;
import java.awt.image.DataBuffer;
import java.awt.image.DataBufferDouble;
import java.awt.image.Raster;
import java.awt.image.WritableRaster;
import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.BitSet;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.function.Consumer;

import javax.imageio.ImageIO;
import javax.imageio.ImageReadParam;
import javax.imageio.ImageReader;
import javax.imageio.stream.ImageInputStream;
import io.bioimage.modelrunner.numpy.NpyImageFile;

/**
 * Thin Java-side normalizer for image/mask segmentation datasets.
 * <p>
 * It keeps already-supported layouts untouched and creates linked canonical
 * train/val folders only when the backend would otherwise misread the dataset.
 * </p>
 */
public final class SegmentationDatasetPreparer {

    public enum Framework {
        STARDIST,
        UNET,
        CROSS_GOOSE
    }

    public enum Dimensionality {
        UNKNOWN(0),
        TWO_D(2),
        THREE_D(3),
        MIXED(0);

        private final int dimensions;

        Dimensionality(int dimensions) {
            this.dimensions = dimensions;
        }

        public int getDimensions() {
            return dimensions;
        }
    }

    private static final long SPLIT_SEED = 5489L;
    private static final double DEFAULT_VALID_FRACTION = 0.15d;
    private static final int MAX_REPORTED_ITEMS = 5;
    private static final int SUSPICIOUS_UNIQUE_LABEL_COUNT = 128;
    private static final double SUSPICIOUS_DENSE_LABEL_FRACTION = 0.85d;
    private static final int CHANNEL_SAMPLE_PIXELS = 4096;
    private static final double GRAYSCALE_CHANNEL_TOLERANCE = 0.001d;
    private static final String GENERATED_INFO_NAME = "dataset-links.txt";

    private static final Set<String> IMAGE_EXTENSIONS = new HashSet<String>();
    private static final Set<String> MASK_EXTENSIONS = new HashSet<String>();
    private static final List<String> IMAGE_ALIASES = Arrays.asList(
            "images", "image", "imgs", "img", "data");
    private static final List<String> MASK_ALIASES = Arrays.asList(
            "masks", "mask", "labels", "label", "gt");
    private static final List<String> VAL_ALIASES = Arrays.asList("val", "validation", "valid");
    private static final List<String> IMAGE_SUFFIXES = Arrays.asList(
            "_image", "-image", "_images", "-images",
            "_img", "-img", "_imgs", "-imgs",
            "_sample", "-sample", "_samples", "-samples",
            "_raw", "-raw");
    private static final List<String> MASK_SUFFIXES = Arrays.asList(
            "_mask", "-mask", "_masks", "-masks",
            "_label", "-label", "_labels", "-labels",
            "_gt", "-gt", "_seg", "-seg", "_segmentation", "-segmentation");
    private static final List<String> UNET_IMAGE_SUFFIXES = Arrays.asList(
            "_image", "-image", "_img", "-img", "_raw", "-raw");
    private static final List<String> UNET_MASK_SUFFIXES = Arrays.asList(
            "_mask", "-mask", "_label", "-label", "_labels", "-labels", "_gt", "-gt");
    private static final List<String> STARDIST_IMAGE_SUFFIXES = Collections.singletonList("_image");
    private static final List<String> STARDIST_MASK_SUFFIXES = Arrays.asList(
            "_mask", "_masks", "_label", "_labels");
    private static final List<String> CROSS_GOOSE_IMAGE_SUFFIXES = Arrays.asList("_image", "_img");

    static {
        Collections.addAll(IMAGE_EXTENSIONS, ".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp", ".npy");
        Collections.addAll(MASK_EXTENSIONS, ".tif", ".tiff", ".png", ".bmp", ".npy");
    }

    private SegmentationDatasetPreparer() {}

    /**
     * Prepares a segmentation dataset for a Python backend.
     *
     * @param datasetPath the user-provided dataset path.
     * @param modelName the model name, used when a linked dataset is needed.
     * @param modelsDir the software models directory.
     * @param validFraction the validation fraction used for generated train/val splits.
     * @param framework the target framework.
     * @param logConsumer optional log consumer.
     * @return the prepared dataset.
     * @throws IOException if dataset preparation fails.
     */
    public static PreparedDataset prepare(String datasetPath, String modelName, String modelsDir,
            double validFraction, Framework framework, Consumer<String> logConsumer) throws IOException {
        return prepare(datasetPath, modelName, modelsDir, validFraction, framework, logConsumer, null);
    }

    public static PreparedDataset prepare(String datasetPath, String modelName, String modelsDir,
            double validFraction, Framework framework, Consumer<String> logConsumer, TrainingSplit assignment) throws IOException {
        if (datasetPath == null || datasetPath.trim().isEmpty()) {
            throw new IllegalArgumentException("Please provide a training dataset path.");
        }
        Framework target = framework == null ? Framework.UNET : framework;
        File input = new File(datasetPath.trim()).getAbsoluteFile();
        if (!input.isDirectory()) {
            throw new IllegalArgumentException("The training dataset path must be a readable folder: " + input);
        }

        log(logConsumer, "Analyzing segmentation dataset at: " + input.getAbsolutePath());
        Discovery discovery = discover(input, target);
        if (discovery.train.rawPairs.isEmpty()) {
            throw new IllegalArgumentException("Could not find image/mask pairs in: " + input);
        }

        Summary summary = new Summary();
        summary.sourceDescription = discovery.description;
        summary.explicitValidationSplit = !discovery.val.rawPairs.isEmpty();
        boolean hasSidecars = hasSidecars(discovery);
        AnnotationCache cache = null;
        if (hasSidecars) {
            Path parent = assignment == null
                    ? createUniqueGeneratedRoot(input.getName(), modelName, modelsDir).toPath().resolve(".annotation_cache")
                    : assignment.annotationCache();
            cache = new AnnotationCache(parent);
        }
        try {
            Split train = validateSplit("train", discovery.train, summary, target, cache);
            Split val = validateSplit("val", discovery.val, summary, target, cache);
            if (train.pairs.isEmpty()) {
                throw new IllegalArgumentException("No valid training image/mask pairs remain after dataset checks.");
            }
            Dimensionality dimensionality = resolveDimensionality(train, val, target);
            if (target == Framework.CROSS_GOOSE && dimensionality != Dimensionality.TWO_D) {
                throw new IllegalArgumentException("Cross-GOOSE training requires 2D image/mask pairs; "
                        + "volumetric or unresolved image geometry is not supported.");
            }
            summary.dimensionality = dimensionality;

            boolean backendCanPairDirectly = backendCanPairDirectly(train, target)
                    && backendCanPairDirectly(val, target);
            ChannelPlan channelPlan = channelPlan(train, val, target);
            summary.targetImageChannels = channelPlan.targetChannels;
            summary.channelNormalizationRequired = channelPlan.normalizationRequired;
            boolean needsGeneratedDataset = !discovery.directlyDigestible || !backendCanPairDirectly
                    || summary.requiresFilteredDataset() || channelPlan.normalizationRequired;
            boolean planWindows = assignment != null
                    && !summary.explicitValidationSplit
                    && train.pairs.stream().filter(p -> p.objectCount > 0).count() <= 5;
            if (assignment != null && !planWindows) {
                List<Pair> training = new ArrayList<>(train.pairs), validation = new ArrayList<>(val.pairs);
                boolean changed =
                        assignment.assign(
                                training,
                                validation,
                                p -> p.image,
                                p -> p.annotation,
                                p -> p.objectCount > 0,
                                validFraction,
                                SPLIT_SEED,
                                true);
                train = new Split("train", training);
                val = new Split("val", validation);
                summary.generatedValidationSplit = changed && !summary.explicitValidationSplit;
                needsGeneratedDataset |= changed;
            } else if (assignment == null && target == Framework.STARDIST && needsGeneratedDataset
                    && val.pairs.isEmpty() && train.pairs.size() > 1) {
                SplitPair split = splitTrainVal(train.pairs, validFraction, channelPlan.stratify);
                train = new Split("train", split.train);
                val = new Split("val", split.val);
                summary.generatedValidationSplit = !val.pairs.isEmpty();
            }

            File datasetRoot = input;
            boolean generated = false;
            if (hasSidecars || planWindows) {
                datasetRoot = hasSidecars ? cache.directory().resolve("dataset").toFile()
                        : createUniqueGeneratedRoot(input.getName(), modelName, modelsDir);
                Files.createDirectories(datasetRoot.toPath());
                Map<String, List<List<String>>> sources = new LinkedHashMap<>();
                for (Split group : Arrays.asList(train, val)) {
                    List<List<String>> files = new ArrayList<>();
                    for (Pair pair : group.pairs)
                        files.add(
                                Arrays.asList(
                                        pair.image.getAbsolutePath(), pair.mask.getAbsolutePath()));
                    sources.put(group.name, files);
                }
                Files.writeString(
                        datasetRoot.toPath().resolve("jdll-source-pairs.json"),
                        new com.google.gson.Gson().toJson(sources));
                generated = true;
            } else if (needsGeneratedDataset) {
                datasetRoot = writeLinkedDataset(input.getName(), modelName, modelsDir, train, val,
                        channelPlan, logConsumer, assignment != null);
                generated = true;
            }
            if (generated && new File(input, "classes.json").isFile())
                Files.copy(
                        input.toPath().resolve("classes.json"),
                        datasetRoot.toPath().resolve("classes.json"),
                        java.nio.file.StandardCopyOption.REPLACE_EXISTING);
            logSummary(logConsumer, datasetRoot, generated, summary, train, val);
            return new PreparedDataset(datasetRoot, generated, summary, channelPlan.targetChannels, dimensionality,
                    assignment == null ? null : assignment.spatialSource(), cache);
        } catch (IOException | RuntimeException | Error failure) {
            if (cache != null) {
                try { cache.close(); } catch (Exception cleanup) { failure.addSuppressed(cleanup); }
            }
            throw failure;
        }
    }

    /** Discover original image/mask paths for backends that validate pixels and split domains themselves. */
    public static Map<String, List<List<String>>> discoverSourcePairs(File root) throws IOException {
        return discoverSourcePairs(root, null);
    }

    public static Map<String, List<List<String>>> discoverSourcePairs(
            File root, Path annotationCache) throws IOException {
        return discoverSourcePairs(root, annotationCache, null);
    }

    public static Map<String, List<List<String>>> discoverJobSources(File root, AnnotationCache job)
            throws IOException {
        return discoverSourcePairs(root, job.directory(), job);
    }

    private static Map<String, List<List<String>>> discoverSourcePairs(File root, Path annotationCache,
            AnnotationCache job) throws IOException {
        Discovery discovery = discover(root, Framework.UNET);
        if (discovery.train.rawPairs.isEmpty()) throw new IOException("No training image/mask pairs in " + root);
        if (discovery.val.rawPairs.isEmpty()) {
            for (String alias : VAL_ALIASES) {
                Path folder = new File(root, alias).toPath();
                if (Files.isDirectory(folder)) try (java.util.stream.Stream<Path> paths = Files.walk(folder)) {
                        if (paths.anyMatch(p -> Files.isRegularFile(p) && hasExtension(p.toFile(), IMAGE_EXTENSIONS)))
                            throw new IOException("Incomplete validation dataset in " + root);
                    }
            }
        }
        Map<String, List<List<String>>> result = new LinkedHashMap<>();
        for (LayoutResult split : Arrays.asList(discovery.train, discovery.val)) {
            List<List<String>> pairs = new ArrayList<>();
            for (RawPair pair : split.rawPairs) {
                if (annotationCache != null) {
                    TrainingAnnotations.Match match =
                            TrainingAnnotations.resolveInDirectories(
                                    pair.image,
                                    pair.annotationDirectories,
                                    pair.mask != null || pair.ambiguousMasks != null,
                                    false);
                    if (match != null) {
                        pairs.add(
                                Arrays.asList(
                                        pair.image.getAbsolutePath(),
                                        (job == null ? match.annotations.write(annotationCache, match.file)
                                                 : match.annotations.write(job, match.file)).toString()));
                        continue;
                    }
                }
                if (pair.missingMask) continue;
                if (pair.mask == null) throw new IOException("Ambiguous masks for " + pair.image);
                pairs.add(Arrays.asList(pair.image.getAbsolutePath(), pair.mask.getAbsolutePath()));
            }
            result.put(split == discovery.train ? "train" : "val", pairs);
        }
        return result;
    }

    /** Reviews paired headers without decoding masks or generating a dataset. */
    public static Dimensionality inspectUnetDimensionality(File root) throws IOException {
        Discovery discovery = discover(root, Framework.UNET);
        List<RawPair> pairs = new ArrayList<RawPair>(discovery.train.rawPairs);
        pairs.addAll(discovery.val.rawPairs);
        boolean has2d = false;
        boolean has3d = false;
        boolean unresolved = false;
        for (RawPair pair : pairs) {
            boolean sidecar =
                    TrainingAnnotations.hasCandidateInDirectories(pair.image, pair.annotationDirectories);
            if (!sidecar && (pair.missingMask || pair.ambiguousMasks != null)) {
                continue;
            }
            try {
                int depth =
                        sidecar
                                ? SegmentationImageGeometry.read(pair.image).spatialDepth()
                                : unetPairDepth(pair);
                has2d |= depth == 1;
                has3d |= depth > 1;
                unresolved |= depth == 0;
            } catch (IOException | RuntimeException e) {
                unresolved = true;
            }
        }
        return dimensionality(has2d, has3d, unresolved);
    }

    private static int unetPairDepth(RawPair pair) throws IOException {
        return SegmentationImageGeometry.pairedDepth(pair.image, pair.mask);
    }

    private static Discovery discover(File root, Framework framework) throws IOException {
        LayoutResult train = findSplit(root, "train", framework);
        if (!train.rawPairs.isEmpty()) {
            LayoutResult val = new LayoutResult("val", true, Collections.<RawPair>emptyList());
            boolean valDirect = true;
            for (String alias : VAL_ALIASES) {
                LayoutResult candidate = findSplit(root, alias, framework);
                if (!candidate.rawPairs.isEmpty()) {
                    val = candidate;
                    valDirect = candidate.directlyDigestible;
                    break;
                }
            }
            boolean direct = train.directlyDigestible && valDirect;
            return new Discovery(train, val, direct, "split folders");
        }

        LayoutResult rootSeparated = findSeparated(root, framework);
        if (!rootSeparated.rawPairs.isEmpty()) {
            return new Discovery(rootSeparated, new LayoutResult("val", true, Collections.<RawPair>emptyList()),
                    framework != Framework.CROSS_GOOSE && rootSeparated.directlyDigestible, "images/masks folders");
        }

        LayoutResult rootMixed = findMixed(root, "root mixed folder");
        if (!rootMixed.rawPairs.isEmpty()) {
            return new Discovery(rootMixed, new LayoutResult("val", true, Collections.<RawPair>emptyList()),
                    false, "mixed image/mask folder");
        }
        return new Discovery(new LayoutResult("train", false, Collections.<RawPair>emptyList()),
                new LayoutResult("val", false, Collections.<RawPair>emptyList()), false, "unsupported layout");
    }

    private static LayoutResult findSplit(File root, String splitName, Framework framework) throws IOException {
        File splitRoot = new File(root, splitName);
        for (SplitLayout layout : candidateLayouts(root, splitName, framework)) {
            List<RawPair> pairs = pair(layout.imageRoot, layout.maskRoot, false);
            if (!pairs.isEmpty()) {
                return new LayoutResult(splitName, layout.directlyDigestible, pairs);
            }
        }
        for (String alias : IMAGE_ALIASES) {
            for (File folder :
                    Arrays.asList(
                            new File(splitRoot, alias),
                            new File(new File(root, alias), splitName))) {
                LayoutResult adjacent = findMixed(folder, splitName);
                if (containsSidecar(adjacent)) return adjacent;
            }
        }
        if (splitRoot.isDirectory()) {
            LayoutResult mixed = findMixed(splitRoot, splitName + " mixed folder");
            if (!mixed.rawPairs.isEmpty()) {
                return mixed;
            }
        }
        return new LayoutResult(splitName, false, Collections.<RawPair>emptyList());
    }

    private static LayoutResult findSeparated(File root, Framework framework) throws IOException {
        File imageRoot = firstAliasFolder(root, IMAGE_ALIASES);
        File maskRoot = firstAliasFolder(root, MASK_ALIASES);
        List<RawPair> pairs = pair(imageRoot, maskRoot, false);
        if (pairs.isEmpty() && imageRoot != null) {
            LayoutResult adjacent = findMixed(imageRoot, "root");
            if (containsSidecar(adjacent)) return adjacent;
        }
        return new LayoutResult("root", !pairs.isEmpty(), pairs);
    }

    private static LayoutResult findMixed(File root, String description) throws IOException {
        return new LayoutResult(description, false, pair(root, root, true));
    }

    private static List<SplitLayout> candidateLayouts(File root, String splitName, Framework framework) {
        List<SplitLayout> layouts = new ArrayList<SplitLayout>();
        File splitRoot = new File(root, splitName);
        for (String imageAlias : IMAGE_ALIASES) {
            for (String maskAlias : MASK_ALIASES) {
                boolean direct = "train".equals(splitName) || "val".equals(splitName)
                        || (framework == Framework.STARDIST && "validation".equals(splitName));
                if (framework == Framework.CROSS_GOOSE) {
                    direct &= "images".equals(imageAlias) && "masks".equals(maskAlias);
                }
                layouts.add(new SplitLayout(new File(splitRoot, imageAlias), new File(splitRoot, maskAlias), direct));
                layouts.add(new SplitLayout(new File(new File(root, imageAlias), splitName),
                        new File(new File(root, maskAlias), splitName), false));
            }
        }
        for (String maskAlias : MASK_ALIASES) {
            layouts.add(new SplitLayout(splitRoot, new File(new File(root, maskAlias), splitName), false));
            layouts.add(new SplitLayout(splitRoot, new File(splitRoot, maskAlias), false));
        }
        return layouts;
    }

    private static List<RawPair> pair(File imageRoot, File maskRoot, boolean mixed) throws IOException {
        List<RawPair> pairs = rasterPairs(imageRoot, maskRoot, mixed);
        if (pairs.isEmpty()) return pairs;
        List<File> directories = annotationDirectories(imageRoot, maskRoot);
        if (directories.size() > 1 && pairs.stream().anyMatch(p -> p.missingMask)
                && pairs.stream().anyMatch(p -> TrainingAnnotations.hasCandidateInDirectories(p.image, directories))) {
            Map<File, RawPair> alternatives = new HashMap<>();
            for (File directory : directories) {
                if (directory.equals(maskRoot)) continue;
                for (RawPair candidate : rasterPairs(imageRoot, directory, imageRoot.equals(directory))) {
                    if (!candidate.missingMask) alternatives.putIfAbsent(candidate.image, candidate);
                }
            }
            pairs.replaceAll(p -> p.missingMask ? alternatives.getOrDefault(p.image, p) : p);
        }
        for (RawPair pair : pairs) {
            pair.annotationDirectory = maskRoot;
            pair.annotationDirectories = directories;
        }
        return pairs;
    }

    private static List<RawPair> rasterPairs(File imageRoot, File maskRoot, boolean mixed) throws IOException {
        if (imageRoot == null || maskRoot == null || !imageRoot.isDirectory() || !maskRoot.isDirectory()) {
            return Collections.emptyList();
        }
        List<File> imageFiles = firstLevelFiles(imageRoot, IMAGE_EXTENSIONS);
        List<File> maskFiles = firstLevelFiles(maskRoot, MASK_EXTENSIONS);
        if (mixed) {
            List<File> classifiedImages = new ArrayList<File>();
            List<File> classifiedMasks = new ArrayList<File>();
            for (File file : imageFiles) {
                if (maskSuffix(file) == null) {
                    classifiedImages.add(file);
                }
            }
            for (File file : maskFiles) {
                if (maskSuffix(file) != null) {
                    classifiedMasks.add(file);
                }
            }
            imageFiles = classifiedImages;
            maskFiles = classifiedMasks;
        }

        Set<String> rasterStems = new HashSet<>();
        for (File image : imageFiles) if (!NpyImageFile.isNpy(image))
            rasterStems.add(removeExtension(image.getName()).toLowerCase(Locale.ROOT));
        imageFiles.removeIf(image -> NpyImageFile.isNpy(image)
                && rasterStems.contains(removeExtension(image.getName()).toLowerCase(Locale.ROOT)));

        Map<String, Integer> extensionCounts = new HashMap<String, Integer>();
        Map<String, Integer> suffixCounts = new HashMap<String, Integer>();
        Map<String, List<MaskCandidate>> masksByKey = new HashMap<String, List<MaskCandidate>>();
        for (File image : imageFiles) {
            increment(extensionCounts, extension(image));
        }
        for (File mask : maskFiles) {
            String extension = extension(mask);
            String suffix = maskSuffix(mask);
            increment(extensionCounts, extension);
            increment(suffixCounts, suffix == null ? "" : suffix);
            String key = canonicalMaskKey(mask);
            MaskCandidate candidate = new MaskCandidate(mask, extension, suffix == null ? "" : suffix);
            masksByKey.computeIfAbsent(key, k -> new ArrayList<MaskCandidate>()).add(candidate);
        }

        List<RawPair> pairs = new ArrayList<RawPair>();
        for (File image : imageFiles) {
            LinkedHashSet<MaskCandidate> candidates = new LinkedHashSet<MaskCandidate>();
            for (String key : imageKeys(image)) {
                List<MaskCandidate> found = masksByKey.get(key);
                if (found != null) {
                    candidates.addAll(found);
                }
            }
            if (candidates.isEmpty()) {
                pairs.add(RawPair.missing(image));
                continue;
            }
            AmbiguityChoice choice = chooseMask(new ArrayList<MaskCandidate>(candidates),
                    extensionCounts, suffixCounts);
            if (choice.mask == null) {
                pairs.add(RawPair.ambiguous(image, files(candidates)));
            } else {
                pairs.add(RawPair.paired(image, choice.mask.file, canonicalImageKey(image), choice.resolvedAmbiguity));
            }
        }
        Collections.sort(pairs, Comparator.comparing(pair -> pair.image.getAbsolutePath()));
        return pairs;
    }

    private static AmbiguityChoice chooseMask(List<MaskCandidate> candidates,
            Map<String, Integer> extensionCounts, Map<String, Integer> suffixCounts) {
        if (candidates.size() == 1) {
            return new AmbiguityChoice(candidates.get(0), false);
        }
        MaskCandidate best = null;
        int[] bestScore = null;
        boolean tie = false;
        for (MaskCandidate candidate : candidates) {
            int[] score = new int[] {
                    extensionCounts.getOrDefault(candidate.extension, 0),
                    suffixCounts.getOrDefault(candidate.suffix, 0),
                    candidate.suffix.isEmpty() ? 0 : 1
            };
            if (best == null || compareScore(score, bestScore) > 0) {
                best = candidate;
                bestScore = score;
                tie = false;
            } else if (compareScore(score, bestScore) == 0) {
                tie = true;
            }
        }
        return tie ? new AmbiguityChoice(null, false) : new AmbiguityChoice(best, true);
    }

    private static int compareScore(int[] a, int[] b) {
        if (b == null) {
            return 1;
        }
        for (int i = 0; i < a.length; i++) {
            int cmp = Integer.compare(a[i], b[i]);
            if (cmp != 0) {
                return cmp;
            }
        }
        return 0;
    }

    private static boolean containsSidecar(LayoutResult layout) {
        return layout.rawPairs.stream()
                .anyMatch(p -> TrainingAnnotations.hasCandidateInDirectories(p.image, p.annotationDirectories));
    }

    private static boolean hasSidecars(Discovery discovery) {
        return containsSidecar(discovery.train) || containsSidecar(discovery.val);
    }

    /** Source image and optional parallel annotation directory and paired raster mask. */
    public static final class AnnotationSource {
        public final File image, annotationDirectory, raster;

        public AnnotationSource(File image, File annotationDirectory, File raster) {
            this.image = image;
            this.annotationDirectory = annotationDirectory;
            this.raster = raster;
        }
    }

    /** Adjacent sidecars and the matching relative paths under recognized parallel label directories. */
    public static List<File> annotationDirectories(File images, File primary) {
        Set<File> directories = new LinkedHashSet<>();
        if (primary != null && primary.isDirectory()) directories.add(primary);
        for (File base = images; base != null && base.getParentFile() != null; base = base.getParentFile()) {
            if (!IMAGE_ALIASES.contains(base.getName().toLowerCase(Locale.ROOT))) continue;
            Path relative = base.toPath().relativize(images.toPath());
            for (String alias : MASK_ALIASES) {
                File parallel = new File(base.getParentFile(), alias).toPath().resolve(relative).toFile();
                if (parallel.isDirectory()) directories.add(parallel);
            }
            break;
        }
        directories.add(images);
        return new ArrayList<>(directories);
    }

    /** Index a YOLO image directory using the segmentation workflows' raster pairing rules. */
    public static Map<File, File> pairedRasterMasks(File images, List<File> annotationDirectories)
            throws IOException {
        Map<File, File> masks = new LinkedHashMap<>();
        for (File directory : annotationDirectories) {
            for (RawPair pair : rasterPairs(images, directory, images.equals(directory))) {
                if (pair.mask != null) masks.putIfAbsent(pair.image, pair.mask);
            }
        }
        return masks;
    }

    /** Reuse segmentation pairing (including raster-mask fallback) for folder-based detection. */
    public static Map<String, List<AnnotationSource>> detectionSources(File root)
            throws IOException {
        Discovery discovery = discover(root, Framework.UNET);
        Map<String, List<AnnotationSource>> groups = new LinkedHashMap<>();
        for (LayoutResult layout : Arrays.asList(discovery.train, discovery.val)) {
            List<AnnotationSource> items = new ArrayList<>();
            for (RawPair p : layout.rawPairs)
                items.add(new AnnotationSource(p.image, p.annotationDirectory, p.mask));
            groups.put(layout == discovery.train ? "train" : "val", items);
        }
        return groups;
    }

    private static Split validateSplit(
            String name, LayoutResult layout, Summary summary, Framework framework, AnnotationCache cache)
            throws IOException {
        List<Pair> valid = new ArrayList<Pair>();
        for (RawPair raw : layout.rawPairs) {
            summary.sourceImages++;
            if (cache != null) {
                TrainingAnnotations.Match match =
                        TrainingAnnotations.resolveInDirectories(
                                raw.image,
                                raw.annotationDirectories,
                                raw.mask != null || raw.ambiguousMasks != null,
                                false);
                if (match != null) {
                    ImageInfo image = readImageInfo(raw.image);
                    if (image == null) throw new IOException("Cannot inspect image " + raw.image);
                    File index = match.annotations.write(cache, match.file).toFile();
                    int count = match.annotations.eligible(false).size();
                    summary.sourceMasks++;
                    summary.objects += count;
                    if (count == 0) summary.emptyMasks++;
                    summary.countImageChannels(image.sourceChannels, image.effectiveChannels);
                    Pair pair =
                            new Pair(
                                    raw.image,
                                    index,
                                    raw.key,
                                    count,
                                    image.sourceChannels,
                                    image.effectiveChannels,
                                    match.annotations.depth);
                    pair.annotation = match.file;
                    valid.add(pair);
                    continue;
                }
            }
            if (raw.missingMask) {
                summary.missingMasks++;
                addExample(summary.missingMaskExamples, raw.image.getName());
                continue;
            }
            if (raw.ambiguousMasks != null) {
                summary.ambiguousDropped++;
                addExample(summary.ambiguousExamples, raw.image.getName());
                continue;
            }
            if (raw.resolvedAmbiguity) {
                summary.ambiguousResolved++;
            }
            PairStats stats = inspectPair(raw, framework);
            if (stats.unreadable) {
                summary.unreadablePairs++;
                addExample(summary.unreadableExamples, raw.image.getName());
                continue;
            }
            if (stats.shapeMismatch) {
                summary.shapeMismatches++;
                addExample(summary.shapeMismatchExamples, raw.image.getName());
                continue;
            }
            if (stats.unsupportedMask) {
                summary.unsupportedMasks++;
                addExample(summary.unsupportedMaskExamples, raw.mask.getName());
                continue;
            }
            if (stats.emptyMask) {
                summary.emptyMasks++;
            }
            if (stats.multichannelMask) {
                summary.multichannelMasks++;
                addExample(summary.multichannelExamples, raw.mask.getName());
            }
            if (stats.suspiciousContinuousMask) {
                summary.suspiciousMasks++;
                addExample(summary.suspiciousMaskExamples, raw.mask.getName());
            }
            summary.sourceMasks++;
            summary.objects += stats.objectCount;
            summary.countImageChannels(stats.sourceImageChannels, stats.effectiveImageChannels);
            valid.add(new Pair(raw.image, raw.mask, raw.key, stats.objectCount,
                    stats.sourceImageChannels, stats.effectiveImageChannels, stats.depth));
        }
        return new Split(name, valid);
    }

    private static PairStats inspectPair(RawPair raw, Framework framework) throws IOException {
        ImageInfo imageInfo = readImageInfo(raw.image);
        MaskStats maskStats = NpyImageFile.isNpy(raw.mask) && imageInfo != null
                ? readNumpyMaskStats(raw.mask, imageInfo, SegmentationImageGeometry.read(raw.image).spatialDepth(), framework)
                : readMaskStats(raw.mask);
        PairStats stats = new PairStats();
        if (imageInfo == null || maskStats == null) {
            stats.unreadable = true;
            return stats;
        }
        stats.shapeMismatch = imageInfo.width != maskStats.width || imageInfo.height != maskStats.height
                || imageInfo.depth != maskStats.depth;
        stats.depth = imageInfo.depth;
        if (framework != Framework.STARDIST || NpyImageFile.isNpy(raw.image) || NpyImageFile.isNpy(raw.mask)) {
            stats.depth = unetPairDepth(raw);
            stats.shapeMismatch = stats.depth < 0;
        }
        stats.sourceImageChannels = imageInfo.sourceChannels;
        stats.effectiveImageChannels = imageInfo.effectiveChannels;
        stats.unsupportedMask = maskStats.floatData;
        stats.emptyMask = maskStats.objectCount == 0;
        stats.objectCount = maskStats.objectCount;
        stats.multichannelMask = maskStats.numBands > 1;
        stats.suspiciousContinuousMask = maskStats.suspiciousContinuousLike;
        return stats;
    }

    private static MaskStats readMaskStats(File maskFile) throws IOException {

        try (ImageInputStream input = ImageIO.createImageInputStream(maskFile)) {
            if (input == null) return null;

            Iterator<ImageReader> readers = ImageIO.getImageReaders(input);
            if (!readers.hasNext()) return null;

            ImageReader reader = readers.next();

            try {
                reader.setInput(input);

                int pages = Math.max(1, reader.getNumImages(true));
                BufferedImage first = reader.read(0);
                if (first == null) return null;

                MaskStats stats = new MaskStats();
                stats.width = first.getWidth();
                stats.height = first.getHeight();
                stats.depth = pages;
                stats.numBands = first.getRaster().getNumBands();

                BitSet labels = new BitSet();
                int[] row = new int[stats.width];

                for (int page = 0; page < pages; page++) {
                    BufferedImage image = page == 0 ? first : reader.read(page);

                    if (image == null ||
                            image.getWidth() != stats.width ||
                            image.getHeight() != stats.height) {
                        return null;
                    }

                    Raster raster = image.getRaster();
                    int dataType = raster.getTransferType();

                    stats.floatData |= dataType == DataBuffer.TYPE_FLOAT ||
                                       dataType == DataBuffer.TYPE_DOUBLE;

                    stats.numBands = Math.max(stats.numBands, raster.getNumBands());

                    if (stats.floatData) return stats;

                    for (int y = 0; y < stats.height; y++) {
                        raster.getSamples(0, y, stats.width, 1, 0, row);

                        for (int value : row) {
                            if (value > 0) labels.set(value);
                        }
                    }
                }

                stats.objectCount = labels.cardinality();

                if (!labels.isEmpty()) {
                    int min = labels.nextSetBit(1);
                    int max = labels.length() - 1;
                    long valueRange = (long) max - min + 1;

                    double denseFraction = stats.objectCount / (double) valueRange;

                    stats.suspiciousContinuousLike =
                            stats.objectCount >= SUSPICIOUS_UNIQUE_LABEL_COUNT &&
                            denseFraction >= SUSPICIOUS_DENSE_LABEL_FRACTION;
                }

                return stats;

            } finally {
                reader.dispose();
            }
        }
    }

    private static MaskStats readNumpyMaskStats(File file, ImageInfo image, int depth, Framework framework) throws IOException {
        try (NpyImageFile array = new NpyImageFile(file)) {
            array.resolveVolume(image.width, image.height, depth > 0 ? depth : -1, true);
            MaskStats stats = new MaskStats();
            stats.width = array.width();
            stats.height = array.height();
            stats.depth = array.depth();
            stats.numBands = array.channels();
            Set<Integer> labels = new HashSet<>();
            int[] bounds = {Integer.MAX_VALUE, 0, -2};
            array.forEachValue(0, value -> {
                if (!Double.isFinite(value) || value != Math.rint(value) || value > Integer.MAX_VALUE
                        || value < (framework == Framework.STARDIST ? -1 : 0)) {
                    throw new IllegalArgumentException("Expected finite integer instance/class IDs fitting int32");
                }
                if (value > 0 && value != bounds[2]) {
                    int label = (int) value;
                    labels.add(label);
                    bounds[0] = Math.min(bounds[0], label);
                    bounds[1] = Math.max(bounds[1], label);
                    bounds[2] = label;
                }
            });
            stats.objectCount = labels.size();
            stats.suspiciousContinuousLike = labels.size() >= SUSPICIOUS_UNIQUE_LABEL_COUNT
                    && labels.size() / ((double) bounds[1] - bounds[0] + 1) >= SUSPICIOUS_DENSE_LABEL_FRACTION;
            return stats;
        } catch (IllegalArgumentException e) {
            throw new IOException("Unsupported NumPy mask: " + file.getAbsolutePath() + ". "
                    + e.getMessage() + ". See " + NpyImageFile.DOCUMENTATION_URL, e);
        }
    }

    private static Dimensionality resolveDimensionality(Split train, Split val, Framework framework) {
        boolean has2d = false;
        boolean has3d = false;
        boolean unresolved = false;
        List<Pair> pairs = new ArrayList<Pair>(train.pairs);
        pairs.addAll(val.pairs);
        for (Pair pair : pairs) {
            has2d |= pair.depth == 1;
            has3d |= pair.depth > 1;
            unresolved |= pair.depth == 0;
        }
        if (has2d && has3d && framework == Framework.STARDIST) {
            throw new IllegalArgumentException(
                    "StarDist training cannot mix 2D images and 3D volumes in the same dataset.");
        }
        return dimensionality(has2d, has3d, unresolved);
    }

    private static Dimensionality dimensionality(boolean has2d, boolean has3d, boolean unresolved) {
        if (has2d && has3d) {
            return Dimensionality.MIXED;
        }
        if (unresolved || (!has2d && !has3d)) {
            return Dimensionality.UNKNOWN;
        }
        return has3d ? Dimensionality.THREE_D : Dimensionality.TWO_D;
    }

    private static File writeLinkedDataset(String sourceName, String modelName, String modelsDir,
            Split train, Split val, ChannelPlan channelPlan, Consumer<String> logConsumer, boolean allowReferences) throws IOException {
        File root = createUniqueGeneratedRoot(sourceName, modelName, modelsDir);
        log(logConsumer, "Creating linked segmentation dataset at: " + root.getAbsolutePath());
        try {
            writeSplit(root, train);
            writeSplit(root, val);
        } catch (java.nio.file.FileSystemException unavailable) {
            if (!allowReferences) throw unavailable;
            Map<String,List<List<String>>> sources = new LinkedHashMap<>();
            for (Split group : Arrays.asList(train,val)) {
                List<List<String>> files = new ArrayList<>();
                for (Pair pair : group.pairs) files.add(Arrays.asList(pair.image.getAbsolutePath(),pair.mask.getAbsolutePath()));
                sources.put(group.name,files);
            }
            Files.writeString(root.toPath().resolve("jdll-source-pairs.json"), new com.google.gson.Gson().toJson(sources));
            log(logConsumer, "File links are unavailable. Training reads the original images and masks directly.");
            return root;
        }
        List<String> info = new ArrayList<String>(Arrays.asList(
                "This dataset contains links to the original images and masks.",
                "Generated by JDLL to normalize a segmentation dataset layout."));
        if (channelPlan.targetChannels > 0) {
            info.add("Target image channels: " + channelPlan.targetChannels);
            info.add("Channel normalization is applied while images are loaded for training.");
        }
        Files.write(new File(root, GENERATED_INFO_NAME).toPath(), info);
        return root;
    }

    private static boolean backendCanPairDirectly(Split split, Framework framework) {
        List<String> imageSuffixes = framework == Framework.STARDIST
                ? STARDIST_IMAGE_SUFFIXES : framework == Framework.CROSS_GOOSE
                        ? CROSS_GOOSE_IMAGE_SUFFIXES : UNET_IMAGE_SUFFIXES;
        List<String> maskSuffixes = framework == Framework.STARDIST
                ? STARDIST_MASK_SUFFIXES : framework == Framework.CROSS_GOOSE
                        ? STARDIST_MASK_SUFFIXES : UNET_MASK_SUFFIXES;
        for (Pair pair : split.pairs) {
            String imageStem = removeExtension(pair.image.getName()).toLowerCase(Locale.ROOT);
            String maskStem = removeExtension(pair.mask.getName()).toLowerCase(Locale.ROOT);
            String imageKey = stripSuffix(imageStem, imageSuffixes);
            String maskKey = stripSuffix(maskStem, maskSuffixes);
            if (framework == Framework.CROSS_GOOSE) {
                if (!imageKey.equals(maskKey)) return false;
                continue;
            }
            if (!imageStem.equals(maskStem) && !imageStem.equals(maskKey)
                    && !imageKey.equals(maskStem) && !imageKey.equals(maskKey)) {
                return false;
            }
        }
        return true;
    }

    private static void writeSplit(File root, Split split) throws IOException {
        if (split == null || split.pairs.isEmpty()) {
            return;
        }
        Set<String> usedNames = new HashSet<String>();
        File imageRoot = new File(new File(root, split.name), "images");
        File maskRoot = new File(new File(root, split.name), "masks");
        Files.createDirectories(imageRoot.toPath());
        Files.createDirectories(maskRoot.toPath());
        for (Pair pair : split.pairs) {
            String base = uniqueBaseName(safeFileName(pair.key), usedNames);
            File imageTarget = new File(imageRoot, base + extensionOrDefault(pair.image, ".tif"));
            File maskTarget = new File(maskRoot, base + "_mask" + extensionOrDefault(pair.mask, ".tif"));
            linkWithMetadata(pair.image, imageTarget);
            linkWithMetadata(pair.mask, maskTarget);
        }
    }

    private static void linkWithMetadata(File source, File target) throws IOException {
        linkOnly(source.toPath(), target.toPath());
        // Preserve both stem.json and filename.ext.json when sample names change.
        String[] sourceNames = {removeExtension(source.getName()), source.getName()};
        String[] targetNames = {removeExtension(target.getName()), target.getName()};
        for (int i = 0; i < sourceNames.length; i++) {
            Path metadata = new File(source.getParentFile(), sourceNames[i] + ".json").toPath();
            if (Files.isRegularFile(metadata)) {
                linkOnly(metadata, new File(target.getParentFile(), targetNames[i] + ".json").toPath());
            }
        }
    }

    private static SplitPair splitTrainVal(List<Pair> pairs, double validFraction, boolean stratifyChannels) {
        double fraction = validFraction > 0 && validFraction < 1 ? validFraction : DEFAULT_VALID_FRACTION;
        if (!stratifyChannels) {
            return splitGroup(pairs, fraction, SPLIT_SEED);
        }
        Map<Integer, List<Pair>> groups = new LinkedHashMap<Integer, List<Pair>>();
        for (Pair pair : pairs) {
            groups.computeIfAbsent(pair.sourceImageChannels, key -> new ArrayList<Pair>()).add(pair);
        }
        List<Pair> train = new ArrayList<Pair>();
        List<Pair> val = new ArrayList<Pair>();
        for (Map.Entry<Integer, List<Pair>> entry : groups.entrySet()) {
            List<Pair> group = entry.getValue();
            if (group.size() == 1) {
                train.add(group.get(0));
                continue;
            }
            SplitPair split = splitGroup(group, fraction, SPLIT_SEED + entry.getKey());
            train.addAll(split.train);
            val.addAll(split.val);
        }
        if (val.isEmpty() && train.size() > 1) {
            return splitGroup(train, fraction, SPLIT_SEED);
        }
        return new SplitPair(train, val);
    }

    private static SplitPair splitGroup(List<Pair> pairs, double fraction, long seed) {
        List<Pair> shuffled = new ArrayList<Pair>(pairs);
        Collections.shuffle(shuffled, new Random(seed));
        int valCount = Math.max(1, (int) Math.round(shuffled.size() * fraction));
        valCount = Math.min(valCount, shuffled.size() - 1);
        List<Pair> val = new ArrayList<Pair>(shuffled.subList(0, valCount));
        List<Pair> train = new ArrayList<Pair>(shuffled.subList(valCount, shuffled.size()));
        return new SplitPair(train, val);
    }

    private static void logSummary(Consumer<String> logConsumer, File datasetRoot, boolean generated,
            Summary summary, Split train, Split val) {
        log(logConsumer, "Segmentation dataset source: " + summary.sourceDescription
                + (generated ? "; generated linked dataset." : "; reused original dataset."));
        log(logConsumer, "Final dataset path: " + datasetRoot.getAbsolutePath());
        String dimensions = summary.dimensionality == Dimensionality.MIXED ? "mixed 2D/3D"
                : summary.dimensionality == Dimensionality.UNKNOWN ? "pending Python geometry review"
                : summary.dimensionality.getDimensions() + "D";
        log(logConsumer, "Dataset dimensionality: " + dimensions
                + (summary.dimensionality == Dimensionality.THREE_D
                        ? ", depth_range=" + minimumDepth(train, val) + "-" + maximumDepth(train, val) + " slices."
                        : "."));
        log(logConsumer, "Training split: images=" + train.pairs.size()
                + ", masks=" + train.pairs.size()
                + ", objects=" + objectCount(train) + ".");
        log(logConsumer, "Validation split: images=" + val.pairs.size()
                + ", masks=" + val.pairs.size()
                + ", objects=" + objectCount(val)
                + validationSplitNote(summary, val));
        log(logConsumer, "Dataset checks: source_images=" + summary.sourceImages
                + ", source_masks=" + summary.sourceMasks
                + ", missing_masks=" + summary.missingMasks
                + ", shape_mismatches=" + summary.shapeMismatches
                + ", ambiguous_resolved=" + summary.ambiguousResolved
                + ", ambiguous_dropped=" + summary.ambiguousDropped
                + ", empty_masks=" + summary.emptyMasks
                + ", unsupported_masks=" + summary.unsupportedMasks
                + ", unreadable_pairs=" + summary.unreadablePairs
                + ", multichannel_masks=" + summary.multichannelMasks
                + ", suspicious_integer_masks=" + summary.suspiciousMasks + ".");
        if (summary.targetImageChannels > 0) {
            log(logConsumer, "Image channels: one_channel=" + summary.oneChannelImages
                    + ", two_channel=" + summary.twoChannelImages
                    + ", three_or_more_channels=" + summary.threeOrMoreChannelImages
                    + ", effective_grayscale_rgb=" + summary.effectiveGrayscaleRgbImages
                    + ", training_channels=" + summary.targetImageChannels + ".");
            if (summary.channelNormalizationRequired) {
                log(logConsumer, "Mixed-channel normalization: one-channel images are repeated to RGB, "
                        + "two-channel images receive an empty third channel, and extra channels are ignored.");
            }
        }
        logExamples(logConsumer, "Missing mask examples", summary.missingMaskExamples);
        logExamples(logConsumer, "Shape mismatch examples", summary.shapeMismatchExamples);
        logExamples(logConsumer, "Ambiguous mask examples", summary.ambiguousExamples);
        logExamples(logConsumer, "Unsupported mask examples", summary.unsupportedMaskExamples);
        logExamples(logConsumer, "Suspicious integer mask examples", summary.suspiciousMaskExamples);
        if (summary.multichannelMasks > 0) {
            logExamples(logConsumer, "Multichannel masks using first channel", summary.multichannelExamples);
        }
    }

    private static long objectCount(Split split) {
        long count = 0;
        for (Pair pair : split.pairs) {
            count += pair.objectCount;
        }
        return count;
    }

    private static int minimumDepth(Split train, Split val) {
        int minimum = Integer.MAX_VALUE;
        for (Pair pair : combinedPairs(train, val)) {
            minimum = Math.min(minimum, pair.depth);
        }
        return minimum == Integer.MAX_VALUE ? 1 : minimum;
    }

    private static int maximumDepth(Split train, Split val) {
        int maximum = 1;
        for (Pair pair : combinedPairs(train, val)) {
            maximum = Math.max(maximum, pair.depth);
        }
        return maximum;
    }

    private static List<Pair> combinedPairs(Split train, Split val) {
        List<Pair> pairs = new ArrayList<Pair>(train.pairs);
        pairs.addAll(val.pairs);
        return pairs;
    }

    private static String validationSplitNote(Summary summary, Split val) {
        if (summary.generatedValidationSplit) {
            return " (created automatically).";
        }
        if (!summary.explicitValidationSplit && val.pairs.isEmpty()) {
            return " (backend will create validation split from training data).";
        }
        return ".";
    }

    private static void logExamples(Consumer<String> logConsumer, String label, List<String> examples) {
        if (examples.isEmpty()) {
            return;
        }
        log(logConsumer, label + ": " + String.join(", ", examples)
                + (examples.size() == MAX_REPORTED_ITEMS ? ", ..." : ""));
    }

    private static List<File> files(Set<MaskCandidate> candidates) {
        List<File> files = new ArrayList<File>();
        for (MaskCandidate candidate : candidates) {
            files.add(candidate.file);
        }
        return files;
    }

    private static List<File> firstLevelFiles(File root, Set<String> extensions) throws IOException {
        if (root == null || !root.isDirectory()) {
            return Collections.emptyList();
        }
        List<File> files = new ArrayList<File>();
        File[] listed = root.listFiles();
        if (listed == null) {
            return files;
        }
        for (File file : listed) {
            if (file.isFile() && hasExtension(file, extensions) && !file.getName().startsWith(".")) {
                files.add(file.getAbsoluteFile());
            }
        }
        Collections.sort(files, Comparator.comparing(File::getAbsolutePath));
        return files;
    }

    private static File firstAliasFolder(File root, List<String> aliases) {
        if (root == null || !root.isDirectory()) {
            return null;
        }
        File[] children = root.listFiles(File::isDirectory);
        if (children == null) {
            return null;
        }
        Map<String, File> byName = new HashMap<String, File>();
        for (File child : children) {
            byName.put(child.getName().toLowerCase(Locale.ROOT), child);
        }
        for (String alias : aliases) {
            File folder = byName.get(alias);
            if (folder != null) {
                return folder;
            }
        }
        return null;
    }

    private static ImageInfo readImageInfo(File imageFile) throws IOException {
        if (NpyImageFile.isNpy(imageFile)) {
            try (NpyImageFile array = new NpyImageFile(imageFile)) {
                array.resolveVolume(0, 0, -1, false);
                int channels = array.channels();
                int effective = Math.min(3, channels);
                if (channels >= 3) {
                    int step = Math.max(1, (int) Math.sqrt(array.width() * (double) array.height() / CHANNEL_SAMPLE_PIXELS));
                    int width = (array.width() + step - 1) / step, height = (array.height() + step - 1) / step;
                    WritableRaster sample = Raster.createWritableRaster(new BandedSampleModel(DataBuffer.TYPE_DOUBLE, width, height, 3),
                            new DataBufferDouble(width * height, 3), null);
                    for (int y = 0; y < height; y++) for (int x = 0; x < width; x++) for (int c = 0; c < 3; c++)
                        sample.setSample(x, y, c, array.value(x * step, y * step, 0, c));
                    if (channelsAreGrayscale(sample)) effective = 1;
                }
                return new ImageInfo(array.width(), array.height(), array.depth(), channels, effective);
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
                int width = reader.getWidth(0);
                int height = reader.getHeight(0);
                int depth = Math.max(1, reader.getNumImages(true));
                ImageReadParam param = reader.getDefaultReadParam();
                int step = Math.max(1, (int) Math.sqrt((width * (double) height) / CHANNEL_SAMPLE_PIXELS));
                param.setSourceSubsampling(step, step, 0, 0);
                BufferedImage sampled = reader.read(0, param);
                if (sampled == null) {
                    return null;
                }
                Raster raster = sampled.getRaster();
                int sourceChannels = raster.getNumBands();
                int effectiveChannels = sourceChannels >= 3 && channelsAreGrayscale(raster) ? 1
                        : Math.min(3, sourceChannels);
                return new ImageInfo(width, height, depth, sourceChannels, effectiveChannels);
            } finally {
                reader.dispose();
            }
        }
    }

    private static boolean channelsAreGrayscale(Raster raster) {
        if (raster.getNumBands() < 3) {
            return false;
        }
        double min = Double.POSITIVE_INFINITY;
        double max = Double.NEGATIVE_INFINITY;
        for (int y = 0; y < raster.getHeight(); y++) {
            for (int x = 0; x < raster.getWidth(); x++) {
                for (int c = 0; c < 3; c++) {
                    double value = raster.getSampleDouble(x, y, c);
                    min = Math.min(min, value);
                    max = Math.max(max, value);
                }
            }
        }
        double tolerance = Math.max(1d, (max - min) * GRAYSCALE_CHANNEL_TOLERANCE);
        for (int y = 0; y < raster.getHeight(); y++) {
            for (int x = 0; x < raster.getWidth(); x++) {
                double first = raster.getSampleDouble(x, y, 0);
                if (Math.abs(first - raster.getSampleDouble(x, y, 1)) > tolerance
                        || Math.abs(first - raster.getSampleDouble(x, y, 2)) > tolerance) {
                    return false;
                }
            }
        }
        return true;
    }

    private static ChannelPlan channelPlan(Split train, Split val, Framework framework) {
        if (framework != Framework.STARDIST) {
            return new ChannelPlan(0, false, false);
        }
        List<Pair> pairs = new ArrayList<Pair>(train.pairs);
        pairs.addAll(val.pairs);
        boolean requiresRgb = false;
        Set<Integer> sourceChannels = new HashSet<Integer>();
        for (Pair pair : pairs) {
            requiresRgb |= pair.effectiveImageChannels > 1;
            sourceChannels.add(pair.sourceImageChannels);
        }
        int targetChannels = requiresRgb ? 3 : 1;
        boolean normalizationRequired = false;
        for (Pair pair : pairs) {
            if (pair.sourceImageChannels != targetChannels) {
                normalizationRequired = true;
                break;
            }
        }
        return new ChannelPlan(targetChannels, normalizationRequired, sourceChannels.size() > 1);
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

    private static void linkOnly(Path source, Path target) throws IOException {
        Files.createDirectories(target.getParent());
        try {
            Files.createSymbolicLink(target, source.toAbsolutePath());
            return;
        } catch (UnsupportedOperationException | SecurityException | IOException e) {
            // Fall through to hard links. Copying is intentionally avoided for training datasets.
        }
        Files.createLink(target, source.toAbsolutePath());
    }

    private static String uniqueBaseName(String base, Set<String> used) {
        String safe = base == null || base.isEmpty() ? "sample" : base;
        String candidate = safe;
        int suffix = 1;
        while (!used.add(candidate)) {
            candidate = safe + "-" + suffix++;
        }
        return candidate;
    }

    private static Set<String> imageKeys(File image) {
        LinkedHashSet<String> keys = new LinkedHashSet<String>();
        String stem = removeExtension(image.getName());
        keys.add(stem.toLowerCase(Locale.ROOT));
        keys.add(canonicalImageKey(image));
        return keys;
    }

    private static String canonicalImageKey(File image) {
        return stripSuffix(removeExtension(image.getName()), IMAGE_SUFFIXES).toLowerCase(Locale.ROOT);
    }

    private static String canonicalMaskKey(File mask) {
        return stripSuffix(removeExtension(mask.getName()), MASK_SUFFIXES).toLowerCase(Locale.ROOT);
    }

    private static String stripSuffix(String stem, List<String> suffixes) {
        String lower = stem.toLowerCase(Locale.ROOT);
        for (String suffix : suffixes) {
            if (lower.endsWith(suffix)) {
                return stem.substring(0, stem.length() - suffix.length());
            }
        }
        return stem;
    }

    private static String maskSuffix(File mask) {
        String stem = removeExtension(mask.getName()).toLowerCase(Locale.ROOT);
        for (String suffix : MASK_SUFFIXES) {
            if (stem.endsWith(suffix)) {
                return suffix;
            }
        }
        return null;
    }

    private static boolean hasExtension(File file, Set<String> extensions) {
        String name = file.getName().toLowerCase(Locale.ROOT);
        for (String extension : extensions) {
            if (name.endsWith(extension)) {
                return true;
            }
        }
        return false;
    }

    private static String extension(File file) {
        String name = file.getName();
        int dot = name.lastIndexOf('.');
        return dot < 0 ? "" : name.substring(dot).toLowerCase(Locale.ROOT);
    }

    private static String extensionOrDefault(File file, String defaultExtension) {
        String ext = extension(file);
        return ext.isEmpty() ? defaultExtension : ext;
    }

    private static String removeExtension(String name) {
        int dot = name.lastIndexOf('.');
        return dot < 0 ? name : name.substring(0, dot);
    }

    private static String safeFileName(String name) {
        String clean = name == null ? "" : name.trim();
        clean = clean.replaceAll("[^A-Za-z0-9._-]+", "_");
        clean = clean.replaceAll("_+", "_");
        if (clean.isEmpty() || ".".equals(clean) || "..".equals(clean)) {
            return "dataset";
        }
        return clean;
    }

    private static void increment(Map<String, Integer> counts, String key) {
        counts.put(key, counts.getOrDefault(key, 0) + 1);
    }

    private static void addExample(List<String> examples, String value) {
        if (examples.size() < MAX_REPORTED_ITEMS) {
            examples.add(value);
        }
    }

    private static String firstItems(List<String> examples) {
        return examples.isEmpty() ? "" : " (" + String.join(", ", examples) + ")";
    }

    private static void log(Consumer<String> logConsumer, String message) {
        if (logConsumer != null) {
            logConsumer.accept(message);
        }
    }

    public static final class PreparedDataset implements AutoCloseable {
        private final AnnotationCache cache;

        @Override public void close() throws IOException {
            if (cache != null) cache.close();
        }

        private final File spatialSource;
        public String getSpatialSource() { return spatialSource == null ? null : spatialSource.getAbsolutePath(); }
        private final File datasetRoot;
        private final boolean generated;
        private final Summary summary;
        private final int targetImageChannels;
        private final Dimensionality dimensionality;

        private PreparedDataset(File datasetRoot, boolean generated, Summary summary, int targetImageChannels,
                Dimensionality dimensionality, File spatialSource, AnnotationCache cache) {
            this.cache = cache;
            this.spatialSource = spatialSource;
            this.datasetRoot = datasetRoot;
            this.generated = generated;
            this.summary = summary;
            this.targetImageChannels = targetImageChannels;
            this.dimensionality = dimensionality;
        }

        public File getDatasetRoot() {
            return datasetRoot;
        }

        public boolean isGenerated() {
            return generated;
        }

        public Summary getSummary() {
            return summary;
        }

        /**
         * Returns the channel count selected for training, or zero when the
         * target backend manages channels itself.
         *
         * @return the target image channel count.
         */
        public int getTargetImageChannels() {
            return targetImageChannels;
        }

        /**
         * Returns the image channel mode expected by StarDist.
         *
         * @return {@code rgb} for three channels, otherwise {@code grayscale}.
         */
        public String getImageChannels() {
            return targetImageChannels == 3 ? "rgb" : "grayscale";
        }

        public Dimensionality getDimensionality() {
            return dimensionality;
        }

        public boolean is3D() {
            return dimensionality == Dimensionality.THREE_D;
        }
    }

    public static final class Summary {
        private String sourceDescription = "";
        private int sourceImages;
        private int sourceMasks;
        private int missingMasks;
        private int shapeMismatches;
        private int ambiguousResolved;
        private int ambiguousDropped;
        private int emptyMasks;
        private int unsupportedMasks;
        private int unreadablePairs;
        private int multichannelMasks;
        private int suspiciousMasks;
        private int oneChannelImages;
        private int twoChannelImages;
        private int threeOrMoreChannelImages;
        private int effectiveGrayscaleRgbImages;
        private int targetImageChannels;
        private long objects;
        private boolean generatedValidationSplit;
        private boolean explicitValidationSplit;
        private boolean channelNormalizationRequired;
        private Dimensionality dimensionality = Dimensionality.TWO_D;
        private final List<String> missingMaskExamples = new ArrayList<String>();
        private final List<String> shapeMismatchExamples = new ArrayList<String>();
        private final List<String> ambiguousExamples = new ArrayList<String>();
        private final List<String> unsupportedMaskExamples = new ArrayList<String>();
        private final List<String> unreadableExamples = new ArrayList<String>();
        private final List<String> multichannelExamples = new ArrayList<String>();
        private final List<String> suspiciousMaskExamples = new ArrayList<String>();

        private boolean requiresFilteredDataset() {
            return shapeMismatches > 0 || ambiguousResolved > 0 || ambiguousDropped > 0
                    || unsupportedMasks > 0 || unreadablePairs > 0 || missingMasks > 0;
        }

        private void countImageChannels(int sourceChannels, int effectiveChannels) {
            if (sourceChannels <= 1) {
                oneChannelImages++;
            } else if (sourceChannels == 2) {
                twoChannelImages++;
            } else {
                threeOrMoreChannelImages++;
                if (effectiveChannels == 1) {
                    effectiveGrayscaleRgbImages++;
                }
            }
        }
    }

    private static final class Discovery {
        private final LayoutResult train;
        private final LayoutResult val;
        private final boolean directlyDigestible;
        private final String description;

        private Discovery(LayoutResult train, LayoutResult val, boolean directlyDigestible, String description) {
            this.train = train;
            this.val = val;
            this.directlyDigestible = directlyDigestible;
            this.description = description;
        }
    }

    private static final class LayoutResult {
        private final String name;
        private final boolean directlyDigestible;
        private final List<RawPair> rawPairs;

        private LayoutResult(String name, boolean directlyDigestible, List<RawPair> rawPairs) {
            this.name = name;
            this.directlyDigestible = directlyDigestible;
            this.rawPairs = rawPairs;
        }
    }

    private static final class SplitLayout {
        private final File imageRoot;
        private final File maskRoot;
        private final boolean directlyDigestible;

        private SplitLayout(File imageRoot, File maskRoot, boolean directlyDigestible) {
            this.imageRoot = imageRoot;
            this.maskRoot = maskRoot;
            this.directlyDigestible = directlyDigestible;
        }
    }

    private static final class Split {
        private final String name;
        private final List<Pair> pairs;

        private Split(String name, List<Pair> pairs) {
            this.name = name;
            this.pairs = pairs == null ? Collections.<Pair>emptyList() : pairs;
        }
    }

    private static final class SplitPair {
        private final List<Pair> train;
        private final List<Pair> val;

        private SplitPair(List<Pair> train, List<Pair> val) {
            this.train = train;
            this.val = val;
        }
    }

    private static final class RawPair {
        private File annotationDirectory;
        private List<File> annotationDirectories;
        private final File image;
        private final File mask;
        private final String key;
        private final boolean missingMask;
        private final boolean resolvedAmbiguity;
        private final List<File> ambiguousMasks;

        private RawPair(File image, File mask, String key, boolean missingMask,
                boolean resolvedAmbiguity, List<File> ambiguousMasks) {
            this.image = image;
            this.mask = mask;
            this.key = key;
            this.missingMask = missingMask;
            this.resolvedAmbiguity = resolvedAmbiguity;
            this.ambiguousMasks = ambiguousMasks;
        }

        private static RawPair paired(File image, File mask, String key, boolean resolvedAmbiguity) {
            return new RawPair(image, mask, key, false, resolvedAmbiguity, null);
        }

        private static RawPair missing(File image) {
            return new RawPair(image, null, canonicalImageKey(image), true, false, null);
        }

        private static RawPair ambiguous(File image, List<File> masks) {
            return new RawPair(image, null, canonicalImageKey(image), false, false, masks);
        }
    }

    private static final class Pair {
        private File annotation;
        private final File image;
        private final File mask;
        private final String key;
        private final int objectCount;
        private final int sourceImageChannels;
        private final int effectiveImageChannels;
        private final int depth;

        private Pair(File image, File mask, String key, int objectCount,
                int sourceImageChannels, int effectiveImageChannels, int depth) {
            this.annotation = mask;
            this.image = image;
            this.mask = mask;
            this.key = key;
            this.objectCount = objectCount;
            this.sourceImageChannels = sourceImageChannels;
            this.effectiveImageChannels = effectiveImageChannels;
            this.depth = depth;
        }
    }

    private static final class ChannelPlan {
        private final int targetChannels;
        private final boolean normalizationRequired;
        private final boolean stratify;

        private ChannelPlan(int targetChannels, boolean normalizationRequired, boolean stratify) {
            this.targetChannels = targetChannels;
            this.normalizationRequired = normalizationRequired;
            this.stratify = stratify;
        }
    }

    private static final class MaskCandidate {
        private final File file;
        private final String extension;
        private final String suffix;

        private MaskCandidate(File file, String extension, String suffix) {
            this.file = file;
            this.extension = extension;
            this.suffix = suffix;
        }
    }

    private static final class AmbiguityChoice {
        private final MaskCandidate mask;
        private final boolean resolvedAmbiguity;

        private AmbiguityChoice(MaskCandidate mask, boolean resolvedAmbiguity) {
            this.mask = mask;
            this.resolvedAmbiguity = resolvedAmbiguity;
        }
    }

    private static final class PairStats {
        private boolean unreadable;
        private boolean shapeMismatch;
        private boolean unsupportedMask;
        private boolean emptyMask;
        private boolean multichannelMask;
        private boolean suspiciousContinuousMask;
        private int objectCount;
        private int sourceImageChannels;
        private int effectiveImageChannels;
        private int depth;
    }

    private static final class MaskStats {
        private int width;
        private int height;
        private int depth;
        private int numBands;
        private boolean floatData;
        private boolean suspiciousContinuousLike;
        private int objectCount;
    }

    private static final class ImageInfo {
        private final int width;
        private final int height;
        private final int depth;
        private final int sourceChannels;
        private final int effectiveChannels;

        private ImageInfo(int width, int height, int depth, int sourceChannels, int effectiveChannels) {
            this.width = width;
            this.height = height;
            this.depth = depth;
            this.sourceChannels = sourceChannels;
            this.effectiveChannels = effectiveChannels;
        }
    }
}
