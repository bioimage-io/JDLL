package io.bioimage.modelrunner.gui.custom.training;

import java.io.*;
import java.util.*;
import java.util.concurrent.CopyOnWriteArrayList;

/** Per-image native sidecar, raster/detection label, then GeoJSON precedence. */
public final class TrainingAnnotations {
    private static final List<TrainingAnnotationReader> readers = new CopyOnWriteArrayList<>();

    private TrainingAnnotations() {}

    public static synchronized void register(TrainingAnnotationReader reader) {
        for (TrainingAnnotationReader r : readers) if (r.getClass() == reader.getClass()) return;
        readers.add(Objects.requireNonNull(reader));
    }

    public static final class Match {
        public final File file;
        public final RoiAnnotations annotations;

        Match(File file, RoiAnnotations annotations) {
            this.file = file;
            this.annotations = annotations;
        }
    }

    public static List<File> sameStem(File image, File directory, String extension) {
        String name = image.getName();
        int dot = name.lastIndexOf('.');
        name = (dot < 0 ? name : name.substring(0, dot)) + extension;
        File adjacent = new File(image.getParentFile(), name);
        return directory == null || directory.equals(image.getParentFile())
                ? Collections.singletonList(adjacent)
                : Arrays.asList(adjacent, new File(directory, name));
    }

    public static boolean hasCandidate(File image, File directory) {
        for (TrainingAnnotationReader reader : readers)
            for (File f : reader.candidates(image, directory)) if (f.isFile()) return true;
        return sameStem(image, directory, ".geojson").stream().anyMatch(File::isFile);
    }

    public static boolean hasCandidateInDirectories(File image, List<File> directories) {
        for (File directory : directories) if (hasCandidate(image, directory)) return true;
        return false;
    }

    public static Match resolve(
            File image, File directory, boolean hasNativeLabel, boolean detection)
            throws IOException {
        return resolveInDirectories(image, Collections.singletonList(directory), hasNativeLabel, detection);
    }

    /** Apply format precedence across every candidate directory before falling back to GeoJSON. */
    public static Match resolveInDirectories(
            File image, List<File> directories, boolean hasNativeLabel, boolean detection) throws IOException {
        Match empty = null;
        for (TrainingAnnotationReader reader : readers) {
            Set<File> candidates = new LinkedHashSet<>();
            for (File directory : directories) candidates.addAll(reader.candidates(image, directory));
            for (File file : candidates) {
                if (!file.isFile()) continue;
                RoiAnnotations annotations = forImage(image, detection);
                try {
                    reader.read(file, annotations);
                } catch (IOException e) {
                    throw new IOException("Cannot read " + file + ": " + e.getMessage(), e);
                }
                if (!annotations.eligible(detection).isEmpty()) return new Match(file, annotations);
                if (empty == null && annotations.explicitlyEmpty())
                    empty = new Match(file, annotations);
            }
        }
        if (hasNativeLabel) return null;
        Set<File> geoJson = new LinkedHashSet<>();
        for (File directory : directories) geoJson.addAll(sameStem(image, directory, ".geojson"));
        for (File file : geoJson)
            if (file.isFile()) {
                RoiAnnotations annotations = forImage(image, detection);
                GeoJsonAnnotations.read(file, annotations);
                if (!annotations.eligible(detection).isEmpty() || annotations.explicitlyEmpty())
                    return new Match(file, annotations);
            }
        return empty;
    }

    private static RoiAnnotations forImage(File image, boolean detection) throws IOException {
        SegmentationImageGeometry geometry = SegmentationImageGeometry.read(image);
        if (geometry.spatialDepth() <= 0)
            throw new IOException("Training requires resolved XY or ZYX geometry: " + image);
        return new RoiAnnotations(
                geometry.width(), geometry.height(), geometry.spatialDepth(), detection);
    }
}
