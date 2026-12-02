package io.bioimage.modelrunner.gui.custom.training;

import com.google.gson.Gson;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;

/** Host-neutral pixel spans. Each entry represents one annotated object across its Z slices. */
public final class RoiAnnotations {
    public final int width, height, depth;
    public final boolean detection;
    private int sourceEntries;
    private final List<Region> regions = new ArrayList<>();

    public RoiAnnotations(int width, int height, int depth) {
        this(width, height, depth, false);
    }

    public RoiAnnotations(int width, int height, int depth, boolean detection) {
        if (width < 1 || height < 1 || depth < 1)
            throw new IllegalArgumentException("Invalid annotation dimensions");
        this.width = width;
        this.height = height;
        this.depth = depth;
        this.detection = detection;
    }

    public void ignoredEntry() {
        sourceEntries++;
    }

    public boolean explicitlyEmpty() {
        return sourceEntries == 0;
    }

    public Region region(String name, Integer classId, boolean rectangle) {
        Region region = new Region(name, classId, rectangle);
        regions.add(region);
        sourceEntries++;
        return region;
    }

    public List<Region> eligible(boolean detection) {
        boolean includeRectangles =
                detection || regions.stream().anyMatch(r -> !r.rectangle && r.size > 0);
        List<Region> selected = new ArrayList<>();
        for (Region r : regions)
            if ((r.size > 0 || (detection && r.detectionBounds != null))
                    && (includeRectangles || !r.rectangle)) selected.add(r);
        return selected;
    }

    public final class Region {
        public final String name;
        public final Integer classId;
        public final boolean rectangle;
        private int[] runs = new int[32];
        private int size;
        private int left = width, top = height, right, bottom;
        private java.awt.geom.Rectangle2D detectionBounds;

        private Region(String name, Integer classId, boolean rectangle) {
            this.name = name == null ? "" : name.trim();
            this.classId = classId;
            this.rectangle = rectangle;
        }

        /** Half-open horizontal interval. Rows belonging to different ROIs may overlap. */
        public void add(int z, int y, int x0, int x1) throws IOException {
            if (z < 0 || z >= depth || y < 0 || y >= height || x0 < 0 || x1 > width || x0 >= x1)
                throw new IOException(
                        "ROI "
                                + name
                                + " has a run outside the image at "
                                + z
                                + ","
                                + y
                                + ","
                                + x0);
            if (size == runs.length) runs = Arrays.copyOf(runs, Math.multiplyExact(size, 2));
            runs[size++] = z;
            runs[size++] = y;
            runs[size++] = x0;
            runs[size++] = x1;
            left = Math.min(left, x0);
            top = Math.min(top, y);
            right = Math.max(right, x1);
            bottom = Math.max(bottom, y + 1);
        }

        public java.awt.Rectangle bounds() {
            return new java.awt.Rectangle(left, top, right - left, bottom - top);
        }

        public void setDetectionBounds(java.awt.geom.Rectangle2D value) {
            java.awt.geom.Rectangle2D clipped =
                    value.createIntersection(new java.awt.Rectangle(width, height));
            if (!clipped.isEmpty())
                detectionBounds =
                        detectionBounds == null ? clipped : detectionBounds.createUnion(clipped);
        }

        public java.awt.geom.Rectangle2D detectionBounds() {
            return detectionBounds != null ? detectionBounds : bounds();
        }

        private int compare(int a, int b) {
            for (int k = 0; k < 3; k++) {
                int cmp = Integer.compare(runs[4 * a + k], runs[4 * b + k]);
                if (cmp != 0) return cmp;
            }
            return 0;
        }

        private void normalize() {
            int count = size / 4;
            for (int i = 1; i < count; i++)
                if (compare(i - 1, i) > 0) {
                    Integer[] order = new Integer[count];
                    for (int n = 0; n < count; n++) order[n] = n;
                    Arrays.sort(order, this::compare);
                    int[] sorted = new int[size];
                    for (int n = 0; n < count; n++)
                        System.arraycopy(runs, 4 * order[n], sorted, 4 * n, 4);
                    runs = sorted;
                    break;
                }
            int out = 0;
            for (int i = 0; i < size; i += 4) {
                if (out > 0
                        && runs[out - 4] == runs[i]
                        && runs[out - 3] == runs[i + 1]
                        && runs[out - 1] >= runs[i + 2])
                    runs[out - 1] = Math.max(runs[out - 1], runs[i + 3]);
                else {
                    System.arraycopy(runs, i, runs, out, 4);
                    out += 4;
                }
            }
            size = out;
        }
    }

    /**
     * Versioned, memory-mappable object runs, written once and published only after the file is
     * complete.
     */
    public Path write(Path directory, File source) throws IOException {
        return write(directory, source, null, detection);
    }

    public Path write(AnnotationCache cache, File source) throws IOException {
        return write(cache.directory(), source, cache, detection);
    }

    public Path writeDetectionGeometry(AnnotationCache cache, File source) throws IOException {
        return write(cache.directory(),source,cache,true);
    }

    private Path write(Path directory, File source, AnnotationCache cache, boolean detection) throws IOException {
        List<Region> selected = eligible(detection);
        Map<String, Object> header = new LinkedHashMap<>();
        header.put(
                "shape", depth == 1 ? new int[] {height, width} : new int[] {depth, height, width});
        header.put("source", source.getCanonicalPath());
        List<Map<String, Object>> objects = new ArrayList<>();
        for (Region r : selected) {
            r.normalize();
            Map<String, Object> object = new LinkedHashMap<>();
            object.put("name", r.name);
            if (r.classId != null) object.put("class_id", r.classId);
            object.put("runs", r.size / 4);
            objects.add(object);
        }
        header.put("objects", objects);
        byte[] json = new Gson().toJson(header).getBytes(StandardCharsets.UTF_8);
        long count = selected.stream().mapToLong(r -> r.size / 4).sum();
        long bytes = 12L + json.length + 28L * count + 4L * (1L + (long) height * depth);
        if (cache != null) {
            long bookkeeping = 12L * (selected.size() + 1);
            Path reference = cache.store(bytes, bookkeeping, out -> encode(out, selected, json));
            if (reference != null) return reference;
        }
        Files.createDirectories(directory);
        Path temp = Files.createTempFile(directory, "labels-", ".tmp");
        Path target = temp.resolveSibling(temp.getFileName().toString().replace(".tmp", ".jroi"));
        try {
            try (DataOutputStream out =
                    new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(temp)))) {
                encode(out, selected, json);
            }
            Files.move(temp, target);
            return target;
        } finally {
            Files.deleteIfExists(temp);
        }
    }

    private void encode(DataOutputStream out, List<Region> selected, byte[] json) throws IOException {
        out.writeBytes("JDROI001");
        out.writeInt(json.length);
        out.write(json);
        int[] offsets = new int[Math.addExact(Math.multiplyExact(height, depth), 1)];
        int id = 0;
        for (Region r : selected) {
            id++;
            for (int i = 0; i < r.size; i += 4) {
                offsets[r.runs[i] * height + r.runs[i + 1] + 1]++;
                for (int k = 0; k < 4; k++)
                    out.writeInt(Integer.reverseBytes(r.runs[i + k]));
                out.writeInt(Integer.reverseBytes(id));
            }
        }
        for (int i = 1; i < offsets.length; i++)
            offsets[i] = Math.addExact(offsets[i], offsets[i - 1]);
        for (int value : offsets) out.writeInt(Integer.reverseBytes(value));
        int total = offsets[offsets.length - 1], index = 0;
        int[] cursors = offsets.clone(), ends = new int[total];
        long[] ordered = new long[total];
        for (Region r : selected)
            for (int i = 0; i < r.size; i += 4) {
                int row = r.runs[i] * height + r.runs[i + 1];
                ordered[cursors[row]++] = ((long) r.runs[i + 2] << 32) | index;
                ends[index++] = r.runs[i + 3];
            }
        for (int row = 0; row + 1 < offsets.length; row++) {
            Arrays.sort(ordered, offsets[row], offsets[row + 1]);
            int maximum = 0;
            for (int pos = offsets[row]; pos < offsets[row + 1]; pos++) {
                int run = (int) ordered[pos];
                maximum = Math.max(maximum, ends[run]);
                out.writeInt(Integer.reverseBytes(run));
                out.writeInt(Integer.reverseBytes(maximum));
            }
        }
    }
}
