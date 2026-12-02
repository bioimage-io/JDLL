package io.bioimage.modelrunner.gui.custom.training;

import com.google.gson.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.*;

/** Pixel-coordinate Polygon and MultiPolygon features, including holes and per-slice features. */
final class GeoJsonAnnotations {
    private GeoJsonAnnotations() {}

    static void read(File file, RoiAnnotations output) throws IOException {
        try (Reader reader = Files.newBufferedReader(file.toPath(), StandardCharsets.UTF_8)) {
            JsonObject root = JsonParser.parseReader(reader).getAsJsonObject();
            if (!"FeatureCollection".equals(string(root, "type", "")) || root.has("crs"))
                throw new IOException("Expected a pixel-coordinate FeatureCollection in " + file);
            JsonObject meta = properties(root);
            if (!"pixel".equals(string(meta, "coordinate_system", "pixel"))
                    || !"top-left".equals(string(meta, "origin", "top-left")))
                throw new IOException("Unsupported GeoJSON coordinate system in " + file);
            for (String key : Arrays.asList("width", "height", "depth", "frames")) {
                int expected =
                        "width".equals(key)
                                ? output.width
                                : "height".equals(key)
                                        ? output.height
                                        : "depth".equals(key) ? output.depth : 1;
                if (meta.has(key) && integer(meta, key) != expected)
                    throw new IOException(key + " differs from image in " + file);
            }
            Map<String, RoiAnnotations.Region> objects = new HashMap<>();
            for (JsonElement item : root.getAsJsonArray("features")) {
                JsonObject feature = item.getAsJsonObject();
                JsonObject p = properties(feature);
                JsonObject geometry = feature.getAsJsonObject("geometry");
                String type = string(geometry, "type", "");
                if (!type.equals("Polygon") && !type.equals("MultiPolygon")) {
                    output.ignoredEntry();
                    continue;
                }
                String key = string(p, "object_id", null);
                String name = string(p, "name", "");
                Integer cls = p.has("class_id") ? integer(p, "class_id") : null;
                int z = p.has("z") ? integer(p, "z") : 0;
                int t = p.has("t") ? integer(p, "t") : 0;
                if (z < -1 || z >= output.depth || t < -1 || t > 0)
                    throw new IOException("Feature is outside the image at Z=" + z + ", T=" + t);
                RoiAnnotations.Region region = key == null ? null : objects.get(key);
                if (region == null) {
                    // The detection exporter writes a confidence and class ID for each box.
                    boolean detectionBox =
                            p.has("confidence") && cls != null && key == null && isDetectionBox(geometry);
                    region =
                            output.region(
                                    name,
                                    detectionBox && !output.detection ? null : cls,
                                    detectionBox);
                    if (key != null) objects.put(key, region);
                } else if (!region.name.equals(name) || !Objects.equals(region.classId, cls)) {
                    throw new IOException("Inconsistent class or name for object " + key);
                }
                JsonArray coordinates = geometry.getAsJsonArray("coordinates");
                for (int plane = z < 0 ? 0 : z; plane < (z < 0 ? output.depth : z + 1); plane++) {
                    if (type.equals("Polygon")) polygon(coordinates, region, output, plane);
                    else
                        for (JsonElement polygon : coordinates)
                            polygon(polygon.getAsJsonArray(), region, output, plane);
                }
            }
        } catch (RuntimeException e) {
            throw new IOException("Invalid GeoJSON " + file + ": " + e.getMessage(), e);
        }
    }

    private static boolean isDetectionBox(JsonObject geometry) {
        if (!"Polygon".equals(string(geometry, "type", ""))) return false;
        JsonArray rings = geometry.getAsJsonArray("coordinates");
        if (rings.size() != 1) return false;
        JsonArray ring = rings.get(0).getAsJsonArray();
        if (ring.size() != 5 || !ring.get(0).equals(ring.get(4))) return false;
        for (int i = 0; i < 4; i++) {
            JsonArray a = ring.get(i).getAsJsonArray(), b = ring.get(i + 1).getAsJsonArray();
            boolean vertical = a.get(0).getAsDouble() == b.get(0).getAsDouble();
            boolean horizontal = a.get(1).getAsDouble() == b.get(1).getAsDouble();
            if (vertical == horizontal) return false;
        }
        return true;
    }

    private static JsonObject properties(JsonObject object) {
        JsonElement value = object.get("properties");
        return value == null || value.isJsonNull() ? new JsonObject() : value.getAsJsonObject();
    }

    private static String string(JsonObject object, String key, String fallback) {
        return object.has(key) && !object.get(key).isJsonNull()
                ? object.get(key).getAsString()
                : fallback;
    }

    private static int integer(JsonObject p, String key) {
        return p.get(key).getAsBigDecimal().intValueExact();
    }

    private static void polygon(
            JsonArray rings, RoiAnnotations.Region region, RoiAnnotations output, int z)
            throws IOException {
        // Intersections at pixel centers. Even/odd filling is independent of hole orientation.
        Map<Integer, List<Double>> crossings = new TreeMap<>();
        double minX = Double.POSITIVE_INFINITY, minY = Double.POSITIVE_INFINITY;
        double maxX = Double.NEGATIVE_INFINITY, maxY = Double.NEGATIVE_INFINITY;
        if (rings.size() == 0) throw new IOException("Empty polygon");
        for (JsonElement ring : rings) {
            JsonArray coords = ring.getAsJsonArray();
            if (coords.size() < 4)
                throw new IOException("Polygon ring needs at least four coordinates");
            double firstX = 0, firstY = 0, prevX = 0, prevY = 0;
            for (int i = 0; i < coords.size(); i++) {
                JsonArray point = coords.get(i).getAsJsonArray();
                double x = point.get(0).getAsDouble(), y = point.get(1).getAsDouble();
                if (!Double.isFinite(x) || !Double.isFinite(y))
                    throw new IOException("Non-finite polygon coordinate");
                minX = Math.min(minX, x);
                minY = Math.min(minY, y);
                maxX = Math.max(maxX, x);
                maxY = Math.max(maxY, y);
                if (i == 0) {
                    firstX = x;
                    firstY = y;
                } else if (!output.detection || !region.rectangle) {
                    int start = Math.max(0, (int) Math.ceil(Math.min(y, prevY) - 0.5));
                    int end = Math.min(output.height, (int) Math.ceil(Math.max(y, prevY) - 0.5));
                    for (int row = start; row < end; row++) {
                        double at = prevX + (row + 0.5 - prevY) * (x - prevX) / (y - prevY);
                        crossings.computeIfAbsent(row, k -> new ArrayList<>()).add(at);
                    }
                }
                prevX = x;
                prevY = y;
            }
            if (firstX != prevX || firstY != prevY)
                throw new IOException("Polygon ring must be closed");
        }
        if (output.detection) {
            region.setDetectionBounds(
                    new java.awt.geom.Rectangle2D.Double(minX, minY, maxX - minX, maxY - minY));
        }
        for (Map.Entry<Integer, List<Double>> row : crossings.entrySet()) {
            List<Double> xs = row.getValue();
            Collections.sort(xs);
            if (xs.size() % 2 != 0) throw new IOException("Unpaired polygon crossing");
            for (int i = 0; i < xs.size(); i += 2) {
                int start = Math.max(0, (int) Math.ceil(xs.get(i) - 0.5));
                int end = Math.min(output.width, (int) Math.ceil(xs.get(i + 1) - 0.5));
                if (start < end) region.add(z, row.getKey(), start, end);
            }
        }
    }
}
