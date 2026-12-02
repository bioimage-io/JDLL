package io.bioimage.modelrunner.gui.custom.training;

import static org.junit.Assert.*;
import java.awt.image.BufferedImage;
import java.io.*;
import java.nio.file.*;
import java.util.List;
import javax.imageio.ImageIO;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import com.google.gson.*;

public class RoiTrainingTest {
    @Rule public TemporaryFolder tmp = new TemporaryFolder();

    @Test
    public void admissionIncludesExactFitAndConsidersSmallerSourcesAfterSpill() throws Exception {
        assertEquals(16L << 20, AnnotationCache.budget(-1));
        assertEquals(512L << 20, AnnotationCache.budget(16L << 30));
        File original = tmp.newFile("example.xml");
        Path root = tmp.newFolder("indices").toPath();
        RoiAnnotations small = new RoiAnnotations(10, 10, 1);
        small.region("one", null, false).add(0, 3, 5, 6);
        long cost = Files.size(small.write(root, original)) + 24;
        Path job;
        try (AnnotationCache cache = new AnnotationCache(root, cost)) {
            job = cache.directory();
            RoiAnnotations large = new RoiAnnotations(128, 128, 1);
            assertTrue(large.write(cache, original).toString().endsWith(".jroi"));
            assertTrue(small.write(cache, original).toString().endsWith(".jref"));
            assertTrue(small.write(cache, original).toString().endsWith(".jroi"));
            AnnotationCache.recover(root);
            assertTrue(Files.isDirectory(job));
        }
        assertFalse(Files.exists(job));
        assertTrue(original.isFile());
    }

    @Test
    public void liveReadersProtectCacheAndDeadWorkersAreReclaimed() throws Exception {
        String python = System.getenv("JDLL_TEST_PYTHON");
        org.junit.Assume.assumeTrue(python != null);
        File original = tmp.newFile("source.xml");
        RoiAnnotations objects = new RoiAnnotations(18, 12, 1);
        objects.region("cell", null, false).add(0, 3, 5, 12);
        Path root = tmp.newFolder("workers").toPath();
        try (AnnotationCache parent = new AnnotationCache(root, 2048);
             AnnotationCache concurrent = new AnnotationCache(root, 0)) {
            Path resident = objects.write(parent, original);
            Path independent = objects.write(concurrent, original);
            Path ready = tmp.getRoot().toPath().resolve("ready");
            String code = "import sys; from pathlib import Path; from jdll_roi import open_index; "
                    + "a=open_index(sys.argv[1]); Path(sys.argv[2]).touch(); sys.stdin.readline(); "
                    + "assert a.read((3,slice(5,12))).tolist()==[1]*7; print('ok',flush=True); sys.stdin.readline()";
            Process worker = new ProcessBuilder(python, "-c", code, resident.toString(), ready.toString())
                    .redirectError(ProcessBuilder.Redirect.INHERIT).start();
            try {
                long deadline = System.nanoTime() + java.util.concurrent.TimeUnit.SECONDS.toNanos(45);
                while (!Files.exists(ready) && worker.isAlive() && System.nanoTime() < deadline) Thread.sleep(25);
                assertTrue("Worker did not acquire the reader lease", Files.exists(ready));
                parent.close();
                AnnotationCache.recover(root);
                assertTrue(Files.exists(resident));
                worker.getOutputStream().write(10);
                worker.getOutputStream().flush();
                assertEquals("ok", new BufferedReader(new InputStreamReader(worker.getInputStream())).readLine());
            } finally {
                worker.destroyForcibly();
                assertTrue(worker.waitFor(30, java.util.concurrent.TimeUnit.SECONDS));
            }
            AnnotationCache.recover(root);
            assertFalse(Files.exists(parent.directory()));
            assertTrue(Files.isRegularFile(independent));
            // Continuation opens a fresh index for the original annotation reference.
            try (AnnotationCache child = new AnnotationCache(root, 0)) {
                Path rebuilt = objects.write(child, original);
                assertArrayEquals(Files.readAllBytes(independent), Files.readAllBytes(rebuilt));
            }
            assertTrue(original.isFile());
        }
    }

    @Test
    public void pythonReadsResidentAndSpilledJavaIndices() throws Exception {
        String python = System.getenv("JDLL_TEST_PYTHON");
        org.junit.Assume.assumeTrue(python != null);
        File original = tmp.newFile("field.xml");
        RoiAnnotations rois = new RoiAnnotations(100, 100, 1);
        rois.region("first", null, false).add(0, 4, 17, 26);
        Path base = tmp.newFolder("cache").toPath();
        try (AnnotationCache ram = new AnnotationCache(base, 65536);
                AnnotationCache disk = new AnnotationCache(base, 0)) {
            Path a = rois.write(ram, original), b = rois.write(disk, original);
            assertTrue(a.toString().endsWith(".jref"));
            assertTrue(b.toString().endsWith(".jroi"));
            String check = "import sys,numpy as np; from jdll_roi import open_index; "
                    + "a,b=map(open_index,sys.argv[1:]); assert a.source==b.source; "
                    + "np.testing.assert_equal(a.read(),b.read()); "
                    + "assert a.window_counts(([4],[16,17,18,26])) == {1:2}";
            Process worker = new ProcessBuilder(python, "-c", check, a.toString(), b.toString())
                    .redirectErrorStream(true).start();
            String output = new String(worker.getInputStream().readAllBytes(), java.nio.charset.StandardCharsets.UTF_8);
            assertEquals(output, 0, worker.waitFor());
        }
    }

    @Test
    public void geoJsonWithHoleAndMultipartRetainsOneInstance() throws Exception {
        File image = tmp.newFile("case.png");
        ImageIO.write(new BufferedImage(16, 16, BufferedImage.TYPE_BYTE_GRAY), "png", image);
        File geo = tmp.newFile("case.geojson");
        String shell = "[[1,1],[9,1],[9,9],[1,9],[1,1]]";
        String hole = "[[3,3],[6,3],[6,6],[3,6],[3,3]]";
        String island = "[[12,1],[14,1],[14,3],[12,3],[12,1]]";
        Files.writeString(
                geo.toPath(),
                "{\"type\":\"FeatureCollection\",\"features\":[{\"type\":\"Feature\","
                        + "\"properties\":{\"object_id\":\"one\"},\"geometry\":{\"type\":\"MultiPolygon\",\"coordinates\":[["
                        + shell
                        + ","
                        + hole
                        + "],["
                        + island
                        + "]]}}]}");
        assertNull(TrainingAnnotations.resolve(image, null, true, false));
        RoiAnnotations labels = TrainingAnnotations.resolve(image, null, false, false).annotations;
        assertEquals(1, labels.eligible(false).size());
        Path file = labels.write(tmp.getRoot().toPath(), geo);
        try (DataInputStream in = new DataInputStream(Files.newInputStream(file))) {
            assertEquals(
                    "JDROI001",
                    new String(in.readNBytes(8), java.nio.charset.StandardCharsets.US_ASCII));
            JsonObject header =
                    JsonParser.parseString(
                                    new String(
                                            in.readNBytes(in.readInt()),
                                            java.nio.charset.StandardCharsets.UTF_8))
                            .getAsJsonObject();
            int runs =
                    header.getAsJsonArray("objects")
                            .get(0)
                            .getAsJsonObject()
                            .get("runs")
                            .getAsInt();
            boolean[][] mask = new boolean[16][16];
            for (int i = 0; i < runs; i++) {
                assertEquals(0, Integer.reverseBytes(in.readInt()));
                int y = Integer.reverseBytes(in.readInt()),
                        start = Integer.reverseBytes(in.readInt()),
                        end = Integer.reverseBytes(in.readInt());
                assertEquals(1, Integer.reverseBytes(in.readInt()));
                java.util.Arrays.fill(mask[y], start, end, true);
            }
            for (int y = 0; y < 16; y++)
                for (int x = 0; x < 16; x++)
                    assertEquals(
                            x >= 1
                                            && x < 9
                                            && y >= 1
                                            && y < 9
                                            && !(x >= 3 && x < 6 && y >= 3 && y < 6)
                                    || x >= 12 && x < 14 && y >= 1 && y < 3,
                            mask[y][x]);
        }
    }
    @Test
    public void exportedDetectionBoxesKeepFractionalBoundsAndEmptyCollectionsAreNegatives() throws Exception {
        File image = tmp.newFile("field.png");
        ImageIO.write(new BufferedImage(16, 16, BufferedImage.TYPE_BYTE_GRAY), "png", image);
        File geo = tmp.newFile("field.geojson");
        String polygon = "{\"type\":\"Polygon\",\"coordinates\":[[[1.25,2],[3.75,2],[3.75,4],[1.25,4],[1.25,2]]]}";
        String feature = "{\"type\":\"Feature\",\"properties\":{\"confidence\":0.9,\"class_id\":0},\"geometry\":" + polygon + "}";
        Files.writeString(geo.toPath(), "{\"type\":\"FeatureCollection\",\"features\":[" + feature + "]}");
        assertNull(TrainingAnnotations.resolve(image, null, false, false));
        RoiAnnotations.Region box = TrainingAnnotations.resolve(image, null, false, true).annotations.eligible(true).get(0);
        assertEquals(1.25, box.detectionBounds().getMinX(), 0);
        assertEquals(3.75, box.detectionBounds().getMaxX(), 0);
        Files.writeString(geo.toPath(), "{\"type\":\"FeatureCollection\",\"features\":[]}");
        assertTrue(TrainingAnnotations.resolve(image, null, false, false).annotations.explicitlyEmpty());
    }
}
