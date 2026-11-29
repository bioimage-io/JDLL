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
