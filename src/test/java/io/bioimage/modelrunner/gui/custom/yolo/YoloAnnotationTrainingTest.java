package io.bioimage.modelrunner.gui.custom.yolo;

import java.awt.image.BufferedImage;
import java.nio.file.Files;
import java.nio.file.Path;
import javax.imageio.ImageIO;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import static org.junit.Assert.*;

public class YoloAnnotationTrainingTest {
    @Rule public TemporaryFolder temporary = new TemporaryFolder();

    @Test public void yamlKeepsClassNamesAndPrefersRasterToGeoJson() throws Exception {
        Path root = temporary.getRoot().toPath();
        Path dataset = Files.createDirectory(root.resolve("data"));
        Path train = Files.createDirectories(dataset.resolve("images/train"));
        Path val = Files.createDirectories(dataset.resolve("images/val"));
        Path labels = Files.createDirectories(dataset.resolve("labels/train"));
        Path masks = Files.createDirectories(dataset.resolve("masks/val"));
        BufferedImage image = new BufferedImage(128, 128, BufferedImage.TYPE_BYTE_GRAY);
        ImageIO.write(image, "png", train.resolve("a.png").toFile());
        ImageIO.write(image, "png", val.resolve("b.png").toFile());
        String geo = "{\"type\":\"FeatureCollection\",\"features\":[{\"type\":\"Feature\",\"properties\":{\"name\":\"tumor\"},"
                + "\"geometry\":{\"type\":\"Polygon\",\"coordinates\":[[[12,12],[70,12],[40,68],[12,12]]]}}]}";
        Files.writeString(labels.resolve("a.geojson"), geo);
        Files.writeString(val.resolve("b.geojson"), geo);
        for (int y = 32; y < 96; y++) for (int x = 32; x < 96; x++) image.getRaster().setSample(x, y, 0, 1);
        ImageIO.write(image, "png", masks.resolve("b_labels.png").toFile());
        Path original = dataset.resolve("data.yaml");
        Files.writeString(original, "train:\n  - images/train\nval: images/val\nnames:\n  0: normal\n  1: tumor\n");
        Path yaml = YoloDatasetPreparer.prepare(original.toString(), "model", root.resolve("models").toString(), 128, s -> {}).toPath();
        String mapping = Files.readString(yaml);
        assertTrue(mapping.contains("0: 'normal'"));
        assertTrue(mapping.contains("1: 'tumor'"));
        for (String split : new String[]{"train", "val"}) {
            try (java.util.stream.Stream<Path> files = Files.list(yaml.getParent().resolve("labels").resolve(split))) {
                assertTrue(Files.readString(files.findFirst().get()).startsWith(split.equals("train") ? "1 " : "0 "));
            }
        }
    }

    @Test public void displayNamesDoNotCreateDetectionClasses() throws Exception {
        Path root = temporary.getRoot().toPath();
        Path data = root.resolve("dataset");
        for (String split : new String[]{"train", "val"}) {
            Path images = Files.createDirectories(data.resolve(split).resolve("images"));
            BufferedImage image = new BufferedImage(128, 128, BufferedImage.TYPE_BYTE_GRAY);
            ImageIO.write(image, "png", images.resolve("case.png").toFile());
            String feature = "{\"type\":\"Feature\",\"properties\":{\"name\":\"individual-" + split
                    + "\"},\"geometry\":{\"type\":\"Polygon\",\"coordinates\":[[[12,12],[40,18],[28,50],[12,12]]]}}";
            Files.writeString(images.resolve("case.geojson"), "{\"type\":\"FeatureCollection\",\"features\":[" + feature + "]}");
        }
        Path yaml = YoloDatasetPreparer.prepare(data.toString(), "model", root.resolve("models").toString(), 128, s -> {}).toPath();
        String config = Files.readString(yaml);
        assertTrue(config.contains("0: 'object'"));
        assertFalse(config.contains("individual-"));
        for (String split : new String[]{"train", "val"}) {
            try (java.util.stream.Stream<Path> labels = Files.list(yaml.getParent().resolve("labels").resolve(split))) {
                Path annotation = labels.findFirst().get();
                assertTrue(Files.readString(annotation).startsWith("0 "));
            }
        }
    }
}
