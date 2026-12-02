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

    @Test public void plannedDenseMasksKeepOriginalInstanceIdsAlignedWithBoxes() throws Exception {
        Path root=temporary.getRoot().toPath();
        Path images=Files.createDirectories(root.resolve("data/images"));
        Path masks=Files.createDirectories(root.resolve("data/masks"));
        BufferedImage mask = new BufferedImage(32,32,BufferedImage.TYPE_USHORT_GRAY);
        ImageIO.write(mask,"png",images.resolve("field.png").toFile());
        for (int y=2;y<10;y++) for (int x=3;x<11;x++) mask.getRaster().setSample(x,y,0,40000);
        for (int y=14;y<21;y++) for (int x=15;x<22;x++) mask.getRaster().setSample(x,y,0,7);
        assertTrue(ImageIO.write(mask,"png",masks.resolve("field_labels.png").toFile()));
        Path dataset=images.getParent();
        io.bioimage.modelrunner.gui.custom.training.TrainingSplit split =
                new io.bioimage.modelrunner.gui.custom.training.TrainingSplit(dataset.toFile(),root.resolve("run").toFile(),null,null);
        try (YoloDatasetPreparationResult result = YoloDatasetPreparer.prepareDetailed(dataset.toString(),"model",
                root.resolve("models").toString(),64,null,split)) {
            Path file=result.getYaml().toPath().resolveSibling("jdll_detection_sources.json");
            com.google.gson.JsonObject record=com.google.gson.JsonParser.parseString(Files.readString(file)).getAsJsonObject()
                    .entrySet().iterator().next().getValue().getAsJsonObject();
            assertEquals(2,record.getAsJsonArray("boxes").size());
            for (int i=0;i<2;i++) {
                com.google.gson.JsonArray box=record.getAsJsonArray("boxes").get(i).getAsJsonArray();
                int id=record.getAsJsonArray("mask_ids").get(i).getAsInt();
                assertEquals(id,mask.getRaster().getSample(box.get(1).getAsInt(),box.get(2).getAsInt(),0));
            }
        }
    }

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
