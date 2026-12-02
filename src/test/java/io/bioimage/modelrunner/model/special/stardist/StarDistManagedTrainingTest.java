package io.bioimage.modelrunner.model.special.stardist;

import static org.junit.Assert.*;
import com.google.gson.Gson;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import io.bioimage.modelrunner.gui.custom.training.SegmentationDatasetPreparer;
import java.awt.image.BufferedImage;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import javax.imageio.ImageIO;
import org.junit.Assume;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

public class StarDistManagedTrainingTest {
    @Rule public TemporaryFolder tmp = new TemporaryFolder();

    @Test public void generatedWorkerCompilesAsPython() throws Exception {
        String python = System.getenv("JDLL_TEST_PYTHON");
        Assume.assumeTrue(python != null);
        Path root = tmp.getRoot().toPath();
        Path script = root.resolve("worker.py");
        Files.writeString(script,StarDist.buildTrainingCode(root.toString(),null,root.resolve("model").toString(),
                "cpu","grayscale","instance",.2,StarDist.defaultTrainingConfig(1)));
        Process check = new ProcessBuilder(python,"-B","-c",
                "import sys; from pathlib import Path; p=Path(sys.argv[1]); compile(p.read_bytes(),str(p),'exec')",
                script.toString()).redirectErrorStream(true).start();
        String details = new String(check.getInputStream().readAllBytes(),java.nio.charset.StandardCharsets.UTF_8);
        assertEquals(details,0,check.waitFor());
    }

    @Test public void trainExportPreviewAndPredictWithTheGeneratedWorker() throws Exception {
        String python = System.getenv("JDLL_TEST_STARDIST_PYTHON");
        Assume.assumeTrue("Requires JDLL's StarDist Python environment", python != null);
        for (int count : new int[]{1,4}) {
            Path root = tmp.newFolder("dataset-" + count).toPath();
            for (int i = 0; i < count; i++) {
                String name = "field-" + i;
                Path image = root.resolve(name + ".tif");
                BufferedImage labels = new BufferedImage(40,40,BufferedImage.TYPE_BYTE_GRAY);
                List<Map<String,Object>> features = new ArrayList<>();
                for (int id = 0; id < 6; id++) {
                    int x = 4 + id % 3 * 12, y = 5 + id / 3 * 16;
                    for (int j = 0; j < 5; j++) for (int k = 0; k < 5; k++)
                        labels.getRaster().setSample(x + k,y + j,0,id + 1);
                    int[][] ring = {{x,y},{x+5,y},{x+5,y+5},{x,y+5},{x,y}};
                    features.add(Map.of("type","Feature","properties",Map.of("object_id","cell-"+id),
                            "geometry",Map.of("type","Polygon","coordinates",new int[][][]{ring})));
                }
                assertTrue(ImageIO.write(labels,"TIFF",image.toFile()));
                if (i%2 == 0) Files.copy(image,root.resolve(name + "_labels.tif"));
                else Files.writeString(root.resolve(name+".geojson"),
                        new Gson().toJson(Map.of("type","FeatureCollection","features",features)));
            }
            if (count > 1) {
                Path indices = tmp.newFolder("indices").toPath();
                Map<String,List<List<String>>> sources = SegmentationDatasetPreparer.discoverSourcePairs(root.toFile(),indices);
                assertEquals(2,sources.get("train").stream().filter(pair -> pair.get(1).endsWith(".jroi")).count());
                Files.writeString(root.resolve("jdll-source-pairs.json"),new Gson().toJson(sources));
            }
            Path output = tmp.getRoot().toPath().resolve("model-" + count);
            Map<String,Object> config = StarDist.defaultTrainingConfig(1);
            config.put("train_steps_per_epoch",1);
            config.put("train_batch_size",1);
            config.put("train_patch_size",Arrays.asList(32,32));
            config.put("unet_n_depth",1);
            config.put("unet_n_filter_base",4);
            config.put("validation_preview_count",1);
            String worker = StarDist.buildTrainingCode(root.toString(),null,output.toString(),
                    "cpu","grayscale","instance",.2,config);
            runWorker(python,root,output,worker + "\nmodel = StarDist2D(None,name=output_dir.name,basedir=str(output_dir.parent))\n"
                    + "assert model.predict_instances(np.zeros((40,40),np.float32))[0].shape == (40,40)\n");
            JsonObject split = JsonParser.parseString(Files.readString(output.resolve("split.json"))).getAsJsonObject();
            assertEquals(count == 1 ? "windows" : "whole_small",split.get("route").getAsString());
            assertTrue(Files.isRegularFile(output.resolve("weights_last.h5")));
            assertEquals(count > 1,Files.isRegularFile(output.resolve("weights_best.h5")));
            assertTrue(Files.isRegularFile(output.resolve("previews/latest.json")));
            assertTrue(Files.isRegularFile(output.resolve("model_metadata.json")));
            if (count > 1) assertTrue(Files.isRegularFile(output.resolve("thresholds.json")));
        }
    }

    @Test public void explicitVolumeSplitTrainsExportsAndPredicts() throws Exception {
        String python = System.getenv("JDLL_TEST_STARDIST_PYTHON");
        Assume.assumeTrue("Requires JDLL's StarDist Python environment", python != null);
        Path root = tmp.newFolder("volumes").toPath(), output = root.resolve("model");
        Map<String,Object> config = StarDist.defaultTrainingConfig(1);
        config.putAll(StarDist.defaultModelConfig3D());
        config.put("n_dim",3);
        config.put("n_rays",16);
        config.put("train_steps_per_epoch",1);
        config.put("train_patch_size",Arrays.asList(16,32,32));
        config.put("unet_n_depth",1);
        config.put("unet_n_filter_base",4);
        config.put("validation_preview_count",1);
        config.put("validation", Map.of("minimum_batches",1,"minimum_samples",1,"full_every",1));
        String setup = "from pathlib import Path\nimport numpy as np\nimport tifffile\n"
                + "for i,role in enumerate(('train','val')):\n"
                + "  folder = Path(__file__).parent / role\n  folder.mkdir()\n"
                + "  a = np.zeros((16,40,40),dtype=np.uint16)\n"
                + "  a[4:10,6+i:13+i,9:16] = 1\n  a[7:12,22:29,20:27] = 2\n"
                + "  for suffix in ('','_labels'):\n"
                + "    tifffile.imwrite(folder / ('volume'+suffix+'.tif'),a,photometric='minisblack',metadata={'axes':'ZYX'})\n";
        runWorker(python,root,output,setup + StarDist.buildTrainingCode(root.toString(),null,output.toString(),
                "cpu","grayscale","instance",.2,config)
                + "\nmodel = StarDist3D(None,name=output_dir.name,basedir=str(output_dir.parent))\n"
                + "assert model.predict_instances(np.zeros((16,40,40),np.float32))[0].shape == (16,40,40)\n");
        assertTrue(Files.isRegularFile(output.resolve("weights_best.h5")));
        assertTrue(Files.isRegularFile(output.resolve("weights_last.h5")));
        assertTrue(Files.isRegularFile(output.resolve("previews/latest.json")));
        assertTrue(Files.isRegularFile(output.resolve("thresholds.json")));
        JsonObject full = JsonParser.parseString(Files.readString(output.resolve("full_validation_metrics.json"))).getAsJsonObject();
        assertEquals("completed",full.getAsJsonArray("history").get(0).getAsJsonObject().get("status").getAsString());
    }

    private static void runWorker(String python, Path root, Path output, String worker) throws Exception {
        Path script = root.resolve("worker.py"), log = root.resolve("worker.log");
        Files.writeString(script,"class Task:\n  outputs = {}\n  def update(self,**kw): print(kw.get('message',''),flush=True)\ntask = Task()\n" + worker);
        ProcessBuilder builder = new ProcessBuilder(python,"-B",script.toString())
                .redirectErrorStream(true).redirectOutput(log.toFile());
        builder.environment().put("PYTHONIOENCODING", "utf-8");
        Process process = builder.start();
        try {
            assertTrue("StarDist worker timed out",process.waitFor(5,TimeUnit.MINUTES));
            if (process.exitValue()!=0) {
                String detail = Files.readString(log);
                if (Files.exists(output.resolve("training.log"))) detail += Files.readString(output.resolve("training.log"));
                fail(detail);
            }
        } finally {
            if (process.isAlive()) process.destroyForcibly();
        }
    }
}
