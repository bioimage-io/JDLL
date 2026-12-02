package io.bioimage.modelrunner.gui.custom.yolo;

import static org.junit.Assert.assertEquals;

import java.nio.file.Files;
import java.nio.file.Path;
import javax.swing.SwingUtilities;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

public class TrainingPreviewScopeTest {
    @Rule public TemporaryFolder tmp = new TemporaryFolder();

    @Test public void captionFollowsTheManifestAndResetsBetweenRuns() throws Exception {
        Path training = tmp.newFile().toPath();
        Files.writeString(training,"{\"scope\":\"training\",\"samples\":[],\"images\":[]}");
        Path validation = tmp.newFile().toPath();
        Files.writeString(validation,"{\"samples\":[],\"images\":[]}");
        SwingUtilities.invokeAndWait(() -> {
            for (BaseTrainPanel panel : new BaseTrainPanel[]{new YoloTrainPanel(),new StardistTrainPanel()}) {
                panel.getValidationPreviewPanel().loadPreview(training.toString());
                assertEquals("Training preview",panel.getValidationPreviewButton().getText());
                panel.getValidationPreviewPanel().loadPreview(validation.toString());
                assertEquals("Validation preview",panel.getValidationPreviewButton().getText());
                panel.getValidationPreviewPanel().loadPreview(training.toString());
                panel.getValidationPreviewPanel().clearPreview();
                assertEquals("Validation preview",panel.getValidationPreviewButton().getText());
            }
        });
    }
}
