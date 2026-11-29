package io.bioimage.modelrunner.gui.custom.training;

import java.io.File;
import java.io.IOException;
import java.util.List;

/** A consumer supplies its filename conventions and native area decoding. */
public interface TrainingAnnotationReader {
    List<File> candidates(File image, File annotationDirectory);

    void read(File sidecar, RoiAnnotations output) throws IOException;
}
