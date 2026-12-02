/*-
 * #%L
 * Use deep learning frameworks from Java in an agnostic and isolated way.
 * %%
 * Copyright (C) 2022 - 2026 Institut Pasteur and BioImage.IO developers.
 * %%
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * 
 *      http://www.apache.org/licenses/LICENSE-2.0
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * #L%
 */
package io.bioimage.modelrunner.gui.custom.unet;

import java.awt.geom.Rectangle2D;
import java.io.IOException;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.function.Consumer;
import java.util.function.IntFunction;

import org.apposed.appose.BuildException;

import io.bioimage.modelrunner.exceptions.LoadModelException;
import io.bioimage.modelrunner.gui.custom.segmentation.SegmentationRegions.Kind;
import io.bioimage.modelrunner.exceptions.RunModelException;
import io.bioimage.modelrunner.gui.custom.InferenceStack;
import io.bioimage.modelrunner.gui.custom.interfaces.ModelInstaller;
import io.bioimage.modelrunner.model.InferenceProgress;
import io.bioimage.modelrunner.model.special.unet.Unet;
import io.bioimage.modelrunner.tensor.Tensor;
import net.imglib2.FinalInterval;
import net.imglib2.RandomAccessibleInterval;
import net.imglib2.type.NativeType;
import net.imglib2.type.numeric.RealType;
import net.imglib2.view.IntervalView;
import net.imglib2.view.Views;

public class UnetInferenceService implements DenseSegmentationInferenceService {

    private static final int PATCH_PROGRESS_BAR_WIDTH = 20;

    private final ModelInstaller installer;
    private String loadedModelPath;
    private String loadedDevice;
    private Unet model;

    @Override
    public Kind regionKind() {
        if ("instance_friendly".equals(model.getTask()))
            return model.isVolumeModel() ? Kind.INSTANCE_VOLUME : Kind.INSTANCE_PLANES;
        return model.isVolumeModel() ? Kind.SEMANTIC_VOLUME : Kind.SEMANTIC_PLANES;
    }
    private Rectangle2D.Double objectReference;
    private io.bioimage.modelrunner.gui.custom.ImageCalibration measuredSpacing;
    private java.io.File sourceFile;

    @Override public void setCalibration(io.bioimage.modelrunner.gui.custom.ImageCalibration size, java.io.File file) {
        measuredSpacing = size;
        sourceFile = file;
    }
    private IntFunction<Rectangle2D.Double> objectSizeByTime;
    private Consumer<InferenceProgress> progressConsumer;
    private volatile boolean cancelled;

    /**
     * Creates a new UnetInferenceService instance.
     *
     * @param installer the installer.
     */
    public UnetInferenceService(ModelInstaller installer) {
        this.installer = installer;
    }

    /**
     * Runs inference.
     *
     * @param <T> the T type parameter.
     * @param <R> the R type parameter.
     * @param modelPath the model path.
     * @param rai the input RAI.
     * @param logConsumer the log consumer.
     * @param usePatchProgressBar the usePatchProgressBar parameter.
     * @param device the device.
     * @return the output tensors.
     * @throws RunModelException if inference fails.
     * @throws LoadModelException if loading fails.
     * @throws BuildException if environment build fails.
     * @throws IOException if I/O fails.
     * @throws ExecutionException if async install fails.
     * @throws InterruptedException if interrupted.
     */
    public <T extends RealType<T> & NativeType<T>, R extends RealType<R> & NativeType<R>>
    List<Tensor<R>> run(String modelPath, RandomAccessibleInterval<T> rai, Consumer<String> logConsumer,
            boolean usePatchProgressBar, String device)
            throws RunModelException, LoadModelException, BuildException, IOException,
            ExecutionException, InterruptedException {
        ensureLoaded(modelPath, normalizeDevice(device), logConsumer,
                progress -> appendProgressLog(progress, logConsumer, usePatchProgressBar));
        applyObjectSize();
        return runLoadedModel(rai);
    }

    /**
     * Runs inference with progress.
     *
     * @param <T> the T type parameter.
     * @param <R> the R type parameter.
     * @param modelPath the model path.
     * @param rai the input RAI.
     * @param progressConsumer the progress consumer.
     * @param device the device.
     * @return the output tensors.
     * @throws RunModelException if inference fails.
     * @throws LoadModelException if loading fails.
     * @throws BuildException if environment build fails.
     * @throws IOException if I/O fails.
     * @throws ExecutionException if async install fails.
     * @throws InterruptedException if interrupted.
     */
    public <T extends RealType<T> & NativeType<T>, R extends RealType<R> & NativeType<R>>
    List<Tensor<R>> runWithProgress(String modelPath, RandomAccessibleInterval<T> rai,
            Consumer<InferenceProgress> progressConsumer, String device)
            throws RunModelException, LoadModelException, BuildException, IOException,
            ExecutionException, InterruptedException {
        ensureLoaded(modelPath, normalizeDevice(device), null, progressConsumer);
        applyObjectSize();
        return runLoadedModel(rai);
    }

    /**
     * Sets the reference object or semantic region drawn in the preview.
     *
     * @param boxes the preview boxes.
     */
    public void setObjectSize(List<Rectangle2D.Double> boxes) {
        objectSizeByTime = null;
        objectReference = boxes == null || boxes.isEmpty() ? null : boxes.get(0);
        applyObjectSize();
    }

    @Override public void setObjectSizeByTime(IntFunction<Rectangle2D.Double> sizes) {
        objectSizeByTime = sizes;
    }

    /**
     * Closes resources.
     */
    public void close() {
        if (model != null && model.isLoaded()) {
            model.close();
        }
        model = null;
        loadedModelPath = null;
        loadedDevice = null;
    }

    /**
     * Cancels current inference.
     */
    public void cancelCurrentInference() {
        cancelled = true;
        if (model != null) {
            model.cancelCurrentInference();
        }
    }

    private void ensureLoaded(String modelPath, String device, Consumer<String> logConsumer,
            Consumer<InferenceProgress> progressConsumer)
            throws BuildException, IOException, LoadModelException, ExecutionException, InterruptedException {
        cancelled = false;
        this.progressConsumer = progressConsumer;
        if (loadedModelPath != null && (!loadedModelPath.equals(modelPath) || !device.equals(loadedDevice))) {
            close();
        }
        if (model == null || !model.isLoaded()) {
            installer.installIfNeeded(modelPath, logConsumer);
            model = Unet.fromFile(modelPath, progressConsumer, device);
            loadedModelPath = modelPath;
            loadedDevice = device;
        } else {
            model.setInferenceProgressConsumer(progressConsumer);
        }
    }

    private <T extends RealType<T> & NativeType<T>, R extends RealType<R> & NativeType<R>>
    List<Tensor<R>> runLoadedModel(RandomAccessibleInterval<T> rai) throws RunModelException {
        InferenceStack<T> stack = new InferenceStack<>(rai, model.isVolumeModel());
        model.setInferenceProgressConsumer(stack.progress(progressConsumer));
        return stack.run(input -> {
            if (objectSizeByTime != null) {
                objectReference = objectSizeByTime.apply(stack.currentTime());
                applyObjectSize();
            }
            return runSingleInput(input);
        }, () -> cancelled);
    }

    private <T extends RealType<T> & NativeType<T>, R extends RealType<R> & NativeType<R>>
    List<Tensor<R>> runSingleInput(RandomAccessibleInterval<T> rai) throws RunModelException {
        if (model.isVolumeModel()) {
            RandomAccessibleInterval<T> input = volumeInput(rai);
            String axes = input.numDimensions() == 3 ? "xyz" : "xycz";
            return model.inference(Tensor.build("input", axes, input));
        }
        RandomAccessibleInterval<T> input = addDimsToInput(rai, model.getInputChannels());
        return model.inference(Tensor.build("input", "xycb", input));
    }

    private <T extends RealType<T> & NativeType<T>> RandomAccessibleInterval<T> volumeInput(
            RandomAccessibleInterval<T> rai) {
        if (rai.numDimensions() == 5) {
            return Views.hyperSlice(rai, 4, rai.min(4));
        }
        if (rai.numDimensions() == 3 || rai.numDimensions() == 4) {
            return rai;
        }
        throw new IllegalArgumentException("A " + model.getDimensions()
                + " UNet expects a 3D volume with XYZ or XYCZ axes.");
    }

    private static <T extends RealType<T> & NativeType<T>>
    RandomAccessibleInterval<T> addDimsToInput(RandomAccessibleInterval<T> rai, int nChannels) {
        long[] dims = rai.dimensionsAsLongArray();
        if (dims.length == 2) {
            return Views.addDimension(Views.addDimension(rai, 0, 0), 0, 0);
        }
        if (dims.length == 3) {
            RandomAccessibleInterval<T> channels = trimChannelsIfNeeded(rai, nChannels);
            return Views.addDimension(channels, 0, 0);
        }
        if (dims.length == 4) {
            return rai;
        }
        if (dims.length == 5) {
            return Views.hyperSlice(rai, 3, rai.min(3));
        }
        throw new IllegalArgumentException("Unsupported dimensions for UNet model.");
    }

    private void applyObjectSize() {
        if (model == null) {
            return;
        }
        model.setCalibration(measuredSpacing, sourceFile);
        if (objectReference == null || objectReference.width <= 0.0 || objectReference.height <= 0.0) {
            model.setObjectSize(null);
            return;
        }
        if ("instance_friendly".equals(model.getTask())) {
            double area = objectReference.width * objectReference.height;
            model.setObjectSize(2.0 * Math.sqrt(area / Math.PI));
        } else {
            model.setObjectSize(objectReference.width * objectReference.height);
        }
    }

    private static <T extends RealType<T> & NativeType<T>>
    RandomAccessibleInterval<T> trimChannelsIfNeeded(RandomAccessibleInterval<T> rai, int nChannels) {
        long[] dims = rai.dimensionsAsLongArray();
        if (dims.length < 3 || nChannels <= 0 || dims[2] <= nChannels) {
            return rai;
        }
        long[] min = new long[dims.length];
        long[] max = dims.clone();
        for (int i = 0; i < max.length; i ++) {
            max[i] = rai.min(i) + dims[i] - 1L;
            min[i] = rai.min(i);
        }
        max[2] = min[2] + nChannels - 1L;
        FinalInterval interval = new FinalInterval(min, max);
        IntervalView<T> view = Views.interval(rai, interval);
        return view;
    }

    private static String normalizeDevice(String device) {
        if (device == null) {
            return "cpu";
        }
        String normalized = device.trim().toLowerCase();
        return "cuda".equals(normalized) || "mps".equals(normalized) ? normalized : "cpu";
    }

    private static void appendProgressLog(InferenceProgress progress, Consumer<String> logConsumer,
            boolean usePatchProgressBar) {
        if (progress == null || logConsumer == null) {
            return;
        }
        switch (progress.getPhase()) {
            case MODEL_LOADING:
                logConsumer.accept("Loading model: " + progress.getDetail());
                break;
            case MODEL_LOADED:
                logConsumer.accept("Model loaded.");
                break;
            case INFERENCE_START:
                logConsumer.accept("Starting inference on " + progress.getTotalPatches() + " patch(es).");
                break;
            case PATCH_START:
                logConsumer.accept(usePatchProgressBar
                        ? patchProgressBar(progress.getPatchIndex(), progress.getTotalPatches())
                        : patchProgressText(progress.getPatchIndex(), progress.getTotalPatches()));
                break;
            case DEVICE_SELECTED:
            case TASK_RETRY:
                logConsumer.accept(progress.getDetail());
                break;
            case MERGE_START:
                logConsumer.accept("Merging patch predictions.");
                break;
            case INFERENCE_END:
                logConsumer.accept("Inference finished.");
                break;
            default:
                break;
        }
    }

    private static String patchProgressBar(int patchIndex, int totalPatches) {
        int safeTotal = Math.max(1, totalPatches);
        int safePatch = Math.max(0, Math.min(patchIndex, safeTotal));
        int hashes = (int) Math.floor((safePatch / (double) safeTotal) * PATCH_PROGRESS_BAR_WIDTH);
        StringBuilder builder = new StringBuilder(PATCH_PROGRESS_BAR_WIDTH + 16);
        for (int i = 0; i < PATCH_PROGRESS_BAR_WIDTH; i++) {
            builder.append(i < hashes ? '#' : '.');
        }
        builder.append(' ').append(safePatch).append('/').append(safeTotal);
        return builder.toString();
    }

    private static String patchProgressText(int patchIndex, int totalPatches) {
        int safeTotal = Math.max(1, totalPatches);
        int safePatch = Math.max(0, Math.min(patchIndex, safeTotal));
        return "Patch " + safePatch + "/" + safeTotal;
    }
}
