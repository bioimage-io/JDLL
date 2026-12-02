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
package io.bioimage.modelrunner.gui.custom.stardist;

import java.awt.Rectangle;
import java.awt.geom.Rectangle2D;
import java.io.IOException;
import java.util.ArrayList;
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
import io.bioimage.modelrunner.model.special.stardist.StarDist;
import io.bioimage.modelrunner.tensor.Tensor;
import net.imglib2.RandomAccessibleInterval;
import net.imglib2.type.NativeType;
import net.imglib2.type.numeric.RealType;
import net.imglib2.util.ConstantUtils;
import net.imglib2.view.Views;

public class StardistInferenceService {

    private static final int PATCH_PROGRESS_BAR_WIDTH = 20;

    private final ModelInstaller installer;
    private String loadedModelPath;
    private String loadedDevice;
    private StarDist model;

    public Kind regionKind() {
        return model.is3D() ? Kind.INSTANCE_VOLUME : Kind.INSTANCE_PLANES;
    }
    private Rectangle size = null;
    private io.bioimage.modelrunner.gui.custom.ImageCalibration calibration;

    public void setCalibration(io.bioimage.modelrunner.gui.custom.ImageCalibration calibration) {
        this.calibration = calibration;
    }
    private IntFunction<Rectangle2D.Double> objectSizeByTime;
    private Double threshold = null;
    private Consumer<InferenceProgress> progressConsumer;
    private volatile boolean cancelled;

    /**
     * Creates a new StardistInferenceService instance.
     *
     * @param installer the installer.
     */
    public StardistInferenceService(ModelInstaller installer) {
        this.installer = installer;
    }

    /**
     * Runs the run.
     *
     * @param <T> the T type parameter.
     * @param <R> the R type parameter.
     * @param modelPath the model path.
     * @param rai the RAI.
     * @param logConsumer the log consumer callback.
     * @return the resulting list.
     * @throws RunModelException if model inference cannot be run.
     * @throws LoadModelException if the model cannot be loaded.
     * @throws BuildException if the Python environment or service cannot be built.
     * @throws IOException if an I/O error occurs.
     * @throws ExecutionException if an asynchronous operation fails.
     * @throws InterruptedException if the current thread is interrupted.
     */
    public <T extends RealType<T> & NativeType<T>, R extends RealType<R> & NativeType<R>>
    List<Tensor<R>> run(String modelPath, RandomAccessibleInterval<T> rai, Consumer<String> logConsumer)
            throws RunModelException, LoadModelException, BuildException, IOException,
            ExecutionException, InterruptedException {
        return run(modelPath, rai, logConsumer, true, "cpu");
    }

    /**
     * Runs the run.
     *
     * @param <T> the T type parameter.
     * @param <R> the R type parameter.
     * @param modelPath the model path.
     * @param rai the RAI.
     * @param logConsumer the log consumer callback.
     * @param usePatchProgressBar the use patch progress bar.
     * @return the resulting list.
     * @throws RunModelException if model inference cannot be run.
     * @throws LoadModelException if the model cannot be loaded.
     * @throws BuildException if the Python environment or service cannot be built.
     * @throws IOException if an I/O error occurs.
     * @throws ExecutionException if an asynchronous operation fails.
     * @throws InterruptedException if the current thread is interrupted.
     */
    public <T extends RealType<T> & NativeType<T>, R extends RealType<R> & NativeType<R>>
    List<Tensor<R>> run(String modelPath, RandomAccessibleInterval<T> rai, Consumer<String> logConsumer,
            boolean usePatchProgressBar)
            throws RunModelException, LoadModelException, BuildException, IOException,
            ExecutionException, InterruptedException {
        return run(modelPath, rai, logConsumer, usePatchProgressBar, "cpu");
    }

    /**
     * Runs the run.
     *
     * @param <T> the T type parameter.
     * @param <R> the R type parameter.
     * @param modelPath the model path.
     * @param rai the RAI.
     * @param logConsumer the log consumer callback.
     * @param usePatchProgressBar the use patch progress bar.
     * @param device the device.
     * @return the resulting list.
     * @throws RunModelException if model inference cannot be run.
     * @throws LoadModelException if the model cannot be loaded.
     * @throws BuildException if the Python environment or service cannot be built.
     * @throws IOException if an I/O error occurs.
     * @throws ExecutionException if an asynchronous operation fails.
     * @throws InterruptedException if the current thread is interrupted.
     */
    public <T extends RealType<T> & NativeType<T>, R extends RealType<R> & NativeType<R>>
    List<Tensor<R>> run(String modelPath, RandomAccessibleInterval<T> rai, Consumer<String> logConsumer,
            boolean usePatchProgressBar, String device)
            throws RunModelException, LoadModelException, BuildException, IOException,
            ExecutionException, InterruptedException {
        ensureLoaded(modelPath, normalizeDevice(device), logConsumer, usePatchProgressBar);
        configureProgressLogging(logConsumer, usePatchProgressBar);
        model.setInputCalibration(calibration);
        model.setObjectSize(size);
        model.setThreshold(threshold);
        return runLoadedModel(rai);
    }

    /**
     * Runs the run with progress.
     *
     * @param <T> the T type parameter.
     * @param <R> the R type parameter.
     * @param modelPath the model path.
     * @param rai the RAI.
     * @param progressConsumer the progress consumer callback.
     * @return the resulting list.
     * @throws RunModelException if model inference cannot be run.
     * @throws LoadModelException if the model cannot be loaded.
     * @throws BuildException if the Python environment or service cannot be built.
     * @throws IOException if an I/O error occurs.
     * @throws ExecutionException if an asynchronous operation fails.
     * @throws InterruptedException if the current thread is interrupted.
     */
    public <T extends RealType<T> & NativeType<T>, R extends RealType<R> & NativeType<R>>
    List<Tensor<R>> runWithProgress(String modelPath, RandomAccessibleInterval<T> rai,
            Consumer<InferenceProgress> progressConsumer)
            throws RunModelException, LoadModelException, BuildException, IOException,
            ExecutionException, InterruptedException {
        return runWithProgress(modelPath, rai, progressConsumer, "cpu");
    }

    /**
     * Runs the run with progress.
     *
     * @param <T> the T type parameter.
     * @param <R> the R type parameter.
     * @param modelPath the model path.
     * @param rai the RAI.
     * @param progressConsumer the progress consumer callback.
     * @param device the device.
     * @return the resulting list.
     * @throws RunModelException if model inference cannot be run.
     * @throws LoadModelException if the model cannot be loaded.
     * @throws BuildException if the Python environment or service cannot be built.
     * @throws IOException if an I/O error occurs.
     * @throws ExecutionException if an asynchronous operation fails.
     * @throws InterruptedException if the current thread is interrupted.
     */
    public <T extends RealType<T> & NativeType<T>, R extends RealType<R> & NativeType<R>>
    List<Tensor<R>> runWithProgress(String modelPath, RandomAccessibleInterval<T> rai,
            Consumer<InferenceProgress> progressConsumer, String device)
            throws RunModelException, LoadModelException, BuildException, IOException,
            ExecutionException, InterruptedException {
        ensureLoaded(modelPath, normalizeDevice(device), null, progressConsumer);
        model.setInputCalibration(calibration);
        model.setObjectSize(size);
        model.setThreshold(threshold);
        return runLoadedModel(rai);
    }

    /**
     * Closes resources held by this object.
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
     * Performs cancel current inference.
     */
    public void cancelCurrentInference() {
        cancelled = true;
        if (model != null) {
            model.cancelCurrentInference();
        }
    }

    private void ensureLoaded(String modelPath, String device, Consumer<String> logConsumer, boolean usePatchProgressBar)
            throws BuildException, IOException, LoadModelException, ExecutionException, InterruptedException {
        ensureLoaded(modelPath, device, logConsumer,
                progress -> appendProgressLog(progress, logConsumer, usePatchProgressBar));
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
            model = StarDist.fromFile(modelPath, progressConsumer, device);
            loadedModelPath = modelPath;
            loadedDevice = device;
        }
    }

    private static String normalizeDevice(String device) {
        if (device == null) {
            return "cpu";
        }
        String normalized = device.trim().toLowerCase();
        return "cuda".equals(normalized) || "mps".equals(normalized) ? normalized : "cpu";
    }

    private void configureProgressLogging(Consumer<String> logConsumer, boolean usePatchProgressBar) {
        model.setInferenceProgressConsumer(progress -> appendProgressLog(progress, logConsumer, usePatchProgressBar));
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

    private <T extends RealType<T> & NativeType<T>, R extends RealType<R> & NativeType<R>>
    List<Tensor<R>> runLoadedModel(RandomAccessibleInterval<T> rai) throws RunModelException {
        InferenceStack<T> stack = new InferenceStack<>(rai, model.is3D());
        model.setInferenceProgressConsumer(stack.progress(progressConsumer));
        return stack.run(input -> {
            if (objectSizeByTime != null) {
                Rectangle2D.Double reference = objectSizeByTime.apply(stack.currentTime());
                model.setObjectSize(reference == null ? null : reference.getBounds());
            }
            return runSingleInput(input);
        }, () -> cancelled);
    }

    private <T extends RealType<T> & NativeType<T>, R extends RealType<R> & NativeType<R>>
    List<Tensor<R>> runSingleInput(RandomAccessibleInterval<T> rai) throws RunModelException {
        Tensor<T> input = model.is3D()
                ? prepareVolumeInput(rai, model.getNChannels())
                : preparePlanarInput(rai, model.getNChannels());
        List<Tensor<R>> outputs = model.inference(input);
        if (outputs.isEmpty() || !"labels".equals(outputs.get(0).getName()))
            throw new RunModelException("StarDist did not return decoded instance labels.");
        return outputs;
    }

    private static <T extends RealType<T> & NativeType<T>>
    Tensor<T> preparePlanarInput(RandomAccessibleInterval<T> rai, int nChannels) {
        if (rai.numDimensions() == 2 && nChannels == 3) {
            rai = addRepeatedChannels(rai, 3);
        } else {
            rai = normalizeChannelCount(rai, nChannels);
        }
        return Tensor.build("input", "xycb", addDimsToInput(rai, nChannels));
    }

    private static <T extends RealType<T> & NativeType<T>>
    Tensor<T> prepareVolumeInput(RandomAccessibleInterval<T> rai, int nChannels) {
        while (rai.numDimensions() > 4) {
            rai = Views.hyperSlice(rai, rai.numDimensions() - 1, rai.min(rai.numDimensions() - 1));
        }
        if (rai.numDimensions() == 2) {
            rai = Views.addDimension(rai, 0, 0);
        }
        if (rai.numDimensions() == 3) {
            if (rai.dimension(2) < 2) {
                throw new IllegalArgumentException("StarDist3D requires an image volume with at least two Z planes.");
            }
            RandomAccessibleInterval<T> withChannels = nChannels == 1
                    ? Views.addDimension(rai, 0, 0)
                    : addRepeatedChannels(rai, nChannels);
            return Tensor.build("input", "xyzcb", Views.addDimension(withChannels, 0, 0));
        }
        if (rai.numDimensions() != 4) {
            throw new IllegalArgumentException("StarDist 3D expects XYZ or XYCZ image data.");
        }
        if (rai.dimension(3) < 2) {
            throw new IllegalArgumentException("StarDist3D requires an image volume with at least two Z planes.");
        }
        rai = normalizeChannelCount(rai, nChannels);
        return Tensor.build("input", "xyczb", Views.addDimension(rai, 0, 0));
    }

    private static <T extends RealType<T> & NativeType<T>>
    RandomAccessibleInterval<T> normalizeChannelCount(RandomAccessibleInterval<T> rai, int wantedChannels) {
        long[] dims = rai.dimensionsAsLongArray();
        if (dims.length < 3) {
            return rai;
        }
        if (dims[2] == wantedChannels) {
            return rai;
        }
        if (wantedChannels == 1) {
            return firstChannels(rai, 1);
        }
        if (dims[2] == 1) {
            return repeatExistingChannel(rai, wantedChannels);
        }
        if (dims[2] == 2 && wantedChannels == 3) {
            return appendBlankThirdChannel(rai);
        }
        if (dims[2] > wantedChannels) {
            return firstChannels(rai, wantedChannels);
        }
        throw new IllegalArgumentException("Expected " + wantedChannels + " image channels, got " + dims[2] + ".");
    }

    private static <T extends RealType<T> & NativeType<T>>
    RandomAccessibleInterval<T> firstChannels(RandomAccessibleInterval<T> rai, int count) {
        long[] min = new long[rai.numDimensions()];
        long[] max = new long[rai.numDimensions()];
        rai.min(min);
        rai.max(max);
        max[2] = min[2] + count - 1;
        return Views.interval(rai, min, max);
    }

    private static <T extends RealType<T> & NativeType<T>>
    RandomAccessibleInterval<T> addRepeatedChannels(RandomAccessibleInterval<T> rai, int count) {
        List<RandomAccessibleInterval<T>> channels = new ArrayList<RandomAccessibleInterval<T>>();
        for (int i = 0; i < count; i++) {
            channels.add(rai);
        }
        return Views.stack(channels);
    }

    private static <T extends RealType<T> & NativeType<T>>
    RandomAccessibleInterval<T> repeatExistingChannel(RandomAccessibleInterval<T> rai, int count) {
        RandomAccessibleInterval<T> channel = Views.hyperSlice(rai, 2, rai.min(2));
        RandomAccessibleInterval<T> stacked = addRepeatedChannels(channel, count);
        for (int d = stacked.numDimensions() - 1; d > 2; d--) {
            stacked = Views.permute(stacked, d, d - 1);
        }
        return stacked;
    }

    private static <T extends RealType<T> & NativeType<T>>
    RandomAccessibleInterval<T> appendBlankThirdChannel(RandomAccessibleInterval<T> rai) {
        List<RandomAccessibleInterval<T>> channels = new ArrayList<RandomAccessibleInterval<T>>();
        RandomAccessibleInterval<T> first = Views.hyperSlice(rai, 2, rai.min(2));
        channels.add(first);
        channels.add(Views.hyperSlice(rai, 2, rai.min(2) + 1));
        T zero = first.randomAccess().get().createVariable();
        zero.setZero();
        channels.add(ConstantUtils.constantRandomAccessibleInterval(zero, first));
        RandomAccessibleInterval<T> stacked = Views.stack(channels);
        for (int d = stacked.numDimensions() - 1; d > 2; d--) {
            stacked = Views.permute(stacked, d, d - 1);
        }
        return stacked;
    }

    private static <R extends RealType<R> & NativeType<R>>
    RandomAccessibleInterval<R> addDimsToInput(RandomAccessibleInterval<R> rai, int nChannels) {
        long[] dims = rai.dimensionsAsLongArray();
        if (dims.length == 2 && nChannels == 1) {
            return Views.addDimension(Views.addDimension(rai, 0, 0), 0, 0);
        } else if (dims.length == 2) {
            throw new IllegalArgumentException("YOLO expected RGB image and got a grayscale image.");
        } else if (dims.length == 3 && dims[2] == nChannels) {
            return Views.addDimension(rai, 0, 0);
        } else if (dims.length == 3 && nChannels == 1) {
            return Views.permute(Views.addDimension(rai, 0, 0), 2, 3);
        } else if (dims.length >= 3 && dims[2] == 1 && nChannels == 3) {
            throw new IllegalArgumentException("Expected RGB (3 channels) image and got grayscale image (1 channel).");
        } else if (dims.length == 4 && dims[2] == nChannels) {
            return rai;
        } else if (dims.length == 5 && dims[2] == nChannels && dims[4] != 1) {
            return Views.hyperSlice(rai, 3, 0);
        } else if (dims.length == 5 && dims[2] == nChannels && dims[4] == 1) {
            return Views.hyperSlice(Views.permute(rai, 3, 4), 3, 0);
        } else if (dims.length == 4 && dims[2] != nChannels && nChannels == 1) {
            rai = Views.hyperSlice(rai, 2, 0);
            rai = Views.addDimension(rai, 0, 0);
            return Views.permute(rai, 2, 3);
        } else if (dims.length == 5 && dims[2] != nChannels) {
            throw new IllegalArgumentException("Expected grayscale (1 channel) image and got RGB image (3 channels).");
        } else {
            throw new IllegalArgumentException("Unsupported dimensions for YOLO model.");
        }
    }

	/**
	 * Sets the object size.
	 *
	 * @param boxes the boxes.
	 */
	public void setObjectSize(List<Rectangle.Double> boxes) {
		objectSizeByTime = null;
		if (boxes != null && boxes.size() > 0)
			size = boxes.get(0).getBounds();
		else
			size = null;
	}

    public void setObjectSizeByTime(IntFunction<Rectangle2D.Double> sizes) {
        objectSizeByTime = sizes;
    }

    /**
     * Sets the probability threshold.
     *
     * @param threshold the threshold.
     */
    public void setThreshold(Double threshold) {
        this.threshold = threshold;
    }
}
