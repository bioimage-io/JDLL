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
package io.bioimage.modelrunner.model.special.yolo;

import java.awt.Rectangle;
import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Base64;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutionException;
import java.util.function.Consumer;

import io.bioimage.modelrunner.model.python.envs.PixiEnvironmentManager;
import org.apposed.appose.BuildException;
import org.apposed.appose.Environment;
import org.apposed.appose.Service;
import org.apposed.appose.Service.ResponseType;
import org.apposed.appose.Service.Task;
import org.apposed.appose.TaskEvent;
import org.apposed.appose.TaskException;

import com.google.gson.Gson;

import io.bioimage.modelrunner.exceptions.LoadModelException;
import io.bioimage.modelrunner.exceptions.RunModelException;
import io.bioimage.modelrunner.model.python.envs.PixiEnvironmentSpec;
import io.bioimage.modelrunner.model.python.DLModelPytorchProtected;
import io.bioimage.modelrunner.model.python.methods.ConvertDims;
import io.bioimage.modelrunner.model.python.methods.LetterboxPreprocessing;
import io.bioimage.modelrunner.model.python.methods.UndoLetterboxProcessingBoundingBoxes;
import io.bioimage.modelrunner.model.tiling.merger.DetectionMerger;
import io.bioimage.modelrunner.model.tiling.merger.Merger;
import io.bioimage.modelrunner.model.special.common.TrainingCodeUtils;
import io.bioimage.modelrunner.tensor.Tensor;
import io.bioimage.modelrunner.tensor.shm.SharedMemoryArray;
import net.imglib2.FinalInterval;
import net.imglib2.img.array.ArrayImg;
import net.imglib2.img.array.ArrayImgs;
import net.imglib2.img.basictypeaccess.array.FloatArray;
import net.imglib2.type.NativeType;
import net.imglib2.type.numeric.RealType;
import net.imglib2.type.numeric.real.FloatType;
import net.imglib2.view.IntervalView;
import net.imglib2.view.Views;

/**
 * Implementation of an API to run YOLO models out of the box with little configuration.
 * 
 *
 *@author Carlos Garcia
 */
public class Yolo extends DLModelPytorchProtected {
	
	private HashMap<String, String> mappings;
	private Rectangle objectSize;
    private boolean savedFloatRange;
    private String inferenceFloatRange = "None";
		
	private static final Map<String, Long> PRETRAINED_YOLO_MODELS;
	public static final double DEFAULT_VALIDATION_PREVIEW_CONFIDENCE = 0.25d;
	public static final int DEFAULT_VALIDATION_PREVIEW_SAMPLE_COUNT = 100;
	public static final int DEFAULT_ACCELERATED_PROGRESS_EVERY_N_STEPS = 5;
	public static final int DEFAULT_CPU_PROGRESS_EVERY_N_STEPS = 1;
	public static final int DEFAULT_ACCELERATED_LOG_EVERY_N_STEPS = 50;
	public static final int DEFAULT_CPU_LOG_EVERY_N_STEPS = 10;
	public static final int DEFAULT_TRAIN_BATCH_SIZE = 16;
	public static final int DEFAULT_TRAIN_SEED = 0;
	public static final int DEFAULT_NOMINAL_BATCH_SIZE = 64;
	public static final boolean DEFAULT_TRAIN_DETERMINISTIC = false;
	public static final int DEFAULT_TRAIN_WORKERS = 0;
	public static final boolean DEFAULT_TRAIN_EXIST_OK = true;
	public static final boolean DEFAULT_TRAIN_VERBOSE = false;
	public static final boolean DEFAULT_TRAIN_PLOTS = false;
	private static final String DEFAULT_SCRATCH_ARCHITECTURE = "yolo26n.yaml";
	private static final List<String> SCRATCH_ARCHITECTURES = Collections.unmodifiableList(Arrays.asList(
			"yolo26n.yaml",
			"yolo26s.yaml",
			"yolo26m.yaml",
			"yolo26l.yaml",
			"yolo26x.yaml"));
	private static final Gson TRAINING_GSON = new Gson();
	static {
		PRETRAINED_YOLO_MODELS = new HashMap<String, Long>();
		PRETRAINED_YOLO_MODELS.put("YOLO26n", 5_544_453L);
		PRETRAINED_YOLO_MODELS.put("YOLO26m", 44_255_705L);
		PRETRAINED_YOLO_MODELS.put("YOLO26x", 118_667_365L);
	}
	
	protected static final String LOAD_MODEL_CODE_ABSTRACT = ""
			+ "from multiprocessing import shared_memory" + System.lineSeparator()
			+ "import os" + System.lineSeparator()
			+ "import torch" + System.lineSeparator()
			+ "_jdll_requested_device = '%s'" + System.lineSeparator()
			+ TrainingCodeUtils.resolveDevice("torch", "_jdll_requested_device", "device", "task.update")
			+ "from ultralytics import YOLO" + System.lineSeparator()
			+ MODEL_VAR_NAME + " = YOLO(r'%s')" + System.lineSeparator()
			+ "task.export(shared_memory=shared_memory)" + System.lineSeparator()
			+ "task.export(YOLO=YOLO)" + System.lineSeparator()
			+ "task.export(torch=torch)" + System.lineSeparator()
			+ "task.export(os=os)" + System.lineSeparator()
			+ "task.export(device=device)" + System.lineSeparator()
			+ "task.export(" + MODEL_VAR_NAME + "=" + MODEL_VAR_NAME +")" + System.lineSeparator()
			+ "task.outputs['mappings'] = " + MODEL_VAR_NAME + ".names" + System.lineSeparator();

	/**
	 * Creates a new YOLO model.
	 *
	 * @param weightsPath the weightsPath parameter.
	 * @throws BuildException if there is any error building the environment
	 */
	protected Yolo(String weightsPath) throws BuildException {
		this(weightsPath, "cpu");
	}

	/**
	 * Creates a new Yolo instance.
	 *
	 * @param weightsPath the weights path.
	 * @param device the device.
	 * @throws BuildException if the Python environment or service cannot be built.
	 */
	protected Yolo(String weightsPath, String device) throws BuildException {
		super(null, null, null, weightsPath, new HashMap<String, Object>(), true, device);
	}
	
	// TODO add 3D
	/**
	 * Returns the result of check input tensors.
	 *
	 * @param <R> the R type parameter.
	 * @param inputTensors the input tensors to process.
	 * @return the resulting list.
	 */
	protected <R extends RealType<R> & NativeType<R>> 
	List<Tensor<R>> checkInputTensors(List<Tensor<R>> inputTensors) {
		if (inputTensors.size() > 1)
			throw new IllegalArgumentException("The input tensor list should contain just one tensor");
		if (!inputTensors.get(0).getAxesOrderString().equals("xy") && !inputTensors.get(0).getAxesOrderString().equals("xyc"))
			throw new IllegalArgumentException("The input axes should be 'xyc'");

		long[] dims = inputTensors.get(0).getData().dimensionsAsLongArray();
		if (dims.length == 2) {
			FinalInterval interval = new FinalInterval(new long[3], new long[] {dims[0], dims[1], 1});
			IntervalView<R> nData = Views.interval(inputTensors.get(0).getData(), interval);
			inputTensors.set(0, Tensor.build(inputTensors.get(0).getName(), "xyc", nData));
		} else if (dims.length == 3 && dims[2] != 3 && dims[2] != 1)
			throw new IllegalArgumentException("Only 1 and 3 channel images supported. The provided input has " + dims[2]);
		return inputTensors;
	}
	
	public HashMap<String, String> getClassMappings() throws LoadModelException {
		if (mappings == null)
			this.loadModel();
		return mappings;
	}

    /**
     * Returns the output tensor axes.
     *
     * @param outputCount the output count.
     * @return the output tensor axes.
     */
    protected String getOutputTensorAxes(int outputCount) {
		return "bic";
	}
	
	/**
	 * Builds model code.
	 *
	 * @return the resulting string.
	 * @throws IOException if an I/O error occurs.
	 */
	protected String buildModelCode() throws IOException {
		String code = String.format(LOAD_MODEL_CODE_ABSTRACT,
				device,
				weightsPath);
		return code + TrainingCodeUtils.pythonModule("jdll_yolo_data", "python/yolo_data.py")
				+ "_jdll_yolo_normalization = jdll_yolo_data.load_normalization(r'" + TrainingCodeUtils.py(weightsPath) + "') or getattr(" + MODEL_VAR_NAME + ".model, 'jdll_preprocessing', None)\n"
				+ "task.export(jdll_yolo_data=jdll_yolo_data, _jdll_yolo_normalization=_jdll_yolo_normalization)\n"
                + "task.outputs['preprocessing'] = _jdll_yolo_normalization\n";
	}
	
	protected void postLoad(Task task) {
    	this.mappings = (HashMap<String, String>) task.outputs.get("mappings");
        Object preprocessing = task.outputs.get("preprocessing");
        savedFloatRange = preprocessing instanceof Map && ((Map<?, ?>) preprocessing).get("float_min") instanceof Number
                && ((Map<?, ?>) preprocessing).get("float_max") instanceof Number;
    }
	
	/**
	 * Creates the inputs code.
	 *
	 * @param <T> the T type parameter.
	 * @param inRais the in RAIs.
	 * @param names the names.
	 * @return the created string.
	 */
	protected <T extends RealType<T> & NativeType<T>> 
		String createInputsCode(List<Tensor<T>> inRais, List<String> names) {
			String code = "";
			code += ConvertDims.getMethodDeclaration() + System.lineSeparator();
			code += LetterboxPreprocessing.getMethodDeclaration() + System.lineSeparator();
			code += UndoLetterboxProcessingBoundingBoxes.getMethodDeclaration() + System.lineSeparator();
			code += "created_shms.clear()" + System.lineSeparator();
			List<SharedMemoryArray> shmas = createSharedMemoryArraysForInputs(inRais);
			for (int i = 0; i < inRais.size(); i ++) {
				SharedMemoryArray shma = shmas.get(i);
				code += codeToConvertShmaToPython(shma, names.get(i));
				inShmaList.add(shma);
				code += names.get(i) + " = jdll_yolo_data.prepare_pixels(" + names.get(i)
                        + ", _jdll_yolo_normalization if _jdll_yolo_normalization and _jdll_yolo_normalization.get('float_min') is not None else "
                        + inferenceFloatRange + ")" + System.lineSeparator();
				code += names.get(i) + "_torch, meta = " + LetterboxPreprocessing.getMethodName()
				+ "(" + ConvertDims.getMethodName() + "(" + names.get(i)
			+ ", '" + inRais.get(i).getAxesOrderString().toLowerCase() + "',device=device, n_channels=next(layer.in_channels for layer in "
                    + MODEL_VAR_NAME + ".model.modules() if isinstance(layer, torch.nn.Conv2d))))" + System.lineSeparator();
				code += names.get(i) + "_torch = " + names.get(i) + "_torch.float().div(255)" + System.lineSeparator();
		}
		code += OUTPUT_LIST_KEY + " = " + MODEL_VAR_NAME + "(" + names.get(0) + "_torch, device=device)" + System.lineSeparator();;
		code += ""
				+ SHMS_KEY + " = []" + System.lineSeparator()
				+ SHM_NAMES_KEY + " = []" + System.lineSeparator()
				+ DTYPES_KEY + " = []" + System.lineSeparator()
				+ DIMS_KEY + " = []" + System.lineSeparator()
				+ "task.export(" + SHMS_KEY + " = " + SHMS_KEY + ")" + System.lineSeparator()
				+ "task.export(" + SHM_NAMES_KEY + " = " + SHM_NAMES_KEY + ")" + System.lineSeparator()
				+ "task.export(" + DTYPES_KEY + " = " + DTYPES_KEY + ")" + System.lineSeparator()
				+ "task.export(" + DIMS_KEY + " = " + DIMS_KEY + ")" + System.lineSeparator();
		code += "print(" + OUTPUT_LIST_KEY + "[0].boxes)" + System.lineSeparator();
		code += "max_box = max([(0 if r.boxes is None else len(r.boxes)) for r in " + OUTPUT_LIST_KEY + "])" + System.lineSeparator();
		code += "max_box = max([1, max_box])" + System.lineSeparator();
		code += "shm = shared_memory.SharedMemory(create=True, size=len(" + OUTPUT_LIST_KEY + ") * max_box * 6 * 4)" + System.lineSeparator();
		code += "box_tensor = np.ndarray((len(" + OUTPUT_LIST_KEY + "), max_box, 6), dtype='float32', buffer=shm.buf)" + System.lineSeparator();
		code += "box_tensor.fill(0)" + System.lineSeparator();
		code += "" + SHMS_KEY + ".append(shm)" + System.lineSeparator();
		code += "" + SHM_NAMES_KEY + ".append(shm.name)" + System.lineSeparator();
		code += "" + DTYPES_KEY + ".append(str(box_tensor.dtype))" + System.lineSeparator();
		code += "" + DIMS_KEY + ".append(box_tensor.shape)" + System.lineSeparator();
		code += "for i_r, r in enumerate(" + OUTPUT_LIST_KEY + "):" + System.lineSeparator()
				+ "  boxes = r.boxes.xyxy.detach().cpu().numpy()" + System.lineSeparator()
				+ "  confs = r.boxes.conf.detach().cpu().numpy()" + System.lineSeparator()
				+ "  clss = r.boxes.cls.detach().cpu().numpy()" + System.lineSeparator()
				+ "  for i_b, (box, conf, cl) in enumerate(zip(boxes, confs, clss)):" + System.lineSeparator()
				+ "    box_tensor[i_r, i_b, :4] = box" + System.lineSeparator()
				+ "    box_tensor[i_r, i_b, 4] = conf" + System.lineSeparator()
				+ "    box_tensor[i_r, i_b, 5] = cl" + System.lineSeparator()
				+ ""
				+ ""
				+ "box_tensor = " + UndoLetterboxProcessingBoundingBoxes.getMethodName() + "(box_tensor, meta)" + System.lineSeparator();
		code += taskOutputsCode();
		System.out.println(code);
		return code;
	}

	/**
	 * Runs model training.
	 *
	 * @param epochs the epochs.
	 * @param baseModelPath the base model path.
	 * @param datasetYamlPath the dataset YAML path.
	 * @param outputWeightsPath the output weights path.
	 * @param imageSize the image size.
	 * @param previewEpochPeriod the preview epoch period.
	 * @param progressConsumer the progress consumer callback.
	 * @param previewConsumer the preview consumer callback.
	 * @param logConsumer the log consumer callback.
	 * @throws IOException if an I/O error occurs.
	 * @throws BuildException if the Python environment or service cannot be built.
	 * @throws InterruptedException if the current thread is interrupted.
	 * @throws TaskException if task occurs.
	 */
	public static void train(int epochs, String baseModelPath, String datasetYamlPath, String outputWeightsPath,
			int imageSize, int previewEpochPeriod,
			Consumer<YoloTrainingProgress> progressConsumer,
			Consumer<YoloValidationPreview> previewConsumer,
			Consumer<String> logConsumer)
			throws IOException, BuildException, InterruptedException, TaskException {
		train(epochs, baseModelPath, DEFAULT_SCRATCH_ARCHITECTURE, datasetYamlPath, outputWeightsPath,
				imageSize, previewEpochPeriod, progressConsumer, previewConsumer, logConsumer);
	}

	/**
	 * Runs model training.
	 *
	 * @param epochs the epochs.
	 * @param baseModelPath the base model path.
	 * @param scratchArchitecture the scratch architecture.
	 * @param datasetYamlPath the dataset YAML path.
	 * @param outputWeightsPath the output weights path.
	 * @param imageSize the image size.
	 * @param previewEpochPeriod the preview epoch period.
	 * @param progressConsumer the progress consumer callback.
	 * @param previewConsumer the preview consumer callback.
	 * @param logConsumer the log consumer callback.
	 * @throws IOException if an I/O error occurs.
	 * @throws BuildException if the Python environment or service cannot be built.
	 * @throws InterruptedException if the current thread is interrupted.
	 * @throws TaskException if task occurs.
	 */
	public static void train(int epochs, String baseModelPath, String scratchArchitecture,
			String datasetYamlPath, String outputWeightsPath,
			int imageSize, int previewEpochPeriod,
			Consumer<YoloTrainingProgress> progressConsumer,
			Consumer<YoloValidationPreview> previewConsumer,
			Consumer<String> logConsumer)
			throws IOException, BuildException, InterruptedException, TaskException {
		train(epochs, baseModelPath, scratchArchitecture, datasetYamlPath, outputWeightsPath, imageSize,
				previewEpochPeriod, progressConsumer, previewConsumer, logConsumer, "cpu", null, null);
	}

	/**
	 * Runs model training.
	 *
	 * @param epochs the epochs.
	 * @param baseModelPath the base model path.
	 * @param scratchArchitecture the scratch architecture.
	 * @param datasetYamlPath the dataset YAML path.
	 * @param outputWeightsPath the output weights path.
	 * @param imageSize the image size.
	 * @param previewEpochPeriod the preview epoch period.
	 * @param progressConsumer the progress consumer callback.
	 * @param previewConsumer the preview consumer callback.
	 * @param logConsumer the log consumer callback.
	 * @param cancelSignalPath the cancel signal path.
	 * @param serviceConsumer the service consumer callback.
	 * @throws IOException if an I/O error occurs.
	 * @throws BuildException if the Python environment or service cannot be built.
	 * @throws InterruptedException if the current thread is interrupted.
	 * @throws TaskException if task occurs.
	 */
	public static void train(int epochs, String baseModelPath, String scratchArchitecture,
			String datasetYamlPath, String outputWeightsPath,
			int imageSize, int previewEpochPeriod,
			Consumer<YoloTrainingProgress> progressConsumer,
			Consumer<YoloValidationPreview> previewConsumer,
			Consumer<String> logConsumer,
			String cancelSignalPath,
			Consumer<Service> serviceConsumer)
			throws IOException, BuildException, InterruptedException, TaskException {
		train(epochs, baseModelPath, scratchArchitecture, datasetYamlPath, outputWeightsPath, imageSize,
				previewEpochPeriod, progressConsumer, previewConsumer, logConsumer, "cpu", cancelSignalPath,
				serviceConsumer);
	}

	/**
	 * Runs model training.
	 *
	 * @param epochs the epochs.
	 * @param baseModelPath the base model path.
	 * @param scratchArchitecture the scratch architecture.
	 * @param datasetYamlPath the dataset YAML path.
	 * @param outputWeightsPath the output weights path.
	 * @param imageSize the image size.
	 * @param previewEpochPeriod the preview epoch period.
	 * @param progressConsumer the progress consumer callback.
	 * @param previewConsumer the preview consumer callback.
	 * @param logConsumer the log consumer callback.
	 * @param device the device.
	 * @param cancelSignalPath the cancel signal path.
	 * @param serviceConsumer the service consumer callback.
	 * @throws IOException if an I/O error occurs.
	 * @throws BuildException if the Python environment or service cannot be built.
	 * @throws InterruptedException if the current thread is interrupted.
	 * @throws TaskException if task occurs.
	 */
	public static void train(int epochs, String baseModelPath, String scratchArchitecture,
			String datasetYamlPath, String outputWeightsPath,
			int imageSize, int previewEpochPeriod,
			Consumer<YoloTrainingProgress> progressConsumer,
			Consumer<YoloValidationPreview> previewConsumer,
			Consumer<String> logConsumer,
			String device,
			String cancelSignalPath,
			Consumer<Service> serviceConsumer)
			throws IOException, BuildException, InterruptedException, TaskException {
		validateTrainingArguments(epochs, datasetYamlPath, outputWeightsPath, imageSize);
		String normalizedScratchArchitecture = normalizeScratchArchitecture(scratchArchitecture);
		String normalizedDevice = normalizeDevice(device);
		File outputFile = new File(outputWeightsPath);
		File outputDir = outputFile.getParentFile();
		if (outputDir != null && !outputDir.isDirectory() && !outputDir.mkdirs()) {
			throw new IOException("Could not create YOLO output directory: " + outputDir.getAbsolutePath());
		}

		PixiEnvironmentSpec envSpec = resolvePytorchEnv();
        Environment env = PixiEnvironmentManager.openEnvironment(envSpec, logConsumer);
		Service python = PixiEnvironmentManager.pythonService(env);
		if (serviceConsumer != null) {
			serviceConsumer.accept(python);
		}
		try {
			Task task = python.task(buildTrainingCode(epochs, baseModelPath, normalizedScratchArchitecture,
					datasetYamlPath,
					outputWeightsPath, imageSize, previewEpochPeriod, cancelSignalPath, normalizedDevice));
			task.listen(event -> handleTrainingEvent(event, progressConsumer, previewConsumer, logConsumer));
			task.waitFor();
		} finally {
			if (python.isAlive()) {
				python.close();
			}
			if (serviceConsumer != null) {
				serviceConsumer.accept(null);
			}
		}
	}

	/**
	 * Runs one isolated YOLO training attempt with an explicit physical batch request.
	 *
	 * @param epochs the epochs.
	 * @param baseModelPath optional fine-tuning weights.
	 * @param modelSource scratch YAML or built-in architecture.
	 * @param datasetYamlPath dataset YAML.
	 * @param outputWeightsPath attempt output weights.
	 * @param imageSize training image size.
	 * @param previewEpochPeriod validation preview period.
	 * @param trainOptions validated Ultralytics training options.
	 * @param batchRequest an integer batch or {@code "auto"}.
	 * @param progressConsumer progress callback.
	 * @param previewConsumer preview callback.
	 * @param logConsumer log callback.
	 * @param device requested device.
	 * @param cancelSignalPath cancellation signal.
	 * @param serviceConsumer service lifecycle callback.
	 * @param attemptConsumer partially resolved attempt callback.
	 * @return the completed attempt result.
	 * @throws IOException if an I/O error occurs.
	 * @throws BuildException if the environment cannot be built.
	 * @throws InterruptedException if interrupted.
	 * @throws TaskException if training fails.
	 */
	public static YoloTrainingAttemptResult trainAttempt(int epochs, String baseModelPath, String modelSource,
			String datasetYamlPath, String outputWeightsPath, int imageSize, int previewEpochPeriod,
			Map<String, Object> trainOptions, Object batchRequest,
			Consumer<YoloTrainingProgress> progressConsumer,
			Consumer<YoloValidationPreview> previewConsumer,
			Consumer<String> logConsumer, String device, String cancelSignalPath,
			Consumer<Service> serviceConsumer, Consumer<YoloTrainingAttemptResult> attemptConsumer)
			throws IOException, BuildException, InterruptedException, TaskException {
		validateTrainingArguments(epochs, datasetYamlPath, outputWeightsPath, imageSize);
		String source = normalizeTrainingModelSource(baseModelPath, modelSource);
		String normalizedDevice = normalizeDevice(device);
		File outputFile = new File(outputWeightsPath);
		File outputDir = outputFile.getParentFile();
		if (outputDir != null && !outputDir.isDirectory() && !outputDir.mkdirs()) {
			throw new IOException("Could not create YOLO output directory: " + outputDir.getAbsolutePath());
		}

		PixiEnvironmentSpec envSpec = resolvePytorchEnv();
        Environment env = PixiEnvironmentManager.openEnvironment(envSpec, logConsumer);
		Service python = PixiEnvironmentManager.pythonService(env);
		YoloTrainingAttemptResult result = new YoloTrainingAttemptResult();
		if (serviceConsumer != null) {
			serviceConsumer.accept(python);
		}
		try {
			Task task = python.task(buildTrainingCode(epochs, source, datasetYamlPath, outputWeightsPath,
					imageSize, previewEpochPeriod, cancelSignalPath, normalizedDevice,
					trainOptions, batchRequest));
			task.listen(event -> {
				handleTrainingEvent(event, progressConsumer, previewConsumer, logConsumer);
				if (event.responseType.equals(ResponseType.UPDATE) && event.info != null) {
					Object type = event.info.get("type");
					if ("runtime".equals(type)) {
						result.updateRuntime(event.info);
						if (attemptConsumer != null) {
							attemptConsumer.accept(result);
						}
					} else if ("progress".equals(type)) {
						result.updateProgress(event.info);
					}
				}
			});
			task.waitFor();
			result.complete(task.outputs);
			if (attemptConsumer != null) {
				attemptConsumer.accept(result);
			}
			return result;
		} finally {
			if (python.isAlive()) {
				python.close();
			}
			if (serviceConsumer != null) {
				serviceConsumer.accept(null);
			}
		}
	}

	private static void validateTrainingArguments(int epochs, String datasetYamlPath,
			String outputWeightsPath, int imageSize) {
		if (epochs <= 0) {
			throw new IllegalArgumentException("The number of epochs must be greater than zero.");
		}
		if (imageSize <= 0) {
			throw new IllegalArgumentException("The YOLO image size must be greater than zero.");
		}
		if (datasetYamlPath == null || !new File(datasetYamlPath).isFile()) {
			throw new IllegalArgumentException("The YOLO dataset must point to an existing data.yaml file: "
					+ datasetYamlPath);
		}
		if (outputWeightsPath == null || outputWeightsPath.trim().isEmpty()) {
			throw new IllegalArgumentException("The output weights path cannot be empty.");
		}
	}

	private static String normalizeScratchArchitecture(String scratchArchitecture) {
		String architecture = scratchArchitecture == null || scratchArchitecture.trim().isEmpty()
				? DEFAULT_SCRATCH_ARCHITECTURE
				: scratchArchitecture.trim();
		for (String supported : SCRATCH_ARCHITECTURES) {
			if (supported.equalsIgnoreCase(architecture)) {
				return supported;
			}
		}
		throw new IllegalArgumentException("Unsupported YOLO architecture for training from scratch: " + architecture);
	}

	private static String normalizeTrainingModelSource(String baseModelPath, String modelSource) {
		if (baseModelPath != null && !baseModelPath.trim().isEmpty()) {
			File weights = new File(baseModelPath.trim());
			if (!weights.isFile()) {
				throw new IllegalArgumentException("The YOLO fine-tuning weights do not exist: " + weights);
			}
			return weights.getAbsolutePath();
		}
		String source = modelSource == null || modelSource.trim().isEmpty()
				? DEFAULT_SCRATCH_ARCHITECTURE : modelSource.trim();
		for (String supported : SCRATCH_ARCHITECTURES) {
			if (supported.equalsIgnoreCase(source)) {
				return supported;
			}
		}
		File yaml = new File(source);
		if (yaml.isFile() && (source.toLowerCase().endsWith(".yaml") || source.toLowerCase().endsWith(".yml"))) {
			return yaml.getAbsolutePath();
		}
		throw new IllegalArgumentException("Unsupported YOLO model source for training: " + source);
	}

	private static String normalizeDevice(String device) {
		if (device == null) {
			return "cpu";
		}
		String normalized = device.trim().toLowerCase();
		return "cuda".equals(normalized) || "mps".equals(normalized) ? normalized : "cpu";
	}

	private static String buildTrainingCode(int epochs, String baseModelPath, String scratchArchitecture,
			String datasetYamlPath,
			String outputWeightsPath, int imageSize, int previewEpochPeriod) {
		return buildTrainingCode(epochs, baseModelPath, scratchArchitecture, datasetYamlPath, outputWeightsPath,
				imageSize, previewEpochPeriod, null, "cpu");
	}

	private static String buildTrainingCode(int epochs, String baseModelPath, String scratchArchitecture,
			String datasetYamlPath,
			String outputWeightsPath, int imageSize, int previewEpochPeriod, String cancelSignalPath) {
		return buildTrainingCode(epochs, baseModelPath, scratchArchitecture, datasetYamlPath, outputWeightsPath,
				imageSize, previewEpochPeriod, cancelSignalPath, "cpu");
	}

	private static String pyBool(boolean value) {
		return value ? "True" : "False";
	}

	private static String buildTrainingCode(int epochs, String baseModelPath, String scratchArchitecture,
			String datasetYamlPath,
			String outputWeightsPath, int imageSize, int previewEpochPeriod, String cancelSignalPath, String device) {
		String modelSource = baseModelPath == null || baseModelPath.trim().isEmpty()
				? scratchArchitecture
				: new File(baseModelPath).getAbsolutePath();
		return buildTrainingCode(epochs, modelSource, datasetYamlPath, outputWeightsPath, imageSize,
				previewEpochPeriod, cancelSignalPath, device, Collections.<String, Object>emptyMap(),
				Integer.valueOf(DEFAULT_TRAIN_BATCH_SIZE));
	}

	private static String buildTrainingCode(int epochs, String modelSource, String datasetYamlPath,
			String outputWeightsPath, int imageSize, int previewEpochPeriod, String cancelSignalPath, String device,
			Map<String, Object> trainOptions, Object batchRequest) {
		String normalizedDevice = normalizeDevice(device);
		File outputFile = new File(outputWeightsPath);
		File outputDir = outputFile.getParentFile();
		String runName = outputFile.getName();
		if (runName.toLowerCase().endsWith(".pt")) {
			runName = runName.substring(0, runName.length() - 3);
		}
		String project = outputDir == null ? new File(".").getAbsolutePath() : outputDir.getAbsolutePath();
		if (outputDir != null && outputDir.getParentFile() != null && outputDir.getName().equals(runName)) {
			project = outputDir.getParentFile().getAbsolutePath();
		}
		String nl = System.lineSeparator();
		Map<String, Object> options = new HashMap<>();
		options.put("deterministic", DEFAULT_TRAIN_DETERMINISTIC);
		if (trainOptions != null) {
			options.putAll(trainOptions);
		}
		String optionsJson = TRAINING_GSON.toJson(options);
		String optionsBase64 = Base64.getEncoder().encodeToString(optionsJson.getBytes(StandardCharsets.UTF_8));
		return ""
				+ "import base64, contextlib, json, logging, os, platform, random, shutil, sys" + nl
				+ TrainingCodeUtils.apposeStdoutCapture()
				+ "import torch" + nl
				+ "import torchvision" + nl
				+ "import ultralytics" + nl
				+ "from ultralytics import YOLO" + nl
				+ "from ultralytics.utils import LOGGER" + nl
				 + TrainingCodeUtils.pythonModule("jdll_training_continuation", "python/training_continuation.py")
                + TrainingCodeUtils.pythonModule("jdll_yolo_continuation", "python/yolo_continuation.py")
                + TrainingCodeUtils.pythonModule("annotation_windows", "python/annotation_windows.py")
                + TrainingCodeUtils.pythonModule("yolo_windows", "python/yolo_windows.py")
                + TrainingCodeUtils.pythonModule("yolo_window_loss", "python/yolo_window_loss.py")
                + TrainingCodeUtils.pythonModule("jdll_yolo_data", "python/yolo_data.py")
				+ "model_source = r'" + TrainingCodeUtils.py(modelSource) + "'" + nl
				+ "dataset_yaml = r'" + TrainingCodeUtils.py(new File(datasetYamlPath).getAbsolutePath()) + "'" + nl
				+ "output_weights = r'" + TrainingCodeUtils.py(outputFile.getAbsolutePath()) + "'" + nl
				+ "project = r'" + TrainingCodeUtils.py(project) + "'" + nl
				+ "run_name = r'" + TrainingCodeUtils.py(runName) + "'" + nl
				+ "os.makedirs(project, exist_ok=True)" + nl
				+ "run_dir = os.path.join(project, run_name)" + nl
				+ "preview_dir = os.path.join(run_dir, 'validation_preview')" + nl
				+ "preview_json_path = os.path.join(preview_dir, 'latest.json')" + nl
				+ "preview_manifest_path = os.path.join(preview_dir, 'manifest.json')" + nl
				+ "os.makedirs(run_dir, exist_ok=True)" + nl
				+ "os.makedirs(preview_dir, exist_ok=True)" + nl
				+ "yolo_log_path = os.path.join(run_dir, 'training.log')" + nl
				+ "_yolo_log_handler = logging.FileHandler(yolo_log_path, mode='a', encoding='utf-8')" + nl
				+ "_yolo_log_handler.setFormatter(logging.Formatter('%(message)s'))" + nl
				+ "LOGGER.handlers = []" + nl
				+ "LOGGER.addHandler(_yolo_log_handler)" + nl
				+ "LOGGER.propagate = False" + nl
				+ "LOGGER.setLevel(logging.INFO)" + nl
				+ "epochs = " + epochs + nl
				+ "imgsz = " + imageSize + nl
				+ "batch_size = " + batchLiteral(batchRequest, normalizedDevice, modelSource) + nl
				+ "train_options = json.loads(base64.b64decode('" + optionsBase64 + "').decode('utf-8'))" + nl
				 + "run_output = train_options.pop('jdll_run_dir', None)" + nl
                + "attempt = train_options.pop('jdll_attempt', 1)" + nl
                + "run = None" + nl
                + "if run_output:" + nl
                + "  run_dir_path = jdll_training_continuation.Path(run_output)" + nl
                + "  index = run_dir_path / 'continuation.json'" + nl
                + "  if attempt > 1 and index.exists():" + nl
                + "    if jdll_training_continuation.read_json(index).get('checkpoints'): raise RuntimeError('Memory exhausted after a validated epoch. Continue from the saved checkpoint.')" + nl
                + "    index.unlink()" + nl
                + "  run = jdll_training_continuation.TrainingRun(run_output, epochs, model_source, train_options.pop('jdll_legacy', None), report=lambda msg: task.update(message=msg))" + nl
                + "  run.info['dataset'] = train_options.pop('jdll_dataset_path', dataset_yaml)" + nl
                + "  signature = run_dir_path / 'validation.sha256'" + nl
                + "  if signature.exists(): run.info['validation'] = signature.read_text()" + nl
                + "  if run.selected: model_source = str(run.parent / run.selected['weights'])" + nl
                + "  epochs = run.total" + nl
                + "  run.flush()" + nl
                + "preview_assets_dir = train_options.pop('jdll_preview_assets', os.path.join(preview_dir, 'images'))" + nl
				+ "os.makedirs(preview_assets_dir, exist_ok=True)" + nl
				+ "preview_epoch_period = " + Math.max(1, previewEpochPeriod) + nl
				+ "preview_sample_count = " + DEFAULT_VALIDATION_PREVIEW_SAMPLE_COUNT + nl
				+ "preview_confidence = " + DEFAULT_VALIDATION_PREVIEW_CONFIDENCE + nl
				+ "cancel_signal_path = r'" + TrainingCodeUtils.py(cancelSignalPath == null ? "" : cancelSignalPath) + "'" + nl
				+ "requested_device = '" + TrainingCodeUtils.py(normalizedDevice) + "'" + nl
				+ TrainingCodeUtils.resolveDevice("torch", "requested_device", "resolved_device", "task.update", false)
				+ "train_device = 0 if resolved_device == 'cuda' else resolved_device" + nl
				+ "is_accelerated = resolved_device != 'cpu'" + nl
				+ "progress_every_n_steps = " + DEFAULT_ACCELERATED_PROGRESS_EVERY_N_STEPS + " if is_accelerated else " + DEFAULT_CPU_PROGRESS_EVERY_N_STEPS + nl
				+ "log_every_n_steps = " + DEFAULT_ACCELERATED_LOG_EVERY_N_STEPS + " if is_accelerated else " + DEFAULT_CPU_LOG_EVERY_N_STEPS + nl
				+ "state = {'step': 0, 'total_steps': 0, 'preview_paths': set(), 'preview_order': [], 'preview_results': {}, 'preview_epoch': 0, 'capture_preview': False, 'completed_epochs': 0, 'best_epoch': 0, 'best_score': None, 'best_metrics': {}, 'final_metrics': {}, 'resolved_batch': None, 'resolved_device': None}" + nl
				+ TrainingCodeUtils.taskUpdateFunction("_task_update")
				+ TrainingCodeUtils.scalarFunction("_scalar", true)
				+ TrainingCodeUtils.cleanDictFunction("_clean_dict", "_scalar")
				+ TrainingCodeUtils.pytorchMemoryCleanupFunction("_jdll_cleanup_pytorch_memory")
				+ "def _cancel_requested():" + nl
				+ "  return bool(cancel_signal_path) and os.path.exists(cancel_signal_path)" + nl
				+ "def _request_stop(trainer):" + nl
				+ "  try:" + nl
				+ "    trainer.stop = True" + nl
				+ "  except Exception:" + nl
				+ "    pass" + nl
				+ "  try:" + nl
				+ "    trainer.stop_training = True" + nl
				+ "  except Exception:" + nl
				+ "    pass" + nl
				+ "  try:" + nl
				+ "    trainer.epochs = min(int(getattr(trainer, 'epochs', epochs)), int(getattr(trainer, 'epoch', 0)) + 1)" + nl
				+ "  except Exception:" + nl
				+ "    pass" + nl
				+ "def _losses(trainer):" + nl
				+ "  try:" + nl
				+ "    return _clean_dict(trainer.label_loss_items(trainer.tloss, prefix='train'))" + nl
				+ "  except Exception:" + nl
				+ "    return {}" + nl
				+ "def _metrics(trainer):" + nl
				+ "  try:" + nl
				+ "    return _clean_dict(getattr(trainer, 'metrics', {}))" + nl
				+ "  except Exception:" + nl
				+ "    return {}" + nl
				+ "def _runtime_info(trainer):" + nl
				+ "  batch = int(getattr(trainer, 'batch_size', getattr(getattr(trainer, 'args', None), 'batch', 1)))" + nl
				+ "  device = str(getattr(trainer, 'device', train_device))" + nl
				+ "  state['resolved_batch'] = batch" + nl
				+ "  state['resolved_device'] = device" + nl
				+ "  return {'type': 'runtime', 'python_version': platform.python_version(), 'ultralytics_version': ultralytics.__version__, 'torch_version': torch.__version__, 'torchvision_version': torchvision.__version__, 'resolved_device': device, 'resolved_batch': batch, 'preprocessing': trainer.jdll_sources.normalization}" + nl
				+ "def _emit_runtime(trainer):" + nl
				+ "  _task_update(info=_runtime_info(trainer))" + nl
				+ "def _emit_train_start(trainer):" + nl
				+ "  try:" + nl
				+ "    nb = len(trainer.train_loader)" + nl
				+ "  except Exception:" + nl
				+ "    nb = 0" + nl
				+ "  state['total_steps'] = int(getattr(trainer, 'epochs', epochs)) * int(nb)" + nl
				+ "  runtime = _runtime_info(trainer)" + nl
				+ "  _task_update(info=runtime)" + nl
				+ "  info = {'type': 'progress', 'epoch': 0, 'step': 0, 'total_epochs': epochs, 'total_steps': state['total_steps'], 'losses': {}, 'metrics': {}, 'resolved_batch': runtime['resolved_batch'], 'resolved_device': runtime['resolved_device']}" + nl
				+ "  _task_update(message='YOLO training started', current=0, maximum=state['total_steps'], info=info)" + nl
				+ "def _emit_step_progress(trainer):" + nl
				+ "  state['step'] += 1" + nl
				+ "  if _cancel_requested():" + nl
				+ "    _request_stop(trainer)" + nl
				+ "  total_steps = state.get('total_steps', 0)" + nl
				+ "  should_update = state['step'] == 1 or state['step'] % progress_every_n_steps == 0 or state['step'] == total_steps" + nl
				+ "  should_log = state['step'] == 1 or state['step'] % log_every_n_steps == 0 or state['step'] == total_steps" + nl
				+ "  if not should_update:" + nl
				+ "    return" + nl
				+ "  epoch = int(getattr(trainer, 'epoch', 0)) + 1" + nl
				+ "  losses = _losses(trainer)" + nl
				+ "  info = {'type': 'progress', 'epoch': epoch, 'step': state['step'], 'total_epochs': epochs, 'total_steps': total_steps, 'losses': losses, 'metrics': {}, 'resolved_batch': state.get('resolved_batch'), 'resolved_device': state.get('resolved_device')}" + nl
				+ "  kwargs = {'current': state['step'], 'maximum': total_steps, 'info': info}" + nl
				+ "  if should_log:" + nl
				+ "    kwargs['message'] = 'YOLO training step %d/%d' % (state['step'], total_steps)" + nl
				+ "  _task_update(**kwargs)" + nl
				+ "  if should_log:" + nl
				+ "    print('step %05d/%d epoch=%d/%d losses=%s' % (state['step'], total_steps, epoch, epochs, losses), flush=True)" + nl
				+ "def _emit_epoch_progress(trainer):" + nl
				+ "  if _cancel_requested():" + nl
				+ "    _request_stop(trainer)" + nl
				+ "  epoch = int(getattr(trainer, 'epoch', 0)) + 1" + nl
				+ "  metrics = _metrics(trainer)" + nl
				+ "  state['completed_epochs'] = epoch" + nl
				+ "  state['final_metrics'] = metrics" + nl
				+ "  score = metrics.get('metrics/mAP50-95(B)')" + nl
				+ "  if score is not None and (state['best_score'] is None or score > state['best_score']):" + nl
				+ "    state['best_score'] = score" + nl
				+ "    state['best_epoch'] = epoch" + nl
				+ "    state['best_metrics'] = dict(metrics)" + nl
				+ "  info = {'type': 'progress', 'epoch': epoch, 'epoch_complete': True, 'step': state['step'], 'total_epochs': epochs, 'total_steps': state.get('total_steps', 0), 'losses': _losses(trainer), 'metrics': metrics, 'resolved_batch': state.get('resolved_batch'), 'resolved_device': state.get('resolved_device')}" + nl
				+ "  _task_update(message='YOLO training epoch %d/%d' % (epoch, epochs), current=state['step'], maximum=state.get('total_steps', 0), info=info)" + nl
                + "  if getattr(trainer, 'jdll_train_only', False) and preview_sample_count > 0 and _capture_epoch(epoch):" + nl
                + "    from yolo_windows import training_preview" + nl
                + "    path = training_preview(trainer, preview_dir, epoch, preview_sample_count, preview_confidence, trainer.jdll_sources.check)" + nl
                + "    _task_update(message='YOLO training preview epoch %d' % epoch, current=epoch, maximum=epochs, info={'type':'preview','epoch':epoch,'preview_path':path,'scope':'training'})" + nl
				+ "def _capture_epoch(epoch):" + nl
				+ "  return epoch % preview_epoch_period == 0 or epoch == epochs" + nl
				+ "def _prepare_preview_epoch(trainer):" + nl
				+ "  epoch = int(getattr(trainer, 'epoch', 0)) + 1" + nl
				+ "  state['preview_epoch'] = epoch" + nl
				+ "  state['capture_preview'] = bool(_capture_epoch(epoch))" + nl
				+ "  state['preview_results'] = {}" + nl
				+ "def _ensure_preview_sample(validator):" + nl
				+ "  if state.get('preview_order'):" + nl
				+ "    return state['preview_paths']" + nl
				+ "  dataset = getattr(getattr(validator, 'dataloader', None), 'dataset', None)" + nl
				+ "  files = [str(x) for x in getattr(dataset, 'im_files', [])]" + nl
				+ "  if len(files) > preview_sample_count:" + nl
				+ "    files = random.sample(files, preview_sample_count)" + nl
				+ "  state['preview_order'] = files" + nl
				+ "  state['preview_paths'] = set(files)" + nl
				+ "  with open(preview_manifest_path, 'w', encoding='utf-8') as f:" + nl
				+ "    json.dump({'images': files}, f)" + nl
				+ "  return state['preview_paths']" + nl
				+ "def _preview_class_name(validator, cls_id):" + nl
				+ "  names = getattr(validator, 'names', {})" + nl
				+ "  try:" + nl
				+ "    cls_id = int(cls_id)" + nl
				+ "    if isinstance(names, dict):" + nl
				+ "      return str(names.get(cls_id, cls_id))" + nl
				+ "    return str(names[cls_id])" + nl
				+ "  except Exception:" + nl
				+ "    return str(cls_id)" + nl
				+ "def _capture_preview_predictions(validator, preds, batch):" + nl
				+ "  if not state.get('capture_preview'):" + nl
				+ "    return" + nl
				+ "  try:" + nl
				+ "    selected = _ensure_preview_sample(validator)" + nl
				+ "    if not selected:" + nl
				+ "      return" + nl
				+ "    for si, pred in enumerate(preds):" + nl
				+ "      path = str(batch['im_file'][si])" + nl
				+ "      if path not in selected:" + nl
				+ "        continue" + nl
				+ "      pbatch = validator._prepare_batch(si, batch)" + nl
				+ "      predn = validator._prepare_pred(pred)" + nl
				+ "      predn = validator.scale_preds(predn, pbatch)" + nl
				+ "      bboxes = predn['bboxes'].detach().float().cpu().tolist()" + nl
				+ "      confs = predn['conf'].detach().float().cpu().tolist()" + nl
				+ "      clss = predn['cls'].detach().float().cpu().tolist()" + nl
				+ "      boxes = []" + nl
				+ "      for box, conf, cls_id in zip(bboxes, confs, clss):" + nl
				+ "        if float(conf) < preview_confidence:" + nl
				+ "          continue" + nl
				+ "        boxes.append({'xyxy': [float(x) for x in box], 'confidence': float(conf), 'class_id': int(cls_id), 'class_name': _preview_class_name(validator, cls_id)})" + nl
				+ "      state['preview_results'][path] = {'path': path, 'boxes': boxes}" + nl
				+ "  except Exception:" + nl
				+ "    return" + nl
				+ "def _on_val_start(validator):" + nl
				+ "  _ensure_preview_sample(validator)" + nl
				+ "  if getattr(validator, '_deepimagej_preview_wrapped', False):" + nl
				+ "    return" + nl
				+ "  original_update_metrics = validator.update_metrics" + nl
				+ "  def _deepimagej_update_metrics(preds, batch):" + nl
				+ "    result = original_update_metrics(preds, batch)" + nl
				+ "    _capture_preview_predictions(validator, preds, batch)" + nl
				+ "    return result" + nl
				+ "  validator.update_metrics = _deepimagej_update_metrics" + nl
				+ "  validator._deepimagej_preview_wrapped = True" + nl
				+ "def _emit_preview_results(validator):" + nl
				+ "  if not state.get('capture_preview'):" + nl
				+ "    return" + nl
				+ "  images = []" + nl
				+ "  for path in state.get('preview_order', []):" + nl
				+ "    item = dict(state.get('preview_results', {}).get(path, {'path': path, 'boxes': []}))" + nl
				+ "    sources = validator.dataloader.dataset.sources" + nl
				+ "    height, width, _, dtype = sources.info(path)[:4]" + nl
				+ "    if sources.info(path)[5] == 'npy' or dtype.kind == 'f' or dtype.itemsize > 1 or not os.path.isfile(path):" + nl
				+ "      item['source_path'] = sources.entry(path)['source']" + nl
				+ "      item['path'] = jdll_yolo_data.preview_image(sources, path, preview_assets_dir)" + nl
				+ "      scale = min(1.0, 1024 / max(height, width))" + nl
				+ "      scales = (max(1, round(width * scale)) / width, max(1, round(height * scale)) / height)" + nl
				+ "      item['boxes'] = [dict(box, xyxy=[float(v) * scales[i % 2] for i, v in enumerate(box['xyxy'])]) for box in item.get('boxes', [])]" + nl
				+ "    images.append(item)" + nl
				+ "  payload = {'epoch': int(state.get('preview_epoch', 0)), 'confidence_threshold': preview_confidence, 'images': images}" + nl
				+ "  epoch_preview_path = os.path.join(preview_dir, 'epoch_%04d.json' % payload['epoch'])" + nl
				+ "  for path in (epoch_preview_path, preview_json_path):" + nl
				+ "    with open(path, 'w', encoding='utf-8') as f:" + nl
				+ "      json.dump(payload, f)" + nl
				+ "  _task_update(message='YOLO validation preview epoch %d' % payload['epoch'], current=payload['epoch'], maximum=epochs, info={'type': 'preview', 'epoch': payload['epoch'], 'preview_path': epoch_preview_path})" + nl
				+ "  state['capture_preview'] = False" + nl
					+ "try:" + nl
					+ "  model = YOLO(model_source)" + nl
					+ "  model.add_callback('on_train_start', _emit_train_start)" + nl
					+ "  model.add_callback('on_train_epoch_start', _emit_runtime)" + nl
					+ "  model.add_callback('on_train_batch_end', _emit_step_progress)" + nl
					+ "  model.add_callback('on_train_epoch_end', _prepare_preview_epoch)" + nl
					+ "  model.add_callback('on_val_start', _on_val_start)" + nl
					+ "  model.add_callback('on_val_end', _emit_preview_results)" + nl
					+ "  model.add_callback('on_fit_epoch_end', _emit_epoch_progress)" + nl
					+ "  pre_last = os.path.join(run_dir, 'weights', 'last.pt')" + nl
					+ "  pre_best = os.path.join(run_dir, 'weights', 'best.pt')" + nl
					+ "  if os.path.isfile(pre_last):" + nl
					+ "    _task_update(message='Overwriting YOLO last checkpoint during training: ' + pre_last, info={'type': 'checkpoint', 'kind': 'last', 'path': pre_last, 'overwrite': True})" + nl
					+ "  if os.path.isfile(pre_best):" + nl
					+ "    _task_update(message='Overwriting YOLO best checkpoint during training: ' + pre_best, info={'type': 'checkpoint', 'kind': 'best', 'path': pre_best, 'overwrite': True})" + nl
					+ "  train_args = dict(train_options)" + nl
					+ "  jdll_yolo_data.DOCUMENTATION = train_args.pop('jdll_documentation', jdll_yolo_data.DOCUMENTATION)" + nl
					+ "  train_args['trainer'] = jdll_yolo_data.trainer_class(dataset_yaml, jdll_yolo_data.load_normalization(output_weights), _task_update, _cancel_requested, run)" + nl
					+ "  if run: train_args['trainer'] = jdll_yolo_continuation.continuing_trainer(train_args['trainer'], run, _task_update)" + nl
                    + "  train_args.update(data=dataset_yaml, epochs=epochs, imgsz=imgsz, batch=batch_size, project=project, name=run_name, exist_ok=" + pyBool(DEFAULT_TRAIN_EXIST_OK) + ", verbose=" + pyBool(DEFAULT_TRAIN_VERBOSE) + ", plots=" + pyBool(DEFAULT_TRAIN_PLOTS) + ", workers=" + DEFAULT_TRAIN_WORKERS + ", device=train_device)" + nl
					+ "  with open(yolo_log_path, 'a', encoding='utf-8') as yolo_log, contextlib.redirect_stdout(yolo_log), contextlib.redirect_stderr(yolo_log):" + nl
					+ "    results = model.train(**train_args)" + nl
					+ "  trainer = getattr(model, 'trainer', None)" + nl
					+ "  if trainer is not None:" + nl
					+ "    state['resolved_batch'] = int(getattr(trainer, 'batch_size', state.get('resolved_batch') or 1))" + nl
					+ "    state['resolved_device'] = str(getattr(trainer, 'device', state.get('resolved_device') or train_device))" + nl
					+ "  best = str(getattr(trainer, 'best', '') if trainer is not None else '')" + nl
					+ "  last = str(getattr(trainer, 'last', '') if trainer is not None else '')" + nl
					+ "  if last:" + nl
					+ "    _task_update(message='YOLO last checkpoint: ' + last, info={'type': 'checkpoint', 'kind': 'last', 'path': last})" + nl
					+ "  if best and os.path.isfile(best):" + nl
					+ "    _task_update(message='YOLO best checkpoint: ' + best, info={'type': 'checkpoint', 'kind': 'best', 'path': best})" + nl
					+ "  source = best if best and os.path.isfile(best) else last" + nl
					+ "  if not source or not os.path.isfile(source):" + nl
					+ "    raise RuntimeError('Could not find YOLO training checkpoint to save.')" + nl
					+ "  os.makedirs(os.path.dirname(output_weights), exist_ok=True)" + nl
					+ "  output_existed = os.path.isfile(output_weights)" + nl
					+ "  if output_existed:" + nl
					+ "    _task_update(message='Overwriting exported/final YOLO model file: ' + output_weights, info={'type': 'checkpoint', 'kind': 'final', 'path': output_weights, 'overwrite': True})" + nl
					+ "  shutil.copy2(source, output_weights)" + nl
					+ "  _task_update(message='Exported/final YOLO model file: ' + output_weights, info={'type': 'checkpoint', 'kind': 'final', 'path': output_weights})" + nl
					+ "  task.outputs['result'] = output_weights" + nl
					+ "  task.outputs['python_version'] = platform.python_version()" + nl
					+ "  task.outputs['ultralytics_version'] = ultralytics.__version__" + nl
					+ "  task.outputs['torch_version'] = torch.__version__" + nl
					+ "  task.outputs['torchvision_version'] = torchvision.__version__" + nl
					+ "  task.outputs['resolved_device'] = state.get('resolved_device')" + nl
					+ "  task.outputs['resolved_batch'] = state.get('resolved_batch')" + nl
					+ "  task.outputs['preprocessing'] = trainer.jdll_sources.normalization" + nl
					+ "  task.outputs['completed_epochs'] = state.get('completed_epochs', 0)" + nl
					+ "  task.outputs['best_epoch'] = state.get('best_epoch', 0)" + nl
					+ "  task.outputs['best_metrics'] = state.get('best_metrics', {})" + nl
					+ "  task.outputs['final_metrics'] = state.get('final_metrics', {})" + nl
                    + "  if run: run.finish('cancelled' if _cancel_requested() else 'complete')" + nl
                    + "except BaseException:" + nl
                    + "  if run: run.finish('cancelled' if _cancel_requested() else 'failed')" + nl
                    + "  raise" + nl
				+ "finally:" + nl
				+ "  try:" + nl
				+ "    del results" + nl
				+ "  except Exception:" + nl
				+ "    pass" + nl
				+ "  try:" + nl
				+ "    del trainer" + nl
				+ "  except Exception:" + nl
				+ "    pass" + nl
				+ "  try:" + nl
				+ "    del model" + nl
				+ "  except Exception:" + nl
				+ "    pass" + nl
					+ "  _jdll_cleanup_pytorch_memory()" + nl;
	}

	private static String batchLiteral(Object request, String device, String modelSource) {
		if (request instanceof Number) {
			return Integer.toString(Math.max(1, ((Number) request).intValue()));
		}
		if ("auto".equalsIgnoreCase(String.valueOf(request)) && "cuda".equals(device)) {
			return "-1";
		}
		String source = modelSource == null ? "" : modelSource.toLowerCase();
		if (source.contains("yolo26x")) {
			return "1";
		}
		if (source.contains("yolo26l")) {
			return "1";
		}
		if (source.contains("yolo26m")) {
			return "2";
		}
		if (source.contains("yolo26s")) {
			return "4";
		}
		return "8";
	}

	private static void handleTrainingEvent(TaskEvent event,
			Consumer<YoloTrainingProgress> progressConsumer,
			Consumer<YoloValidationPreview> previewConsumer,
			Consumer<String> logConsumer) {
		if (!event.responseType.equals(ResponseType.UPDATE) || event.info == null) {
			return;
		}
		if (event.message != null && logConsumer != null) {
			logConsumer.accept(event.message);
		}
		Object type = event.info.get("type");
		if ("progress".equals(type) && progressConsumer != null) {
			progressConsumer.accept(new YoloTrainingProgress(
					TrainingCodeUtils.asInt(event.info.get("epoch"), (int) event.current),
					TrainingCodeUtils.asInt(event.info.get("step"), (int) event.current),
					TrainingCodeUtils.asInt(event.info.get("total_epochs"), 0),
					TrainingCodeUtils.asInt(event.info.get("total_steps"), (int) event.maximum),
					TrainingCodeUtils.asDoubleMap(event.info.get("losses")),
					TrainingCodeUtils.asDoubleMap(event.info.get("metrics"))));
		} else if ("preview".equals(type) && previewConsumer != null) {
			Object checkpoint = event.info.get("checkpoint");
			Object previewPath = event.info.get("preview_path");
			previewConsumer.accept(new YoloValidationPreview(
					TrainingCodeUtils.asInt(event.info.get("epoch"), (int) event.current),
					checkpoint == null ? null : checkpoint.toString(),
					previewPath == null ? null : previewPath.toString()));
		}
	}
	
	/**
	 * Initialize a Cellpose model with the path to the model weigths.
	 *
	 * @param weightsPath the weights path.
	 * @return the resulting yolo.
	 * @throws IOException if an I/O error occurs.
	 * @throws BuildException if the Python environment or service cannot be built.
	 */
	public static Yolo init(String weightsPath) throws IOException, BuildException {
		return init(weightsPath, "cpu");
	}

	/**
	 * Initializes the yolo.
	 *
	 * @param weightsPath the weights path.
	 * @param device the device.
	 * @return the resulting yolo.
	 * @throws IOException if an I/O error occurs.
	 * @throws BuildException if the Python environment or service cannot be built.
	 */
	public static Yolo init(String weightsPath, String device) throws IOException, BuildException {
		File wFile = new File(weightsPath);
		if (!wFile.isFile())
			throw new IllegalArgumentException("The path provided does not correspond to an existing file: " + weightsPath);		        
        Yolo cellpose = new Yolo(weightsPath, device);
		return cellpose;
	}

	/**
	 * Sets the object size.
	 *
	 * @param size the size.
	 */
	public void setObjectSize(Rectangle size) {
		this.objectSize = size;
	}

    /**
     * Returns the tile maker.
     *
     * @param <T> the T type parameter.
     * @param <R> the R type parameter.
     * @param inputs the inputs to process.
     * @return the tile maker.
     */
    @Override
    protected <T extends RealType<T> & NativeType<T>, R extends RealType<R> & NativeType<R>>
    Merger<Tensor<T>, Tensor<R>> getTileMaker(final List<Tensor<T>> inputs) {
        inferenceFloatRange = "None";
        if (!savedFloatRange) {
            double low = Double.POSITIVE_INFINITY, high = Double.NEGATIVE_INFINITY;
            for (Tensor<T> input : inputs) {
                T type = Views.iterable(input.getData()).firstElement();
                if (!(type instanceof FloatType) && !(type instanceof net.imglib2.type.numeric.real.DoubleType)) continue;
                for (T pixel : Views.iterable(input.getData())) {
                    double value = pixel.getRealDouble();
                    if (!Double.isFinite(value)) throw new IllegalArgumentException("YOLO floating-point inputs contain NaN or Inf");
                    low = Math.min(low, value);
                    high = Math.max(high, value);
                }
            }
            if (Double.isFinite(low)) inferenceFloatRange = "{'float_min': " + low + ", 'float_max': " + high + "}";
        }
        Merger<Tensor<T>, Tensor<R>> merger = new DetectionMerger<T, R>(objectSize);
        merger.configure(inputs);
        return merger;
    }
	
	
	/**
	 * Example code that shows how to run a model with cellpose
	 *
	 * @param <R> the R type parameter.
	 * @param <T> the T type parameter.
	 * @param args command-line arguments.
	 * @throws IOException if an I/O error occurs.
	 * @throws InterruptedException if the current thread is interrupted.
	 * @throws ExecutionException if an asynchronous operation fails.
	 * @throws LoadModelException if the model cannot be loaded.
	 * @throws RunModelException if model inference cannot be run.
	 * @throws BuildException if the Python environment or service cannot be built.
	 */
	public static <R extends RealType<R> & NativeType<R>, T extends RealType<T> & NativeType<T>>
	void main(String[] args) throws IOException, InterruptedException, ExecutionException, LoadModelException, RunModelException, BuildException {
		Yolo model = Yolo.init("/home/carlos/git/JDLL/models/yolo/yolo26n.pt");
		model.loadModel();
		ArrayImg<FloatType, FloatArray> rai = ArrayImgs.floats(new long[] {2, 512, 512, 3});
		long tt = System.currentTimeMillis();
		Tensor<FloatType> tensor = Tensor.build("input", "bxyc", rai);
		List<Tensor<T>> res = model.inference(tensor);
		System.out.println(System.currentTimeMillis() - tt);
		tt = System.currentTimeMillis();
		
		List<List<Tensor<R>>> rees = model.inferenceBatch(Arrays.asList(tensor));
		System.out.println(System.currentTimeMillis() - tt);
		model.close();
		System.out.println(false);
	}
}
