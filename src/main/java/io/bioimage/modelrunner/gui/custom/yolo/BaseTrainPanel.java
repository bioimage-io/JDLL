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
package io.bioimage.modelrunner.gui.custom.yolo;

import io.bioimage.modelrunner.gui.custom.training.TrainingContinuation;

import java.awt.CardLayout;
import java.awt.Color;
import java.awt.FontMetrics;
import java.awt.datatransfer.DataFlavor;
import java.io.File;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Pattern;

import javax.swing.ButtonGroup;
import javax.swing.DefaultComboBoxModel;
import javax.swing.JButton;
import javax.swing.JToggleButton;
import javax.swing.JComboBox;
import javax.swing.JComponent;
import javax.swing.JFileChooser;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JProgressBar;
import javax.swing.JRadioButton;
import javax.swing.JTextField;
import javax.swing.TransferHandler;

public abstract class BaseTrainPanel extends JPanel {

    private static final long serialVersionUID = -1127872966672515154L;

    protected static final int OUTER_PAD = 8;
    protected static final int ROW_GAP = 6;
    protected static final double GRAPH_WIDTH_RATIO = 0.9;
    protected static final double GRAPH_HEIGHT_RATIO = 0.4;
    protected static final double TRAIN_ACTION_HEIGHT_RATIO = 0.1;
    protected static final double LABEL_WIDTH_RATIO = 0.24;
    protected static final double BROWSE_WIDTH_RATIO = 0.14;
    protected static final double RADIO_WIDTH_RATIO = 0.16;
    protected static final double SCRATCH_RADIO_WIDTH_RATIO = 0.24;
    protected static final int SCRATCH_COMBO_EXTRA_WIDTH = 42;
    protected static final double EPOCH_WIDTH_RATIO = 0.18;
    protected static final double SWITCH_BUTTON_WIDTH_RATIO = 0.16;
    protected static final double TOP_ROW_UNITS = 1.0;
    protected static final double DATASET_ROW_UNITS = 1.0;
    protected static final double TUNE_ROW_UNITS = 1.0;
    protected static final double SCRATCH_ROW_UNITS = 1.0;
    protected static final double EPOCH_ROW_UNITS = 1.0;
    protected static final double SWITCH_ROW_UNITS = 0.9;

    protected final JLabel modelNameLabel = new JLabel("Model name");
    protected final YoloPlaceholderTextField modelNameField = new YoloPlaceholderTextField("name of the model to train");

    protected final JLabel datasetLabel = new JLabel("Training dataset");
    protected final YoloPlaceholderTextField datasetField = new YoloPlaceholderTextField("path to the training dataset");
    protected final JButton datasetBrowseButton = new JButton("Browse");

    protected final JRadioButton fineTuneRadio = new JRadioButton("Fine tune", true);
    protected final JComboBox<YoloModelSelectionEntry> baseModelComboBox = new JComboBox<YoloModelSelectionEntry>();
    protected final JButton baseModelBrowseButton = new JButton("Browse");

    protected final JRadioButton scratchRadio = new JRadioButton("Train from scratch");
    protected final JComboBox<YoloModelSelectionEntry> scratchArchitectureComboBox =
            new JComboBox<YoloModelSelectionEntry>();
    private final JProgressBar datasetReviewProgress = new JProgressBar();

    protected final JLabel epochsLabel = new JLabel("Epochs");
    protected final YoloIntegerTextField epochsField = new YoloIntegerTextField("100");
    protected final JLabel epochsErrorLabel = new JLabel();

    protected final JButton lossButton = new JButton("Loss");
    protected final JButton metricButton = new JButton("Metric");
    protected final JButton validationPreviewButton = new JButton("Validation preview");
    protected final JButton logButton = new JButton("Log");
    private final JToggleButton fullValidationButton = new JToggleButton("Full validation");
    private final java.util.Set<String> pendingValidationRequests = new java.util.HashSet<String>();
    private boolean fullValidationReady;
    protected final JPanel graphCardPanel = new JPanel(new CardLayout());
    protected final YoloGraphPlaceholderPanel lossGraphPanel = new YoloGraphPlaceholderPanel("Loss");
    protected final YoloGraphPlaceholderPanel metricGraphPanel = new YoloGraphPlaceholderPanel("Metric");
    protected final YoloValidationPreviewPanel validationPreviewPanel;
    protected final TrainingLogPanel trainingLogPanel = new TrainingLogPanel();
    protected final YoloActionPanel trainActionPanel = new YoloActionPanel();
    private boolean trainingRunning;
    private boolean datasetReviewRunning;

    protected static final Color ERROR_FG = new Color(255, 0, 0, 170);
    protected static final Pattern INVALID_MODEL_NAME_CHARS = Pattern.compile("[\\\\/:*?\"<>|]");

    /**
     * Creates a new BaseTrainPanel instance.
     */
    protected BaseTrainPanel() {
        this(new YoloValidationPreviewPanel());
    }

    /**
     * Creates a new BaseTrainPanel instance.
     *
     * @param validationPreviewPanel the validation preview panel.
     */
    protected BaseTrainPanel(YoloValidationPreviewPanel validationPreviewPanel) {
        setLayout(null);
        setOpaque(true);
        setBackground(YoloUiUtils.PANEL_BG);
        this.validationPreviewPanel = validationPreviewPanel;
        validationPreviewPanel.addPropertyChangeListener(YoloValidationPreviewPanel.TRAINING_PREVIEW_PROPERTY, event -> {
            YoloUiUtils.setFullText(validationPreviewButton,
                    Boolean.TRUE.equals(event.getNewValue()) ? "Training preview" : "Validation preview");
            revalidate();
        });

        ButtonGroup group = new ButtonGroup();
        group.add(fineTuneRadio);
        group.add(scratchRadio);

        YoloUiUtils.alignLabel(modelNameLabel);
        YoloUiUtils.alignLabel(datasetLabel);
        YoloUiUtils.alignLabel(epochsLabel);
        styleErrorLabel(epochsErrorLabel);

        YoloUiUtils.styleInput(modelNameField);
        YoloUiUtils.styleInput(datasetField);
        baseModelComboBox.setEditable(true);
        YoloUiUtils.styleInput(baseModelComboBox);
        scratchArchitectureComboBox.setEditable(false);
        YoloUiUtils.styleInput(scratchArchitectureComboBox);
        datasetReviewProgress.setString("Analyzing dataset...");
        datasetReviewProgress.setStringPainted(true);
        datasetReviewProgress.setBorderPainted(false);
        datasetReviewProgress.setVisible(false);
        YoloUiUtils.styleInput(epochsField);
        datasetField.setTransferHandler(new PathDropHandler(path -> datasetField.setText(path)));
        TransferHandler baseModelDropHandler = new PathDropHandler(this::setSelectedBaseModelValue);
        baseModelComboBox.setTransferHandler(baseModelDropHandler);
        ((JComponent) baseModelComboBox.getEditor().getEditorComponent()).setTransferHandler(baseModelDropHandler);

        YoloUiUtils.styleFlatSecondaryButton(datasetBrowseButton);
        YoloUiUtils.styleFlatSecondaryButton(baseModelBrowseButton);
        YoloUiUtils.styleFlatSecondaryButton(fullValidationButton);
        fullValidationButton.setVisible(false);
        fullValidationButton.setEnabled(false);
        fullValidationButton.setToolTipText("Run full-volume validation at the next epoch end, once. This can take longer than patch validation.");
        trainActionPanel.getRunButton().setText("Train");
        trainActionPanel.getCancelButton().setEnabled(false);

        graphCardPanel.setOpaque(false);
        graphCardPanel.add(lossGraphPanel, "loss");
        graphCardPanel.add(metricGraphPanel, "metric");
        graphCardPanel.add(validationPreviewPanel, "validationPreview");
        graphCardPanel.add(trainingLogPanel, "log");

        lossButton.addActionListener(e -> showGraph("loss"));
        metricButton.addActionListener(e -> showGraph("metric"));
        validationPreviewButton.addActionListener(e -> showGraph("validationPreview"));
        logButton.addActionListener(e -> showGraph("log"));
        showGraph("loss");
        datasetBrowseButton.addActionListener(e -> browseDataset());
        baseModelBrowseButton.addActionListener(e -> browseBaseModel());

        add(modelNameLabel);
        add(modelNameField);
        add(datasetLabel);
        add(datasetField);
        add(datasetBrowseButton);
        add(fineTuneRadio);
        add(baseModelComboBox);
        add(baseModelBrowseButton);
        add(scratchRadio);
        add(scratchArchitectureComboBox);
        add(datasetReviewProgress);
        add(epochsLabel);
        add(epochsField);
        add(epochsErrorLabel);
        add(lossButton);
        add(metricButton);
        add(validationPreviewButton);
        add(logButton);
        add(fullValidationButton);
        add(graphCardPanel);
        add(trainActionPanel);

        updateMode();
        baseModelComboBox.addActionListener(e -> suggestEpochs());
        fineTuneRadio.addActionListener(e -> updateMode());
        scratchRadio.addActionListener(e -> updateMode());
    }

    private void showGraph(String name) {
        CardLayout layout = (CardLayout) graphCardPanel.getLayout();
        layout.show(graphCardPanel, name);
        YoloUiUtils.styleToggleButton(lossButton, "loss".equals(name));
        YoloUiUtils.styleToggleButton(metricButton, "metric".equals(name));
        YoloUiUtils.styleToggleButton(validationPreviewButton, "validationPreview".equals(name));
        YoloUiUtils.styleToggleButton(logButton, "log".equals(name));
    }

    private static void styleErrorLabel(JLabel label) {
        label.setForeground(ERROR_FG);
        label.setText("");
    }

    private String suggestedModel;
    private String normalEpochs;

    protected YoloModelSelectionEntry trainingEntry(String name, String value) {
        TrainingContinuation run = TrainingContinuation.find(value);
        if (run != null) name += " (continue training from " + run.checkpoint + ", epoch " + run.epoch + "/" + run.budget + ")";
        return new YoloModelSelectionEntry(name, value);
    }

    private void suggestEpochs() {
        String value = fineTuneRadio.isSelected() ? getSelectedBaseModelValue() : null;
        if (java.util.Objects.equals(suggestedModel, value)) return;
        suggestedModel = value;
        TrainingContinuation run = TrainingContinuation.find(value);
        if (run != null) {
            if (normalEpochs == null) normalEpochs = epochsField.getText();
            epochsField.setText(Integer.toString(Math.max(1, run.budget - run.epoch)));
            epochsLabel.setText("More epochs");
            if (datasetField.getText().trim().isEmpty() && run.dataset() != null && new java.io.File(run.dataset()).exists())
                datasetField.setText(run.dataset());
        } else if (normalEpochs != null) {
            epochsField.setText(normalEpochs);
            normalEpochs = null;
            epochsLabel.setText("Epochs");
        }
    }

    private void updateMode() {
        suggestEpochs();
        boolean fineTune = fineTuneRadio.isSelected();
        boolean available = !trainingRunning && !datasetReviewRunning;
        fineTuneRadio.setEnabled(available);
        scratchRadio.setEnabled(available);
        baseModelComboBox.setEnabled(available && fineTune);
        baseModelBrowseButton.setEnabled(available && fineTune);
        scratchArchitectureComboBox.setEnabled(available && !fineTune);
        trainActionPanel.getRunButton().setEnabled(available);
    }

    /** Shows metadata analysis activity and locks model selection until it completes. */
    public void setDatasetReviewRunning(boolean running) {
        datasetReviewRunning = running;
        datasetReviewProgress.setVisible(running);
        datasetReviewProgress.setIndeterminate(running);
        updateMode();
        revalidate();
        repaint();
    }

    /**
     * Sets the training running.
     *
     * @param running the running.
     */
    public void setTrainingRunning(boolean running) {
        if (trainingRunning != running) {
            showGraph("log");
            if (running) {
                trainingLogPanel.followLatestOutput();
            }
        }
        this.trainingRunning = running;
        modelNameField.setEnabled(!running);
        datasetField.setEnabled(!running);
        datasetBrowseButton.setEnabled(!running);
        epochsField.setEnabled(!running);
        trainActionPanel.getCancelButton().setEnabled(running);
        setFullValidationState(false, false);
        updateMode();
    }

    /** Opt-in control; backends without the request protocol keep their existing layout. */
    public void setFullValidationAvailable(boolean available) {
        pendingValidationRequests.clear();
        fullValidationReady = false;
        fullValidationButton.setVisible(available);
        setFullValidationState(false, false);
        revalidate();
        repaint();
    }

    public void setFullValidationState(boolean ready, boolean pending) {
        fullValidationButton.setSelected(pending);
        fullValidationButton.setEnabled(fullValidationButton.isVisible() && trainingRunning && ready && !pending);
        fullValidationButton.setText(pending ? "Validation queued" : "Full validation");
    }

    public JToggleButton getFullValidationButton() {
        return fullValidationButton;
    }

    public void fullValidationRequested(String id) {
        if (id != null) pendingValidationRequests.add(id);
        setFullValidationState(fullValidationReady, !pendingValidationRequests.isEmpty());
    }

    /** An old pass completing must not clear a newer request queued while it ran. */
    public void handleValidationEvent(java.util.Map<String, Object> event) {
        String type = String.valueOf(event.get("type"));
        if ("full_validation".equals(type)) {
            String status = String.valueOf(event.get("status"));
            if ("ready".equals(status)) {
                setFullValidationAvailable(Boolean.TRUE.equals(event.get("supported")));
                fullValidationReady = fullValidationButton.isVisible();
            } else if ("pending".equals(status) && event.get("request_id") != null) {
                pendingValidationRequests.add(event.get("request_id").toString());
            } else if ("accepted".equals(status) && event.get("request_ids") instanceof Iterable) {
                for (Object id : (Iterable<?>) event.get("request_ids")) pendingValidationRequests.remove(String.valueOf(id));
            } else if ("closed".equals(status)) {
                pendingValidationRequests.clear();
                fullValidationReady = false;
            }
            setFullValidationState(fullValidationReady, !pendingValidationRequests.isEmpty());
        }
        if ("validation".equals(type) || "full_validation".equals(type)) {
            Object current = event.containsKey("current") ? event.get("current") : event.get("completed");
            Object maximum = event.containsKey("maximum") ? event.get("maximum") : event.get("total");
            fullValidationButton.setToolTipText(type.replace('_', ' ') + ": " + event.get("status")
                    + (current == null ? "" : " " + current + "/"
                            + maximum + " " + event.getOrDefault("unit", "patches")));
        }
    }

	/**
	 * Performs browse dataset.
	 */
	protected void browseDataset() {
        JFileChooser chooser = new JFileChooser();
        chooser.setFileSelectionMode(JFileChooser.FILES_AND_DIRECTORIES);
        if (chooser.showOpenDialog(this) != JFileChooser.APPROVE_OPTION) {
            return;
        }
        File selected = chooser.getSelectedFile();
        if (selected != null) {
            datasetField.setText(selected.getAbsolutePath());
        }
    }

    /**
     * Performs browse base model.
     */
    protected abstract void browseBaseModel();

    /**
     * Performs do layout.
     */
    @Override
    public void doLayout() {
        int w = Math.max(0, getWidth());
        int h = Math.max(0, getHeight());
        int gap = Math.max(2, Math.min(ROW_GAP, h / 90));
        int innerW = Math.max(0, w - 2 * OUTER_PAD);
        int graphW = Math.max(1, (int) Math.round(innerW * GRAPH_WIDTH_RATIO));
        int maxControlH = Math.max(1, YoloUiUtils.controlHeightForFontSize(YoloUiUtils.MAX_CONTROL_FONT_SIZE));
        int actionH = Math.max(1, Math.min(maxControlH, (int) Math.round(h * TRAIN_ACTION_HEIGHT_RATIO)));
        int actionGap = gap;
        int graphBaseH = Math.max(1, (int) Math.round(h * GRAPH_HEIGHT_RATIO) - actionH - actionGap);

        int topAreaH = Math.max(1, h - 2 * OUTER_PAD - graphBaseH - actionH - actionGap - gap);
        double rowUnits = TOP_ROW_UNITS + DATASET_ROW_UNITS + TUNE_ROW_UNITS + SCRATCH_ROW_UNITS + EPOCH_ROW_UNITS + SWITCH_ROW_UNITS;
        int rowUnitPx = Math.max(1, (int) Math.floor((topAreaH - 5 * gap) / rowUnits));

        int compactControlH = Math.max(1, maxControlH - 2);
        int row1H = Math.max(1, Math.min(compactControlH, (int) Math.round(rowUnitPx * TOP_ROW_UNITS)));
        int row2H = Math.max(1, Math.min(compactControlH, (int) Math.round(rowUnitPx * DATASET_ROW_UNITS)));
        int row3H = Math.max(1, Math.min(compactControlH, (int) Math.round(rowUnitPx * TUNE_ROW_UNITS)));
        int row4H = Math.max(1, Math.min(compactControlH, (int) Math.round(rowUnitPx * SCRATCH_ROW_UNITS)));
        int row5H = Math.max(1, Math.min(compactControlH, (int) Math.round(rowUnitPx * EPOCH_ROW_UNITS)));
        int row6H = Math.max(1, Math.min(maxControlH, Math.max(
                topAreaH - row1H - row2H - row3H - row4H - row5H - 5 * gap,
                (int) Math.round(rowUnitPx * SWITCH_ROW_UNITS))));
        int usedControlsH = row1H + row2H + row3H + row4H + row5H + row6H + 5 * gap;
        int graphH = Math.max(1, Math.max(graphBaseH, h - 2 * OUTER_PAD - usedControlsH - actionH - actionGap));

        int labelW = (int) Math.round(innerW * LABEL_WIDTH_RATIO);
        int browseW = (int) Math.round(innerW * BROWSE_WIDTH_RATIO);
        int radioW = (int) Math.round(innerW * RADIO_WIDTH_RATIO);
        int epochsW = (int) Math.round(innerW * EPOCH_WIDTH_RATIO);
        int switchBtnW = (int) Math.round(innerW * SWITCH_BUTTON_WIDTH_RATIO);
        int fieldW = Math.max(1, innerW - labelW - gap);

        int x = OUTER_PAD;
        int y = OUTER_PAD;

        modelNameLabel.setBounds(x, y, labelW, row1H);
        modelNameField.setBounds(x + labelW + gap, y, fieldW, row1H);
        y += row1H + gap;

        int datasetFieldW = Math.max(1, innerW - labelW - browseW - 2 * gap);
        datasetLabel.setBounds(x, y, labelW, row2H);
        datasetField.setBounds(x + labelW + gap, y, datasetFieldW, row2H);
        datasetBrowseButton.setBounds(x + labelW + datasetFieldW + 2 * gap, y, browseW, row2H);
        y += row2H + gap;

        int baseFieldW = Math.max(1, innerW - radioW - browseW - 2 * gap);
        fineTuneRadio.setBounds(x, y, radioW, row3H);
        baseModelComboBox.setBounds(x + radioW + gap, y, baseFieldW, row3H);
        baseModelBrowseButton.setBounds(x + radioW + baseFieldW + 2 * gap, y, browseW, row3H);
        y += row3H + gap;

        int scratchRadioW = Math.max(radioW, (int) Math.round(innerW * SCRATCH_RADIO_WIDTH_RATIO));
        int reviewW = datasetReviewRunning ? Math.min(220, (int) Math.round(innerW * 0.36)) : 0;
        int scratchFieldW = Math.max(1, Math.min(preferredComboWidth(scratchArchitectureComboBox),
                innerW - scratchRadioW - gap - (datasetReviewRunning ? reviewW + gap : 0)));
        scratchRadio.setBounds(x, y, scratchRadioW, row4H);
        scratchArchitectureComboBox.setBounds(x + scratchRadioW + gap, y, scratchFieldW, row4H);
        datasetReviewProgress.setBounds(scratchArchitectureComboBox.getX() + scratchFieldW + gap,
                y, reviewW, row4H);
        y += row4H + gap;

        epochsLabel.setBounds(x, y, labelW, row5H);
        epochsField.setBounds(x + labelW + gap, y, epochsW, row5H);
        int epochsErrorX = x + labelW + epochsW + 2 * gap;
        epochsErrorLabel.setBounds(epochsErrorX, y, Math.max(1, x + innerW - epochsErrorX), row5H);
        y += row5H + gap;

        int switchCount = fullValidationButton.isVisible() ? 5 : 4;
        switchBtnW = Math.min(switchBtnW, Math.max(1, (innerW - (switchCount - 1) * gap) / switchCount));
        int totalSwitchW = switchCount * switchBtnW + (switchCount - 1) * gap;
        int switchX = x + Math.max(0, (innerW - totalSwitchW) / 2);
        lossButton.setBounds(switchX, y, switchBtnW, row6H);
        metricButton.setBounds(lossButton.getX() + switchBtnW + gap, y, switchBtnW, row6H);
        validationPreviewButton.setBounds(metricButton.getX() + switchBtnW + gap, y, switchBtnW, row6H);
        logButton.setBounds(validationPreviewButton.getX() + switchBtnW + gap, y, switchBtnW, row6H);
        fullValidationButton.setBounds(logButton.getX() + switchBtnW + gap, y, switchBtnW, row6H);

        int graphX = x + (innerW - graphW) / 2;
        int actionW = graphW;
        int actionX = graphX;
        int actionY = h - OUTER_PAD - actionH;
        graphCardPanel.setBounds(graphX, actionY - actionGap - graphH, graphW, graphH);
        trainActionPanel.setBounds(actionX, actionY, actionW, actionH);

        YoloUiUtils.applyResponsiveText(modelNameLabel, labelW - 4, row1H);
        YoloUiUtils.applyResponsiveFont(modelNameField, row1H);
        YoloUiUtils.applyResponsiveText(datasetLabel, labelW - 4, row2H);
        YoloUiUtils.applyResponsiveFont(datasetField, row2H);
        YoloUiUtils.applyResponsiveText(datasetBrowseButton, browseW - 8, row2H);
        YoloUiUtils.applyResponsiveText(fineTuneRadio, radioW - 4, row3H);
        YoloUiUtils.applyResponsiveFont(baseModelComboBox, row3H);
        YoloUiUtils.applyResponsiveText(baseModelBrowseButton, browseW - 8, row3H);
        YoloUiUtils.applyResponsiveText(scratchRadio, scratchRadioW - 4, row4H);
        YoloUiUtils.applyResponsiveFont(scratchArchitectureComboBox, row4H);
        datasetReviewProgress.setFont(scratchRadio.getFont().deriveFont(scratchRadio.getFont().getSize2D() * 0.85f));
        YoloUiUtils.applyResponsiveText(epochsLabel, labelW - 4, row5H);
        YoloUiUtils.applyResponsiveFont(epochsField, row5H);
        epochsErrorLabel.setFont(epochsLabel.getFont());
        YoloUiUtils.applyResponsiveText(lossButton, switchBtnW - 8, row6H);
        YoloUiUtils.applyResponsiveText(metricButton, switchBtnW - 8, row6H);
        YoloUiUtils.applyResponsiveText(validationPreviewButton, switchBtnW - 8, row6H);
        YoloUiUtils.applyResponsiveText(logButton, switchBtnW - 8, row6H);
        YoloUiUtils.applyResponsiveText(fullValidationButton, switchBtnW - 8, row6H);
        trainActionPanel.doLayout();
    }

    private static int preferredComboWidth(JComboBox<YoloModelSelectionEntry> comboBox) {
        FontMetrics fm = comboBox.getFontMetrics(comboBox.getFont());
        int width = 1;
        for (int i = 0; i < comboBox.getItemCount(); i++) {
            YoloModelSelectionEntry entry = comboBox.getItemAt(i);
            if (entry != null) {
                width = Math.max(width, fm.stringWidth(entry.toString()) + SCRATCH_COMBO_EXTRA_WIDTH);
            }
        }
        return width;
    }

    /**
     * Returns the model name field.
     *
     * @return the model name field.
     */
    public YoloPlaceholderTextField getModelNameField() {
        return modelNameField;
    }

    /**
     * Returns whether validate training fields.
     *
     * @return true if validate training fields; false otherwise.
     */
    public boolean validateTrainingFields() {
        clearTrainingErrors();
        boolean valid = true;

        String modelName = modelNameField.getText() == null ? "" : modelNameField.getText().trim();
        if (!isValidModelFileName(modelName)) {
            modelNameField.setText("");
            modelNameField.setErrorPlaceholder("Please enter a valid model name");
            valid = false;
        }

        File datasetPath = datasetField.getText() == null ? null : new File(datasetField.getText().trim());
        if (datasetPath == null || !isValidDatasetPath(datasetPath)) {
            datasetField.setText("");
            datasetField.setErrorPlaceholder(invalidDatasetMessage());
            valid = false;
        } else {
            datasetField.setText(datasetPath.getAbsolutePath());
        }

        if (!isValidEpochs()) {
            epochsErrorLabel.setText("Please enter epochs > 0");
            valid = false;
        }

        if (fineTuneRadio.isSelected() && !isValidFineTuneBaseModel()) {
            setComboBoxErrorPlaceholder(baseModelComboBox, "Please select a valid base model");
            valid = false;
        }
        if (scratchRadio.isSelected() && !isValidScratchArchitecture()) {
            valid = false;
        }

        revalidate();
        repaint();
        return valid;
    }

    /**
     * Performs clear training errors.
     */
    public void clearTrainingErrors() {
        modelNameField.clearErrorPlaceholder();
        datasetField.clearErrorPlaceholder();
        setComboBoxErrorPlaceholder(baseModelComboBox, null);
        epochsErrorLabel.setText("");
    }

    private static void setComboBoxErrorPlaceholder(JComboBox<?> comboBox, String message) {
        JComponent editor = (JComponent) comboBox.getEditor().getEditorComponent();
        if (editor instanceof JTextField) {
            JTextField field = (JTextField) editor;
            if (message != null) {
                comboBox.setSelectedItem(null);
                field.setText(message);
            }
            field.setForeground(message == null ? Color.BLACK : ERROR_FG);
            field.repaint();
        }
        comboBox.repaint();
    }

    /**
     * Returns whether valid model file name.
     *
     * @param modelName the model name.
     * @return true if valid model file name; false otherwise.
     */
    protected abstract boolean isValidModelFileName(String modelName);

    /**
     * Returns whether valid dataset path.
     *
     * @param datasetPath the dataset path.
     * @return true if valid dataset path; false otherwise.
     */
    protected boolean isValidDatasetPath(File datasetPath) {
        return datasetPath != null && datasetPath.exists();
    }

    /**
     * Returns the result of invalid dataset message.
     *
     * @return the resulting string.
     */
    protected String invalidDatasetMessage() {
        return "Please select an existing dataset path";
    }

    private boolean isValidEpochs() {
        try {
            return Integer.parseInt(epochsField.getText().trim()) > 0;
        } catch (Exception e) {
            return false;
        }
    }

    /**
     * Returns whether valid fine tune base model.
     *
     * @return true if valid fine tune base model; false otherwise.
     */
    protected abstract boolean isValidFineTuneBaseModel();

    /**
     * Returns whether valid scratch architecture.
     *
     * @return true if valid scratch architecture; false otherwise.
     */
    protected abstract boolean isValidScratchArchitecture();

    private static class PathDropHandler extends TransferHandler {
        private static final long serialVersionUID = 2448864258216265787L;

        private final java.util.function.Consumer<String> pathConsumer;

        private PathDropHandler(java.util.function.Consumer<String> pathConsumer) {
            this.pathConsumer = pathConsumer;
        }

        /**
         * Returns whether can import.
         *
         * @param support the support.
         * @return true if can import; false otherwise.
         */
        @Override
        public boolean canImport(TransferSupport support) {
            return support.isDataFlavorSupported(DataFlavor.javaFileListFlavor);
        }

        /**
         * Returns whether import data.
         *
         * @param support the support.
         * @return true if import data; false otherwise.
         */
        @Override
        public boolean importData(TransferSupport support) {
            try {
                @SuppressWarnings("unchecked")
                List<File> files = (List<File>) support.getTransferable().getTransferData(DataFlavor.javaFileListFlavor);
                if (files == null || files.isEmpty()) {
                    return false;
                }
                pathConsumer.accept(files.get(0).getAbsolutePath());
                return true;
            } catch (Exception e) {
                return false;
            }
        }
    }

    /**
     * Returns the dataset field.
     *
     * @return the dataset field.
     */
    public YoloPlaceholderTextField getDatasetField() {
        return datasetField;
    }

    /**
     * Returns the dataset browse button.
     *
     * @return the dataset browse button.
     */
    public JButton getDatasetBrowseButton() {
        return datasetBrowseButton;
    }

    /**
     * Returns the fine tune radio.
     *
     * @return the fine tune radio.
     */
    public JRadioButton getFineTuneRadio() {
        return fineTuneRadio;
    }

    /**
     * Returns the base model combo box.
     *
     * @return the base model combo box.
     */
    public JComboBox<YoloModelSelectionEntry> getBaseModelComboBox() {
        return baseModelComboBox;
    }

    /**
     * Sets the base models.
     *
     * @param models the models.
     */
    public abstract void setBaseModels(LinkedHashMap<String, String> models);

    /**
     * Returns the selected base model value.
     *
     * @return the selected base model value.
     */
    public String getSelectedBaseModelValue() {
        Object selected = baseModelComboBox.getSelectedItem();
        if (selected instanceof YoloModelSelectionEntry) {
            return ((YoloModelSelectionEntry) selected).getValue();
        }
        Object editorItem = baseModelComboBox.getEditor().getItem();
        return editorItem == null ? null : editorItem.toString().trim();
    }

    /**
     * Sets the selected base model value.
     *
     * @param value the value.
     */
    public void setSelectedBaseModelValue(String value) {
        if (value == null) {
            baseModelComboBox.setSelectedItem(null);
            return;
        }
        DefaultComboBoxModel<YoloModelSelectionEntry> model =
                (DefaultComboBoxModel<YoloModelSelectionEntry>) baseModelComboBox.getModel();
        for (int i = 0; i < model.getSize(); i++) {
            if (value.equals(model.getElementAt(i).getValue())) {
                baseModelComboBox.setSelectedIndex(i);
                return;
            }
        }
        baseModelComboBox.setSelectedItem(value);
    }

    /**
     * Returns the base model browse button.
     *
     * @return the base model browse button.
     */
    public JButton getBaseModelBrowseButton() {
        return baseModelBrowseButton;
    }

    /**
     * Returns the scratch radio.
     *
     * @return the scratch radio.
     */
    public JRadioButton getScratchRadio() {
        return scratchRadio;
    }

    /**
     * Returns the scratch architecture combo box.
     *
     * @return the scratch architecture combo box.
     */
    public JComboBox<YoloModelSelectionEntry> getScratchArchitectureComboBox() {
        return scratchArchitectureComboBox;
    }

    /**
     * Sets the scratch architectures.
     *
     * @param architectures the architectures.
     */
    public void setScratchArchitectures(LinkedHashMap<String, String> architectures) {
        setScratchArchitectures(architectures, null);
    }

    /**
     * Sets the scratch architectures.
     *
     * @param architectures the architectures.
     * @param preferredValue the value to select after replacing the model.
     */
    public void setScratchArchitectures(LinkedHashMap<String, String> architectures, String preferredValue) {
        String previousValue = preferredValue == null ? getSelectedScratchArchitectureValue() : preferredValue;
        DefaultComboBoxModel<YoloModelSelectionEntry> comboModel =
                new DefaultComboBoxModel<YoloModelSelectionEntry>();
        if (architectures != null) {
            for (Map.Entry<String, String> entry : architectures.entrySet()) {
                comboModel.addElement(new YoloModelSelectionEntry(entry.getKey(), entry.getValue()));
            }
        }
        scratchArchitectureComboBox.setModel(comboModel);
        if (!selectScratchArchitectureValue(previousValue) && comboModel.getSize() > 0) {
            scratchArchitectureComboBox.setSelectedIndex(0);
        }
    }

    /**
     * Selects a scratch architecture by value.
     *
     * @param value the value.
     * @return true if selected.
     */
    public boolean selectScratchArchitectureValue(String value) {
        if (value == null) {
            return false;
        }
        DefaultComboBoxModel<YoloModelSelectionEntry> comboModel =
                (DefaultComboBoxModel<YoloModelSelectionEntry>) scratchArchitectureComboBox.getModel();
        for (int i = 0; i < comboModel.getSize(); i++) {
            if (value.equals(comboModel.getElementAt(i).getValue())) {
                scratchArchitectureComboBox.setSelectedIndex(i);
                return true;
            }
        }
        return false;
    }

    /**
     * Returns the selected scratch architecture value.
     *
     * @return the selected scratch architecture value.
     */
    public String getSelectedScratchArchitectureValue() {
        Object selected = scratchArchitectureComboBox.getSelectedItem();
        if (selected instanceof YoloModelSelectionEntry) {
            return ((YoloModelSelectionEntry) selected).getValue();
        }
        return selected == null ? null : selected.toString().trim();
    }

    /**
     * Returns the epochs field.
     *
     * @return the epochs field.
     */
    public YoloIntegerTextField getEpochsField() {
        return epochsField;
    }

    /**
     * Returns the graph card panel.
     *
     * @return the graph card panel.
     */
    public JPanel getGraphCardPanel() {
        return graphCardPanel;
    }

    /**
     * Returns the loss button.
     *
     * @return the loss button.
     */
    public JButton getLossButton() {
        return lossButton;
    }

    /**
     * Returns the metric button.
     *
     * @return the metric button.
     */
    public JButton getMetricButton() {
        return metricButton;
    }

    /**
     * Returns the validation preview button.
     *
     * @return the validation preview button.
     */
    public JButton getValidationPreviewButton() {
        return validationPreviewButton;
    }

    /**
     * Returns the log button.
     *
     * @return the log button.
     */
    public JButton getLogButton() {
        return logButton;
    }

    /**
     * Returns the loss graph panel.
     *
     * @return the loss graph panel.
     */
    public YoloGraphPlaceholderPanel getLossGraphPanel() {
        return lossGraphPanel;
    }

    /**
     * Returns the metric graph panel.
     *
     * @return the metric graph panel.
     */
    public YoloGraphPlaceholderPanel getMetricGraphPanel() {
        return metricGraphPanel;
    }

    /**
     * Returns the validation preview panel.
     *
     * @return the validation preview panel.
     */
    public YoloValidationPreviewPanel getValidationPreviewPanel() {
        return validationPreviewPanel;
    }

    /**
     * Returns the training log panel.
     *
     * @return the training log panel.
     */
    public TrainingLogPanel getTrainingLogPanel() {
        return trainingLogPanel;
    }

    /**
     * Returns the train action panel.
     *
     * @return the train action panel.
     */
    public YoloActionPanel getTrainActionPanel() {
        return trainActionPanel;
    }
}
