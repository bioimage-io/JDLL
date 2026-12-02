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

import javax.swing.event.DocumentEvent;
import javax.swing.event.DocumentListener;
import javax.swing.event.ListDataEvent;
import javax.swing.event.ListDataListener;
import javax.swing.JButton;
import javax.swing.JComponent;
import javax.swing.JLabel;
import javax.swing.JPanel;

import io.bioimage.modelrunner.gui.custom.gui.ThresholdSlider;

public class YoloInferencePanel extends JPanel {

    private static final long serialVersionUID = 8213303922324227868L;

    protected static final int OUTER_PAD = 8;
    protected static final int ROW_GAP = 8;
    protected static final double BOTTOM_GAP_EXTRA_RATIO = 1.0 / 24.0;
    protected static final double DISPLAY_WIDTH_RATIO = 0.95;
    protected static final double DISPLAY_MIN_HEIGHT_RATIO = 0.4;
    protected static final double DISPLAY_MAX_HEIGHT_RATIO = 0.5;
    protected static final double LOG_WIDTH_RATIO = 0.95;
    protected static final double DISPLAY_BASE_HEIGHT_RATIO = 0.45;
    protected static final double HELP_WIDTH_RATIO = 0.045;
    protected static final double DRAW_LABEL_RATIO = 0.56;
    protected static final double DRAW_BUTTON_RATIO = 0.14;
    protected static final double ROW_UNIT_MODEL = 1.3;
    protected static final double ROW_UNIT_SOURCE = 2.0;
    protected static final double ROW_UNIT_DRAW = 0.81;
    protected static final double ROW_UNIT_ACTION = 1.0;
    protected static final double ROW_UNIT_WARNING = 1.3;
    protected static final double ROW_UNIT_LOG = 2.94;
    protected static final int DRAW_ROW_FONT_BOOST = 2;
    protected static final double THRESHOLD_LABEL_FONT_RATIO = 0.82;

    protected final YoloModelSelectionPanel modelSelectionPanel = new YoloModelSelectionPanel();
    protected final YoloImageSourcePanel imageSourcePanel = new YoloImageSourcePanel();
    protected final YoloImageDisplayPanel imageDisplayPanel = new YoloImageDisplayPanel();
    protected final JLabel drawLabel = new JLabel("Draw reference bounding box");
    protected final JButton drawButton = new JButton("Draw");
    protected final JButton refreshButton = new JButton("\u27f3");
    protected final YoloHelpIcon helpLabel = new YoloHelpIcon();
    protected final YoloHtmlLogPanel logPanel = new YoloHtmlLogPanel();
    protected final YoloActionPanel actionPanel = new YoloActionPanel();
    protected final JLabel thresholdLabel = new JLabel("Probability threshold");
    protected final ThresholdSlider thresholdSlider = new ThresholdSlider();
    protected final JLabel warningLabel = new JLabel(
            "<html><div style='text-align:center;'>&#9888; YOLO is optional third-party software, installed separately, and governed by its own license terms. See documentation for details.</div></html>");
    private final boolean disclaimer;
    private final boolean thresholdControls;
    private final JComponent optionsPanel;
    private final double optionsRowUnits;

    /**
     * Creates a new YoloInferencePanel instance.
     */
    protected YoloInferencePanel() {
        this(true, false);
    }
    
    /**
     * Creates a new YoloInferencePanel instance.
     *
     * @param disclaimer the disclaimer.
     */
    protected YoloInferencePanel(boolean disclaimer) {
        this(disclaimer, !disclaimer);
    }

    /**
     * Creates a new YoloInferencePanel instance.
     *
     * @param disclaimer whether the YOLO disclaimer should be displayed.
     * @param thresholdControls whether probability threshold controls should be displayed.
     */
    protected YoloInferencePanel(boolean disclaimer, boolean thresholdControls) {
        this(disclaimer, thresholdControls, null, 0.0);
    }

    /**
     * Creates an inference panel with an optional model-specific controls area.
     *
     * @param disclaimer whether the YOLO disclaimer should be displayed.
     * @param thresholdControls whether probability threshold controls should be displayed.
     * @param optionsPanel optional controls displayed between image selection and preview.
     * @param optionsRowUnits relative height allocated to the optional controls.
     */
    protected YoloInferencePanel(boolean disclaimer, boolean thresholdControls,
            JComponent optionsPanel, double optionsRowUnits) {
        setLayout(null);
        setOpaque(true);
        setBackground(YoloUiUtils.PANEL_BG);
        this.disclaimer = disclaimer;
        this.thresholdControls = thresholdControls;
        this.optionsPanel = optionsPanel;
        this.optionsRowUnits = Math.max(0.0, optionsRowUnits);
        imageDisplayPanel.setTitleBackground(true);
        imageDisplayPanel.setSizeHintsEnabled(true);
        YoloUiUtils.alignLabel(drawLabel);
        YoloUiUtils.alignLabel(thresholdLabel);
        YoloUiUtils.styleToggleButton(drawButton, false);
        YoloUiUtils.styleFlatSecondaryButton(refreshButton);
        thresholdSlider.setOpaque(false);
        thresholdSlider.getSlider().setOpaque(false);
        drawButton.setMargin(new java.awt.Insets(1, 6, 1, 6));
        refreshButton.setMargin(new java.awt.Insets(1, 4, 1, 4));
        drawButton.addActionListener(e -> {
            setDrawModeEnabled(!drawButton.isSelected());
            if (imageDisplayPanel.isDrawEnabled()) imageDisplayPanel.showCalibrationHint();
        });
        refreshButton.addActionListener(e -> imageDisplayPanel.clearBoxes());
        refreshButton.setToolTipText("Clear the shared size, or remove this image's exception and use the shared size.");
        imageSourcePanel.getOpenImagesComboBox().addActionListener(e -> updateImageActionState());
        imageSourcePanel.getOpenImagesRadio().addActionListener(e -> updateImageActionState());
        imageSourcePanel.getSystemImagesRadio().addActionListener(e -> updateImageActionState());
        imageSourcePanel.getSystemPathField().getDocument().addDocumentListener(new DocumentListener() {
            /**
             * Performs insert update.
             *
             * @param e the e.
             */
            @Override
            public void insertUpdate(DocumentEvent e) {
                updateImageActionState();
            }

            /**
             * Performs remove update.
             *
             * @param e the e.
             */
            @Override
            public void removeUpdate(DocumentEvent e) {
                updateImageActionState();
            }

            /**
             * Performs changed update.
             *
             * @param e the e.
             */
            @Override
            public void changedUpdate(DocumentEvent e) {
                updateImageActionState();
            }
        });
        imageSourcePanel.getOpenImagesComboBox().getModel().addListDataListener(new ListDataListener() {
            /**
             * Performs interval added.
             *
             * @param e the e.
             */
            @Override
            public void intervalAdded(ListDataEvent e) {
                updateImageActionState();
            }

            /**
             * Performs interval removed.
             *
             * @param e the e.
             */
            @Override
            public void intervalRemoved(ListDataEvent e) {
                updateImageActionState();
            }

            /**
             * Performs contents changed.
             *
             * @param e the e.
             */
            @Override
            public void contentsChanged(ListDataEvent e) {
                updateImageActionState();
            }
        });
        add(modelSelectionPanel);
        add(imageSourcePanel);
        add(imageDisplayPanel);
        add(drawLabel);
        add(drawButton);
        add(refreshButton);
        add(helpLabel);
        add(logPanel);
        add(actionPanel);
        if (thresholdControls) {
            add(thresholdLabel);
            add(thresholdSlider);
        }
        if (optionsPanel != null) {
            add(optionsPanel);
        }
        warningLabel.setForeground(new java.awt.Color(170, 35, 35));
        if (disclaimer)
        	add(warningLabel);
        updateImageActionState();
    }

    /**
     * Sets the draw mode enabled.
     *
     * @param enabled the enabled.
     */
    public void setDrawModeEnabled(boolean enabled) {
        imageDisplayPanel.setDrawEnabled(enabled);
        YoloUiUtils.styleToggleButton(drawButton, enabled);
    }

    /**
     * Performs update image action state.
     */
    public void updateImageActionState() {
        imageSourcePanel.updateEnabledState();
        boolean hasValidSource = imageSourcePanel.hasValidSelectedSource();
        boolean hasValidOpenImage = imageSourcePanel.getOpenImagesRadio().isSelected()
                && imageSourcePanel.hasValidOpenImageSelection();
        actionPanel.setRunAvailable(hasValidSource);
        drawButton.setEnabled(hasValidSource);
        refreshButton.setEnabled(hasValidSource);
        imageSourcePanel.getFocusButton().setEnabled(hasValidOpenImage);
        if (!hasValidSource && drawButton.isSelected()) {
            setDrawModeEnabled(false);
        }
    }

    /**
     * Performs do layout.
     */
    @Override
    public void doLayout() {
        int w = Math.max(0, getWidth());
        int h = Math.max(0, getHeight());
        int rowGap = Math.max(2, Math.min(ROW_GAP, h / 70));
        int previewToDrawGap = Math.max(1, rowGap / 2);
        int drawToLogGap = previewToDrawGap;
        int innerW = Math.max(0, w - 2 * OUTER_PAD);
        int x = OUTER_PAD;
        int y = OUTER_PAD;

        int extraBottomGap = Math.max(0, (int) Math.round(rowGap * BOTTOM_GAP_EXTRA_RATIO));
        int totalGapH = (4 + (optionsPanel == null ? 0 : 1)) * rowGap
                + previewToDrawGap + drawToLogGap;
        int totalAvailH = Math.max(8, h - 2 * OUTER_PAD - extraBottomGap - totalGapH);
        int previewBaseH = Math.max(1, (int) Math.round(h * DISPLAY_BASE_HEIGHT_RATIO));
        int controlsAvailH = Math.max(4, totalAvailH - previewBaseH);
        boolean extraRow = thresholdControls || disclaimer;
        double totalUnits = ROW_UNIT_MODEL + ROW_UNIT_SOURCE + ROW_UNIT_DRAW + ROW_UNIT_LOG + ROW_UNIT_ACTION
                + (extraRow ? ROW_UNIT_WARNING : 0) + optionsRowUnits;
        int rowUnitPx = Math.max(1, (int) Math.floor(controlsAvailH / totalUnits));

        int maxControlH = Math.max(1, YoloUiUtils.controlHeightForFontSize(YoloUiUtils.MAX_CONTROL_FONT_SIZE));
        int maxSourceH = maxControlH * 2;
        int maxDrawH = Math.max(1, (int) Math.round(maxControlH * 0.75));
        int maxLogH = Math.max(1, (int) Math.round(maxControlH * 5.5));
        int maxWarningH = maxControlH * 2;
        int maxOptionsH = Math.max(1, (int) Math.round(maxControlH * optionsRowUnits));

        int modelH = Math.max(1, Math.min(maxControlH, (int) Math.round(rowUnitPx * ROW_UNIT_MODEL)));
        int sourceH = Math.max(1, Math.min(maxSourceH, modelH * 2));
        int drawH = Math.max(1, Math.min(maxDrawH, (int) Math.round(rowUnitPx * ROW_UNIT_DRAW)));
        int logH = Math.max(1, Math.min(maxLogH, (int) Math.round(rowUnitPx * ROW_UNIT_LOG)));
        int actionH = Math.max(1, Math.min(maxControlH, (int) Math.round(rowUnitPx * ROW_UNIT_ACTION)));
        int warningH = extraRow
                ? Math.max(18, Math.min(maxWarningH, (int) Math.round(rowUnitPx * ROW_UNIT_WARNING)))
                : 0;
        int optionsH = optionsPanel == null ? 0
                : Math.max(1, Math.min(maxOptionsH, (int) Math.round(rowUnitPx * optionsRowUnits)));

        int previewH = Math.max(1,
                totalAvailH - modelH - sourceH - drawH - logH - actionH - warningH - optionsH);
        int displayMinH = Math.max(1, (int) Math.round(h * DISPLAY_MIN_HEIGHT_RATIO));
        int displayMaxH = Math.max(displayMinH, (int) Math.round(h * DISPLAY_MAX_HEIGHT_RATIO));
        previewH = Math.max(displayMinH, previewH);
        previewH = Math.min(displayMaxH, previewH);

        int usedH = modelH + sourceH + previewH + drawH + logH + actionH + warningH
                + optionsH + totalGapH;
        int bottomGap = Math.max(0, h - OUTER_PAD - usedH);
        int reclaimedBottomGap = bottomGap - Math.max(0, bottomGap / 3);
        int drawBonus = reclaimedBottomGap / 2;
        drawH += drawBonus;
        drawToLogGap += reclaimedBottomGap - drawBonus;

        modelSelectionPanel.setBounds(x, y, innerW, modelH);
        y += modelH + rowGap;

        imageSourcePanel.setBounds(x, y, innerW, sourceH);
        y += sourceH + rowGap;

        int logW = Math.max(1, (int) Math.round(innerW * LOG_WIDTH_RATIO));
        int logX = x + (innerW - logW) / 2;
        if (optionsPanel != null) {
            optionsPanel.setBounds(logX, y, logW, optionsH);
            y += optionsH + rowGap;
        }
        if (thresholdControls) {
            int labelW = Math.max(1, (int) Math.round(logW * 0.28));
            int sliderW = Math.max(1, logW - labelW - rowGap);
            thresholdLabel.setBounds(logX, y, labelW, warningH);
            thresholdSlider.setBounds(logX + labelW + rowGap, y, sliderW, warningH);
            int thresholdLabelReferenceH = Math.max(1, (int) Math.round(modelH * THRESHOLD_LABEL_FONT_RATIO));
            YoloUiUtils.applyResponsiveText(thresholdLabel, labelW - 4, thresholdLabelReferenceH);
            y += warningH + rowGap;
        }

        imageDisplayPanel.setBounds(logX, y, logW, previewH);
        y += previewH + previewToDrawGap;

        int drawLabelW = (int) Math.round(innerW * DRAW_LABEL_RATIO);
        int drawBtnW = (int) Math.round(innerW * DRAW_BUTTON_RATIO);
        int helpW = (int) Math.round(innerW * HELP_WIDTH_RATIO);
        int refreshW = Math.max(1, drawBtnW / 2);
        int totalDrawRowW = drawLabelW + drawBtnW + refreshW + helpW + 3 * rowGap;
        int rowX = x + Math.max(0, (innerW - totalDrawRowW) / 2);
        drawLabel.setBounds(rowX, y, drawLabelW, drawH);
        rowX += drawLabelW + rowGap;
        drawButton.setBounds(rowX, y, drawBtnW, drawH);
        rowX += drawBtnW + rowGap;
        refreshButton.setBounds(rowX, y, refreshW, drawH);
        rowX += refreshW + rowGap;
        int helpSize = Math.max(12, Math.min(helpW, drawH));
        helpLabel.setBounds(rowX + Math.max(0, (helpW - helpSize) / 2), y + Math.max(0, (drawH - helpSize) / 2), helpSize, helpSize);
        y += drawH + drawToLogGap;

        logPanel.setBounds(logX, y, logW, logH);
        y += logH + rowGap;

        actionPanel.setBounds(logX, y, logW, actionH);
        y += actionH + rowGap;
        if (!thresholdControls && disclaimer) {
            warningLabel.setBounds(logX, y, logW, warningH);
        }

        YoloUiUtils.applyResponsiveText(drawLabel, drawLabelW - 4, drawH);
        YoloUiUtils.applyResponsiveText(drawButton, drawBtnW - 8, drawH);
        YoloUiUtils.applyResponsiveText(refreshButton, refreshW - 8, drawH);
        boostDrawRowFont(drawLabel);
        boostDrawRowFont(drawButton);
        boostDrawRowFont(refreshButton);
        if (disclaimer) {
            warningLabel.setFont(actionPanel.getRunButton().getFont().deriveFont(Math.max((float) YoloUiUtils.MIN_FONT_SIZE, actionPanel.getRunButton().getFont().getSize2D() * 0.78f)));
        }
    }

    private static void boostDrawRowFont(JComponent component) {
        float fontSize = Math.min(YoloUiUtils.MAX_CONTROL_FONT_SIZE,
                component.getFont().getSize2D() + DRAW_ROW_FONT_BOOST);
        component.setFont(component.getFont().deriveFont(fontSize));
    }

    /**
     * Returns the model selection panel.
     *
     * @return the model selection panel.
     */
    public YoloModelSelectionPanel getModelSelectionPanel() {
        return modelSelectionPanel;
    }

    /**
     * Returns the image source panel.
     *
     * @return the image source panel.
     */
    public YoloImageSourcePanel getImageSourcePanel() {
        return imageSourcePanel;
    }

    /**
     * Returns the image display panel.
     *
     * @return the image display panel.
     */
    public YoloImageDisplayPanel getImageDisplayPanel() {
        return imageDisplayPanel;
    }

    /**
     * Returns the draw button.
     *
     * @return the draw button.
     */
    public JButton getDrawButton() {
        return drawButton;
    }

    /**
     * Returns the refresh button.
     *
     * @return the refresh button.
     */
    public JButton getRefreshButton() {
        return refreshButton;
    }

    /**
     * Returns the log panel.
     *
     * @return the log panel.
     */
    public YoloHtmlLogPanel getLogPanel() {
        return logPanel;
    }

    /**
     * Returns the action panel.
     *
     * @return the action panel.
     */
    public YoloActionPanel getActionPanel() {
        return actionPanel;
    }

    /**
     * Returns the threshold slider.
     *
     * @return the threshold slider.
     */
    public ThresholdSlider getThresholdSlider() {
        return thresholdSlider;
    }

    /**
     * Sets the reference-object instruction shown beside the draw button.
     *
     * @param text the instruction text.
     */
    public void setDrawLabelText(String text) {
        drawLabel.setText(text == null ? "" : text);
    }
}
