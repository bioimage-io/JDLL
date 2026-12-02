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

import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Font;
import java.awt.FontMetrics;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.Point;
import java.awt.Rectangle;
import java.awt.RenderingHints;
import java.awt.event.MouseAdapter;
import java.awt.event.MouseEvent;
import java.awt.event.MouseWheelEvent;
import java.awt.geom.Rectangle2D;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Iterator;
import java.util.List;
import java.util.concurrent.CancellationException;
import java.util.concurrent.ExecutionException;
import java.util.function.Consumer;

import javax.imageio.ImageIO;
import javax.imageio.ImageReadParam;
import javax.imageio.ImageReader;
import javax.imageio.stream.ImageInputStream;
import javax.swing.JButton;
import javax.swing.JCheckBox;
import javax.swing.JPanel;
import javax.swing.JScrollBar;
import javax.swing.SwingWorker;
import javax.swing.Timer;
import javax.swing.border.LineBorder;
import javax.swing.plaf.basic.BasicScrollBarUI;

import io.bioimage.modelrunner.gui.custom.ConsumerInterface;
import io.bioimage.modelrunner.gui.custom.PreviewReader;
import io.bioimage.modelrunner.gui.custom.SizeHints;
import net.imglib2.RandomAccess;
import net.imglib2.RandomAccessibleInterval;
import net.imglib2.type.NativeType;
import net.imglib2.type.numeric.RealType;
import net.imglib2.view.Views;

public class YoloImageDisplayPanel extends JPanel {

    private static final long serialVersionUID = 2304277744020621731L;

    private static final double MIN_ZOOM = 0.2;
    private static final double ZOOM_STEP = 1.1;
    private static final double MIN_VISIBLE_SOURCE_SIZE = 64.0;
    private static final int BOX_STROKE = 2;
    private static final Color BOX_COLOR = new Color(80, 220, 120);
    private static final Color ACTIVE_BOX_COLOR = new Color(255, 166, 0);
    private static final Color EMPTY_BG = new Color(245, 245, 245);
    private static final Color HELP_TEXT = new Color(110, 110, 110);
    private static final int VIEW_PAD = 4;
    private static final double OVERLAY_BUTTON_SIZE_RATIO = 0.09;
    private static final int OVERLAY_BUTTON_MIN = 18;
    private static final int OVERLAY_BUTTON_MAX = 30;
    private static final String EXPAND_SYMBOL = "\u2199\u2197";
    private static final String CONTRACT_SYMBOL = "\u2197\u2199";
    private static final int HINT_HOLD_MS = 1500;
    private static final int HINT_FADE_MS = 1500;
    private static final int HINT_TIMER_DELAY_MS = 40;
    private static final int MAX_RENDER_SIDE = 1024;
    private static final int MAX_RENDER_PIXELS = MAX_RENDER_SIDE * MAX_RENDER_SIDE;
    private static final int RANGE_SAMPLE_BUDGET = 65536;
    private static final String DEFAULT_HINT_LINE_1 = "Ctrl + wheel for zooming in/out";
    private static final String DEFAULT_HINT_LINE_2 = "Click and move the mouse for panning";

    private volatile PreviewSource previewSource;
    private BufferedImage renderedViewport;
    private RenderRequest renderedRequest;
    private RenderRequest pendingRequest;
    private RenderRequest failedRequest;
    private String renderError;
    private SwingWorker<RenderResult, Void> renderWorker;
    private BufferedImage overviewImage;
    private boolean overviewFailed;
    private SwingWorker<BufferedImage, Void> overviewWorker;
    private volatile long sourceVersion;
    private volatile long renderVersion;
    private volatile long overviewVersion;
    private String title;
    private double zoom = 1.0;
    private boolean expandedToFill;
    private boolean drawEnabled;
    private boolean calibratedModel, calibrationHint;

    public void setCalibratedModel(boolean calibrated) {
        calibratedModel = calibrated;
        calibrationHint = false;
        repaint();
    }

    public void showCalibrationHint() {
        if (calibratedModel && previewSource != null && previewSource.calibration() != null) {
            showDefaultHint();
            calibrationHint = true;
            repaint();
        }
    }
    private Rectangle imageDrawArea = new Rectangle();
    private Rectangle currentImageRect = new Rectangle();
    private double panX;
    private double panY;
    private Point dragStartScreen;
    private Point panStartScreen;
    private double panStartX;
    private double panStartY;
    private Point zoomAnchorScreen;
    private double zoomAnchorImageX;
    private double zoomAnchorImageY;
    private Rectangle2D.Double activeBox;
    private final List<Rectangle2D.Double> boxes = new ArrayList<Rectangle2D.Double>();
    private String emptyMessage = "Preview will appear here";
    private Color emptyMessageColor = HELP_TEXT;
    private Color boxColor = BOX_COLOR;
    private Color titleColor = HELP_TEXT;
    private boolean titleBackground;
    private final JButton expandButton = new JButton(EXPAND_SYMBOL);
    private final JButton previousFileButton = new JButton("\u2039");
    private final JButton nextFileButton = new JButton("\u203a");
    private final JCheckBox sharedSizeCheckBox = new JCheckBox("Use shared size", true) {
        private static final long serialVersionUID = 1L;
        @Override protected void paintComponent(Graphics graphics) {
            graphics.setColor(getBackground());
            graphics.fillRoundRect(0, 0, getWidth(), getHeight(), 6, 6);
            super.paintComponent(graphics);
        }
    };
    private final SizeHints sizeHints = new SizeHints();
    private boolean sizeHintsEnabled;
    private final JScrollBar zScrollBar = createPlaneScrollBar();
    private final JScrollBar timeScrollBar = createPlaneScrollBar();
    private final Timer planeSelectionTimer;
    private List<File> previewFiles = Collections.emptyList();
    private int previewFileIndex, selectedZ, selectedTime;
    private boolean updatingNavigation;
    private ConsumerInterface previewHost;
    private Consumer<File> previewFileConsumer;
    private SwingWorker<PreviewSource, Void> metadataWorker;
    private SwingWorker<Void, Void> prefetchWorker;
    private volatile long metadataVersion;
    private final Timer hintFadeTimer;
    private long hintShownAt;
    private float hintAlpha;
    private Consumer<Viewport> viewportConsumer;
    private boolean applyingViewport;
    private boolean hintOnHoverOnly;
    private boolean mouseInside;

    private static JScrollBar createPlaneScrollBar() {
        return new JScrollBar(JScrollBar.HORIZONTAL) {
            private static final long serialVersionUID = 1L;
            @Override public void updateUI() {
                // Some host themes hide scrollbar arrows, preventing single-plane stepping.
                setUI(new BasicScrollBarUI());
            }
        };
    }

    /**
     * Creates a new YoloImageDisplayPanel instance.
     */
    public YoloImageDisplayPanel() {
        setLayout(null);
        setBorder(new LineBorder(Color.GRAY));
        setBackground(YoloUiUtils.INPUT_BG);
        setOpaque(true);
        updateToolTip();
        YoloUiUtils.styleFlatSecondaryButton(expandButton);
        expandButton.setToolTipText("Expand image to fill preview");
        expandButton.addActionListener(e -> setExpandedToFill(!expandedToFill));
        add(expandButton);
        sharedSizeCheckBox.setVisible(false);
        sharedSizeCheckBox.setOpaque(false);
        sharedSizeCheckBox.setBackground(new Color(20, 24, 32, 190));
        sharedSizeCheckBox.setForeground(Color.WHITE);
        sharedSizeCheckBox.setToolTipText("Checked: drawing updates the shared size. Uncheck to adjust only this image/time point. Z slices always share a size.");
        sharedSizeCheckBox.addActionListener(e -> {
            sizeHints.useShared(getPreviewFile(), selectedTime, sharedSizeCheckBox.isSelected());
            restoreSizeHint();
            repaint();
        });
        add(sharedSizeCheckBox);
        planeSelectionTimer = new Timer(100, e -> selectPreviewPlane());
        planeSelectionTimer.setRepeats(false);
        for (JScrollBar bar : new JScrollBar[] {zScrollBar, timeScrollBar}) {
            bar.setVisible(false);
            bar.setUnitIncrement(1);
            bar.addAdjustmentListener(e -> {
                if (updatingNavigation || previewSource == null) return;
                cancelPrefetch();
                if (e.getValueIsAdjusting()) planeSelectionTimer.restart();
                else { planeSelectionTimer.stop(); selectPreviewPlane(); }
            });
            add(bar);
        }
        YoloUiUtils.styleFlatSecondaryButton(previousFileButton);
        YoloUiUtils.styleFlatSecondaryButton(nextFileButton);
        previousFileButton.setToolTipText("Previous inference file");
        nextFileButton.setToolTipText("Next inference file");
        previousFileButton.addActionListener(e -> navigateFile(-1));
        nextFileButton.addActionListener(e -> navigateFile(1));
        previousFileButton.setVisible(false);
        nextFileButton.setVisible(false);
        add(previousFileButton);
        add(nextFileButton);
        hintFadeTimer = new Timer(HINT_TIMER_DELAY_MS, e -> updateHintAlpha());
        hintFadeTimer.setRepeats(true);

        MouseAdapter mouseAdapter = new MouseAdapter() {
            @Override
            public void mouseEntered(MouseEvent e) {
                mouseInside = true;
                if (hintOnHoverOnly && previewSource != null) {
                    showHoverHint();
                }
            }

            @Override
            public void mouseExited(MouseEvent e) {
                mouseInside = false;
                if (hintOnHoverOnly) {
                    hideHint();
                }
            }

            /**
             * Performs mouse pressed.
             *
             * @param e the e.
             */
            @Override
            public void mousePressed(MouseEvent e) {
                clearZoomAnchor();
                updateCurrentImageRect();
                if (previewSource == null || !currentImageRect.contains(e.getPoint())) {
                    return;
                }
                if (!drawEnabled) {
                    panStartScreen = e.getPoint();
                    panStartX = panX;
                    panStartY = panY;
                    return;
                }
                boxes.clear();
                dragStartScreen = e.getPoint();
                activeBox = toImageRectangle(dragStartScreen, dragStartScreen);
                repaint();
            }

            /**
             * Performs mouse dragged.
             *
             * @param e the e.
             */
            @Override
            public void mouseDragged(MouseEvent e) {
                clearZoomAnchor();
                if (previewSource == null) {
                    return;
                }
                if (!drawEnabled) {
                    if (panStartScreen == null) {
                        return;
                    }
                    panX = panStartX + e.getX() - panStartScreen.x;
                    panY = panStartY + e.getY() - panStartScreen.y;
                    currentImageRect = computeCurrentImageRect(computeImageDrawArea());
                    notifyViewportChanged();
                    repaint();
                    return;
                }
                if (dragStartScreen == null) {
                    return;
                }
                activeBox = toImageRectangle(dragStartScreen, e.getPoint());
                repaint();
            }

            /**
             * Performs mouse released.
             *
             * @param e the e.
             */
            @Override
            public void mouseReleased(MouseEvent e) {
                clearZoomAnchor();
                if (!drawEnabled) {
                    panStartScreen = null;
                    repaint();
                    return;
                }
                if (dragStartScreen == null || activeBox == null) {
                    dragStartScreen = null;
                    activeBox = null;
                    repaint();
                    return;
                }
                if (activeBox.width > 1 && activeBox.height > 1) {
                    if (sizeHintsEnabled) {
                        sizeHints.set(getPreviewFile(), selectedTime, activeBox);
                        restoreSizeHint();
                    } else boxes.add(activeBox);
                } else if (sizeHintsEnabled) {
                    restoreSizeHint();
                }
                dragStartScreen = null;
                activeBox = null;
                repaint();
            }

            /**
             * Performs mouse wheel moved.
             *
             * @param e the e.
             */
            @Override
            public void mouseWheelMoved(MouseWheelEvent e) {
                if (!e.isControlDown()) {
                    return;
                }
                if (previewSource == null) {
                    return;
                }
                e.consume();
                imageDrawArea = computeImageDrawArea();
                Rectangle oldRect = computeCurrentImageRect(imageDrawArea);
                updateZoomAnchorIfNeeded(e.getPoint(), oldRect);
                double nextZoom = e.getWheelRotation() < 0 ? zoom * ZOOM_STEP : zoom / ZOOM_STEP;
                zoom = clampZoom(nextZoom, imageDrawArea);
                positionImagePointAtScreenPoint(zoomAnchorImageX, zoomAnchorImageY, zoomAnchorScreen);
                notifyViewportChanged();
                repaint();
            }

            /**
             * Performs mouse moved.
             *
             * @param e the e.
             */
            @Override
            public void mouseMoved(MouseEvent e) {
                if (zoomAnchorScreen != null && !zoomAnchorScreen.equals(e.getPoint())) {
                    clearZoomAnchor();
                }
            }
        };
        addMouseListener(mouseAdapter);
        addMouseMotionListener(mouseAdapter);
        addMouseWheelListener(mouseAdapter);
    }

    /**
     * Sets the draw enabled.
     *
     * @param drawEnabled the draw enabled.
     */
    public void setDrawEnabled(boolean drawEnabled) {
        this.drawEnabled = drawEnabled;
        clearZoomAnchor();
        updateToolTip();
    }

    /**
     * Returns whether draw enabled.
     *
     * @return true if draw enabled; false otherwise.
     */
    public boolean isDrawEnabled() {
        return drawEnabled;
    }

    /**
     * Performs clear boxes.
     */
    public void clearBoxes() {
        boxes.clear();
        activeBox = null;
        if (sizeHintsEnabled) {
            sizeHints.clear(getPreviewFile(), selectedTime);
            restoreSizeHint();
        }
        repaint();
    }

    /** Enables inference-only reference sizing, leaving annotation/validation panels unchanged. */
    public void setSizeHintsEnabled(boolean enabled) {
        sizeHintsEnabled = enabled;
        updateNavigation();
    }

    public SizeHints.Snapshot getSizeHints() { return sizeHints.snapshot(); }

    private void restoreSizeHint() {
        if (!sizeHintsEnabled) return;
        boxes.clear();
        activeBox = null;
        Rectangle2D.Double rectangle = sizeHints.get(getPreviewFile(), selectedTime);
        if (rectangle != null) boxes.add(rectangle);
        updateNavigation();
    }

    /**
     * Returns the boxes.
     *
     * @return the boxes.
     */
    public List<Rectangle2D.Double> getBoxes() {
        return new ArrayList<Rectangle2D.Double>(boxes);
    }

    /**
     * Performs clear image.
     */
    public void clearImage() {
        resetFileNavigation();
        releaseSource(previewSource);
        cancelRenderWorker();
        cancelOverviewWorker();
        this.previewSource = null;
        clearRenderedViewport();
        clearOverview();
        this.title = null;
        this.zoom = 1.0;
        this.expandedToFill = false;
        this.panX = 0.0;
        this.panY = 0.0;
        this.dragStartScreen = null;
        this.panStartScreen = null;
        clearZoomAnchor();
        this.activeBox = null;
        this.imageDrawArea = new Rectangle();
        this.currentImageRect = new Rectangle();
        this.boxes.clear();
        this.hintAlpha = 0.0f;
        this.hintFadeTimer.stop();
        updateNavigation();
        repaint();
    }

    /**
     * Sets the empty message.
     *
     * @param emptyMessage the empty message.
     */
    public void setEmptyMessage(String emptyMessage) {
        setEmptyMessage(emptyMessage, HELP_TEXT);
    }

    /**
     * Sets the empty message.
     *
     * @param emptyMessage the empty message.
     * @param color the color.
     */
    public void setEmptyMessage(String emptyMessage, Color color) {
        this.emptyMessage = emptyMessage == null || emptyMessage.trim().isEmpty()
                ? "Preview will appear here"
                : emptyMessage.trim();
        this.emptyMessageColor = color == null ? HELP_TEXT : color;
        repaint();
    }

    /**
     * Sets the image.
     *
     * @param <T> the T type parameter.
     * @param rai the RAI.
     * @param title the title.
     */
    public <T extends RealType<T> & NativeType<T>> void setImage(RandomAccessibleInterval<T> rai, String title) {
        resetFileNavigation();
        releaseSource(previewSource);
        cancelRenderWorker();
        cancelOverviewWorker();
        this.previewSource = rai == null ? null : new RaiPreviewSource<T>(rai);
        clearRenderedViewport();
        clearOverview();
        this.sourceVersion++;
        selectedZ = selectedTime = 0;
        updateNavigation();
        requestOverviewRender();
        this.title = title;
        this.zoom = 1.0;
        this.expandedToFill = false;
        this.panX = 0.0;
        this.panY = 0.0;
        this.panStartScreen = null;
        clearZoomAnchor();
        this.boxColor = BOX_COLOR;
        this.titleColor = HELP_TEXT;
        this.emptyMessageColor = HELP_TEXT;
        clearBoxes();
        updateExpandButtonState();
        updateHintVisibility(true);
        repaint();
    }

    /**
     * Shows an open host image without wrapping or loading its complete stack.
     * Metadata must already be available; pixels are read by background workers.
     * This panel owns the reader, not the underlying host image.
     */
    public void setImageReader(PreviewReader reader, String title) {
        boolean drawing = drawEnabled;
        setBufferedImage(null, title, false);
        setDrawEnabled(drawing);
        if (reader == null) return;
        previewSource = new PyramidPreviewSource(new PreviewTileCache(reader), 0, 0);
        updateNavigation();
        requestOverviewRender();
        updateHintVisibility(true);
        repaint();
    }

    /**
     * Shows the zoom and pan hint only while the pointer is over this panel.
     *
     * @param hoverOnly whether to use hover-only hint visibility.
     */
    public void setHintOnHoverOnly(boolean hoverOnly) {
        hintOnHoverOnly = hoverOnly;
        if (hoverOnly) {
            if (mouseInside && previewSource != null) showHoverHint();
            else hideHint();
        }
    }

    /**
     * Sets the buffered image.
     *
     * @param image the image.
     * @param title the title.
     */
    public void setBufferedImage(BufferedImage image, String title) {
        setBufferedImage(image, title, true);
    }

    /**
     * Sets the image file.
     *
     * @param imageFile the image file.
     * @param title the title.
     * @param showHint the show hint.
     * @throws IOException if an I/O error occurs.
     */
    public void setImageFile(File imageFile, String title, boolean showHint) throws IOException {
        setImageFile(imageFile, title, showHint, null);
    }

    /** Uses the host decoder if ImageIO cannot render the image. */
    public void setImageFile(File imageFile, String title, boolean showHint, ConsumerInterface host) throws IOException {
        setImageFiles(imageFile == null ? Collections.emptyList() : Collections.singletonList(imageFile),
                imageFile, host, title, showHint);
    }

    /** Navigates exactly the ordered files that the inference workflow will process. */
    public void setImageFiles(List<File> files, File selected, ConsumerInterface host) throws IOException {
        setImageFiles(files, selected, host, selected == null ? "" : selected.getName(), true);
    }

    private void setImageFiles(List<File> files, File selected, ConsumerInterface host, String title, boolean showHint)
            throws IOException {
        if (selected != null && !selected.isFile()) throw new IOException("Image file does not exist: " + selected);
        resetFileNavigation();
        previewFiles = new ArrayList<>(files);
        previewFileIndex = Math.max(0, previewFiles.indexOf(selected));
        previewHost = host;
        loadPreviewFile(selected, title, showHint);
    }

    public File getPreviewFile() { return previewFiles.isEmpty() ? null : previewFiles.get(previewFileIndex); }
    public int getPreviewZ() { return selectedZ; }
    public int getPreviewTime() { return selectedTime; }
    public void setPreviewFileConsumer(Consumer<File> consumer) { previewFileConsumer = consumer; }

    private void loadPreviewFile(File imageFile, String title, boolean showHint) {
        cancelMetadata();
        cancelRenderWorker();
        cancelOverviewWorker();
        releaseSource(previewSource);
        this.previewSource = null;
        clearRenderedViewport();
        clearOverview();
        this.sourceVersion++;
        selectedZ = selectedTime = 0;
        updateNavigation();
        this.title = title;
        this.zoom = 1.0;
        this.expandedToFill = false;
        this.drawEnabled = false;
        this.panX = 0.0;
        this.panY = 0.0;
        this.dragStartScreen = null;
        this.panStartScreen = null;
        clearZoomAnchor();
        this.activeBox = null;
        this.boxes.clear();
        this.boxColor = BOX_COLOR;
        this.titleColor = HELP_TEXT;
        this.emptyMessageColor = HELP_TEXT;
        updateToolTip();
        updateExpandButtonState();
        hideHint();
        if (imageFile != null) {
            emptyMessage = "Reading image metadata...";
            long version = metadataVersion;
            ConsumerInterface host = previewHost;
            metadataWorker = new SwingWorker<PreviewSource, Void>() {
                private volatile PreviewSource opened;
                @Override protected PreviewSource doInBackground() throws IOException {
                    PreviewReader reader = host == null ? null : host.openPreviewReader(imageFile);
                    opened = reader == null ? new FilePreviewSource(imageFile, host)
                            : new PyramidPreviewSource(new PreviewTileCache(reader), 0, 0);
                    if (isCancelled() || version != metadataVersion) { releaseSource(opened); return null; }
                    return opened;
                }
                @Override protected void done() {
                    if (isCancelled() || version != metadataVersion) { releaseSource(opened); return; }
                    try {
                        previewSource = get();
                        restoreSizeHint();
                        updateNavigation();
                        requestOverviewRender();
                        updateHintVisibility(showHint);
                        if (previewFileConsumer != null) previewFileConsumer.accept(imageFile);
                    } catch (InterruptedException error) {
                        Thread.currentThread().interrupt();
                    } catch (ExecutionException | CancellationException error) {
                        releaseSource(opened);
                        emptyMessage = "Could not open image preview.";
                        Throwable cause = error.getCause() == null ? error : error.getCause();
                        setToolTipText(cause.getMessage());
                    }
                    revalidate();
                    repaint();
                }
            };
            metadataWorker.execute();
        }
        repaint();
    }

    /**
     * Sets the buffered image.
     *
     * @param image the image.
     * @param title the title.
     * @param showHint the show hint.
     */
    public void setBufferedImage(BufferedImage image, String title, boolean showHint) {
        resetFileNavigation();
        releaseSource(previewSource);
        cancelRenderWorker();
        cancelOverviewWorker();
        this.previewSource = image == null ? null : new BufferedImagePreviewSource(image);
        clearRenderedViewport();
        clearOverview();
        this.sourceVersion++;
        selectedZ = selectedTime = 0;
        updateNavigation();
        requestOverviewRender();
        this.title = title;
        this.zoom = 1.0;
        this.expandedToFill = false;
        this.drawEnabled = false;
        this.panX = 0.0;
        this.panY = 0.0;
        this.dragStartScreen = null;
        this.panStartScreen = null;
        clearZoomAnchor();
        this.activeBox = null;
        this.boxes.clear();
        this.boxColor = BOX_COLOR;
        this.titleColor = HELP_TEXT;
        this.emptyMessageColor = HELP_TEXT;
        updateToolTip();
        updateExpandButtonState();
        updateHintVisibility(image != null && showHint);
        repaint();
    }

    /**
     * Sets the read only boxes.
     *
     * @param boxes the boxes.
     * @param color the color.
     */
    public void setReadOnlyBoxes(List<Rectangle2D.Double> boxes, Color color) {
        this.drawEnabled = false;
        this.boxes.clear();
        if (boxes != null) {
            this.boxes.addAll(boxes);
        }
        this.boxColor = color == null ? BOX_COLOR : color;
        updateToolTip();
        repaint();
    }

    /**
     * Sets the title color.
     *
     * @param color the color.
     */
    public void setTitleColor(Color color) {
        this.titleColor = color == null ? HELP_TEXT : color;
        repaint();
    }

    /** Keeps preview names readable independently of image and annotation colors. */
    public void setTitleBackground(boolean enabled) {
        titleBackground = enabled;
        repaint();
    }

    /**
     * Sets the title.
     *
     * @param title the title.
     */
    public void setTitle(String title) {
        this.title = title;
        repaint();
    }

    /**
     * Sets the expanded to fill.
     *
     * @param expandedToFill the expanded to fill.
     */
    public void setExpandedToFill(boolean expandedToFill) {
        this.expandedToFill = expandedToFill;
        this.zoom = 1.0;
        this.panX = 0.0;
        this.panY = 0.0;
        clearZoomAnchor();
        cancelRenderWorker();
        clearRenderedViewport();
        updateExpandButtonState();
        notifyViewportChanged();
        repaint();
    }

    /**
     * Sets a callback invoked after user-driven viewport changes.
     *
     * @param consumer viewport callback, or {@code null}.
     */
    public void setViewportConsumer(Consumer<Viewport> consumer) {
        this.viewportConsumer = consumer;
    }

    /**
     * Returns the current zoom, pan, and fit state.
     *
     * @return current viewport.
     */
    public Viewport getViewport() {
        return new Viewport(zoom, panX, panY, expandedToFill);
    }

    /**
     * Applies a viewport without feeding it back to the synchronization callback.
     *
     * @param viewport viewport to apply.
     */
    public void setViewport(Viewport viewport) {
        if (viewport == null) {
            return;
        }
        applyingViewport = true;
        try {
            zoom = viewport.zoom;
            panX = viewport.panX;
            panY = viewport.panY;
            expandedToFill = viewport.expandedToFill;
            updateExpandButtonState();
            repaint();
        } finally {
            applyingViewport = false;
        }
    }

    private void notifyViewportChanged() {
        if (!applyingViewport && viewportConsumer != null) {
            viewportConsumer.accept(getViewport());
        }
    }

    /** Immutable preview viewport. */
    public static final class Viewport {
        private final double zoom;
        private final double panX;
        private final double panY;
        private final boolean expandedToFill;

        public Viewport(double zoom, double panX, double panY, boolean expandedToFill) {
            this.zoom = zoom;
            this.panX = panX;
            this.panY = panY;
            this.expandedToFill = expandedToFill;
        }

        public double getZoom() { return zoom; }
        public double getPanX() { return panX; }
        public double getPanY() { return panY; }
        public boolean isExpandedToFill() { return expandedToFill; }
    }

    /**
     * Returns whether expanded to fill.
     *
     * @return true if expanded to fill; false otherwise.
     */
    public boolean isExpandedToFill() {
        return expandedToFill;
    }

    private void updateToolTip() {
        String dragHelp = drawEnabled
                ? "Click and move the mouse to draw rectangle"
                : "Click and move the mouse for panning";
        setToolTipText("<html>Ctrl + wheel for zooming in/out<br>" + dragHelp + "</html>");
    }

    private void updateExpandButtonState() {
        expandButton.setText(expandedToFill ? CONTRACT_SYMBOL : EXPAND_SYMBOL);
        expandButton.setToolTipText(expandedToFill ? "Contract image to fit preview" : "Expand image to fill preview");
    }

    private int navigationHeight() { return Math.max(12, (int) Math.round(getHeight() * 0.05)); }

    private void updateNavigation() {
        updatingNavigation = true;
        try {
            int depth = previewSource == null ? 1 : previewSource.depth();
            int frames = previewSource == null ? 1 : previewSource.frames();
            zScrollBar.setValues(selectedZ, 1, 0, depth);
            timeScrollBar.setValues(selectedTime, 1, 0, frames);
            zScrollBar.setVisible(depth > 1);
            timeScrollBar.setVisible(frames > 1);
            sharedSizeCheckBox.setSelected(sizeHints.usesShared(getPreviewFile(), selectedTime));
            sharedSizeCheckBox.setVisible(sizeHintsEnabled && previewSource != null && sizeHints.hasAny()
                    && (previewFiles.size() > 1 || frames > 1));
            zScrollBar.setToolTipText("Z " + (selectedZ + 1) + "/" + depth);
            timeScrollBar.setToolTipText("Time " + (selectedTime + 1) + "/" + frames);
            previousFileButton.setVisible(previewFiles.size() > 1);
            nextFileButton.setVisible(previewFiles.size() > 1);
            previousFileButton.setEnabled(previewFileIndex > 0);
            nextFileButton.setEnabled(previewFileIndex + 1 < previewFiles.size());
        } finally { updatingNavigation = false; }
        revalidate();
        doLayout();
    }

    private String navigationTitle() {
        String prefix = previewFiles.size() > 1 ? (previewFileIndex + 1) + "/" + previewFiles.size() + " | " : "";
        if (previewSource != null && previewSource.depth() > 1)
            prefix += "Z " + (selectedZ + 1) + "/" + previewSource.depth() + " | ";
        if (previewSource != null && previewSource.frames() > 1)
            prefix += "T " + (selectedTime + 1) + "/" + previewSource.frames() + " | ";
        String text = prefix + (title == null ? "" : title);
        if (calibratedModel && previewSource != null && previewSource.calibration() != null)
            text += "   " + previewSource.calibration().label(previewSource.depth() > 1);
        return text;
    }

    private void selectPreviewPlane() {
        if (previewSource == null || (selectedZ == zScrollBar.getValue() && selectedTime == timeScrollBar.getValue())) return;
        cancelRenderWorker();
        cancelOverviewWorker();
        clearRenderedViewport();
        clearOverview();
        selectedZ = zScrollBar.getValue();
        selectedTime = timeScrollBar.getValue();
        previewSource = previewSource.plane(selectedZ, selectedTime);
        restoreSizeHint();
        sourceVersion++;
        updateNavigation();
        requestOverviewRender();
        repaint();
    }

    private void navigateFile(int delta) {
        int index = previewFileIndex + delta;
        if (index < 0 || index >= previewFiles.size()) return;
        planeSelectionTimer.stop();
        previewFileIndex = index;
        File file = getPreviewFile();
        boolean drawing = drawEnabled;
        loadPreviewFile(file, file.getName(), false);
        setDrawEnabled(drawing);
    }

    private void resetFileNavigation() {
        sizeHints.reset();
        cancelMetadata();
        planeSelectionTimer.stop();
        previewFiles = Collections.emptyList();
        previewFileIndex = selectedZ = selectedTime = 0;
        previewHost = null;
    }

    private void cancelMetadata() {
        metadataVersion++;
        if (metadataWorker != null) metadataWorker.cancel(true);
        metadataWorker = null;
    }

    private static void releaseSource(PreviewSource source) {
        if (source == null) return;
        java.util.concurrent.CompletableFuture.runAsync(() -> {
            try { source.close(); } catch (IOException error) { /* A stale preview must still be released. */ }
        });
    }

    private void cancelPrefetch() {
        if (prefetchWorker != null) prefetchWorker.cancel(false);
        prefetchWorker = null;
    }

    private void startPrefetch(PreviewSource source, RenderRequest request) {
        if (!(source instanceof PyramidPreviewSource)) return;
        cancelPrefetch();
        long version = renderVersion;
        prefetchWorker = new SwingWorker<Void, Void>() {
            @Override protected Void doInBackground() throws IOException {
                PyramidPreviewSource pyramid = (PyramidPreviewSource) source;
                pyramid.cache.prefetch(pyramid.z, pyramid.t, request.sourceRect, request.targetW, request.targetH,
                        () -> isCancelled() || version != renderVersion || source != previewSource);
                return null;
            }
        };
        prefetchWorker.execute();
    }

    /**
     * Performs do layout.
     */
    @Override
    public void doLayout() {
        int size = Math.max(OVERLAY_BUTTON_MIN,
                Math.min(OVERLAY_BUTTON_MAX, (int) Math.round(Math.min(getWidth(), getHeight()) * OVERLAY_BUTTON_SIZE_RATIO)));
        expandButton.setBounds(getWidth() - VIEW_PAD - size, VIEW_PAD, size, size);
        expandButton.setFont(expandButton.getFont().deriveFont((float) Math.max(YoloUiUtils.MIN_FONT_SIZE,
                Math.min(YoloUiUtils.MAX_CONTROL_FONT_SIZE - 2, size * 0.42f))));
        previousFileButton.setBounds(VIEW_PAD + 2, VIEW_PAD, size, size);
        nextFileButton.setBounds(VIEW_PAD + size + 3, VIEW_PAD, size, size);
        int hintX = VIEW_PAD + 2;
        int hintY = VIEW_PAD + (previewFiles.size() > 1 ? Math.max(23, size + 2) : 23);
        int hintHeight = Math.max(18, getFontMetrics(getFont()).getHeight() + 4);
        sharedSizeCheckBox.setFont(getFont());
        sharedSizeCheckBox.setBounds(hintX, hintY,
                Math.max(1, Math.min(getWidth() - hintX - VIEW_PAD, sharedSizeCheckBox.getPreferredSize().width + 6)), hintHeight);
        int barHeight = navigationHeight();
        int y = getHeight() - VIEW_PAD - barHeight * ((zScrollBar.isVisible() ? 1 : 0) + (timeScrollBar.isVisible() ? 1 : 0));
        if (zScrollBar.isVisible()) {
            zScrollBar.setBounds(VIEW_PAD, y, Math.max(1, getWidth() - 2 * VIEW_PAD), barHeight);
            y += barHeight;
        }
        if (timeScrollBar.isVisible()) timeScrollBar.setBounds(VIEW_PAD, y, Math.max(1, getWidth() - 2 * VIEW_PAD), barHeight);
    }

    /**
     * Performs paint component.
     *
     * @param g the g.
     */
    @Override
    protected void paintComponent(Graphics g) {
        super.paintComponent(g);
        Graphics2D g2 = (Graphics2D) g.create();
        g2.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);

        if (previewSource == null) {
            g2.setColor(EMPTY_BG);
            g2.fillRect(0, 0, getWidth(), getHeight());
            g2.setColor(emptyMessageColor);
            drawCenteredMessage(g2, emptyMessage);
            g2.dispose();
            return;
        }

        imageDrawArea = computeImageDrawArea();
        currentImageRect = computeCurrentImageRect(imageDrawArea);
        RenderGeometry renderGeometry = computeRenderGeometry(imageDrawArea, currentImageRect);

        g2.setClip(imageDrawArea);
        g2.setColor(EMPTY_BG);
        g2.fillRect(imageDrawArea.x, imageDrawArea.y, imageDrawArea.width, imageDrawArea.height);
        if (renderGeometry != null) {
            requestRender(renderGeometry.request);
            if (renderGeometry.request.equals(renderedRequest) && renderedViewport != null) {
                Rectangle screen = renderGeometry.screenRect;
                g2.drawImage(renderedViewport, screen.x, screen.y, screen.width, screen.height, null);
            } else if (!drawOverviewFallback(g2, renderGeometry)) {
                requestOverviewRender();
                g2.setColor(HELP_TEXT);
                drawCenteredMessage(g2, renderError == null ? "Rendering preview..." : renderError);
            } else {
                requestOverviewRender();
            }
        }
        drawBoxes(g2, currentImageRect.x, currentImageRect.y, currentImageRect.width, currentImageRect.height);
        g2.setClip(null);

        if (title != null && !title.isEmpty()) {
            Graphics2D label = (Graphics2D) g2.create();
            label.clip(imageDrawArea);
            int x = previewFiles.size() > 1 ? nextFileButton.getX() + nextFileButton.getWidth() + 6 : imageDrawArea.x + 6;
            int y = imageDrawArea.y + 16;
            String displayedTitle = navigationTitle();
            int available = Math.max(0, expandButton.getX() - x - 8);
            while (displayedTitle.length() > 3 && label.getFontMetrics().stringWidth(displayedTitle) > available)
                displayedTitle = displayedTitle.substring(0, displayedTitle.length() - 4) + "...";
            if (titleBackground) {
                FontMetrics metrics = label.getFontMetrics();
                label.setColor(new Color(20, 24, 32, 170));
                label.fillRoundRect(x - 4, y - metrics.getAscent() - 3,
                        metrics.stringWidth(displayedTitle) + 8, metrics.getHeight() + 6, 6, 6);
            }
            label.setColor(titleBackground ? Color.WHITE : titleColor);
            label.drawString(displayedTitle, x, y);
            label.dispose();
        }
        paintHintOverlay(g2);
        g2.dispose();
    }

    private void showDefaultHint() {
        calibrationHint = false;
        hintShownAt = System.currentTimeMillis();
        hintAlpha = 1.0f;
        hintFadeTimer.restart();
    }

    private void updateHintVisibility(boolean requested) {
        if (!requested) {
            hideHint();
        } else if (hintOnHoverOnly) {
            if (mouseInside) showHoverHint();
            else hideHint();
        } else {
            showDefaultHint();
        }
    }

    private void showHoverHint() {
        if (calibrationHint && hintFadeTimer.isRunning()) return;
        calibrationHint = false;
        hintFadeTimer.stop();
        hintAlpha = 1.0f;
        repaint();
    }

    private void hideHint() {
        calibrationHint = false;
        hintFadeTimer.stop();
        hintAlpha = 0.0f;
        repaint();
    }

    private void updateHintAlpha() {
        long elapsed = System.currentTimeMillis() - hintShownAt;
        if (elapsed <= HINT_HOLD_MS) {
            hintAlpha = 1.0f;
        } else {
            float fadeProgress = (elapsed - HINT_HOLD_MS) / (float) HINT_FADE_MS;
            hintAlpha = Math.max(0.0f, 1.0f - fadeProgress);
        }
        if (hintAlpha <= 0.0f) {
            hintFadeTimer.stop();
        }
        repaint();
    }

    private void paintHintOverlay(Graphics2D g2) {
        if (hintAlpha <= 0.0f || previewSource == null) {
            return;
        }
        Graphics2D overlay = (Graphics2D) g2.create();
        overlay.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
        overlay.setComposite(java.awt.AlphaComposite.getInstance(java.awt.AlphaComposite.SRC_OVER, hintAlpha));
        int fontSize = Math.max(11, Math.min(16, getHeight() / 20));
        Font font = overlay.getFont().deriveFont(Font.BOLD, (float) fontSize);
        overlay.setFont(font);
        FontMetrics fm = overlay.getFontMetrics();
        String first = calibrationHint ? "Image scale is calibrated." : DEFAULT_HINT_LINE_1;
        String second = calibrationHint ? "No need to draw." : DEFAULT_HINT_LINE_2;
        int textW = Math.max(fm.stringWidth(first), fm.stringWidth(second));
        int padX = 16;
        int padY = 10;
        int lineGap = 4;
        int lineH = fm.getHeight();
        int boxW = textW + 2 * padX;
        int boxH = 2 * lineH + lineGap + 2 * padY;
        int boxX = (getWidth() - boxW) / 2;
        int boxY = (getHeight() - boxH) / 2;

        overlay.setColor(new Color(255, 255, 255, 210));
        overlay.fillRoundRect(boxX, boxY, boxW, boxH, 14, 14);
        overlay.setColor(new Color(120, 128, 144, 180));
        overlay.drawRoundRect(boxX, boxY, boxW, boxH, 14, 14);
        overlay.setColor(calibrationHint ? new Color(155, 45, 50) : new Color(70, 78, 98));
        drawCenteredOverlayLine(overlay, first, boxX, boxY + padY, boxW, lineH);
        drawCenteredOverlayLine(overlay, second, boxX, boxY + padY + lineH + lineGap, boxW, lineH);
        overlay.dispose();
    }

    private static void drawCenteredOverlayLine(Graphics2D g2, String text, int x, int y, int width, int height) {
        FontMetrics fm = g2.getFontMetrics();
        int tx = x + (width - fm.stringWidth(text)) / 2;
        int ty = y + ((height - fm.getHeight()) / 2) + fm.getAscent();
        g2.drawString(text, tx, ty);
    }

    private static void drawCenteredMessage(Graphics2D g2, String text) {
        FontMetrics fm = g2.getFontMetrics();
        Rectangle clip = g2.getClipBounds();
        if (clip == null) {
            return;
        }
        String message = text == null ? "" : text;
        int tx = clip.x + Math.max(8, (clip.width - fm.stringWidth(message)) / 2);
        int ty = clip.y + Math.max(fm.getAscent(), (clip.height - fm.getHeight()) / 2 + fm.getAscent());
        g2.drawString(message, tx, ty);
    }

    private void drawBoxes(Graphics2D g2, int drawX, int drawY, int drawW, int drawH) {
        double sx = drawW / (double) previewSource.width();
        double sy = drawH / (double) previewSource.height();

        g2.setStroke(new BasicStroke(BOX_STROKE));
        g2.setColor(boxColor);
        for (Rectangle2D.Double box : boxes) {
            double x = sizeHintsEnabled ? Math.max(0, Math.min(box.x, previewSource.width() - box.width)) : box.x;
            double y = sizeHintsEnabled ? Math.max(0, Math.min(box.y, previewSource.height() - box.height)) : box.y;
            g2.draw(new Rectangle2D.Double(drawX + x * sx, drawY + y * sy, box.width * sx, box.height * sy));
        }
        if (activeBox != null) {
            g2.setColor(ACTIVE_BOX_COLOR);
            g2.draw(new Rectangle2D.Double(drawX + activeBox.x * sx, drawY + activeBox.y * sy,
                    activeBox.width * sx, activeBox.height * sy));
        }
    }

    private Rectangle computeImageDrawArea() {
        int panelW = Math.max(1, getWidth() - 2 * VIEW_PAD);
        int controls = navigationHeight() * ((zScrollBar.isVisible() ? 1 : 0) + (timeScrollBar.isVisible() ? 1 : 0));
        int panelH = Math.max(1, getHeight() - 2 * VIEW_PAD - controls);
        return new Rectangle(VIEW_PAD, VIEW_PAD, panelW, panelH);
    }

    private Rectangle computeCurrentImageRect(Rectangle area) {
        Rectangle baseRect = computeBaseImageRect(area);
        int drawnW = Math.max(1, (int) Math.round(baseRect.width * zoom));
        int drawnH = Math.max(1, (int) Math.round(baseRect.height * zoom));
        int centeredX = area.x + (area.width - drawnW) / 2;
        int centeredY = area.y + (area.height - drawnH) / 2;
        int x = centeredX + (int) Math.round(panX);
        int y = centeredY + (int) Math.round(panY);

        if (drawnW <= area.width) {
            x = centeredX;
            panX = 0.0;
        } else {
            int minX = area.x + area.width - drawnW;
            int maxX = area.x;
            x = Math.max(minX, Math.min(maxX, x));
            panX = x - centeredX;
        }
        if (drawnH <= area.height) {
            y = centeredY;
            panY = 0.0;
        } else {
            int minY = area.y + area.height - drawnH;
            int maxY = area.y;
            y = Math.max(minY, Math.min(maxY, y));
            panY = y - centeredY;
        }
        return new Rectangle(x, y, drawnW, drawnH);
    }

    private Rectangle computeBaseImageRect(Rectangle area) {
        double imgRatio = previewSource.width() / (double) previewSource.height();
        int drawW;
        int drawH;
        if (!expandedToFill) {
            drawW = area.width;
            drawH = (int) Math.round(drawW / imgRatio);
            if (drawH > area.height) {
                drawH = area.height;
                drawW = (int) Math.round(drawH * imgRatio);
            }
        } else {
            drawW = area.width;
            drawH = (int) Math.round(drawW / imgRatio);
            if (drawH < area.height) {
                drawH = area.height;
                drawW = (int) Math.round(drawH * imgRatio);
            }
        }
        int x = area.x + (area.width - drawW) / 2;
        int y = area.y + (area.height - drawH) / 2;
        return new Rectangle(x, y, Math.max(1, drawW), Math.max(1, drawH));
    }

    private void updateCurrentImageRect() {
        if (previewSource == null) {
            currentImageRect = new Rectangle();
            return;
        }
        imageDrawArea = computeImageDrawArea();
        currentImageRect = computeCurrentImageRect(imageDrawArea);
    }

    private RenderGeometry computeRenderGeometry(Rectangle drawArea, Rectangle imageRect) {
        if (previewSource == null || imageRect.width <= 0 || imageRect.height <= 0) {
            return null;
        }
        Rectangle visibleScreen = imageRect.intersection(drawArea);
        if (visibleScreen.width <= 0 || visibleScreen.height <= 0) {
            return null;
        }

        double sourceX = (visibleScreen.x - imageRect.x) * previewSource.width() / (double) imageRect.width;
        double sourceY = (visibleScreen.y - imageRect.y) * previewSource.height() / (double) imageRect.height;
        double sourceW = visibleScreen.width * previewSource.width() / (double) imageRect.width;
        double sourceH = visibleScreen.height * previewSource.height() / (double) imageRect.height;
        Rectangle2D.Double sourceRect = clampSourceRect(sourceX, sourceY, sourceW, sourceH);
        if (sourceRect.width <= 0.0 || sourceRect.height <= 0.0) {
            return null;
        }

        int targetW = Math.max(1, Math.min(MAX_RENDER_SIDE, visibleScreen.width));
        int targetH = Math.max(1, Math.min(MAX_RENDER_SIDE, visibleScreen.height));
        double pixelCount = targetW * (double) targetH;
        if (pixelCount > MAX_RENDER_PIXELS) {
            double scale = Math.sqrt(MAX_RENDER_PIXELS / pixelCount);
            targetW = Math.max(1, (int) Math.floor(targetW * scale));
            targetH = Math.max(1, (int) Math.floor(targetH * scale));
        }

        RenderRequest request = new RenderRequest(sourceVersion, sourceRect, targetW, targetH);
        return new RenderGeometry(visibleScreen, request);
    }

    private Rectangle2D.Double clampSourceRect(double x, double y, double width, double height) {
        double x1 = Math.max(0.0, Math.min(previewSource.width(), x));
        double y1 = Math.max(0.0, Math.min(previewSource.height(), y));
        double x2 = Math.max(0.0, Math.min(previewSource.width(), x + width));
        double y2 = Math.max(0.0, Math.min(previewSource.height(), y + height));
        return new Rectangle2D.Double(x1, y1, Math.max(0.0, x2 - x1), Math.max(0.0, y2 - y1));
    }

    private void positionImagePointAtScreenPoint(double imageX, double imageY, Point screenPoint) {
        Rectangle area = computeImageDrawArea();
        Rectangle baseRect = computeBaseImageRect(area);
        int drawnW = Math.max(1, (int) Math.round(baseRect.width * zoom));
        int drawnH = Math.max(1, (int) Math.round(baseRect.height * zoom));
        int centeredX = area.x + (area.width - drawnW) / 2;
        int centeredY = area.y + (area.height - drawnH) / 2;

        double targetX = screenPoint.x - imageX * drawnW / (double) previewSource.width();
        double targetY = screenPoint.y - imageY * drawnH / (double) previewSource.height();
        panX = targetX - centeredX;
        panY = targetY - centeredY;
        currentImageRect = computeCurrentImageRect(area);
    }

    private double clampZoom(double requestedZoom, Rectangle area) {
        if (previewSource == null) {
            return 1.0;
        }
        Rectangle baseRect = computeBaseImageRect(area);
        double minVisibleByWidth = previewSource.width() * area.width
                / (double) Math.max(1, baseRect.width) / MIN_VISIBLE_SOURCE_SIZE;
        double minVisibleByHeight = previewSource.height() * area.height
                / (double) Math.max(1, baseRect.height) / MIN_VISIBLE_SOURCE_SIZE;
        double maxZoom = Math.max(1.0, Math.min(minVisibleByWidth, minVisibleByHeight));
        return Math.max(MIN_ZOOM, Math.min(maxZoom, requestedZoom));
    }

    private void updateZoomAnchorIfNeeded(Point screenPoint, Rectangle imageRect) {
        if (zoomAnchorScreen != null && zoomAnchorScreen.equals(screenPoint)) {
            return;
        }
        zoomAnchorScreen = new Point(screenPoint);
        zoomAnchorImageX = previewSource.width() / 2.0;
        zoomAnchorImageY = previewSource.height() / 2.0;
        if (imageRect.width > 0 && imageRect.height > 0 && imageRect.contains(screenPoint)) {
            zoomAnchorImageX = (screenPoint.x - imageRect.x) * previewSource.width() / (double) imageRect.width;
            zoomAnchorImageY = (screenPoint.y - imageRect.y) * previewSource.height() / (double) imageRect.height;
        }
    }

    private void clearZoomAnchor() {
        zoomAnchorScreen = null;
    }

    private void clearRenderedViewport() {
        renderedViewport = null;
        renderedRequest = null;
        pendingRequest = null;
        failedRequest = null;
        renderError = null;
    }

    private void clearOverview() {
        overviewImage = null;
        overviewFailed = false;
    }

    private void cancelRenderWorker() {
        cancelPrefetch();
        renderVersion++;
        if (renderWorker != null && !renderWorker.isDone()) {
            // Interrupting a shared decoder can close its file channel permanently.
            // Discard stale work between bounded tiles instead of interrupting a read.
            renderWorker.cancel(false);
        }
        renderWorker = null;
    }

    private void cancelOverviewWorker() {
        overviewVersion++;
        if (overviewWorker != null && !overviewWorker.isDone()) {
            overviewWorker.cancel(false);
        }
        overviewWorker = null;
    }

    private boolean drawOverviewFallback(Graphics2D g2, RenderGeometry geometry) {
        if (overviewImage == null || geometry == null || previewSource == null) {
            return false;
        }
        Rectangle screen = geometry.screenRect;
        Rectangle2D.Double source = geometry.request.sourceRect;
        int sx1 = clamp((int) Math.floor(source.x * overviewImage.getWidth() / previewSource.width()),
                0, overviewImage.getWidth() - 1);
        int sy1 = clamp((int) Math.floor(source.y * overviewImage.getHeight() / previewSource.height()),
                0, overviewImage.getHeight() - 1);
        int sx2 = clamp((int) Math.ceil((source.x + source.width) * overviewImage.getWidth() / previewSource.width()),
                sx1 + 1, overviewImage.getWidth());
        int sy2 = clamp((int) Math.ceil((source.y + source.height) * overviewImage.getHeight() / previewSource.height()),
                sy1 + 1, overviewImage.getHeight());
        g2.drawImage(overviewImage, screen.x, screen.y, screen.x + screen.width, screen.y + screen.height,
                sx1, sy1, sx2, sy2, null);
        return true;
    }

    private void requestOverviewRender() {
        if (previewSource == null || overviewImage != null || overviewFailed
                || (overviewWorker != null && !overviewWorker.isDone())) {
            return;
        }
        final PreviewSource source = previewSource;
        final long sourceSnapshot = sourceVersion;
        final long workerVersion = overviewVersion;
        final int[] size = overviewSize(source.width(), source.height());
        overviewWorker = new SwingWorker<BufferedImage, Void>() {
            /**
             * Returns the result of do in background.
             *
             * @return the resulting buffered image.
             */
            @Override
            protected BufferedImage doInBackground() throws IOException {
                return source.render(new Rectangle2D.Double(0.0, 0.0, source.width(), source.height()),
                        size[0], size[1], () -> isCancelled() || workerVersion != overviewVersion
                                || sourceSnapshot != sourceVersion);
            }

            /**
             * Performs done.
             */
            @Override
            protected void done() {
                if (isCancelled() || workerVersion != overviewVersion || sourceSnapshot != sourceVersion
                        || source != previewSource) {
                    return;
                }
                try {
                    overviewImage = get();
                    overviewFailed = overviewImage == null;
                    repaint();
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                } catch (CancellationException | ExecutionException e) {
                    overviewFailed = true;
                    // Exact viewport rendering still works if the overview cannot be built.
                }
            }
        };
        overviewWorker.execute();
    }

    private static int[] overviewSize(int sourceW, int sourceH) {
        double scale = Math.min(1.0, MAX_RENDER_SIDE / (double) Math.max(sourceW, sourceH));
        int targetW = Math.max(1, (int) Math.round(sourceW * scale));
        int targetH = Math.max(1, (int) Math.round(sourceH * scale));
        double pixelCount = targetW * (double) targetH;
        if (pixelCount > MAX_RENDER_PIXELS) {
            scale *= Math.sqrt(MAX_RENDER_PIXELS / pixelCount);
            targetW = Math.max(1, (int) Math.floor(sourceW * scale));
            targetH = Math.max(1, (int) Math.floor(sourceH * scale));
        }
        return new int[] {targetW, targetH};
    }

    private void requestRender(RenderRequest request) {
        if (request == null || previewSource == null) {
            return;
        }
        if (request.equals(renderedRequest) || request.equals(pendingRequest) || request.equals(failedRequest)) {
            return;
        }
        cancelRenderWorker();
        pendingRequest = request;
        failedRequest = null;
        renderError = null;
        final long workerVersion = renderVersion;
        final PreviewSource source = previewSource;
        final RenderRequest workerRequest = request;
        renderWorker = new SwingWorker<RenderResult, Void>() {
            /**
             * Returns the result of do in background.
             *
             * @return the resulting render result.
             */
            @Override
            protected RenderResult doInBackground() throws IOException {
                BufferedImage image = source.render(workerRequest.sourceRect, workerRequest.targetW,
                        workerRequest.targetH, () -> isCancelled() || workerVersion != renderVersion);
                return image == null ? null : new RenderResult(workerRequest, image);
            }

            /**
             * Performs done.
             */
            @Override
            protected void done() {
                if (isCancelled() || workerVersion != renderVersion) {
                    return;
                }
                try {
                    RenderResult result = get();
                    if (result == null) {
                        failedRequest = workerRequest;
                        pendingRequest = null;
                        renderError = "Could not render image preview.";
                        repaint();
                        return;
                    }
                    if (!result.request.equals(pendingRequest)) {
                        return;
                    }
                    renderedViewport = result.image;
                    renderedRequest = result.request;
                    pendingRequest = null;
                    startPrefetch(source, workerRequest);
                    repaint();
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                } catch (CancellationException | ExecutionException e) {
                    if (workerVersion == renderVersion) {
                        pendingRequest = null;
                        failedRequest = workerRequest;
                        renderError = "Could not render image preview.";
                        Throwable cause = e.getCause() == null ? e : e.getCause();
                        setToolTipText("Preview failed: " + cause.getMessage());
                        repaint();
                    }
                }
            }
        };
        renderWorker.execute();
    }

    private Rectangle2D.Double toImageRectangle(Point start, Point end) {
        Rectangle area = currentImageRect;
        int minX = Math.max(area.x, Math.min(start.x, end.x));
        int minY = Math.max(area.y, Math.min(start.y, end.y));
        int maxX = Math.min(area.x + area.width, Math.max(start.x, end.x));
        int maxY = Math.min(area.y + area.height, Math.max(start.y, end.y));
        double relX1 = (minX - area.x) / (double) area.width;
        double relY1 = (minY - area.y) / (double) area.height;
        double relX2 = (maxX - area.x) / (double) area.width;
        double relY2 = (maxY - area.y) / (double) area.height;
        return new Rectangle2D.Double(
                relX1 * previewSource.width(),
                relY1 * previewSource.height(),
                Math.max(0, (relX2 - relX1) * previewSource.width()),
                Math.max(0, (relY2 - relY1) * previewSource.height()));
    }

    private static int scaleToByte(double value, double min, double max) {
        double norm = (value - min) / (max - min);
        norm = Math.max(0, Math.min(1, norm));
        return (int) Math.round(norm * 255.0);
    }

    private static int clamp(int value, int min, int max) {
        return Math.max(min, Math.min(max, value));
    }

    private interface RenderAbortCheck {
        /**
         * Returns whether rendering should abort.
         *
         * @return true if the operation should abort; false otherwise.
         */
        boolean shouldAbort();
    }

    private interface PreviewSource {
        default io.bioimage.modelrunner.gui.custom.ImageCalibration calibration() { return null; }
        default int depth() { return 1; }
        default int frames() { return 1; }
        default PreviewSource plane(int z, int t) { return this; }
        default void close() throws IOException {}
        /**
         * Returns the preview width.
         *
         * @return the width.
         */
        int width();

        /**
         * Returns the preview height.
         *
         * @return the height.
         */
        int height();

        /**
         * Renders a preview image.
         *
         * @param sourceRect the source rect.
         * @param targetW the target width.
         * @param targetH the target height.
         * @param abortCheck the abort check callback.
         * @return the rendered image.
         */
        BufferedImage render(Rectangle2D.Double sourceRect, int targetW, int targetH, RenderAbortCheck abortCheck)
                throws IOException;
    }

    private static final class PyramidPreviewSource implements PreviewSource {
        private final PreviewTileCache cache;
        private final int z, t;
        PyramidPreviewSource(PreviewTileCache cache, int z, int t) { this.cache = cache; this.z = z; this.t = t; }
        @Override public int width() { return cache.info().width; }
        @Override public io.bioimage.modelrunner.gui.custom.ImageCalibration calibration() { return cache.calibration(); }
        @Override public int height() { return cache.info().height; }
        @Override public int depth() { return cache.info().depth; }
        @Override public int frames() { return cache.info().frames; }
        @Override public PreviewSource plane(int z, int t) { return new PyramidPreviewSource(cache, z, t); }
        @Override public void close() throws IOException { cache.close(); }
        @Override public BufferedImage render(Rectangle2D.Double region, int width, int height, RenderAbortCheck abort)
                throws IOException { return cache.render(z, t, region, width, height, abort::shouldAbort); }
    }

    private static final class BufferedImagePreviewSource implements PreviewSource {
        private final BufferedImage image;

        private BufferedImagePreviewSource(BufferedImage image) {
            this.image = image;
        }

        /**
         * Returns the result of width.
         *
         * @return the resulting int.
         */
        @Override
        public int width() {
            return image.getWidth();
        }

        /**
         * Returns the result of height.
         *
         * @return the resulting int.
         */
        @Override
        public int height() {
            return image.getHeight();
        }

        /**
         * Returns the result of render.
         *
         * @param sourceRect the source rect.
         * @param targetW the target w.
         * @param targetH the target h.
         * @param abortCheck the abort check.
         * @return the resulting buffered image.
         */
        @Override
        public BufferedImage render(Rectangle2D.Double sourceRect, int targetW, int targetH,
                RenderAbortCheck abortCheck) {
            if (abortCheck.shouldAbort()) {
                return null;
            }
            BufferedImage out = new BufferedImage(targetW, targetH, BufferedImage.TYPE_INT_RGB);
            Graphics2D g2 = out.createGraphics();
            g2.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
            int sx1 = clamp((int) Math.floor(sourceRect.x), 0, image.getWidth() - 1);
            int sy1 = clamp((int) Math.floor(sourceRect.y), 0, image.getHeight() - 1);
            int sx2 = clamp((int) Math.ceil(sourceRect.x + sourceRect.width), sx1 + 1, image.getWidth());
            int sy2 = clamp((int) Math.ceil(sourceRect.y + sourceRect.height), sy1 + 1, image.getHeight());
            g2.drawImage(image, 0, 0, targetW, targetH, sx1, sy1, sx2, sy2, null);
            g2.dispose();
            return out;
        }
    }

    private static final class FilePreviewSource implements PreviewSource {
        private final File file;
        private final int width;
        private final int height;
        private final ConsumerInterface host;
        private volatile PreviewSource hostPreview;
        private volatile boolean imageIoFailed;

        private FilePreviewSource(File file, ConsumerInterface host) throws IOException {
            this.file = file;
            this.host = host;
            ReaderHandle handle = openReader(file);
            try {
                this.width = Math.max(1, handle.reader.getWidth(0));
                this.height = Math.max(1, handle.reader.getHeight(0));
            } finally {
                handle.close();
            }
        }

        /**
         * Returns the result of width.
         *
         * @return the resulting int.
         */
        @Override
        public int width() {
            return width;
        }

        /**
         * Returns the result of height.
         *
         * @return the resulting int.
         */
        @Override
        public int height() {
            return height;
        }

        /**
         * Returns the result of render.
         *
         * @param sourceRect the source rect.
         * @param targetW the target w.
         * @param targetH the target h.
         * @param abortCheck the abort check.
         * @return the resulting buffered image.
         */
        @Override
        public BufferedImage render(Rectangle2D.Double sourceRect, int targetW, int targetH,
                RenderAbortCheck abortCheck) throws IOException {
            if (abortCheck.shouldAbort()) {
                return null;
            }
            if (imageIoFailed) return hostPreview().render(sourceRect, targetW, targetH, abortCheck);
            ReaderHandle handle = null;
            try {
                handle = openReader(file);
                ImageReadParam param = handle.reader.getDefaultReadParam();
                int sx1 = clamp((int) Math.floor(sourceRect.x), 0, width - 1);
                int sy1 = clamp((int) Math.floor(sourceRect.y), 0, height - 1);
                int sx2 = clamp((int) Math.ceil(sourceRect.x + sourceRect.width), sx1 + 1, width);
                int sy2 = clamp((int) Math.ceil(sourceRect.y + sourceRect.height), sy1 + 1, height);
                int sourceW = Math.max(1, sx2 - sx1);
                int sourceH = Math.max(1, sy2 - sy1);
                param.setSourceRegion(new Rectangle(sx1, sy1, sourceW, sourceH));
                int subsampleX = Math.max(1, (int) Math.floor(sourceW / (double) Math.max(1, targetW)));
                int subsampleY = Math.max(1, (int) Math.floor(sourceH / (double) Math.max(1, targetH)));
                param.setSourceSubsampling(subsampleX, subsampleY, 0, 0);
                if (abortCheck.shouldAbort()) {
                    return null;
                }
                BufferedImage read = handle.reader.read(0, param);
                if (abortCheck.shouldAbort()) {
                    return null;
                }
                if (read == null) throw new IOException("Image reader returned no pixels.");
                if (read.getWidth() == targetW && read.getHeight() == targetH
                        && read.getType() == BufferedImage.TYPE_INT_RGB) {
                    return read;
                }
                BufferedImage out = new BufferedImage(targetW, targetH, BufferedImage.TYPE_INT_RGB);
                Graphics2D g2 = out.createGraphics();
                g2.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
                g2.drawImage(read, 0, 0, targetW, targetH, null);
                g2.dispose();
                return out;
            } catch (IOException | RuntimeException e) {
                if (host == null) throw new IOException("Could not decode preview: " + file.getName(), e);
                imageIoFailed = true;
                if (abortCheck.shouldAbort()) return null;
                return hostPreview().render(sourceRect, targetW, targetH, abortCheck);
            } finally {
                if (handle != null) {
                    handle.close();
                }
            }
        }

        private synchronized PreviewSource hostPreview() throws IOException {
            if (hostPreview == null) hostPreview = loadHostPreview();
            return hostPreview;
        }

        private <T extends RealType<T> & NativeType<T>> PreviewSource loadHostPreview() throws IOException {
            RandomAccessibleInterval<T> image = host.openImagePreviewAsRai(file);
            if (image == null || image.dimension(0) != width || image.dimension(1) != height)
                throw new IOException("Host preview geometry does not match the image.");
            return new RaiPreviewSource<>(image);
        }

        private static ReaderHandle openReader(File file) throws IOException {
            ImageInputStream stream = ImageIO.createImageInputStream(file);
            if (stream == null) {
                throw new IOException("Could not open image stream: " + file);
            }
            Iterator<ImageReader> readers = ImageIO.getImageReaders(stream);
            if (!readers.hasNext()) {
                try {
                    stream.close();
                } catch (IOException e) {
                    // Ignore cleanup failure before throwing the real validation error.
                }
                throw new IOException("Unsupported image format: " + file);
            }
            ImageReader reader = readers.next();
            reader.setInput(stream, true, true);
            return new ReaderHandle(reader, stream);
        }

        private static final class ReaderHandle {
            private final ImageReader reader;
            private final ImageInputStream stream;

            private ReaderHandle(ImageReader reader, ImageInputStream stream) {
                this.reader = reader;
                this.stream = stream;
            }

            private void close() {
                reader.dispose();
                try {
                    stream.close();
                } catch (IOException e) {
                    // Ignore preview cleanup errors.
                }
            }
        }
    }

    private static final class RaiPreviewSource<T extends RealType<T> & NativeType<T>> implements PreviewSource {
        private final RandomAccessibleInterval<T> original;
        private final RandomAccessibleInterval<T> rai;
        private final long minX;
        private final long minY;
        private final long minC;
        private final int width;
        private final int height;
        private final int channels;
        private double minValue = 0.0;
        private double maxValue = 1.0;
        private boolean rangeReady;

        private RaiPreviewSource(RandomAccessibleInterval<T> source) {
            this(source, 0, 0);
        }

        private RaiPreviewSource(RandomAccessibleInterval<T> source, int z, int t) {
            original = source;
            RandomAccessibleInterval<T> view = source;
            if (view.numDimensions() == 5) view = Views.hyperSlice(view, 4, view.min(4) + t);
            if (view.numDimensions() == 4) view = Views.hyperSlice(view, 3, view.min(3) + z);
            while (view.numDimensions() > 3) {
                view = Views.hyperSlice(view, view.numDimensions() - 1, view.min(view.numDimensions() - 1));
            }
            if (view.numDimensions() == 3 && view.dimension(2) != 3 && view.dimension(2) != 4) {
                view = Views.hyperSlice(view, 2, view.min(2));
            }
            this.rai = view;
            this.minX = view.min(0);
            this.minY = view.min(1);
            this.minC = view.numDimensions() > 2 ? view.min(2) : 0L;
            this.width = Math.max(1, (int) Math.min(Integer.MAX_VALUE, view.dimension(0)));
            this.height = Math.max(1, (int) Math.min(Integer.MAX_VALUE, view.dimension(1)));
            this.channels = view.numDimensions() > 2 ? Math.max(1, (int) Math.min(4, view.dimension(2))) : 1;
        }

        @Override public int depth() { return original.numDimensions() >= 4 ? Math.toIntExact(original.dimension(3)) : 1; }
        @Override public int frames() { return original.numDimensions() >= 5 ? Math.toIntExact(original.dimension(4)) : 1; }
        @Override public PreviewSource plane(int z, int t) { return new RaiPreviewSource<>(original, z, t); }

        /**
         * Returns the result of width.
         *
         * @return the resulting int.
         */
        @Override
        public int width() {
            return width;
        }

        /**
         * Returns the result of height.
         *
         * @return the resulting int.
         */
        @Override
        public int height() {
            return height;
        }

        /**
         * Returns the result of render.
         *
         * @param sourceRect the source rect.
         * @param targetW the target w.
         * @param targetH the target h.
         * @param abortCheck the abort check.
         * @return the resulting buffered image.
         */
        @Override
        public BufferedImage render(Rectangle2D.Double sourceRect, int targetW, int targetH,
                RenderAbortCheck abortCheck) {
            if (!ensureRange(abortCheck)) {
                return null;
            }
            BufferedImage out = new BufferedImage(targetW, targetH, BufferedImage.TYPE_INT_RGB);
            RandomAccess<T> access = rai.randomAccess();
            for (int y = 0; y < targetH; y++) {
                if (abortCheck.shouldAbort()) {
                    return null;
                }
                long sourceY = minY + sourceCoordinate(sourceRect.y, sourceRect.height, y, targetH, height);
                for (int x = 0; x < targetW; x++) {
                    long sourceX = minX + sourceCoordinate(sourceRect.x, sourceRect.width, x, targetW, width);
                    access.setPosition(sourceX, 0);
                    access.setPosition(sourceY, 1);
                    if (channels == 1) {
                        int v = scaleToByte(access.get().getRealDouble(), minValue, maxValue);
                        out.setRGB(x, y, (v << 16) | (v << 8) | v);
                    } else {
                        int[] rgb = new int[] {0, 0, 0};
                        for (int c = 0; c < Math.min(3, channels); c++) {
                            access.setPosition(minC + c, 2);
                            rgb[c] = scaleToByte(access.get().getRealDouble(), minValue, maxValue);
                        }
                        out.setRGB(x, y, (rgb[0] << 16) | (rgb[1] << 8) | rgb[2]);
                    }
                }
            }
            return out;
        }

        private synchronized boolean ensureRange(RenderAbortCheck abortCheck) {
            if (rangeReady) {
                return true;
            }
            double[] range = estimateRange(rai, abortCheck);
            if (range == null) {
                return false;
            }
            minValue = range[0];
            maxValue = range[1] <= range[0] ? range[0] + 1.0 : range[1];
            rangeReady = true;
            return true;
        }

        private static long sourceCoordinate(double origin, double size, int targetIndex, int targetSize,
                int sourceLimit) {
            double source = origin + (targetIndex + 0.5) * size / Math.max(1, targetSize);
            return Math.max(0L, Math.min(sourceLimit - 1L, (long) Math.floor(source)));
        }

        private static <T extends RealType<T> & NativeType<T>> double[] estimateRange(
                RandomAccessibleInterval<T> rai, RenderAbortCheck abortCheck) {
            double min = Double.POSITIVE_INFINITY;
            double max = Double.NEGATIVE_INFINITY;
            int width = Math.max(1, (int) Math.min(Integer.MAX_VALUE, rai.dimension(0)));
            int height = Math.max(1, (int) Math.min(Integer.MAX_VALUE, rai.dimension(1)));
            int channels = rai.numDimensions() > 2 ? Math.max(1, (int) Math.min(3, rai.dimension(2))) : 1;
            int step = Math.max(1, (int) Math.ceil(Math.sqrt(width * (double) height / RANGE_SAMPLE_BUDGET)));
            RandomAccess<T> access = rai.randomAccess();
            for (int y = 0; y < height; y += step) {
                if (abortCheck.shouldAbort()) {
                    return null;
                }
                for (int x = 0; x < width; x += step) {
                    access.setPosition(rai.min(0) + x, 0);
                    access.setPosition(rai.min(1) + y, 1);
                    for (int c = 0; c < channels; c++) {
                        if (rai.numDimensions() > 2) {
                            access.setPosition(rai.min(2) + c, 2);
                        }
                        double value = access.get().getRealDouble();
                        min = Math.min(min, value);
                        max = Math.max(max, value);
                    }
                }
            }
            if (!Double.isFinite(min) || !Double.isFinite(max)) {
                return new double[] {0.0, 1.0};
            }
            return new double[] {min, max};
        }
    }

    private static final class RenderGeometry {
        private final Rectangle screenRect;
        private final RenderRequest request;

        private RenderGeometry(Rectangle screenRect, RenderRequest request) {
            this.screenRect = screenRect;
            this.request = request;
        }
    }

    private static final class RenderRequest {
        private final long sourceVersion;
        private final Rectangle2D.Double sourceRect;
        private final int targetW;
        private final int targetH;

        private RenderRequest(long sourceVersion, Rectangle2D.Double sourceRect, int targetW, int targetH) {
            this.sourceVersion = sourceVersion;
            this.sourceRect = sourceRect;
            this.targetW = targetW;
            this.targetH = targetH;
        }

        /**
         * Returns whether equals.
         *
         * @param obj the obj.
         * @return true if equals; false otherwise.
         */
        @Override
        public boolean equals(Object obj) {
            if (!(obj instanceof RenderRequest)) {
                return false;
            }
            RenderRequest other = (RenderRequest) obj;
            return sourceVersion == other.sourceVersion
                    && targetW == other.targetW
                    && targetH == other.targetH
                    && Double.compare(sourceRect.x, other.sourceRect.x) == 0
                    && Double.compare(sourceRect.y, other.sourceRect.y) == 0
                    && Double.compare(sourceRect.width, other.sourceRect.width) == 0
                    && Double.compare(sourceRect.height, other.sourceRect.height) == 0;
        }

        /**
         * Returns the result of hash code.
         *
         * @return the resulting int.
         */
        @Override
        public int hashCode() {
            int result = Long.hashCode(sourceVersion);
            long bits = Double.doubleToLongBits(sourceRect.x);
            result = 31 * result + Long.hashCode(bits);
            bits = Double.doubleToLongBits(sourceRect.y);
            result = 31 * result + Long.hashCode(bits);
            bits = Double.doubleToLongBits(sourceRect.width);
            result = 31 * result + Long.hashCode(bits);
            bits = Double.doubleToLongBits(sourceRect.height);
            result = 31 * result + Long.hashCode(bits);
            result = 31 * result + targetW;
            result = 31 * result + targetH;
            return result;
        }
    }

    private static final class RenderResult {
        private final RenderRequest request;
        private final BufferedImage image;

        private RenderResult(RenderRequest request, BufferedImage image) {
            this.request = request;
            this.image = image;
        }
    }
}
