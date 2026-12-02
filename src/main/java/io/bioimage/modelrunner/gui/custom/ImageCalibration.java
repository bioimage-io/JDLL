package io.bioimage.modelrunner.gui.custom;

import java.util.Locale;

/** Measured pixel spacing in micrometres. Z may be unknown even when XY is calibrated. */
public final class ImageCalibration {
    public final double x, y, z;

    private ImageCalibration(double x, double y, double z) {
        this.x = x;
        this.y = y;
        this.z = z;
    }

    public static ImageCalibration measured(double x, double y, double z) {
        if (!Double.isFinite(x) || !Double.isFinite(y) || x <= 0 || y <= 0) return null;
        return new ImageCalibration(x, y, Double.isFinite(z) && z > 0 ? z : Double.NaN);
    }

    public String label(boolean volume) {
        String xy = x == y ? String.format(Locale.ROOT, "XY %.3g", x)
                : String.format(Locale.ROOT, "X %.3g, Y %.3g", x, y);
        String label = xy + " µm/px";
        return volume && Double.isFinite(z) ? label + String.format(Locale.ROOT," · Z %.3g µm/slice",z) : label;
    }
}
