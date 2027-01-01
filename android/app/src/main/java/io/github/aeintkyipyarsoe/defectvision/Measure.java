package io.github.aeintkyipyarsoe.defectvision;

import static io.github.aeintkyipyarsoe.defectvision.Rules.round;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.PriorityQueue;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.MatOfDouble;
import org.opencv.core.MatOfPoint;
import org.opencv.core.MatOfPoint2f;
import org.opencv.core.Point;
import org.opencv.core.RotatedRect;
import org.opencv.geometry.Geometry;
import org.opencv.imgproc.Imgproc;

/** Measurements and photo checks. Does exactly what measure.py does. */
final class Measure {
    // The thinning table of scikit-image (BSD-3-Clause, see THIRD_PARTY.md): 0 keep, 1 drop in the first half step, 2 in the second, 3 in both.
    private static final String THINNING =
            "0001001300311013000000002020303300000000300000000000000020003022"
            + "0000000000000000000000000000000020000000200020003000000030003020"
            + "0031001300000001000000000000000131000000000000002000000000000000"
            + "2313001300000001000000000000000023010001000000003301000022002000";
    private static final double DIAGONAL = 1.4142;

    private Measure() { }

    static JSONObject checkQuality(Mat gray, JSONObject cfg) throws JSONException {
        Mat edges = new Mat();
        Imgproc.Laplacian(gray, edges, CvType.CV_64F);
        MatOfDouble mean = new MatOfDouble(), spread = new MatOfDouble();
        Core.meanStdDev(edges, mean, spread);
        double sharp = spread.get(0, 0)[0] * spread.get(0, 0)[0], bright = Core.mean(gray).val[0];
        edges.release();
        byte[] px = new byte[(int) gray.total()];
        gray.get(0, 0, px);
        int lost = 0;
        for (byte b : px) if ((b & 255) <= 2 || (b & 255) >= 253) lost++;
        double clipped = (double) lost / px.length;
        List<String> warnings = new ArrayList<>();
        if (sharp < cfg.getDouble("min_sharpness")) warnings.add("The photo looks blurred. Check the focus.");
        if (bright < cfg.getDouble("min_brightness")) warnings.add("The photo is too dark. Add light or raise the exposure.");
        if (bright > cfg.getDouble("max_brightness")) warnings.add("The photo is too bright. Lower the exposure.");
        else if (clipped > cfg.getDouble("max_clipped")) warnings.add("Large areas are pure black or white, so defects there cannot be seen.");
        return new JSONObject().put("sharpness", round(sharp, 1)).put("brightness", round(bright, 1)).put("clipped", round(clipped, 3))
                .put("ok", warnings.isEmpty()).put("warnings", new JSONArray(warnings));
    }

    /** Thin a shape to lines one pixel wide, with an empty border of one pixel around it. */
    static Shape skeleton(Shape s) {
        Shape m = s.window(s.x - 1, s.y - 1, s.w + 2, s.h + 2);
        int w = m.w;
        byte[] on = m.on;
        int[] spots = new int[m.count()];
        int left = 0;
        for (int i = 0; i < on.length; i++) if (on[i] != 0) spots[left++] = i;
        int[] gone = new int[left];
        for (boolean changed = true; changed; ) {
            changed = false;
            for (int half = 1; half <= 2; half++) {
                int drops = 0, kept = 0;
                for (int k = 0; k < left; k++) {
                    int i = spots[k];
                    int code = on[i - w - 1] + 2 * on[i - w] + 4 * on[i - w + 1] + 8 * on[i + 1] + 16 * on[i + w + 1] + 32 * on[i + w]
                            + 64 * on[i + w - 1] + 128 * on[i - 1];
                    if (((THINNING.charAt(code) - '0') & half) != 0) gone[drops++] = i;
                    else spots[kept++] = i;
                }
                for (int k = 0; k < drops; k++) on[gone[k]] = 0;
                left = kept;
                changed |= drops > 0;
            }
        }
        return m;
    }

    /** Length in pixels of a thin shape, along its longest route (branches are left out). */
    static double pathLength(Shape s) {
        Shape skel = skeleton(s);
        int w = skel.w, n = 0;
        int[] index = new int[skel.on.length], at = new int[skel.count()];
        Arrays.fill(index, -1);
        for (int i = 0; i < index.length; i++) if (skel.on[i] != 0) { index[i] = n; at[n++] = i; }
        if (n < 2) return Math.max(s.w, s.h);
        int[] step = {-w - 1, -w, -w + 1, -1, 1, w - 1, w, w + 1};
        double total = 0;
        boolean[] seen = new boolean[n];
        for (int i = 0; i < n; i++) {
            if (seen[i]) continue;
            double[] far = farthest(i, index, at, step, seen);
            total += farthest((int) far[0], index, at, step, seen)[1] + 1;
        }
        return total;
    }

    private static double[] farthest(int start, int[] index, int[] at, int[] step, boolean[] seen) {
        double[] dist = new double[at.length];
        Arrays.fill(dist, Double.MAX_VALUE);
        PriorityQueue<double[]> heap = new PriorityQueue<>((a, b) -> Double.compare(a[0], b[0]));
        dist[start] = 0;
        heap.add(new double[] {0, start});
        int end = start;
        while (!heap.isEmpty()) {
            double[] top = heap.poll();
            int i = (int) top[1];
            if (top[0] > dist[i]) continue;
            seen[i] = true;
            if (dist[i] > dist[end]) end = i;
            for (int k = 0; k < 8; k++) {
                int j = index[at[i] + step[k]];
                if (j < 0) continue;
                double d = top[0] + (k == 0 || k == 2 || k == 5 || k == 7 ? DIAGONAL : 1);
                if (d < dist[j]) { dist[j] = d; heap.add(new double[] {d, j}); }
            }
        }
        return new double[] {end, dist[end]};
    }

    static Mat mat(Shape s) {
        Mat m = new Mat(s.h, s.w, CvType.CV_8U);
        m.put(0, 0, s.on);
        return m;
    }

    /** Measure one defect. `s` is trimmed, `gray` is the whole photo, `mm` is millimetres per pixel. */
    static JSONObject measure(Shape s, byte[] gray, int width, int height, double mm) throws JSONException {
        int area = s.count();
        Point[] pts = new Point[area];
        for (int i = 0, n = 0; i < s.on.length; i++) if (s.on[i] != 0) pts[n++] = new Point(s.x + i % s.w, s.y + i / s.w);
        RotatedRect r = Geometry.minAreaRect(new MatOfPoint2f(pts));
        double rw = r.size.width, rh = r.size.height, angle = r.angle;
        double major = Math.max(rw, rh) + 1, minor = Math.min(rw, rh) + 1;
        if (rw < rh) angle += 90;
        double length = Math.max(pathLength(s), major);
        Mat m = mat(s), labels = new Mat();
        int pieces = Imgproc.connectedComponents(m, labels) - 1;
        m.release();
        labels.release();

        int x0 = Math.max(0, s.x - 12), y0 = Math.max(0, s.y - 12), x1 = Math.min(width, s.x + s.w + 12), y1 = Math.min(height, s.y + s.h + 12);
        Shape win = s.window(x0, y0, x1 - x0, y1 - y0);
        byte[] wide = grow(win, 15), near = grow(win, 5);
        double in = 0, out = 0;
        int around = 0;
        for (int i = 0; i < win.on.length; i++) {
            int g = gray[(y0 + i / win.w) * width + x0 + i % win.w] & 255;
            if (win.on[i] != 0) in += g;
            if (wide[i] != 0 && near[i] == 0) { out += g; around++; }
        }
        double contrast = around > 0 ? Math.abs(in / area - out / around) : 0;
        return new JSONObject().put("area_mm2", round(area * mm * mm, 3)).put("length_mm", round(length * mm, 2))
                .put("width_mm", round(area / Math.max(length, 1) * mm, 2)).put("diameter_mm", round(major * mm, 2)).put("minor_mm", round(minor * mm, 2))
                .put("angle_deg", round(((angle % 180) + 180) % 180, 0)).put("pieces", pieces).put("contrast", round(contrast, 1));
    }

    private static byte[] grow(Shape s, int size) {
        Mat m = mat(s), out = new Mat(), square = Mat.ones(size, size, CvType.CV_8U);
        Imgproc.dilate(m, out, square);
        byte[] b = new byte[s.on.length];
        out.get(0, 0, b);
        m.release();
        out.release();
        return b;
    }

    /** Outlines as [[x, y], ...] lists in photo pixels, for drawing. */
    static JSONArray polygons(Shape s, double scale) throws JSONException {
        List<MatOfPoint> contours = new ArrayList<>();
        Mat m = mat(s), order = new Mat();
        Imgproc.findContours(m, contours, order, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_NONE, new Point(s.x, s.y));
        m.release();
        order.release();
        JSONArray out = new JSONArray();
        for (MatOfPoint c : contours) {
            MatOfPoint2f simple = new MatOfPoint2f();
            Geometry.approxPolyDP(new MatOfPoint2f(c.toArray()), simple, 0.6, true);
            Point[] p = simple.toArray();
            if (p.length < 3) continue;
            JSONArray poly = new JSONArray();
            for (Point q : p) poly.put(new JSONArray().put(round(q.x * scale, 1)).put(round(q.y * scale, 1)));
            out.put(poly);
        }
        return out;
    }

    static String placeName(double cx, double cy) {
        String row = cy < 1 / 3.0 ? "upper" : cy > 2 / 3.0 ? "lower" : "middle", col = cx < 1 / 3.0 ? "left" : cx > 2 / 3.0 ? "right" : "centre";
        return row.equals("middle") && col.equals("centre") ? "centre" : row + " " + col;
    }
}
