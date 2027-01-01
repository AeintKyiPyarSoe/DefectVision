package io.github.aeintkyipyarsoe.defectvision;

import static io.github.aeintkyipyarsoe.defectvision.Rules.CLASSES;
import static io.github.aeintkyipyarsoe.defectvision.Rules.round;

import ai.onnxruntime.OrtException;
import io.github.aeintkyipyarsoe.defectvision.Models.Box;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.MatOfPoint;
import org.opencv.core.Point;
import org.opencv.core.Rect;
import org.opencv.core.RotatedRect;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;

/** YOLO finds and names defects, the U-Net outlines them, OpenCV measures them, rules grade them. The Java twin of pipeline.py. */
final class Inspector {
    private final Models models;

    Inspector(Models models) { this.models = models; }

    private static final class Found {
        int type;
        double conf;
        String source, why = "";
        Shape mask, outlined;
    }

    static int[] windowStarts(int length, int tile, int overlap) {
        if (length <= tile) return new int[] {0};
        int n = Math.max(2, (int) Math.ceil((double) (length - overlap) / (tile - overlap)));
        int[] out = new int[n];
        for (int i = 0; i < n; i++) out[i] = (int) Math.rint((double) i * (length - tile) / (n - 1));
        return out;
    }

    static double workingScale(int longSide, double mm, JSONObject inf) throws JSONException {
        double want = Math.min(Math.min(mm / inf.getDouble("trained_mm_per_pixel"), inf.getDouble("max_enlarge")), inf.getDouble("max_side") / longSide);
        return want > 0.97 && want < 1.03 ? 1 : want;
    }

    /** Join boxes that mostly cover each other: the same defect seen in two windows, or under two names. */
    static List<Box> mergeBoxes(List<Box> in) {
        List<Box> boxes = new ArrayList<>(in);
        Collections.sort(boxes, (a, b) -> Double.compare(b.conf, a.conf));
        for (boolean changed = true; changed; ) {
            changed = false;
            List<Box> kept = new ArrayList<>();
            for (Box b : boxes) {
                boolean joined = false;
                for (Box k : kept) {
                    double inter = b.shared(k), ab = Math.max(1, b.area()), ak = Math.max(1, k.area());
                    boolean same = b.type == k.type && inter / Math.min(ab, ak) > 0.5, twin = b.type != k.type && inter / (ab + ak - inter) > 0.7;
                    if (same) { k.x0 = Math.min(b.x0, k.x0); k.y0 = Math.min(b.y0, k.y0); k.x1 = Math.max(b.x1, k.x1); k.y1 = Math.max(b.y1, k.y1); }
                    if (same || twin) { joined = changed = true; break; }
                }
                if (!joined) kept.add(b);
            }
            boxes = kept;
        }
        return boxes;
    }

    // ----- the two networks -----

    private List<Box> detect(Mat img, Mat padded, int[] ys, int[] xs, JSONObject inf) throws OrtException, JSONException {
        int t = inf.getInt("tile"), w = img.cols(), h = img.rows();
        double conf = inf.getDouble("detector_conf");
        List<Box> found = new ArrayList<>();
        for (int y : ys) for (int x : xs) collect(models.detect(padded.submat(new Rect(x, y, t, t)), conf, 0.5), x, y, w, h, found);
        if (ys.length * xs.length > 1) collect(models.detect(img, conf, 0.5), 0, 0, w, h, found);  // for defects longer than one window
        return mergeBoxes(found);
    }

    private static void collect(List<Box> boxes, int ox, int oy, int w, int h, List<Box> found) {
        for (Box b : boxes) {
            b.x0 = Math.max(0, b.x0 + ox); b.x1 = Math.min(w, b.x1 + ox); b.y0 = Math.max(0, b.y0 + oy); b.y1 = Math.min(h, b.y1 + oy);
            if (b.x1 - b.x0 >= 2 && b.y1 - b.y0 >= 2) found.add(b);
        }
    }

    /** What the U-Net says about every pixel: how sure it is of a defect, and of which type. */
    private static final class Map {
        float[] fg;
        byte[] kind;
    }

    private Map segment(Mat padded, int[] ys, int[] xs, int w, int h, JSONObject inf) throws OrtException, JSONException {
        int t = inf.getInt("tile"), edge = inf.getInt("overlap") / 2, layers = CLASSES.size() + 1;
        float[] ramp = new float[t * t];
        for (int j = 0; j < t; j++) for (int i = 0; i < t; i++)
            ramp[j * t + i] = (float) ((double) Math.min(Math.min(j + 1, t - j), edge) / edge * Math.min(Math.min(i + 1, t - i), edge) / edge);
        Mat weight = new Mat(t, t, CvType.CV_32F), norm = Mat.zeros(padded.size(), CvType.CV_32F), part = new Mat();
        weight.put(0, 0, ramp);
        Mat[] total = new Mat[layers];
        for (int c = 0; c < layers; c++) total[c] = Mat.zeros(padded.size(), CvType.CV_32F);
        for (int y : ys) for (int x : xs) {
            Rect at = new Rect(x, y, t, t);
            Mat p = models.segment(padded.submat(at));
            for (int c = 0; c < layers; c++) {
                Core.multiply(p.rowRange(c * t, (c + 1) * t), weight, part);
                Mat spot = total[c].submat(at);
                Core.add(spot, part, spot);
            }
            p.release();
            Mat spot = norm.submat(at);
            Core.add(spot, weight, spot);
        }
        Mat best = new Mat(), more = new Mat(), kind = Mat.zeros(padded.size(), CvType.CV_8U);
        for (int c = 0; c < layers; c++) {
            Core.divide(total[c], norm, total[c]);
            if (c == 1) total[1].copyTo(best);
            if (c > 1) {
                Core.compare(total[c], best, more, Core.CMP_GT);
                kind.setTo(new Scalar(c - 1), more);
                total[c].copyTo(best, more);
            }
            if (c > 0) total[c].release();
        }
        Map out = new Map();
        out.fg = new float[w * h];
        out.kind = new byte[w * h];
        total[0].submat(0, h, 0, w).clone().get(0, 0, out.fg);
        kind.submat(0, h, 0, w).clone().get(0, 0, out.kind);
        for (int i = 0; i < out.fg.length; i++) out.fg[i] = 1 - out.fg[i];
        for (Mat m : new Mat[] {total[0], best, more, kind, norm, weight, part}) m.release();
        return out;
    }

    // ----- joining them -----

    /** Best guess at a defect's shape from its box: a line corner to corner if thin, otherwise an oval. */
    private static Shape shapeFromBox(Box b, float[] fg, int w, int h) {
        int x0 = (int) Math.rint(b.x0), y0 = (int) Math.rint(b.y0), x1 = (int) Math.rint(b.x1), y1 = (int) Math.rint(b.y1);
        Mat m = Mat.zeros(h, w, CvType.CV_8U);
        try {
            if (b.type > 1) {
                Imgproc.ellipse(m, new RotatedRect(new Point((x0 + x1) / 2.0, (y0 + y1) / 2.0), new Size(Math.max(2, x1 - x0), Math.max(2, y1 - y0)), 0), new Scalar(1), -1);
                return cut(m, b);
            }
            Imgproc.line(m, new Point(x0, y0), new Point(x1, y1), new Scalar(1), 3);
            Shape down = cut(m, b);
            m.setTo(new Scalar(0));
            Imgproc.line(m, new Point(x0, y1), new Point(x1, y0), new Scalar(1), 3);
            Shape up = cut(m, b);
            return mean(up, fg, w) > mean(down, fg, w) ? up : down;  // the way the faint evidence runs
        } finally { m.release(); }
    }

    private static Shape cut(Mat m, Box b) {
        int x0 = Math.max(0, (int) b.x0 - 6), y0 = Math.max(0, (int) b.y0 - 6), x1 = Math.min(m.cols(), (int) b.x1 + 7), y1 = Math.min(m.rows(), (int) b.y1 + 7);
        Shape s = new Shape(x0, y0, x1 - x0, y1 - y0);
        m.submat(y0, y1, x0, x1).clone().get(0, 0, s.on);
        return s.trim();
    }

    private static double mean(Shape s, float[] fg, int w) {
        double sum = 0;
        for (int i = 0; i < s.on.length; i++) if (s.on[i] != 0) sum += fg[(s.y + i / s.w) * w + s.x + i % s.w];
        return sum / s.count();
    }

    private static List<Found> combine(List<Box> boxes, Map map, int w, int h, JSONObject inf) throws JSONException {
        double level = inf.getDouble("mask_threshold"), share = inf.getDouble("min_outline_share"), reviewConf = inf.getDouble("review_conf");
        boolean[] used = new boolean[w * h];
        List<Found> out = new ArrayList<>();
        for (Box b : boxes) {
            int x0 = Math.max(0, (int) b.x0 - 4), y0 = Math.max(0, (int) b.y0 - 4), x1 = Math.min(w, (int) Math.ceil(b.x1) + 4), y1 = Math.min(h, (int) Math.ceil(b.y1) + 4);
            Shape inside = new Shape(x0, y0, x1 - x0, y1 - y0), same = new Shape(x0, y0, x1 - x0, y1 - y0);
            for (int j = y0; j < y1; j++) for (int i = x0; i < x1; i++) {
                int p = j * w + i, q = (j - y0) * inside.w + i - x0;
                if (map.fg[p] > level && !used[p]) { inside.on[q] = 1; if (map.kind[p] == b.type) same.on[q] = 1; }
            }
            Shape mask = same.count() >= 0.4 * Math.max(1, inside.count()) ? same.trim() : inside.trim();
            Found f = new Found();
            f.type = b.type;
            f.conf = b.conf;
            int size = mask == null ? 0 : mask.count();
            if (size < 8) {
                f.mask = shapeFromBox(b, map.fg, w, h);
                f.source = "yolo";
                f.why = "The outline model did not see it, so its size is estimated from the box.";
            } else {
                f.source = "both";
                boolean partly = Math.hypot(mask.w, mask.h) / Math.max(1, Math.hypot(b.x1 - b.x0, b.y1 - b.y0)) < share;
                if (partly) f.why = "Only part of it was outlined, so its size is estimated from the box.";
                int[] votes = new int[CLASSES.size()];
                for (int i = 0; i < mask.on.length; i++) if (mask.on[i] != 0) {
                    int p = (mask.y + i / mask.w) * w + mask.x + i % mask.w;
                    votes[map.kind[p]]++;
                    used[p] = true;
                }
                int top = 0;
                for (int c = 1; c < votes.length; c++) if (votes[c] > votes[top]) top = c;
                if (!partly && top != b.type && votes[top] > 0.6 * size) f.why = "The two models disagree: " + CLASSES.get(b.type) + " or " + CLASSES.get(top) + ".";
                f.mask = mask;
                if (partly) {
                    if (b.conf >= reviewConf) f.outlined = mask;
                    f.mask = mask.join(shapeFromBox(b, map.fg, w, h));
                }
            }
            if (f.why.isEmpty() && b.conf < reviewConf) f.why = "Low confidence (" + (int) Math.rint(b.conf * 100) + "%).";
            out.add(f);
        }
        addMissed(boxes, map, used, w, h, inf, level, out);
        return out;
    }

    /** Anything the U-Net is sure about that YOLO missed goes to a person. */
    private static void addMissed(List<Box> boxes, Map map, boolean[] used, int w, int h, JSONObject inf, double level, List<Found> out) throws JSONException {
        byte[] flat = new byte[w * h];
        for (int i = 0; i < flat.length; i++) if (used[i]) flat[i] = 1;
        Mat m = new Mat(h, w, CvType.CV_8U), grown = new Mat(), labels = new Mat(), square = Mat.ones(15, 15, CvType.CV_8U);
        Mat round = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, new Size(15, 15));
        m.put(0, 0, flat);
        Imgproc.dilate(m, grown, square);
        byte[] covered = new byte[w * h];
        grown.get(0, 0, covered);
        for (Box b : boxes)
            for (int j = Math.max(0, (int) b.y0 - 4); j < Math.min(h, (int) b.y1 + 5); j++)
                Arrays.fill(covered, j * w + Math.max(0, (int) b.x0 - 4), j * w + Math.min(w, (int) b.x1 + 5), (byte) 1);
        int least = inf.getInt("segment_only_min_area");
        double sure = inf.getDouble("segment_only_conf");
        for (int c = 0; c < CLASSES.size(); c++) {
            boolean any = false;
            for (int i = 0; i < flat.length; i++) { flat[i] = (byte) (map.fg[i] > level && map.kind[i] == c && covered[i] == 0 ? 1 : 0); any |= flat[i] != 0; }
            if (!any) continue;
            m.put(0, 0, flat);
            Imgproc.dilate(m, grown, round);
            int n = Imgproc.connectedComponents(grown, labels);
            int[] lab = new int[w * h];
            labels.get(0, 0, lab);
            int[] count = new int[n], left = new int[n], top = new int[n], right = new int[n], bottom = new int[n];
            double[] sum = new double[n];
            Arrays.fill(left, w);
            Arrays.fill(top, h);
            for (int i = 0; i < flat.length; i++) if (flat[i] != 0) {
                int k = lab[i], x = i % w, y = i / w;
                count[k]++; sum[k] += map.fg[i];
                left[k] = Math.min(left[k], x); right[k] = Math.max(right[k], x); top[k] = Math.min(top[k], y); bottom[k] = Math.max(bottom[k], y);
            }
            for (int k = 1; k < n; k++) {
                if (count[k] < least || sum[k] / count[k] < sure) continue;
                Found f = new Found();
                f.type = c; f.conf = sum[k] / count[k]; f.source = "unet"; f.why = "Only the outline model found it.";
                f.mask = new Shape(left[k], top[k], right[k] - left[k] + 1, bottom[k] - top[k] + 1);
                for (int y = top[k]; y <= bottom[k]; y++) for (int x = left[k]; x <= right[k]; x++)
                    if (flat[y * w + x] != 0 && lab[y * w + x] == k) f.mask.on[(y - top[k]) * f.mask.w + x - left[k]] = 1;
                out.add(f);
            }
        }
        for (Mat q : new Mat[] {m, grown, labels, square, round}) q.release();
    }

    // ----- public -----

    /** `mmPerPixel` may be null: then the saved scale is used. */
    synchronized JSONObject inspect(Mat bgr, JSONObject cfg, Double mmPerPixel) throws OrtException, JSONException {
        long start = System.nanoTime();
        JSONObject inf = cfg.getJSONObject("inference");
        int height = bgr.rows(), width = bgr.cols();
        double mm = mmPerPixel != null ? mmPerPixel : cfg.getJSONObject("calibration").getDouble("mm_per_pixel");
        double scale = workingScale(Math.max(height, width), mm, inf);
        Mat img = bgr;
        if (scale != 1) {
            img = new Mat();
            Imgproc.resize(bgr, img, new Size(Math.max(1, Math.rint(width * scale)), Math.max(1, Math.rint(height * scale))), 0, 0,
                    scale < 1 ? Imgproc.INTER_AREA : Imgproc.INTER_CUBIC);
        }
        int w = img.cols(), h = img.rows(), t = inf.getInt("tile");
        Mat grayMat = new Mat();
        Imgproc.cvtColor(img, grayMat, Imgproc.COLOR_BGR2GRAY);
        byte[] gray = new byte[w * h];
        grayMat.get(0, 0, gray);
        JSONObject quality = Measure.checkQuality(grayMat, cfg.getJSONObject("quality"));
        grayMat.release();
        double off = mm / scale / inf.getDouble("trained_mm_per_pixel");
        if (!(off >= 0.67 && off <= 1.5)) {
            quality.put("ok", false).getJSONArray("warnings").put(scale < 1
                    ? "The photo covers too large an area for its scale. Photograph the part in sections."
                    : "The photo shows too little detail for its scale. Move the camera closer.");
        }
        int[] ys = windowStarts(h, t, inf.getInt("overlap")), xs = windowStarts(w, t, inf.getInt("overlap"));
        Mat padded = Models.pad(img, t, t);
        List<Box> boxes = detect(img, padded, ys, xs, inf);
        Map map = segment(padded, ys, xs, w, h, inf);
        padded.release();
        if (img != bgr) img.release();

        JSONObject limits = cfg.getJSONObject("severity");
        List<JSONObject> defects = new ArrayList<>();
        boolean[] any = new boolean[w * h];
        for (Found f : combine(boxes, map, w, h, inf)) {
            String type = CLASSES.get(f.type);
            JSONObject sizes = Measure.measure(f.mask, gray, w, h, mm / scale), graded = Rules.grade(type, sizes, limits);
            if (f.outlined != null && Rules.grade(type, Measure.measure(f.outlined, gray, w, h, mm / scale), limits).getString("severity").equals(graded.getString("severity")))
                f.why = "";  // the exact size makes no difference, e.g. any crack is severe
            Shape s = f.mask;
            double cx = 0, cy = 0;
            for (int i = 0; i < s.on.length; i++) if (s.on[i] != 0) { int x = s.x + i % s.w, y = s.y + i / s.w; cx += x; cy += y; any[y * w + x] = true; }
            int n = s.count();
            cx /= n;
            cy /= n;
            defects.add(new JSONObject().put("type", type).put("confidence", round(f.conf, 3)).put("source", f.source)
                    .put("needs_review", !f.why.isEmpty()).put("review_reason", f.why)
                    .put("severity", graded.get("severity")).put("score", graded.get("score")).put("reason", graded.get("reason")).put("sizes", sizes)
                    .put("box", new JSONArray().put((int) (s.x / scale)).put((int) (s.y / scale)).put((int) Math.ceil((s.x + s.w) / scale)).put((int) Math.ceil((s.y + s.h) / scale)))
                    .put("location", Measure.placeName(cx / w, cy / h)).put("x_mm", round(cx / scale * mm, 1)).put("y_mm", round(cy / scale * mm, 1))
                    .put("polygons", Measure.polygons(s, 1 / scale)));
        }
        Collections.sort(defects, (a, b) -> a.optInt("score") != b.optInt("score") ? b.optInt("score") - a.optInt("score")
                : Double.compare(b.optDouble("confidence"), a.optDouble("confidence")));
        for (int i = 0; i < defects.size(); i++) defects.get(i).put("id", i + 1);
        int covered = 0;
        for (boolean b : any) if (b) covered++;
        JSONObject out = new JSONObject().put("width", width).put("height", height).put("mm_per_pixel", mm).put("quality", quality).put("defects", new JSONArray(defects));
        Rules.decide(defects, quality, cfg, out);
        return out.put("defect_area_pct", round(100.0 * covered / any.length, 3)).put("seconds", round((System.nanoTime() - start) / 1e9, 2));
    }

    /** The photo with outlines, shaded shapes and numbers, for reports. */
    static Mat drawOverlay(Mat bgr, JSONArray defects) throws JSONException {
        Mat out = bgr.clone(), shade = bgr.clone();
        double unit = Math.max(1, Math.max(out.rows(), out.cols()) / 700.0);
        int pad = (int) (4 * unit), stroke = Math.max(1, (int) Math.rint(1.5 * unit));
        for (int i = 0; i < defects.length(); i++) {
            JSONArray polys = defects.getJSONObject(i).getJSONArray("polygons");
            for (int k = 0; k < polys.length(); k++) {
                Point[] p = new Point[polys.getJSONArray(k).length()];
                for (int q = 0; q < p.length; q++) p[q] = new Point(Math.rint(polys.getJSONArray(k).getJSONArray(q).getDouble(0)), Math.rint(polys.getJSONArray(k).getJSONArray(q).getDouble(1)));
                Imgproc.fillPoly(shade, Collections.singletonList(new MatOfPoint(p)), color(defects.getJSONObject(i)));
            }
        }
        Core.addWeighted(shade, 0.4, out, 0.6, 0, out);
        shade.release();
        for (int i = 0; i < defects.length(); i++) {
            JSONObject d = defects.getJSONObject(i);
            JSONArray b = d.getJSONArray("box");
            int x0 = Math.max(0, b.getInt(0) - pad), y0 = Math.max(0, b.getInt(1) - pad);
            int x1 = Math.min(out.cols() - 1, b.getInt(2) + pad), y1 = Math.min(out.rows() - 1, b.getInt(3) + pad);
            Imgproc.rectangle(out, new Point(x0, y0), new Point(x1, y1), color(d), Math.max(1, (int) Math.rint(1.6 * unit)), Imgproc.LINE_AA);
            String text = String.valueOf(d.getInt("id"));
            Size size = Imgproc.getTextSize(text, Imgproc.FONT_HERSHEY_SIMPLEX, 0.55 * unit, stroke, null);
            int top = y0 - size.height - 2 * pad >= 0 ? (int) (y0 - size.height - 2 * pad) : y0;
            Imgproc.rectangle(out, new Point(x0, top), new Point(x0 + size.width + 2 * pad, top + size.height + 2 * pad), color(d), -1);
            Imgproc.putText(out, text, new Point(x0 + pad, top + size.height + pad), Imgproc.FONT_HERSHEY_SIMPLEX, 0.55 * unit, new Scalar(255, 255, 255), stroke, Imgproc.LINE_AA);
        }
        return out;
    }

    private static Scalar color(JSONObject d) throws JSONException {
        switch (d.getString("severity")) {
            case "minor": return new Scalar(190, 140, 40);
            case "moderate": return new Scalar(20, 150, 235);
            case "severe": return new Scalar(30, 80, 225);
            default: return new Scalar(90, 20, 170);
        }
    }
}
