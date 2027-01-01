package io.github.aeintkyipyarsoe.defectvision;

import ai.onnxruntime.OnnxJavaType;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Rect;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;

/** Runs the two exported networks. The same steps as engine.py. */
final class Models {
    static final int WINDOW = 512;
    private final OrtSession detector, segmenter;

    /** A box around a possible defect. */
    static final class Box {
        final int type;
        final double conf;
        double x0, y0, x1, y1;

        Box(int type, double conf, double x0, double y0, double x1, double y1) {
            this.type = type; this.conf = conf; this.x0 = x0; this.y0 = y0; this.x1 = x1; this.y1 = y1;
        }

        double area() { return (x1 - x0) * (y1 - y0); }

        double shared(Box o) {
            return Math.max(0, Math.min(x1, o.x1) - Math.max(x0, o.x0)) * Math.max(0, Math.min(y1, o.y1) - Math.max(y0, o.y0));
        }
    }

    Models(byte[] yolo, byte[] unet) throws OrtException {
        detector = session(yolo);
        segmenter = session(unet);
    }

    private static OrtSession session(byte[] model) throws OrtException {
        OrtSession s = OrtEnvironment.getEnvironment().createSession(model, new OrtSession.SessionOptions());
        String classes = s.getMetadata().getCustomMetadata().get("classes");
        if (!String.join(",", Rules.CLASSES).equals(classes)) throw new IllegalStateException("The model was trained for other defect types: " + classes);
        return s;
    }

    /** `window` is a 512 x 512 BGR picture. */
    private static float[] run(OrtSession session, Mat window) throws OrtException {
        byte[] px = new byte[WINDOW * WINDOW * 3];
        (window.isContinuous() ? window : window.clone()).get(0, 0, px);
        ByteBuffer in = ByteBuffer.allocateDirect(px.length).order(ByteOrder.nativeOrder());
        in.put(px).rewind();
        try (OnnxTensor t = OnnxTensor.createTensor(OrtEnvironment.getEnvironment(), in, new long[] {WINDOW, WINDOW, 3}, OnnxJavaType.UINT8);
             OrtSession.Result out = session.run(Collections.singletonMap("window", t))) {
            FloatBuffer f = ((OnnxTensor) out.get(0)).getFloatBuffer();
            float[] v = new float[f.remaining()];
            f.get(v);
            return v;
        }
    }

    /** Boxes in the pixels of `view`, which may have any size. */
    List<Box> detect(Mat view, double conf, double iou) throws OrtException {
        int h = view.rows(), w = view.cols();
        double k = Math.min((double) WINDOW / h, (double) WINDOW / w);
        int nh = Math.min(WINDOW, Math.max(1, (int) Math.rint(h * k))), nw = Math.min(WINDOW, Math.max(1, (int) Math.rint(w * k)));
        int top = (WINDOW - nh) / 2, left = (WINDOW - nw) / 2;
        Mat window = new Mat(WINDOW, WINDOW, CvType.CV_8UC3, new Scalar(114, 114, 114));
        Mat spot = window.submat(new Rect(left, top, nw, nh));
        if (nh == h && nw == w) view.copyTo(spot);
        else Imgproc.resize(view, spot, new Size(nw, nh), 0, 0, Imgproc.INTER_LINEAR);
        List<Box> out = keepBest(run(detector, window), conf, iou);
        window.release();
        for (Box b : out) { b.x0 = (b.x0 - left) / k; b.x1 = (b.x1 - left) / k; b.y0 = (b.y0 - top) / k; b.y1 = (b.y1 - top) / k; }
        return out;
    }

    static List<Box> keepBest(float[] rows, double conf, double iou) {
        List<Box> all = new ArrayList<>(), out = new ArrayList<>();
        int wide = 4 + Rules.CLASSES.size();
        for (int r = 0; r < rows.length; r += wide) {
            int best = 0;
            for (int c = 1; c < wide - 4; c++) if (rows[r + 4 + c] > rows[r + 4 + best]) best = c;
            float p = rows[r + 4 + best], hw = rows[r + 2] / 2, hh = rows[r + 3] / 2;
            if (p > conf) all.add(new Box(best, p, rows[r] - hw, rows[r + 1] - hh, rows[r] + hw, rows[r + 1] + hh));
        }
        Collections.sort(all, (a, b) -> Double.compare(b.conf, a.conf));
        for (Box b : all) {
            boolean free = true;
            for (Box k : out) {
                double shared = b.shared(k);
                if (k.type == b.type && shared > iou * (k.area() + b.area() - shared)) { free = false; break; }
            }
            if (free) out.add(b);
        }
        return out;
    }

    /** Probabilities for one 512 x 512 window: background first, then one layer per type, as rows under each other. */
    Mat segment(Mat window) throws OrtException {
        Mat m = new Mat((Rules.CLASSES.size() + 1) * WINDOW, WINDOW, CvType.CV_32F);
        m.put(0, 0, run(segmenter, window));
        return m;
    }

    static Mat pad(Mat img, int h, int w) {
        Mat out = new Mat();
        Core.copyMakeBorder(img, out, 0, Math.max(0, h - img.rows()), 0, Math.max(0, w - img.cols()), Core.BORDER_REPLICATE);
        return out;
    }
}
