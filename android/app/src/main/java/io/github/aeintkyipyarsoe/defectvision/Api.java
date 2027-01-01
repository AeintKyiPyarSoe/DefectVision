package io.github.aeintkyipyarsoe.defectvision;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.ColorSpace;
import android.graphics.ImageDecoder;
import android.net.Uri;
import android.util.AtomicFile;
import android.util.Base64;
import android.util.Log;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.List;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;
import org.opencv.android.OpenCVLoader;
import org.opencv.android.Utils;
import org.opencv.core.Mat;
import org.opencv.imgproc.Imgproc;

/** Answers the page's requests inside the app, with the same addresses and answers as server.py. Nothing here uses the internet. */
final class Api {
    static final String TAG = "DefectVision";
    private static final int MAX_BYTES = 30 * 1024 * 1024, MAX_PIXELS = 60_000_000;

    static final class Reply {
        final int status;
        final String type, filename;
        final byte[] body;

        Reply(int status, String type, byte[] body, String filename) { this.status = status; this.type = type; this.body = body; this.filename = filename; }

        static Reply json(Object o) { return new Reply(200, "application/json", o.toString().getBytes(StandardCharsets.UTF_8), null); }
    }

    /** A problem to tell the person about. */
    static final class Problem extends Exception {
        final int status;
        Problem(int status, String message) { super(message); this.status = status; }
    }

    private final Context context;
    private final Store store;
    private final JSONObject defaults;
    private final AtomicFile settings;
    private Inspector inspector;
    private String problem;

    Api(Context context) throws IOException, JSONException {
        this.context = context.getApplicationContext();
        store = new Store(this.context);
        settings = new AtomicFile(new File(this.context.getFilesDir(), "settings.json"));
        defaults = new JSONObject(new String(asset("config.json"), StandardCharsets.UTF_8));
    }

    byte[] asset(String name) throws IOException {
        try (InputStream in = context.getAssets().open(name)) {
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            byte[] part = new byte[1 << 16];
            for (int n; (n = in.read(part)) > 0; ) out.write(part, 0, n);
            return out.toByteArray();
        }
    }

    /** The models are loaded by the first request that needs them. */
    private synchronized Inspector inspector() {
        if (inspector == null && problem == null) {
            try {
                if (!OpenCVLoader.initLocal()) throw new IllegalStateException("OpenCV did not load");
                inspector = new Inspector(new Models(asset("models/yolo_defects.onnx"), asset("models/unet_defects.onnx")));
            } catch (Exception | LinkageError e) {
                Log.e(TAG, "models", e);
                problem = "The models could not be loaded on this phone. " + e.getMessage();
            }
        }
        return inspector;
    }

    private String notice() throws JSONException { return defaults.getJSONObject("models").optString("notice"); }

    private String version() throws JSONException { return defaults.getString("version"); }

    private JSONObject config() throws JSONException, Problem {
        if (!settings.getBaseFile().exists()) return Rules.merge(defaults, null);
        try { return Rules.merge(defaults, new JSONObject(new String(settings.readFully(), StandardCharsets.UTF_8))); }
        catch (IOException | JSONException | IllegalArgumentException e) {
            // Quietly grading with the example limits would be worse than stopping.
            throw new Problem(503, "Your saved limits cannot be read. Restore the example values on the Limits page, then set yours again.");
        }
    }

    Reply handle(String method, Uri url, String body) {
        try {
            return answer(method, url, body == null ? "" : body);
        } catch (Problem e) {
            return error(e.status, e.getMessage());
        } catch (IllegalArgumentException e) {
            return error(422, e.getMessage());
        } catch (OutOfMemoryError e) {
            return error(507, "The photo is too large for this phone's memory. Crop it or save it smaller.");
        } catch (Exception e) {
            Log.e(TAG, method + " " + url.getPath(), e);
            return error(500, "Something went wrong: " + e.getMessage());
        }
    }

    private static Reply error(int status, String message) {
        try { return new Reply(status, "application/json", new JSONObject().put("detail", message).toString().getBytes(StandardCharsets.UTF_8), null); }
        catch (JSONException e) { throw new IllegalStateException(e); }
    }

    private static String ask(Uri url, String name) { String v = url.getQueryParameter(name); return v == null ? "" : v; }

    private static int number(Uri url, String name, int other) {
        try { return Integer.parseInt(ask(url, name)); } catch (NumberFormatException e) { return other; }
    }

    private Reply answer(String method, Uri url, String body) throws Exception {
        List<String> path = url.getPathSegments();
        if (path.isEmpty() || !path.get(0).equals("api")) return page(path.isEmpty() ? "index.html" : String.join("/", path));
        String route = method + " " + (path.size() > 1 ? path.get(1) : "");
        switch (route) {
            case "GET status": {
                inspector();
                return Reply.json(new JSONObject().put("ready", inspector != null).put("problem", problem == null ? JSONObject.NULL : problem).put("version", version())
                        .put("notice", notice()).put("source", defaults.getString("source")).put("licences", true).put("samples", new JSONArray(context.getAssets().list("samples"))));
            }
            case "GET settings": return Reply.json(Rules.editable(config()));
            case "PUT settings": save(Rules.validate(new JSONObject(body), config())); return Reply.json(Rules.editable(config()));
            case "DELETE settings": settings.delete(); return Reply.json(Rules.editable(config()));
            case "POST inspect": return Reply.json(inspect(new JSONObject(body)));
            case "GET batches": return Reply.json(store.batches());
            case "GET stats": return Reply.json(store.stats(ask(url, "batch")));
            case "GET export.csv": return new Reply(200, "text/csv", store.csv(ask(url, "batch")).getBytes(StandardCharsets.UTF_8), "inspections.csv");
            case "GET batch.pdf": {
                if (store.stats(ask(url, "batch")).getInt("total") == 0) throw new Problem(404, "There are no inspections to report.");
                return new Reply(200, "application/pdf", Report.batch(store, ask(url, "batch"), version(), notice()), "batch-report.pdf");
            }
            case "GET inspections":
                if (path.size() == 2) return Reply.json(store.listing(ask(url, "verdict"), ask(url, "batch"), ask(url, "search"),
                        Math.min(Math.max(number(url, "limit", 50), 1), 200), Math.max(number(url, "offset", 0), 0)));
                return inspection(path);
            case "DELETE inspections":
                if (path.size() != 3 || !store.delete(path.get(2))) throw new Problem(404, "No inspection with this number.");
                return Reply.json(new JSONObject().put("deleted", path.get(2)));
            default: throw new Problem(404, "Not found.");
        }
    }

    private Reply inspection(List<String> path) throws Exception {
        String id = path.get(2), file = path.size() > 3 ? path.get(3) : "";
        if (file.endsWith(".jpg")) {
            byte[] picture = store.picture(id, file.substring(0, file.length() - 4));
            if (picture == null) throw new Problem(404, "No such picture.");
            return new Reply(200, "image/jpeg", picture, null);
        }
        JSONObject r = store.load(id);
        if (r == null) throw new Problem(404, "No inspection with this number.");
        switch (file) {
            case "": return Reply.json(r);
            case "report.json": return new Reply(200, "application/json", r.toString(1).getBytes(StandardCharsets.UTF_8), "inspection-" + id + ".json");
            case "report.pdf": return new Reply(200, "application/pdf", Report.part(store, r, version(), notice()), "inspection-" + id + ".pdf");
            default: throw new Problem(404, "Not found.");
        }
    }

    private Reply page(String name) throws Problem {
        String type = name.endsWith(".html") ? "text/html" : name.endsWith(".js") ? "text/javascript" : name.endsWith(".css") ? "text/css"
                : name.endsWith(".jpg") ? "image/jpeg" : name.endsWith(".txt") ? "text/plain" : null;
        if (type == null || name.contains("..")) throw new Problem(404, "Not found.");
        try { return new Reply(200, type, asset(name.startsWith("samples/") ? name : "web/" + name), null); }
        catch (IOException e) { throw new Problem(404, "Not found."); }
    }

    private void save(JSONObject clean) throws IOException {
        FileOutputStream out = settings.startWrite();
        try { out.write(clean.toString().getBytes(StandardCharsets.UTF_8)); settings.finishWrite(out); }
        catch (IOException e) { settings.failWrite(out); throw e; }
    }

    private JSONObject inspect(JSONObject in) throws Exception {
        Inspector i = inspector();
        if (i == null) throw new Problem(503, problem);
        Double mm = null;
        if (!in.optString("mm_per_pixel").isEmpty()) {
            mm = in.getDouble("mm_per_pixel");
            if (!(mm >= 0.0001 && mm <= 100)) throw new Problem(422, "Scale must be between 0.0001 and 100 mm per pixel.");
        }
        JSONObject cfg = config();
        String name = cut(in.optString("name", "photo"), 120), part = cut(in.optString("part").trim(), 80), batch = cut(in.optString("batch").trim(), 80);
        byte[] data = Base64.decode(in.getString("photo"), Base64.DEFAULT);
        in.remove("photo");
        Mat photo = decode(data);
        try { return store.save(i.inspect(photo, cfg, mm), photo, part.isEmpty() ? cut(name.replaceFirst("\\.[^.]+$", ""), 80) : part, batch, name); }
        finally { photo.release(); }
    }

    private static String cut(String s, int most) { return s.length() > most ? s.substring(0, most) : s; }

    /** Opened by Android itself, which also reads HEIC and turns the photo the right way up. */
    static Mat decode(byte[] data) throws Problem {
        if (data.length == 0) throw new Problem(400, "The file is empty.");
        if (data.length > MAX_BYTES) throw new Problem(413, "The photo is over 30 MB.");
        String[] refused = {null};
        Bitmap picture;
        try {
            picture = ImageDecoder.decodeBitmap(ImageDecoder.createSource(ByteBuffer.wrap(data)), (decoder, info, source) -> {
                long w = info.getSize().getWidth(), h = info.getSize().getHeight();
                if (w * h > MAX_PIXELS) { refused[0] = "The photo is over 60 megapixels. Crop it or save it smaller."; decoder.setTargetSize(1, 1); }
                else if (Math.min(w, h) < 32) refused[0] = "The photo is too small. It must be at least 32 pixels on each side.";
                decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE);
                decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB));
            });
        } catch (IOException e) { throw new Problem(415, "This file is not a photo the app can read. Use JPG, PNG, WebP, BMP or HEIC."); }
        if (refused[0] != null) throw new Problem(refused[0].contains("small.") ? 400 : 413, refused[0]);
        Mat rgba = new Mat(), bgr = new Mat();
        if (picture.getConfig() != Bitmap.Config.ARGB_8888) picture = picture.copy(Bitmap.Config.ARGB_8888, false);
        Utils.bitmapToMat(picture, rgba);
        picture.recycle();
        Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR);
        rgba.release();
        return bgr;
    }
}
