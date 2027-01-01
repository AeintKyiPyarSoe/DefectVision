package io.github.aeintkyipyarsoe.defectvision;

import android.content.ContentValues;
import android.content.Context;
import android.database.Cursor;
import android.database.sqlite.SQLiteDatabase;
import android.database.sqlite.SQLiteOpenHelper;
import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.UUID;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;
import org.opencv.core.Mat;
import org.opencv.core.MatOfByte;
import org.opencv.core.MatOfInt;
import org.opencv.core.Size;
import org.opencv.imgcodecs.Imgcodecs;
import org.opencv.imgproc.Imgproc;

/** Saved inspections: one folder of files each, plus an SQLite index. The same layout as store.py. */
final class Store extends SQLiteOpenHelper {
    private final File root;

    Store(Context context) {
        super(context, "inspections.db", null, 1);
        root = new File(context.getFilesDir(), "inspections");
    }

    @Override public void onConfigure(SQLiteDatabase db) { db.setForeignKeyConstraintsEnabled(true); }

    @Override public void onCreate(SQLiteDatabase db) {
        db.execSQL("CREATE TABLE inspections (id TEXT PRIMARY KEY, created TEXT NOT NULL, part TEXT NOT NULL, batch TEXT NOT NULL,"
                + " verdict TEXT NOT NULL, worst TEXT, score INTEGER NOT NULL, defects INTEGER NOT NULL)");
        db.execSQL("CREATE TABLE defects (inspection TEXT NOT NULL REFERENCES inspections(id) ON DELETE CASCADE, type TEXT NOT NULL, severity TEXT NOT NULL)");
        db.execSQL("CREATE INDEX by_created ON inspections(created)");
        db.execSQL("CREATE INDEX by_batch ON inspections(batch)");
        db.execSQL("CREATE INDEX by_inspection ON defects(inspection)");
    }

    @Override public void onUpgrade(SQLiteDatabase db, int from, int to) { }

    File file(String id, String name) { return new File(new File(root, id), name); }

    JSONObject save(JSONObject result, Mat bgr, String part, String batch, String filename) throws JSONException, IOException {
        Date now = new Date();
        String id = new SimpleDateFormat("yyyyMMdd-HHmmss-", Locale.ROOT).format(now) + UUID.randomUUID().toString().substring(0, 6);
        JSONArray defects = result.getJSONArray("defects");
        result.put("id", id).put("created", new SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ssXXX", Locale.ROOT).format(now)).put("part", part).put("batch", batch).put("filename", filename);
        if (!new File(root, id).mkdirs()) throw new IOException("The phone could not save the inspection.");
        try {
            write(id, "photo.jpg", bgr, 92);
            Mat overlay = Inspector.drawOverlay(bgr, defects);
            write(id, "overlay.jpg", overlay, 90);
            double k = Math.min(1, 160.0 / Math.max(bgr.rows(), bgr.cols()));
            Mat small = new Mat();
            Imgproc.resize(overlay, small, new Size(Math.max(1, Math.rint(bgr.cols() * k)), Math.max(1, Math.rint(bgr.rows() * k))), 0, 0, Imgproc.INTER_AREA);
            write(id, "small.jpg", small, 85);
            overlay.release();
            small.release();
            Files.write(file(id, "result.json").toPath(), result.toString(1).getBytes(StandardCharsets.UTF_8));
            SQLiteDatabase db = getWritableDatabase();
            db.beginTransaction();
            try {
                ContentValues v = new ContentValues();
                v.put("id", id); v.put("created", result.getString("created")); v.put("part", part); v.put("batch", batch);
                v.put("verdict", result.getString("verdict")); v.put("worst", result.isNull("worst") ? null : result.getString("worst"));
                v.put("score", result.getInt("max_score")); v.put("defects", defects.length());
                db.insertOrThrow("inspections", null, v);
                for (int i = 0; i < defects.length(); i++) {
                    v = new ContentValues();
                    v.put("inspection", id); v.put("type", defects.getJSONObject(i).getString("type")); v.put("severity", defects.getJSONObject(i).getString("severity"));
                    db.insertOrThrow("defects", null, v);
                }
                db.setTransactionSuccessful();
            } finally { db.endTransaction(); }
        } catch (IOException | RuntimeException e) {
            clear(id);  // no half-saved inspections
            throw e;
        }
        return result;
    }

    private void write(String id, String name, Mat picture, int quality) throws IOException {
        MatOfByte out = new MatOfByte();
        Imgcodecs.imencode(".jpg", picture, out, new MatOfInt(Imgcodecs.IMWRITE_JPEG_QUALITY, quality));
        Files.write(file(id, name).toPath(), out.toArray());
        out.release();
    }

    private boolean known(String id) {
        try (Cursor c = getReadableDatabase().rawQuery("SELECT 1 FROM inspections WHERE id=?", new String[] {id})) { return c.moveToFirst(); }
    }

    /** Null when there is no such inspection. The id must be one this app gave out, so it can never be a path. */
    JSONObject load(String id) {
        if (!known(id)) return null;
        try { return new JSONObject(new String(Files.readAllBytes(file(id, "result.json").toPath()), StandardCharsets.UTF_8)); }
        catch (IOException | JSONException e) { return null; }
    }

    byte[] picture(String id, String kind) {
        if (!known(id) || !(kind.equals("photo") || kind.equals("overlay") || kind.equals("small"))) return null;
        try { return Files.readAllBytes(file(id, kind + ".jpg").toPath()); } catch (IOException e) { return null; }
    }

    boolean delete(String id) {
        if (getWritableDatabase().delete("inspections", "id=?", new String[] {id}) == 0) return false;
        clear(id);
        return true;
    }

    private void clear(String id) {
        File folder = new File(root, id);
        File[] files = folder.listFiles();
        if (files != null) for (File f : files) f.delete();
        folder.delete();
    }

    /** Newest first. A limit of -1 returns everything. */
    JSONObject listing(String verdict, String batch, String search, int limit, int offset) throws JSONException {
        StringBuilder where = new StringBuilder(" WHERE 1=1");
        List<String> args = new ArrayList<>();
        if (!verdict.isEmpty()) { where.append(" AND verdict=?"); args.add(verdict); }
        if (!batch.isEmpty()) { where.append(" AND batch=?"); args.add(batch); }
        if (!search.isEmpty()) { where.append(" AND (instr(lower(part), lower(?)) OR instr(lower(batch), lower(?)))"); args.add(search); args.add(search); }
        String[] a = args.toArray(new String[0]);
        JSONObject out = new JSONObject();
        try (Cursor c = getReadableDatabase().rawQuery("SELECT count(*) FROM inspections" + where, a)) { c.moveToFirst(); out.put("total", c.getInt(0)); }
        JSONArray items = new JSONArray();
        try (Cursor c = getReadableDatabase().rawQuery("SELECT id, created, part, batch, verdict, worst, score, defects FROM inspections" + where
                + " ORDER BY created DESC, rowid DESC LIMIT " + limit + " OFFSET " + offset, a)) {
            while (c.moveToNext()) items.put(new JSONObject().put("id", c.getString(0)).put("created", c.getString(1)).put("part", c.getString(2)).put("batch", c.getString(3))
                    .put("verdict", c.getString(4)).put("worst", c.isNull(5) ? JSONObject.NULL : c.getString(5)).put("score", c.getInt(6)).put("defects", c.getInt(7)));
        }
        return out.put("items", items);
    }

    JSONArray batches() {
        JSONArray out = new JSONArray();
        try (Cursor c = getReadableDatabase().rawQuery("SELECT batch FROM inspections WHERE batch<>'' GROUP BY batch ORDER BY max(created) DESC", null)) {
            while (c.moveToNext()) out.put(c.getString(0));
        }
        return out;
    }

    JSONObject stats(String batch) throws JSONException {
        String where = batch.isEmpty() ? "" : " WHERE i.batch=?";
        String[] a = batch.isEmpty() ? null : new String[] {batch};
        JSONObject out = new JSONObject().put("pass", 0).put("review", 0).put("fail", 0), types = new JSONObject();
        int total = 0;
        try (Cursor c = getReadableDatabase().rawQuery("SELECT verdict, count(*) FROM inspections i" + where + " GROUP BY verdict", a)) {
            while (c.moveToNext()) { out.put(c.getString(0), c.getInt(1)); total += c.getInt(1); }
        }
        for (String t : Rules.CLASSES) {
            JSONObject row = new JSONObject();
            for (String l : Rules.LEVELS) row.put(l, 0);
            types.put(t, row);
        }
        try (Cursor c = getReadableDatabase().rawQuery("SELECT d.type, d.severity, count(*) FROM defects d JOIN inspections i ON i.id=d.inspection" + where + " GROUP BY d.type, d.severity", a)) {
            while (c.moveToNext()) types.getJSONObject(c.getString(0)).put(c.getString(1), c.getInt(2));
        }
        return out.put("total", total).put("pass_rate", total > 0 ? Rules.round(100.0 * out.getInt("pass") / total, 1) : JSONObject.NULL).put("by_type", types);
    }

    private static String cell(Object value) {
        String s = String.valueOf(value);
        return s.matches("(?s).*[\",\r\n].*") ? '"' + s.replace("\"", "\"\"") + '"' : s;
    }

    /** Stop a spreadsheet treating a part number such as =1+1 as a formula. */
    private static String safe(String s) { return !s.isEmpty() && "=+-@\t\r".indexOf(s.charAt(0)) >= 0 ? "'" + s : s; }

    String csv(String batch) throws JSONException {
        StringBuilder out = new StringBuilder("\uFEFFinspection,date,part,batch,verdict,defect,type,severity,score,confidence,area_mm2,length_mm,width_mm,diameter_mm,x_mm,y_mm,location,needs_review\r\n");
        JSONArray items = listing("", batch, "", -1, 0).getJSONArray("items");
        for (int i = items.length() - 1; i >= 0; i--) {
            JSONObject r = load(items.getJSONObject(i).getString("id"));
            if (r == null) continue;
            String head = cell(r.get("id")) + "," + cell(r.get("created")) + "," + cell(safe(r.getString("part"))) + "," + cell(safe(r.getString("batch"))) + "," + r.getString("verdict");
            JSONArray defects = r.getJSONArray("defects");
            if (defects.length() == 0) out.append(head).append(",,,,,,,,,,,,,\r\n");
            for (int k = 0; k < defects.length(); k++) {
                JSONObject d = defects.getJSONObject(k), s = d.getJSONObject("sizes");
                out.append(head);
                for (Object v : new Object[] {d.get("id"), d.get("type"), d.get("severity"), d.get("score"), d.get("confidence"), s.get("area_mm2"), s.get("length_mm"),
                        s.get("width_mm"), s.get("diameter_mm"), d.get("x_mm"), d.get("y_mm"), d.get("location"), d.getBoolean("needs_review") ? "yes" : "no"}) out.append(',').append(cell(v));
                out.append("\r\n");
            }
        }
        return out.toString();
    }
}
