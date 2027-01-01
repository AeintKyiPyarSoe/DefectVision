package io.github.aeintkyipyarsoe.defectvision;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Rect;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.graphics.pdf.PdfDocument;
import android.text.Layout;
import android.text.StaticLayout;
import android.text.TextPaint;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Date;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/** PDF inspection reports for one part or a whole batch, with the same contents as report.py. */
final class Report {
    private static final int WIDE = 595, HIGH = 842, EDGE = 51, SPAN = WIDE - 2 * EDGE, END = HIGH - 56;
    private static final int INK = 0xff17212b, MUTED = 0xff5a6875, LINE = 0xffcfd6dc, PALE = 0xfff2f4f6, AMBER = 0xffa86200;

    private final PdfDocument pdf = new PdfDocument();
    private final Store store;
    private final String version, notice;
    private PdfDocument.Page page;
    private Canvas canvas;
    private float y;
    private List<List<Object>> heads;  // of the table being drawn, repeated when it goes on to another page

    private Report(Store store, String version, String notice) {
        this.store = store;
        this.version = version;
        this.notice = notice;
        turn();
    }

    // ----- drawing -----

    private void turn() {
        if (page != null) pdf.finishPage(page);
        int number = pdf.getPages().size() + 1;
        page = pdf.startPage(new PdfDocument.PageInfo.Builder(WIDE, HIGH, number).create());
        canvas = page.getCanvas();
        y = 42;
        TextPaint p = ink(7.5f, MUTED, false);
        canvas.drawText("DefectVision " + version + "  |  generated " + new SimpleDateFormat("dd MMM yyyy HH:mm", Locale.ENGLISH).format(new Date()), EDGE, HIGH - 28, p);
        String right = "Page " + number;
        canvas.drawText(right, WIDE - EDGE - p.measureText(right), HIGH - 28, p);
    }

    private void need(float height) { if (y + height > END) turn(); }

    private static TextPaint ink(float size, int color, boolean bold) {
        TextPaint p = new TextPaint(Paint.ANTI_ALIAS_FLAG | Paint.LINEAR_TEXT_FLAG | Paint.SUBPIXEL_TEXT_FLAG);
        p.setTextSize(size);
        p.setColor(color);
        if (bold) p.setTypeface(Typeface.DEFAULT_BOLD);
        return p;
    }

    /** A cell of text. */
    private static final class Text {
        final String text;
        final TextPaint paint;
        Text(String text, float size, int color, boolean bold) { this.text = text; paint = ink(size, color, bold); }
        StaticLayout in(float width) { return StaticLayout.Builder.obtain(text, 0, text.length(), paint, Math.max(1, (int) width)).setLineSpacing(0, 1.08f).setBreakStrategy(Layout.BREAK_STRATEGY_SIMPLE).build(); }
    }

    private static Text body(String s) { return new Text(s, 9, INK, false); }
    private static Text small(String s) { return new Text(s, 8, MUTED, false); }

    private void at(StaticLayout text, float x, float top) {
        canvas.save();
        canvas.translate(x, top);
        text.draw(canvas);
        canvas.restore();
    }

    private void write(Text t) {
        StaticLayout s = t.in(SPAN);
        need(s.getHeight());
        at(s, EDGE, y);
        y += s.getHeight() + 2;
    }

    private void heading(String s) { need(60); y += 12; write(new Text(s, 12, INK, true)); y += 3; }

    private void line(float top, int color, float stroke) {
        Paint p = new Paint();
        p.setColor(color);
        p.setStrokeWidth(stroke);
        canvas.drawLine(EDGE, top, WIDE - EDGE, top, p);
    }

    private void box(float x, float top, float w, float h, int color) {
        Paint p = new Paint();
        p.setColor(color);
        canvas.drawRect(x, top, x + w, top + h, p);
    }

    /** One row of a table. Each cell is a list of Text and Bitmap, drawn under each other. */
    private void row(float[] shares, List<List<Object>> cells, boolean head) {
        float tall = 0;
        for (int c = 0; c < shares.length; c++) {
            float h = 9;
            for (Object o : cells.get(c)) h += o instanceof Text ? ((Text) o).in(shares[c] * SPAN - 10).getHeight() : fit((Bitmap) o, shares[c] * SPAN - 10, 56)[1];
            tall = Math.max(tall, h);
        }
        if (!head && y + tall > END) { turn(); row(shares, heads, true); }
        if (head) box(EDGE, y, SPAN, tall, PALE);
        float x = EDGE;
        for (int c = 0; c < shares.length; c++) {
            float top = y + 4;
            for (Object o : cells.get(c)) {
                if (o instanceof Text) { StaticLayout s = ((Text) o).in(shares[c] * SPAN - 10); at(s, x + 5, top); top += s.getHeight(); }
                else { float[] size = fit((Bitmap) o, shares[c] * SPAN - 10, 56); picture((Bitmap) o, x + 5, top, size); top += size[1]; }
            }
            x += shares[c] * SPAN;
        }
        y += tall;
        line(y, LINE, 0.5f);
    }

    private static List<Object> cell(Object... parts) {
        List<Object> out = new ArrayList<>();
        Collections.addAll(out, parts);
        return out;
    }

    private void head(float[] shares, String... names) {
        need(70);
        List<List<Object>> cells = new ArrayList<>();
        for (String n : names) cells.add(cell(new Text(n, 8, MUTED, true)));
        heads = cells;
        row(shares, cells, true);
    }

    private static float[] fit(Bitmap b, float w, float h) {
        float k = Math.min(w / b.getWidth(), h / b.getHeight());
        return new float[] {b.getWidth() * k, b.getHeight() * k};
    }

    private void picture(Bitmap b, float x, float top, float[] size) {
        canvas.drawBitmap(b, null, new RectF(x, top, x + size[0], top + size[1]), new Paint(Paint.FILTER_BITMAP_FLAG));
    }

    private void banner(String title, String under, String verdict) {
        float wide = verdict == null ? SPAN : SPAN - 130;
        StaticLayout a = new Text(title, 17, INK, true).in(wide), b = small(under).in(wide);
        at(a, EDGE, y);
        at(b, EDGE, y + a.getHeight() + 2);
        if (verdict != null) {
            int color = color(verdict);
            box(WIDE - EDGE - 119, y - 2, 119, 38, color);
            TextPaint p = ink(18, Color.WHITE, true);
            String word = verdict.toUpperCase(Locale.ROOT);
            canvas.drawText(word, WIDE - EDGE - 59.5f - p.measureText(word) / 2, y + 23.5f, p);
        }
        y += Math.max(38, a.getHeight() + b.getHeight() + 2) + 8;
    }

    private void facts(String... pairs) {
        line(y, INK, 0.8f);
        y += 4;
        float w = SPAN / 4f;
        for (int i = 0; i < pairs.length; i += 8) {
            float tall = 0;
            for (int k = i; k < Math.min(pairs.length, i + 8); k += 2) {
                StaticLayout a = small(pairs[k]).in(w - 8), b = new Text(pairs[k + 1].isEmpty() ? "-" : pairs[k + 1], 9.5f, INK, true).in(w - 8);
                float x = EDGE + (k - i) / 2f * w;
                at(a, x, y);
                at(b, x, y + a.getHeight());
                tall = Math.max(tall, a.getHeight() + b.getHeight());
            }
            y += tall + 6;
        }
        line(y, LINE, 0.5f);
        y += 7;
    }

    private static int color(String word) {
        switch (word) {
            case "pass": return 0xff1d7a4c;
            case "fail": return 0xffb3261e;
            case "minor": return 0xff28639a;
            case "severe": return 0xffc2410c;
            case "critical": return 0xff9d1458;
            default: return AMBER;
        }
    }

    private static Text level(String s) { return new Text(Rules.cap(s), 9, color(s), true); }

    private byte[] finish() throws IOException {
        if (!notice.isEmpty()) { y += 8; write(new Text(notice, 8, AMBER, true)); }
        pdf.finishPage(page);
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        pdf.writeTo(out);
        pdf.close();
        return out.toByteArray();
    }

    private static String when(String iso) {
        try { return new SimpleDateFormat("dd MMM yyyy HH:mm", Locale.ENGLISH).format(new SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ssXXX", Locale.ROOT).parse(iso)); }
        catch (java.text.ParseException e) { return iso; }
    }

    // ----- the reports -----

    static String summary(JSONObject r) throws JSONException {
        JSONArray defects = r.getJSONArray("defects");
        int n = defects.length();
        if (n == 0) return "No defects were found on this surface.";
        Map<String, Integer> tally = new LinkedHashMap<>();
        for (int i = 0; i < n; i++) { String t = defects.getJSONObject(i).getString("type"); tally.put(t, (tally.containsKey(t) ? tally.get(t) : 0) + 1); }
        List<Map.Entry<String, Integer>> order = new ArrayList<>(tally.entrySet());
        Collections.sort(order, (a, b) -> b.getValue() - a.getValue());
        StringBuilder kinds = new StringBuilder();
        for (Map.Entry<String, Integer> e : order) kinds.append(kinds.length() > 0 ? ", " : "").append(e.getValue()).append(' ').append(e.getKey());
        JSONObject top = defects.getJSONObject(0);
        return n + " defect" + (n > 1 ? "s" : "") + " found (" + kinds + "), covering " + Rules.num(r.getDouble("defect_area_pct")) + "% of the photo. The worst is a "
                + top.getString("severity") + " " + top.getString("type") + " at the " + top.getString("location") + ": " + top.getString("reason") + ".";
    }

    private static String size(JSONObject d) throws JSONException {
        JSONObject s = d.getJSONObject("sizes");
        switch (d.getString("type")) {
            case "scratch": case "crack": return Rules.num(s.getDouble("length_mm")) + " mm long\n" + Rules.num(s.getDouble("width_mm")) + " mm wide";
            case "porosity": return s.getInt("pieces") + (s.getInt("pieces") == 1 ? " spot" : " spots") + "\n" + Rules.num(s.getDouble("area_mm2")) + " mm² total";
            default: return Rules.num(s.getDouble("diameter_mm")) + " x " + Rules.num(s.getDouble("minor_mm")) + " mm\n" + Rules.num(s.getDouble("area_mm2")) + " mm²";
        }
    }

    /** A saved picture, no larger than a page needs. */
    private Bitmap open(String id, String kind, int most) {
        byte[] data = store.picture(id, kind);
        if (data == null) return null;
        BitmapFactory.Options o = new BitmapFactory.Options();
        o.inJustDecodeBounds = true;
        BitmapFactory.decodeByteArray(data, 0, data.length, o);
        for (o.inSampleSize = 1; Math.max(o.outWidth, o.outHeight) / o.inSampleSize > most; ) o.inSampleSize *= 2;
        o.inJustDecodeBounds = false;
        return BitmapFactory.decodeByteArray(data, 0, data.length, o);
    }

    static byte[] part(Store store, JSONObject r, String version, String notice) throws JSONException, IOException {
        Report p = new Report(store, version, notice);
        String id = r.getString("id");
        JSONArray defects = r.getJSONArray("defects"), reasons = r.getJSONArray("reasons");
        double mm = r.getDouble("mm_per_pixel");
        p.banner("Surface inspection report", "Inspection " + id, r.getString("verdict"));
        p.facts("Part", r.getString("part"), "Batch", r.getString("batch"), "Inspected", when(r.getString("created")), "Photo", r.getString("filename"),
                "Scale", Rules.num(mm) + " mm per pixel", "Area in view", Math.round(r.getInt("width") * mm) + " x " + Math.round(r.getInt("height") * mm) + " mm",
                "Defects", String.valueOf(defects.length()), "Photo check", r.getJSONObject("quality").getBoolean("ok") ? "Good" : "Problem found");
        p.write(new Text(summary(r), 10, INK, false));
        Bitmap overlay = p.open(id, "overlay", 2200);
        if (overlay != null) {
            float[] size = fit(overlay, SPAN, 297);
            p.y += 5;
            p.need(size[1]);
            p.picture(overlay, EDGE + (SPAN - size[0]) / 2, p.y, size);
            p.y += size[1];
            overlay.recycle();
        }
        p.heading("Why this result");
        for (int i = 0; i < reasons.length(); i++) p.write(body("- " + reasons.getString(i)));
        if (defects.length() > 0) {
            p.heading("Defects");
            float[] shares = {.055f, .165f, .21f, .11f, .155f, .18f, .125f};
            p.head(shares, "No.", "Close-up", "Defect", "Severity", "Size", "Position", "Confidence");
            Bitmap photo = p.open(id, "photo", 3200);
            Set<String> types = new LinkedHashSet<>();
            for (int i = 0; i < defects.length(); i++) {
                JSONObject d = defects.getJSONObject(i);
                types.add(d.getString("type"));
                List<Object> conf = cell(body(Math.round(d.getDouble("confidence") * 100) + "%"));
                if (d.getBoolean("needs_review")) conf.add(new Text(d.getString("review_reason"), 7, AMBER, false));
                List<List<Object>> row = new ArrayList<>();
                row.add(cell(body(String.valueOf(d.getInt("id")))));
                row.add(photo == null ? cell() : cell(crop(photo, d.getJSONArray("box"), (double) photo.getWidth() / r.getInt("width"))));
                row.add(cell(new Text(Rules.cap(d.getString("type")), 9, INK, true), new Text(d.getString("reason"), 7.5f, MUTED, false)));
                row.add(cell(level(d.getString("severity")), small(d.getInt("score") + " / 100")));
                row.add(cell(body(size(d))));
                row.add(cell(body(Rules.cap(d.getString("location"))), small("x " + Rules.num(d.getDouble("x_mm")) + ", y " + Rules.num(d.getDouble("y_mm")) + " mm")));
                row.add(conf);
                p.row(shares, row, false);
            }
            p.heading("Suggested next steps");
            for (String t : types) p.write(body(Rules.cap(t) + ": " + Rules.action(t)));
        }
        p.need(80);
        p.y += 44;
        float third = SPAN / 3f;
        String[] sign = {"Checked by", "Decision", "Date"};
        for (int i = 0; i < 3; i++) p.at(small(sign[i]).in(third), EDGE + i * third, p.y);
        p.y += 13;
        p.line(p.y, INK, 0.6f);
        p.y += 5;
        p.write(small("Sizes come from a flat photo. Depth is not measured. Positions are from the top left corner of the photo."));
        return p.finish();
    }

    private static Bitmap crop(Bitmap photo, JSONArray box, double k) throws JSONException {
        int x0 = (int) (box.getInt(0) * k), y0 = (int) (box.getInt(1) * k), x1 = (int) Math.ceil(box.getInt(2) * k), y1 = (int) Math.ceil(box.getInt(3) * k);
        int pad = Math.max((int) (12 * k), (int) (0.2 * Math.max(x1 - x0, y1 - y0)));
        Rect r = new Rect(Math.max(0, x0 - pad), Math.max(0, y0 - pad), Math.min(photo.getWidth(), x1 + pad), Math.min(photo.getHeight(), y1 + pad));
        return Bitmap.createBitmap(photo, r.left, r.top, Math.max(1, r.width()), Math.max(1, r.height()));
    }

    static byte[] batch(Store store, String batch, String version, String notice) throws JSONException, IOException {
        Report p = new Report(store, version, notice);
        JSONObject s = store.stats(batch), types = s.getJSONObject("by_type");
        JSONArray items = store.listing("", batch, "", -1, 0).getJSONArray("items");
        p.banner("Batch inspection report", batch.isEmpty() ? "All inspections" : "Batch " + batch, null);
        p.facts("Parts inspected", s.getString("total"), "Passed", s.getString("pass"), "To review", s.getString("review"), "Failed", s.getString("fail"),
                "Pass rate", Rules.num(s.getDouble("pass_rate")) + "%", "First", when(items.getJSONObject(items.length() - 1).getString("created")), "Last", when(items.getJSONObject(0).getString("created")));
        Map<String, Integer> sums = new LinkedHashMap<>();
        for (String t : Rules.CLASSES) { int n = 0; for (String l : Rules.LEVELS) n += types.getJSONObject(t).getInt(l); sums.put(t, n); }
        List<String> order = new ArrayList<>(Rules.CLASSES);
        Collections.sort(order, (a, b) -> sums.get(b) - sums.get(a));
        p.heading("Defects by type and severity");
        float[] shares = {.25f, .15f, .15f, .15f, .15f, .15f};
        p.head(shares, "Type", "Minor", "Moderate", "Severe", "Critical", "Total");
        for (String t : order) {
            List<List<Object>> row = new ArrayList<>();
            row.add(cell(body(Rules.cap(t))));
            for (String l : Rules.LEVELS) { int n = types.getJSONObject(t).getInt(l); row.add(cell(body(n > 0 ? String.valueOf(n) : "-"))); }
            row.add(cell(new Text(String.valueOf(sums.get(t)), 9, INK, true)));
            p.row(shares, row, false);
        }
        List<String> top = new ArrayList<>();
        for (String t : order) if (sums.get(t) > 0) top.add(t);
        Collections.sort(top, (a, b) -> {
            for (int l = 3; l >= 0; l--) { int d = types.optJSONObject(b).optInt(Rules.LEVELS.get(l)) - types.optJSONObject(a).optInt(Rules.LEVELS.get(l)); if (d != 0) return d; }
            return 0;
        });
        if (!top.isEmpty()) p.heading("Suggested next steps");
        for (String t : top.subList(0, Math.min(2, top.size()))) p.write(body(Rules.cap(t) + ": " + Rules.action(t)));
        p.heading("Parts");
        shares = new float[] {.2f, .2f, .12f, .11f, .13f, .24f};
        p.head(shares, "Part", "Inspected", "Result", "Defects", "Worst", "Inspection");
        for (int i = 0; i < items.length(); i++) {
            JSONObject it = items.getJSONObject(i);
            List<List<Object>> row = new ArrayList<>();
            row.add(cell(body(it.getString("part"))));
            row.add(cell(body(when(it.getString("created")))));
            row.add(cell(level(it.getString("verdict"))));
            row.add(cell(body(it.getString("defects"))));
            row.add(cell(it.isNull("worst") ? body("-") : level(it.getString("worst"))));
            row.add(cell(small(it.getString("id"))));
            p.row(shares, row, false);
        }
        return p.finish();
    }
}
