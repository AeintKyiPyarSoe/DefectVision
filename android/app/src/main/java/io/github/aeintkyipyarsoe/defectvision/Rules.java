package io.github.aeintkyipyarsoe.defectvision;

import java.math.BigDecimal;
import java.math.MathContext;
import java.math.RoundingMode;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Iterator;
import java.util.List;
import java.util.Locale;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/** Settings, severity grading and the pass / review / fail decision. The same rules as config.py and severity.py. */
final class Rules {
    static final List<String> CLASSES = Arrays.asList("scratch", "crack", "dent", "porosity", "inclusion", "corrosion");
    static final List<String> LEVELS = Arrays.asList("minor", "moderate", "severe", "critical");
    private static final String[] EDITABLE = {"calibration", "severity", "verdict"};

    private Rules() { }

    static String action(String kind) {
        switch (kind) {
            case "crack": return "Quarantine the part. Confirm the crack depth with dye penetrant or ultrasonic testing.";
            case "scratch": return "Check the depth with a fingernail or profilometer. Polish or refinish if the drawing allows it.";
            case "dent": return "Measure the depth with a gauge and check the fit. Look for handling or tooling damage upstream.";
            case "porosity": return "Section or X-ray a sample from the same batch. Review melt, gas and pouring settings.";
            case "inclusion": return "Check for loose material. Review raw material cleanliness and rolling or casting filters.";
            default: return "Clean and re-inspect for pitting. Review storage humidity and surface protection.";
        }
    }

    // ----- numbers, written the way the Windows app writes them -----

    static double round(double v, int digits) {
        return new BigDecimal(v).setScale(digits, RoundingMode.HALF_EVEN).doubleValue();
    }

    /** At most six digits and no zeros at the end. */
    static String num(double v) {
        if (v == 0) return "0";
        return new BigDecimal(v).round(new MathContext(6, RoundingMode.HALF_EVEN)).stripTrailingZeros().toPlainString();
    }

    static String cap(String s) { return s.isEmpty() ? s : s.substring(0, 1).toUpperCase(Locale.ROOT) + s.substring(1); }

    // ----- settings -----

    /** The default settings with the saved ones on top. */
    static JSONObject merge(JSONObject defaults, JSONObject saved) throws JSONException {
        JSONObject cfg = new JSONObject(defaults.toString());
        if (saved == null) return cfg;
        JSONObject clean = validate(saved, cfg);
        for (String section : EDITABLE) {
            JSONObject from = clean.getJSONObject(section), to = cfg.getJSONObject(section);
            for (Iterator<String> it = from.keys(); it.hasNext(); ) {
                String key = it.next();
                if (section.equals("severity")) to.getJSONObject(key).put("limits", from.getJSONObject(key).getJSONArray("limits"));
                else to.put(key, from.get(key));
            }
        }
        return cfg;
    }

    static JSONObject editable(JSONObject cfg) throws JSONException {
        JSONObject out = new JSONObject();
        for (String section : EDITABLE) out.put(section, cfg.get(section));
        return out;
    }

    /** A clean copy of the editable settings. Throws IllegalArgumentException with a readable message. */
    static JSONObject validate(JSONObject in, JSONObject cfg) throws JSONException {
        JSONObject given = part(in, "calibration");
        double mm = number(given.has("mm_per_pixel") ? given.get("mm_per_pixel") : cfg.getJSONObject("calibration").get("mm_per_pixel"), "Scale");
        if (!(mm >= 0.0001 && mm <= 100)) throw new IllegalArgumentException("Scale must be between 0.0001 and 100 mm per pixel.");
        JSONObject severity = new JSONObject(), newSeverity = part(in, "severity");
        for (String name : CLASSES) {
            JSONObject one = part(newSeverity, name);
            Object raw = one.has("limits") ? one.get("limits") : cfg.getJSONObject("severity").getJSONObject(name).get("limits");
            if (!(raw instanceof JSONArray) || ((JSONArray) raw).length() != 3) throw new IllegalArgumentException(cap(name) + " needs three limits.");
            JSONArray limits = new JSONArray();
            double before = 0;
            for (int i = 0; i < 3; i++) {
                double v = number(((JSONArray) raw).get(i), cap(name));
                if (v < before) throw new IllegalArgumentException(cap(name) + " limits must go up from moderate to critical.");
                limits.put(before = v);
            }
            severity.put(name, new JSONObject().put("limits", limits));
        }
        JSONObject verdict = part(in, "verdict"), old = cfg.getJSONObject("verdict");
        String failAt = String.valueOf(verdict.has("fail_at") ? verdict.get("fail_at") : old.get("fail_at"));
        if (LEVELS.indexOf(failAt) < 1) throw new IllegalArgumentException("The fail level must be moderate, severe or critical.");
        int most = (int) number(verdict.has("max_moderate") ? verdict.get("max_moderate") : old.get("max_moderate"), "Moderate count");
        if (most < 0) throw new IllegalArgumentException("The moderate count cannot be negative.");
        return new JSONObject().put("calibration", new JSONObject().put("mm_per_pixel", mm)).put("severity", severity)
                .put("verdict", new JSONObject().put("fail_at", failAt).put("max_moderate", most));
    }

    private static JSONObject part(JSONObject in, String key) throws JSONException {
        if (!in.has(key)) return new JSONObject();
        if (!(in.get(key) instanceof JSONObject)) throw new IllegalArgumentException("The settings are not in the right shape.");
        return in.getJSONObject(key);
    }

    private static double number(Object value, String label) {
        try {
            double v = value instanceof Number ? ((Number) value).doubleValue() : Double.parseDouble(String.valueOf(value).trim());
            if (!Double.isNaN(v) && !Double.isInfinite(v)) return v;
        } catch (NumberFormatException e) { /* told below */ }
        throw new IllegalArgumentException(label + " must be a number.");
    }

    // ----- grading -----

    /** Grade one defect: severity, score (0-100, 25 points per level) and reason. */
    static JSONObject grade(String kind, JSONObject sizes, JSONObject rules) throws JSONException {
        JSONObject rule = rules.getJSONObject(kind);
        String metric = rule.getString("metric");
        String label = metric.equals("length_mm") ? "length" : metric.equals("diameter_mm") ? "longest side" : "area";
        String unit = metric.equals("area_mm2") ? "mm²" : "mm";
        double value = sizes.getDouble(metric);
        double[] limits = new double[3];
        int level = 0;
        for (int i = 0; i < 3; i++) if (value >= (limits[i] = rule.getJSONArray("limits").getDouble(i))) level++;
        double low = level > 0 ? limits[level - 1] : 0, high = level < 3 ? limits[level] : Math.max(low, 1e-6) * 2;
        double part = high > low ? Math.min(1, Math.max(0, (value - low) / (high - low))) : 0;
        String reason;
        if (level == 0) reason = label + " " + num(value) + " " + unit + ", under the " + num(limits[0]) + " " + unit + " moderate limit";
        else if (limits[level - 1] == 0) reason = label + " " + num(value) + " " + unit + "; any " + kind + " counts as at least " + LEVELS.get(level);
        else reason = label + " " + num(value) + " " + unit + ", over the " + num(limits[level - 1]) + " " + unit + " " + LEVELS.get(level) + " limit";
        return new JSONObject().put("severity", LEVELS.get(level)).put("score", (int) Math.rint(25 * (level + part))).put("reason", reason);
    }

    /** Verdict for the part, with the reasons that led to it. Adds its answer to `out`. */
    static void decide(List<JSONObject> defects, JSONObject quality, JSONObject cfg, JSONObject out) throws JSONException {
        int bar = LEVELS.indexOf(cfg.getJSONObject("verdict").getString("fail_at")), most = cfg.getJSONObject("verdict").getInt("max_moderate");
        List<JSONObject> sure = new ArrayList<>(), notable = new ArrayList<>(), doubtful = new ArrayList<>();
        JSONObject worst = null;
        for (JSONObject d : defects) {
            int level = LEVELS.indexOf(d.getString("severity"));
            boolean unsure = d.getBoolean("needs_review");
            if (unsure) doubtful.add(d);
            else if (level >= bar) sure.add(d);
            else if (level > 0) notable.add(d);
            if (worst == null || d.getInt("score") > worst.getInt("score")) worst = d;
        }
        boolean good = quality.getBoolean("ok");
        List<String> reasons = new ArrayList<>();
        String verdict;
        if (!sure.isEmpty()) {
            verdict = "fail";
            for (JSONObject d : sure) reasons.add(describe(d));
        } else if (notable.size() > most) {
            verdict = "fail";
            reasons.add(notable.size() + " defects at moderate level or above; the limit is " + most + ".");
        } else if (!notable.isEmpty() || !doubtful.isEmpty() || !good) {
            verdict = "review";
            for (JSONObject d : notable) reasons.add(describe(d));
            for (JSONObject d : doubtful) reasons.add("Defect " + d.getInt("id") + " (" + d.getString("type") + "): " + d.getString("review_reason"));
        } else {
            verdict = "pass";
            reasons.add(defects.isEmpty() ? "No defects found." : "Only minor defects found (" + defects.size() + ").");
        }
        if (!good) for (int i = 0; i < quality.getJSONArray("warnings").length(); i++) reasons.add(quality.getJSONArray("warnings").getString(i));
        out.put("verdict", verdict).put("reasons", new JSONArray(reasons)).put("worst", worst == null ? JSONObject.NULL : worst.getString("severity"))
                .put("max_score", worst == null ? 0 : worst.getInt("score"));
    }

    private static String describe(JSONObject d) throws JSONException {
        return "Defect " + d.getInt("id") + ": " + d.getString("severity") + " " + d.getString("type") + ", " + d.getString("reason") + ".";
    }
}
