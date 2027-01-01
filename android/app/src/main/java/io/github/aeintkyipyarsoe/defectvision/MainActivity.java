package io.github.aeintkyipyarsoe.defectvision;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.ContentValues;
import android.content.Intent;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.provider.MediaStore;
import android.util.Log;
import android.view.WindowInsets;
import android.webkit.JavascriptInterface;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;
import android.widget.Toast;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import org.json.JSONObject;

/** Shows the same page as the Windows app. Every request is answered inside the app, which has no internet permission. */
public class MainActivity extends Activity {
    static final String HOST = "app.defectvision.invalid", HOME = "https://" + HOST + "/";  // not a real website
    private static final int PICK = 1, CAMERA = 2, SAVE = 3;
    private static final String POLICY = "default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'";

    private final ExecutorService work = Executors.newSingleThreadExecutor();
    private Api api;
    private WebView web;
    private ValueCallback<Uri[]> chosen;
    private Uri shot;
    private volatile Api.Reply download;

    @SuppressLint({"SetJavaScriptEnabled", "AddJavascriptInterface"})
    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        try { api = new Api(this); } catch (Exception e) { throw new IllegalStateException(e); }
        FrameLayout frame = new FrameLayout(this);
        frame.setBackgroundColor(0xff1c3f94);
        web = new WebView(this);
        web.setBackgroundColor(0xffdde2e6);
        frame.addView(web);
        setContentView(frame);
        if (Build.VERSION.SDK_INT >= 30) frame.setOnApplyWindowInsetsListener((v, all) -> {  // stay clear of the system bars and the keyboard
            android.graphics.Insets i = all.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout() | WindowInsets.Type.ime());
            v.setPadding(i.left, i.top, i.right, i.bottom);
            return WindowInsets.CONSUMED;
        });
        web.getSettings().setJavaScriptEnabled(true);
        web.getSettings().setUseWideViewPort(true);  // follow the page's own width setting, or turning the phone leaves it zoomed in
        web.getSettings().setAllowFileAccess(false);
        web.getSettings().setAllowContentAccess(false);
        web.setWebViewClient(new Pages());
        web.setWebChromeClient(new Chooser());
        web.addJavascriptInterface(new Bridge(), "DefectVisionPhone");
        web.loadUrl(HOME);
    }

    @Override protected void onDestroy() {
        work.shutdown();
        web.destroy();
        super.onDestroy();
    }

    @SuppressWarnings("deprecation")
    @Override public void onBackPressed() {
        if (web.canGoBack()) web.goBack();
        else super.onBackPressed();
    }

    /** Requests with a body. A web view does not show those to shouldInterceptRequest. */
    private final class Bridge {
        @JavascriptInterface public void send(String id, String method, String path, String body) {
            work.execute(() -> {
                Api.Reply r = api.handle(method, Uri.parse(HOME).buildUpon().encodedPath(path).build(), body);
                String text = new String(r.body, java.nio.charset.StandardCharsets.UTF_8);
                runOnUiThread(() -> web.evaluateJavascript("phoneReply(" + JSONObject.quote(id) + "," + r.status + "," + JSONObject.quote(text) + ")", null));
            });
        }
    }

    private final class Pages extends WebViewClient {
        @Override public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest request) {
            Map<String, String> headers = new HashMap<>();
            headers.put("Content-Security-Policy", POLICY);
            headers.put("X-Content-Type-Options", "nosniff");
            headers.put("Cache-Control", "no-cache");
            if (!HOST.equals(request.getUrl().getHost())) return new WebResourceResponse("text/plain", "utf-8", 403, "Blocked", headers, new ByteArrayInputStream(new byte[0]));
            Api.Reply r = api.handle("GET", request.getUrl(), null);
            return new WebResourceResponse(r.type, r.type.startsWith("image/") ? null : "utf-8", r.status, r.status == 200 ? "OK" : "Problem", headers, new ByteArrayInputStream(r.body));
        }

        @Override public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
            Uri url = request.getUrl();
            if (!HOST.equals(url.getHost())) { open(new Intent(Intent.ACTION_VIEW, url)); return true; }
            if (url.getPath() == null || !url.getPath().startsWith("/api/")) return false;
            Toast.makeText(MainActivity.this, "Preparing the file…", Toast.LENGTH_SHORT).show();
            work.execute(() -> {
                Api.Reply r = api.handle("GET", url, null);
                runOnUiThread(() -> {
                    if (r.status != 200 || r.filename == null) { say("The file could not be made."); return; }
                    download = r;
                    open(new Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType(r.type).putExtra(Intent.EXTRA_TITLE, r.filename), SAVE);
                });
            });
            return true;
        }
    }

    private final class Chooser extends WebChromeClient {
        @Override public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> callback, FileChooserParams params) {
            if (chosen != null) chosen.onReceiveValue(null);
            chosen = callback;
            Intent ask;
            if (params.isCaptureEnabled()) {
                ContentValues v = new ContentValues();
                v.put(MediaStore.Images.Media.DISPLAY_NAME, "DefectVision-" + System.currentTimeMillis() + ".jpg");
                v.put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg");
                v.put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/DefectVision");
                shot = getContentResolver().insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, v);
                ask = new Intent(MediaStore.ACTION_IMAGE_CAPTURE).putExtra(MediaStore.EXTRA_OUTPUT, shot);
            } else {
                ask = new Intent(Intent.ACTION_GET_CONTENT).addCategory(Intent.CATEGORY_OPENABLE).setType("image/*").putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
            }
            if (!open(ask, params.isCaptureEnabled() ? CAMERA : PICK)) picked(null);
            return true;
        }
    }

    private void picked(Uri[] files) {
        if (files == null && shot != null) getContentResolver().delete(shot, null, null);  // the empty place for a photo that was not taken
        shot = null;
        if (chosen != null) chosen.onReceiveValue(files);
        chosen = null;
    }

    @Override protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        boolean ok = result == RESULT_OK;
        if (request == CAMERA) picked(ok && shot != null ? new Uri[] {shot} : null);
        else if (request == PICK) picked(ok ? WebChromeClient.FileChooserParams.parseResult(result, data) != null && data.getClipData() == null
                ? WebChromeClient.FileChooserParams.parseResult(result, data) : several(data) : null);
        else if (request == SAVE) {
            Api.Reply r = download;
            download = null;
            if (!ok || data == null || data.getData() == null || r == null) return;
            work.execute(() -> {
                String said = "Saved.";
                try (OutputStream out = getContentResolver().openOutputStream(data.getData(), "wt")) { out.write(r.body); }
                catch (IOException | RuntimeException e) { Log.e(Api.TAG, "save", e); said = "The file could not be saved."; }
                String text = said;
                runOnUiThread(() -> say(text));
            });
        }
    }

    private static Uri[] several(Intent data) {
        if (data == null || data.getClipData() == null) return null;
        Uri[] out = new Uri[data.getClipData().getItemCount()];
        for (int i = 0; i < out.length; i++) out[i] = data.getClipData().getItemAt(i).getUri();
        return out;
    }

    private void say(String text) { Toast.makeText(this, text, Toast.LENGTH_LONG).show(); }

    private boolean open(Intent intent, int request) {
        try { startActivityForResult(intent, request); return true; }
        catch (ActivityNotFoundException | SecurityException e) { say("No app on this phone can do that."); return false; }
    }

    private void open(Intent intent) {
        try { startActivity(intent); } catch (ActivityNotFoundException e) { say("No app on this phone can open that."); }
    }
}
