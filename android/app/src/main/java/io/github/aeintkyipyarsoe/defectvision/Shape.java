package io.github.aeintkyipyarsoe.defectvision;

/** The pixels of one defect: a small picture of ones and zeros, and where it lies in the photo. */
final class Shape {
    final int x, y, w, h;
    final byte[] on;

    Shape(int x, int y, int w, int h) { this(x, y, w, h, new byte[w * h]); }

    Shape(int x, int y, int w, int h, byte[] on) { this.x = x; this.y = y; this.w = w; this.h = h; this.on = on; }

    int count() {
        int n = 0;
        for (byte b : on) n += b;
        return n;
    }

    /** Cut down to the pixels that are set, or null when there are none. */
    Shape trim() {
        int x0 = w, y0 = h, x1 = -1, y1 = -1;
        for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) if (on[j * w + i] != 0) {
            x0 = Math.min(x0, i); x1 = Math.max(x1, i); y0 = Math.min(y0, j); y1 = Math.max(y1, j);
        }
        if (x1 < 0) return null;
        return x1 - x0 + 1 == w && y1 - y0 + 1 == h ? this : window(x + x0, y + y0, x1 - x0 + 1, y1 - y0 + 1);
    }

    /** The same pixels seen through another window of the photo. */
    Shape window(int nx, int ny, int nw, int nh) {
        Shape out = new Shape(nx, ny, nw, nh);
        for (int j = Math.max(y, ny); j < Math.min(y + h, ny + nh); j++)
            for (int i = Math.max(x, nx); i < Math.min(x + w, nx + nw); i++)
                out.on[(j - ny) * nw + i - nx] = on[(j - y) * w + i - x];
        return out;
    }

    Shape join(Shape o) {
        int nx = Math.min(x, o.x), ny = Math.min(y, o.y);
        Shape out = window(nx, ny, Math.max(x + w, o.x + o.w) - nx, Math.max(y + h, o.y + o.h) - ny);
        for (int j = 0; j < o.h; j++) for (int i = 0; i < o.w; i++) if (o.on[j * o.w + i] != 0) out.on[(j + o.y - ny) * out.w + i + o.x - nx] = 1;
        return out;
    }
}
