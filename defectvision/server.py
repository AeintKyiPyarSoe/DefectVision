"""Local web app. Start with: python -m defectvision.server"""
from __future__ import annotations

import argparse
import socket
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import __version__, config, report, store
from .photo import MAX_BYTES, BadPhoto, decode
from .pipeline import Inspector, ModelsMissing

WEB = Path(__file__).parent / "web"
SAMPLES = config.ROOT / "samples"
HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; "
                               "form-action 'self'; frame-ancestors 'none'",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.inspector, app.state.problem = None, None
    try:
        app.state.inspector = await run_in_threadpool(Inspector)
    except (ModelsMissing, config.SettingsDamaged, ValueError) as e:
        app.state.problem = str(e)
        print("WARNING:", e)
    yield


# The interactive API pages are off: they load scripts from the internet.
app = FastAPI(title="DefectVision", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


@app.exception_handler(config.SettingsDamaged)
async def settings_damaged(request: Request, e: config.SettingsDamaged):
    return JSONResponse({"detail": str(e)}, 503)


@app.middleware("http")
async def same_site_only(request: Request, call_next):
    """Other websites open in the same browser must not be able to post here."""
    origin = request.headers.get("origin")
    if request.method not in ("GET", "HEAD") and origin and origin != f"{request.url.scheme}://{request.headers.get('host')}":
        return JSONResponse({"detail": "Request came from another site."}, 403)
    if request.headers.get("sec-fetch-site") == "cross-site" and request.url.path.startswith("/api/"):
        return JSONResponse({"detail": "Request came from another site."}, 403)
    if int(request.headers.get("content-length") or 0) > MAX_BYTES + 100_000:  # the rest of the form is small
        return JSONResponse({"detail": "The photo is over 30 MB."}, 413)
    response = await call_next(request)
    response.headers.update(HEADERS)
    if not request.url.path.startswith("/api/inspections/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.post("/api/inspect")
async def inspect(request: Request, photo: UploadFile = File(), part: str = Form(""), batch: str = Form(""),
                  mm_per_pixel: float | None = Form(None)):
    inspector = request.app.state.inspector
    if inspector is None:
        raise HTTPException(503, request.app.state.problem or "The models are still loading.")
    if mm_per_pixel is not None and not 0.0001 <= mm_per_pixel <= 100:
        raise HTTPException(422, "Scale must be between 0.0001 and 100 mm per pixel.")
    data = await photo.read(MAX_BYTES + 1)
    name = Path((photo.filename or "photo").replace("\\", "/")).name[:120]
    part, batch = part.strip()[:80] or Path(name).stem[:80], batch.strip()[:80]

    def work():
        try:
            img = decode(data)
        except BadPhoto as e:
            raise HTTPException(e.status, str(e)) from None
        return store.save(inspector.inspect(img, mm_per_pixel=mm_per_pixel), img, part, batch, name)
    return await run_in_threadpool(work)


def _get(iid: str) -> dict:
    result = store.load(iid)
    if result is None:
        raise HTTPException(404, "No inspection with this number.")
    return result


@app.get("/api/inspections")
def inspections(verdict: str = "", batch: str = "", search: str = "", limit: int = 50, offset: int = 0):
    return store.listing(verdict, batch, search, min(max(limit, 1), 200), max(offset, 0))


@app.get("/api/inspections/{iid}")
def inspection(iid: str):
    return _get(iid)


@app.get("/api/inspections/{iid}/{kind}.jpg")
def picture(iid: str, kind: str):
    _get(iid)
    path = store.folder(iid) / f"{kind}.jpg"
    if kind == "small" and not path.exists():  # saved before small pictures existed
        path = path.with_name("overlay.jpg")
    if kind not in ("photo", "overlay", "small") or not path.exists():
        raise HTTPException(404, "No such picture.")
    return FileResponse(path, headers={"Cache-Control": "private, max-age=86400"})


@app.delete("/api/inspections/{iid}")
def delete(iid: str):
    if not store.delete(iid):
        raise HTTPException(404, "No inspection with this number.")
    return {"deleted": iid}


def _download(body, media, filename):
    return Response(body, media_type=media, headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@app.get("/api/inspections/{iid}/report.pdf")
def part_pdf(iid: str):
    return _download(report.part_report(_get(iid)), "application/pdf", f"inspection-{iid}.pdf")


@app.get("/api/inspections/{iid}/report.json")
def part_json(iid: str):
    _get(iid)
    return FileResponse(store.folder(iid) / "result.json", media_type="application/json", filename=f"inspection-{iid}.json")


@app.get("/api/batches")
def batches():
    return store.batches()


@app.get("/api/stats")
def stats(batch: str = ""):
    return store.stats(batch)


@app.get("/api/batch.pdf")
def batch_pdf(batch: str = ""):
    if not store.stats(batch)["total"]:
        raise HTTPException(404, "There are no inspections to report.")
    return _download(report.batch_report(batch), "application/pdf", "batch-report.pdf")


@app.get("/api/export.csv")
def export(batch: str = ""):
    return _download(store.export_csv(batch).encode("utf-8-sig"), "text/csv; charset=utf-8", "inspections.csv")


@app.get("/api/settings")
def settings():
    return {k: config.load_config()[k] for k in config.EDITABLE}


@app.put("/api/settings")
def update_settings(new: dict = Body()):
    try:
        config.save_settings(new)
    except (ValueError, AttributeError) as e:
        raise HTTPException(422, str(e) if isinstance(e, ValueError) else "The settings are not in the right shape.")
    return settings()


@app.delete("/api/settings")
def reset_settings():
    config.reset_settings()
    return settings()


@app.get("/api/status")
def status(request: Request):
    return {"ready": request.app.state.inspector is not None, "problem": request.app.state.problem,
            "version": __version__, "notice": config.load_notice(), "source": config.SOURCE_URL,
            "licences": (WEB / "licences.txt").exists(),
            "samples": sorted(p.name for p in SAMPLES.glob("*.jpg"))}


if SAMPLES.is_dir():
    app.mount("/samples", StaticFiles(directory=SAMPLES))
app.mount("/", StaticFiles(directory=WEB, html=True))


def open_when_ready(port: int, opener=webbrowser.open, tries: int = 240):
    for _ in range(tries):
        try:
            socket.create_connection(("127.0.0.1", port), 1).close()
        except OSError:
            time.sleep(0.5)
        else:
            return opener(f"http://127.0.0.1:{port}")


def port_is_free(port: int) -> bool:
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def main():
    import uvicorn
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8742)
    p.add_argument("--open", action="store_true", help="open the app in the browser once it is ready")
    a = p.parse_args()
    if not port_is_free(a.port):
        raise SystemExit(f"Port {a.port} is in use. DefectVision may already be running: http://127.0.0.1:{a.port}\n"
                         "To start another copy, add --port with a different number.")
    if a.open:
        threading.Thread(target=open_when_ready, args=(a.port,), daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=a.port)


if __name__ == "__main__":
    main()
