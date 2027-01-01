import csv
import io

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import FakeInspector
from defectvision import config, report, server, store


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(server, "Inspector", FakeInspector)
    with TestClient(server.app, base_url="http://127.0.0.1") as c:
        yield c


def photo(h=120, w=160, ext=".png"):
    return cv2.imencode(ext, np.full((h, w, 3), 120, np.uint8))[1].tobytes()


def send(client, data=None, name="part 7.png", **form):
    return client.post("/api/inspect", files={"photo": (name, photo() if data is None else data)}, data=form)


def test_inspect_save_and_reopen(client):
    r = send(client, part="P-100", batch="B1", mm_per_pixel=0.05).json()
    assert r["part"] == "P-100" and r["verdict"] == "fail" and r["mm_per_pixel"] == 0.05
    assert client.get(f"/api/inspections/{r['id']}").json() == r
    for kind in ("photo", "overlay"):
        assert client.get(f"/api/inspections/{r['id']}/{kind}.jpg").content[:2] == b"\xff\xd8"
    assert client.get(f"/api/inspections/{r['id']}/report.json").json()["id"] == r["id"]


def test_part_defaults_to_file_name(client):
    assert send(client).json()["part"] == "part 7"
    assert send(client, name="..\\..\\evil.png").json()["filename"] == "evil.png"


def test_pdf_reports(client):
    r = send(client, part="<b>ชิ้นส่วน</b> & co", batch="B<1>").json()
    for url in (f"/api/inspections/{r['id']}/report.pdf", "/api/batch.pdf?batch=B%3C1%3E", "/api/batch.pdf"):
        res = client.get(url)
        assert res.status_code == 200 and res.content.startswith(b"%PDF") and len(res.content) > 2000


def test_clean_part_report(client, monkeypatch):
    monkeypatch.setattr(FakeInspector, "defects", [])
    r = send(client).json()
    assert r["verdict"] == "pass" and client.get(f"/api/inspections/{r['id']}/report.pdf").content.startswith(b"%PDF")
    assert report.summary_line(r) == "No defects were found on this surface."


def test_history_filters_and_totals(client):
    for i in range(3):
        send(client, part=f"P{i}", batch="A" if i else "100%_real")
    assert client.get("/api/inspections").json()["total"] == 3
    assert client.get("/api/inspections?batch=A").json()["total"] == 2
    assert client.get("/api/inspections?verdict=pass").json()["total"] == 0
    assert [i["part"] for i in client.get("/api/inspections?search=p1").json()["items"]] == ["P1"]
    assert client.get("/api/inspections", params={"search": "%"}).json()["total"] == 1
    s = client.get("/api/stats").json()
    assert (s["total"], s["fail"], s["pass_rate"], s["by_type"]["crack"]["critical"]) == (3, 3, 0.0, 3)
    assert set(client.get("/api/batches").json()) == {"A", "100%_real"}


def test_csv_blocks_spreadsheet_formulas(client):
    send(client, part="=1+1")
    rows = list(csv.reader(io.StringIO(client.get("/api/export.csv").content.decode("utf-8-sig"))))
    assert len(rows) == 3 and rows[1][2] == "'=1+1" and all(len(r) == len(rows[0]) for r in rows)


@pytest.mark.parametrize("data,code", [(b"", 400), (b"not a picture", 415), (photo()[:60], 415), (photo(10, 10), 400)])
def test_bad_files_are_refused(client, data, code):
    res = send(client, data)
    assert res.status_code == code and isinstance(res.json()["detail"], str)
    assert client.get("/api/inspections").json()["total"] == 0


def test_bad_scale_is_refused(client):
    assert send(client, mm_per_pixel=0).status_code == 422
    assert send(client, mm_per_pixel=-1).status_code == 422


def test_unknown_ids_and_paths(client):
    for url in ("nope", "..%2f..%2fconfig.yaml", "nope/report.pdf", "nope/photo.jpg"):
        assert client.get(f"/api/inspections/{url}").status_code == 404
    assert client.get("/api/batch.pdf?batch=none").status_code == 404


def test_other_websites_cannot_post(client):
    assert client.put("/api/settings", json={}, headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.get("/api/settings", headers={"Host": "evil.example"}).status_code == 400


def test_settings_save_check_and_reset(client):
    s = client.get("/api/settings").json()
    s["severity"]["scratch"]["limits"] = [1, 2, 3]
    s["calibration"]["mm_per_pixel"] = 0.02
    assert client.put("/api/settings", json=s).json()["severity"]["scratch"]["limits"] == [1, 2, 3]
    assert client.get("/api/settings").json()["calibration"]["mm_per_pixel"] == 0.02
    for bad in ([3, 2, 1], [1, 2], ["a", 2, 3], [-1, 2, 3], [None, 2, 3]):
        assert client.put("/api/settings", json={"severity": {"scratch": {"limits": bad}}}).status_code == 422
    assert client.put("/api/settings", json={"severity": []}).status_code == 422
    assert client.delete("/api/settings").json()["severity"]["scratch"]["limits"] == [8, 20, 40]


def test_app_explains_missing_models(monkeypatch):
    def missing():
        raise server.ModelsMissing("Model file missing: x.pt.")
    monkeypatch.setattr(server, "Inspector", missing)
    with TestClient(server.app, base_url="http://127.0.0.1") as c:
        assert c.get("/api/status").json()["problem"]
        assert send(c).status_code == 503
        assert c.get("/").status_code == 200


def test_browser_opens_only_once_the_server_answers():
    import socket
    from defectvision.server import open_when_ready
    opened = []
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        open_when_ready(port, opened.append, tries=1)  # nothing is listening yet
        assert opened == []
        s.listen()
        open_when_ready(port, opened.append, tries=1)
    assert opened == [f"http://127.0.0.1:{port}"]


def test_delete_removes_the_photo_too(client, own_data_folder):
    keep, gone = send(client).json()["id"], send(client, part="=x").json()["id"]
    assert client.delete(f"/api/inspections/{gone}").status_code == 200
    assert client.delete(f"/api/inspections/{gone}").status_code == 404
    assert client.get(f"/api/inspections/{gone}/photo.jpg").status_code == 404
    assert [p.name for p in (own_data_folder / "inspections").iterdir()] == [keep]
    s = client.get("/api/stats").json()
    assert s["total"] == 1 and s["by_type"]["crack"]["critical"] == 1


def test_missing_files_do_not_break_the_lists(client):
    import shutil
    a, b = send(client, part="A").json()["id"], send(client, part="B").json()["id"]
    shutil.rmtree(store.folder(a))
    for url in (f"/api/inspections/{a}", f"/api/inspections/{a}/photo.jpg", f"/api/inspections/{a}/report.pdf"):
        assert client.get(url).status_code == 404
    rows = client.get("/api/export.csv").text
    assert b in rows and a not in rows
    assert client.get("/api/batch.pdf").status_code == 200


def test_small_picture_and_older_inspections_without_one(client):
    i = send(client, photo(900, 1200)).json()["id"]
    small = client.get(f"/api/inspections/{i}/small.jpg").content
    assert max(cv2.imdecode(np.frombuffer(small, np.uint8), 1).shape) == 160
    (store.folder(i) / "small.jpg").unlink()
    assert len(client.get(f"/api/inspections/{i}/small.jpg").content) > len(small)


def test_damaged_settings_are_reported_and_can_be_reset(client, own_data_folder):
    """Falling back to the example limits without a word would grade parts wrongly."""
    own_data_folder.mkdir(parents=True, exist_ok=True)
    for text in ("{broken", '{"severity": {"scratch": {"limits": [3, 2, 1]}}}', "[]"):
        (own_data_folder / "settings.json").write_text(text, encoding="utf-8")
        res = client.get("/api/settings")
        assert res.status_code == 503 and "saved limits" in res.json()["detail"]
    assert client.delete("/api/settings").json()["severity"]["scratch"]["limits"] == [8, 20, 40]


def test_a_batch_report_lists_every_part(client, monkeypatch):
    send(client)
    with store._db() as db, db:
        db.executemany("INSERT INTO inspections VALUES (?,?,?,?,?,?,?,?)",
                       [(f"x{i}", "2026-01-01T00:00:00+07:00", f"P{i}", "", "pass", None, 0, 0) for i in range(2100)])
    assert len(store.listing()["items"]) == store.stats()["total"] == 2101


def test_pages_cannot_be_framed_or_load_from_elsewhere(client):
    h = client.get("/").headers
    assert "frame-ancestors 'none'" in h["content-security-policy"] and "default-src 'self'" in h["content-security-policy"]
    assert client.get("/api/inspections", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert client.get("/docs").status_code == 404 and client.get("/openapi.json").status_code == 404


def test_oversized_upload_is_refused(client, monkeypatch):
    from defectvision import photo as photos
    monkeypatch.setattr(photos, "MAX_BYTES", 100)
    assert send(client).status_code == 413
    monkeypatch.setattr(server, "MAX_BYTES", -99_950)
    assert send(client).status_code == 413


def test_status_warns_about_the_example_models(client):
    s = client.get("/api/status").json()
    assert "computer-made" in s["notice"] and s["source"] == config.SOURCE_URL and s["version"]


def test_installed_app_keeps_data_outside_its_own_folder(monkeypatch, tmp_path):
    monkeypatch.delenv("DEFECTVISION_DATA", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr("sys.frozen", True, raising=False)
    assert config._data_dir() == tmp_path / "DefectVision"


def test_desktop_server_picks_a_free_port(monkeypatch):
    import httpx
    from defectvision.desktop import start_server
    monkeypatch.setattr(server, "Inspector", FakeInspector)
    running, url = start_server()
    assert httpx.get(url + "/api/status").json()["ready"]
    running.should_exit = True


def test_command_line(monkeypatch, tmp_path, capsys):
    from defectvision import cli
    monkeypatch.setattr(cli, "Inspector", FakeInspector)
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "a.png").write_bytes(photo())
    monkeypatch.setattr("sys.argv", ["x", str(tmp_path / "in"), "--reports", str(tmp_path / "out"), "--batch", "B/1"])
    cli.main()
    assert {f.suffix for f in (tmp_path / "out").iterdir()} == {".pdf", ".csv"}
    (tmp_path / "in" / "b.jpg").write_bytes(b"junk")
    with pytest.raises(SystemExit) as stop:  # a part that was not checked must not look like success
        cli.main()
    assert stop.value.code == 1 and "SKIPPED b.jpg" in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["x", str(tmp_path / "in"), "--mm-per-pixel", "nan"])
    with pytest.raises(SystemExit):
        cli.main()
