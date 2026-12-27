import csv
import io

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import FakeInspector
from defectvision import report, server


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(server, "Inspector", FakeInspector)
    with TestClient(server.app) as c:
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
    with TestClient(server.app) as c:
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
