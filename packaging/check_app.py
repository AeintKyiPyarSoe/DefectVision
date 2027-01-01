"""Use the finished Windows app like a person would: python packaging/check_app.py FOLDER_OR_SETUP.EXE
With a setup file it is installed first. Used by the build."""
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WANT = {"01-cracked-casting": "fail", "03-dented-panel": "fail", "04-porous-casting": "fail", "05-rusted-sheet": "fail",
        "06-large-panel": "fail", "07-good-part": "pass", "09-clean-steel": "pass"}
PORT = 8793

app = Path(sys.argv[1]).resolve()
if app.suffix == ".exe":
    subprocess.run([str(app), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"], check=True)
    app = Path(os.environ["LOCALAPPDATA"]) / "Programs" / "DefectVision"
print("App:", app, round(sum(f.stat().st_size for f in app.rglob("*") if f.is_file()) / 1e6), "MB")

work = Path(tempfile.mkdtemp())
# Without Python on the PATH, so that nothing is borrowed from this computer.
env = {k: v for k, v in os.environ.items() if not k.upper().startswith("PYTHON")}
env.update(PATH=os.pathsep.join([r"C:\Windows\System32", r"C:\Windows"]), DEFECTVISION_DATA=str(work / "data"), DEFECTVISION_PORT=str(PORT))

out = subprocess.run([str(app / "defectvision-cli.exe"), str(ROOT / "samples"), "--batch", "check", "--reports", str(work / "reports")],
                     env=env, cwd=work, capture_output=True, encoding="utf-8", timeout=300)
print(out.stdout, out.stderr)
assert out.returncode == 0
got = {line.split()[1].removesuffix(".jpg:"): line.split()[0].lower() for line in out.stdout.splitlines() if ".jpg:" in line}
assert {k: got.get(k) for k in WANT} == WANT
assert len(list((work / "reports").glob("*.pdf"))) == 10


def ask(path, data=None, headers={}):
    return urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data, headers), timeout=30).read()


window = subprocess.Popen([str(app / "DefectVision.exe")], env=env, cwd=work)
for _ in range(90):
    assert window.poll() is None, f"the app stopped with code {window.returncode}"
    try:
        status = json.loads(ask("/api/status"))
        break
    except OSError:
        time.sleep(1)
else:
    sys.exit("The app did not start")
assert status["ready"] and status["licences"] and not status["problem"], status
assert b"<title>DefectVision" in ask("/") and ask(f"/samples/{status['samples'][0]}")[:2] == b"\xff\xd8"
photo = (ROOT / "samples" / "01-cracked-casting.jpg").read_bytes()
body = b'--x\r\nContent-Disposition: form-data; name="photo"; filename="a.jpg"\r\n\r\n' + photo + b"\r\n--x--\r\n"
r = json.loads(ask("/api/inspect", body, {"Content-Type": "multipart/form-data; boundary=x"}))
assert r["verdict"] == "fail" and ask(f"/api/inspections/{r['id']}/report.pdf").startswith(b"%PDF")
titles = ""
for _ in range(30):  # the window appears a little after the server
    titles = subprocess.run(["tasklist", "/v", "/fo", "csv", "/fi", f"PID eq {window.pid}"], capture_output=True, text=True, errors="replace").stdout
    if '"DefectVision"' in titles:
        break
    time.sleep(1)
print("Window:", '"DefectVision"' in titles)
time.sleep(3)
subprocess.run(["taskkill", "/pid", str(window.pid)], capture_output=True)  # asks it to close, as the X does
try:
    print("Closed with code", window.wait(20))
except subprocess.TimeoutExpired:
    window.kill()
    sys.exit("Closing the window did not stop the app")
assert '"DefectVision"' in titles, "no window was shown"
print((work / "data" / "log.txt").read_text(encoding="utf-8"))
print("The app works.")
