"""Put everything the Android app shows or runs into build/android-assets: python packaging/android_assets.py"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "packaging")]
import licences  # noqa: E402

from defectvision import __version__, config  # noqa: E402

out = ROOT / "build" / "android-assets"
if out.exists():
    shutil.rmtree(out)
shutil.copytree(ROOT / "defectvision" / "web", out / "web", ignore=shutil.ignore_patterns("licences.txt"))
shutil.copytree(ROOT / "samples", out / "samples")
(out / "models").mkdir()
cfg = config.defaults()
for name in ("detector", "segmenter"):
    shutil.copy(ROOT / cfg["models"][name], out / "models")
cfg.update(version=__version__, source=config.SOURCE_URL)
(out / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
licences.main("android", out / "web" / "licences.txt")
print(f"{out}: {sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e6:.1f} MB")
