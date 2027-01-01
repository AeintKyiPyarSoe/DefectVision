"""What the Python engine says about the samples, for check.mjs to compare the phone with: python android/expected.py OUT
The photos are saved again as PNG, because every JPEG reader rounds a little differently."""
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from defectvision.pipeline import Inspector  # noqa: E402

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
inspector, results = Inspector(), {}
for path in sorted((ROOT / "samples").glob("*.jpg")):
    photo = cv2.imread(str(path))
    cv2.imwrite(str(out / f"{path.stem}.png"), photo)
    results[path.stem] = inspector.inspect(photo)
(out / "expected.json").write_text(json.dumps(results), encoding="utf-8")
print(len(results), "samples")
