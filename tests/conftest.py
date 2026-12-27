import numpy as np
import pytest

from defectvision import config


@pytest.fixture(autouse=True)
def own_data_folder(tmp_path, monkeypatch):
    """Tests never touch the real inspections or settings."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    return tmp_path / "data"


@pytest.fixture
def cfg():
    return config.load_config()


def defect(**kw):
    base = dict(id=1, type="scratch", confidence=0.9, source="both", needs_review=False, review_reason="",
                severity="minor", score=10, reason="length 3 mm, under the 8 mm moderate limit", box=[20, 20, 60, 40],
                location="upper left", x_mm=4.0, y_mm=3.0, polygons=[[[20, 20], [60, 20], [60, 40]]],
                sizes=dict(area_mm2=1.0, length_mm=3.0, width_mm=0.3, diameter_mm=3.0, minor_mm=0.3, angle_deg=0, pieces=1, contrast=20))
    return {**base, **kw}


class FakeInspector:
    """Stands in for the trained models, so the web app and reports are tested quickly."""
    defects = [defect(severity="critical", type="crack", score=90), defect(id=2, needs_review=True, review_reason="Low confidence (40%).")]

    def inspect(self, bgr, cfg=None, mm_per_pixel=None):
        h, w = np.shape(bgr)[:2]
        return dict(width=w, height=h, mm_per_pixel=mm_per_pixel or 0.1,
                    quality=dict(sharpness=50, brightness=120, clipped=0, ok=True, warnings=[]), defects=self.defects,
                    verdict="fail" if self.defects else "pass", reasons=["Because <b>x</b> & y."],
                    worst="critical" if self.defects else None, max_score=90 if self.defects else 0,
                    defect_area_pct=0.5, seconds=0.1)
