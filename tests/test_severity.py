import pytest

from conftest import defect
from defectvision.severity import decide, grade

GOOD, BAD = {"ok": True, "warnings": []}, {"ok": False, "warnings": ["The photo is too dark."]}


@pytest.mark.parametrize("length,level", [(3, "minor"), (7.99, "minor"), (8, "moderate"), (20, "severe"), (40, "critical"), (400, "critical")])
def test_scratch_levels(cfg, length, level):
    assert grade("scratch", {"length_mm": length}, cfg["severity"])["severity"] == level


@pytest.mark.parametrize("length,level", [(0.1, "severe"), (7.9, "severe"), (8, "critical")])
def test_any_crack_is_at_least_severe(cfg, length, level):
    g = grade("crack", {"length_mm": length}, cfg["severity"])
    assert g["severity"] == level
    assert length >= 8 or "any crack" in g["reason"]


def test_score_rises_with_size_and_stays_in_range(cfg):
    scores = [grade("dent", {"diameter_mm": d}, cfg["severity"])["score"] for d in (0, 1, 3, 4, 6, 8, 11, 14, 20, 28, 500)]
    assert scores == sorted(scores) and scores[0] == 0 and scores[-1] == 100


def test_all_zero_limits_do_not_divide_by_zero():
    rules = {"crack": {"metric": "length_mm", "limits": [0, 0, 0]}}
    assert grade("crack", {"length_mm": 1}, rules)["severity"] == "critical"


def verdict(cfg, defects, quality=GOOD):
    return decide(defects, quality, cfg)["verdict"]


def test_verdicts(cfg):
    severe, moderate = defect(severity="severe", score=60), defect(severity="moderate", score=30)
    assert verdict(cfg, []) == "pass"
    assert verdict(cfg, [defect()]) == "pass"
    assert verdict(cfg, [moderate]) == "review"
    assert verdict(cfg, [moderate] * 3) == "fail"
    assert verdict(cfg, [severe]) == "fail"


def test_doubtful_findings_and_bad_photos_never_pass(cfg):
    unsure = defect(needs_review=True, review_reason="Low confidence (35%).")
    assert verdict(cfg, [unsure]) == "review"
    assert verdict(cfg, [{**unsure, "severity": "critical", "score": 90}]) == "review"
    assert verdict(cfg, [], BAD) == "review"


def test_fail_level_setting_is_used(cfg):
    cfg["verdict"]["fail_at"] = "critical"
    assert verdict(cfg, [defect(severity="severe", score=60)]) != "pass"


def test_the_count_in_the_reason_leaves_out_doubtful_defects(cfg):
    moderate = defect(severity="moderate", score=30)
    r = decide([moderate] * 3 + [{**moderate, "needs_review": True}], GOOD, cfg)
    assert r["verdict"] == "fail" and r["reasons"][0].startswith("3 defects")
