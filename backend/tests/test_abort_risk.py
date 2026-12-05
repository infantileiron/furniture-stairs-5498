import pytest

from src.business.abort_risk import (
    RISK_OPTION_DEFAULTS,
    build_risk_bundle,
    candidate_support_gaps,
    risk_features,
    risk_settings,
    score_candidate,
)
from src.business.trip_ledger import reconcile_trips
from tests.factories import candidate, separable_ledger, ticket


def _labels(rows):
    return reconcile_trips(rows)["labels"]


def test_features_use_only_pre_dispatch_conditions():
    row = candidate("C1", crew_minutes=999.0, receipt="yes", receipt_id="RC-X",
                    trip_outcome="aborted", aborted="yes", furniture_id="F-SECRET")
    features = risk_features(row)
    # 特征键里只能出现白名单条件与交叉项。
    assert all(not key.startswith(("crew", "receipt", "trip", "abort", "furniture_id", "case"))
               for key in features)
    # 事后字段无论怎么改，特征都不变。
    row2 = candidate("C1", crew_minutes=1.0, receipt="", receipt_id="",
                    trip_outcome="completed", aborted="no", furniture_id="F-OTHER")
    assert risk_features(row2) == features
    # 关键派车前条件确实进入向量。
    assert features["clearance/10"] == (row["turn_cm"] - row["section_cm"]) / 10
    assert features["furniture=sofa|stair=winder"] == 1
    assert "building=B01" in features


def test_tiny_sample_is_insufficient_and_gives_no_probability():
    rows = [ticket(f"T{i}", building=f"B{i}", trip_no=1) for i in range(4)]
    bundle = build_risk_bundle(_labels(rows), {})
    assert bundle["status"] == "insufficient_samples"
    assert bundle["model"] is None
    assert any("样本量" in reason or "正样本" in reason for reason in bundle["reasons"])
    score = score_candidate(candidate(), bundle)
    assert score["risk_status"] == "insufficient_samples"
    assert score["first_trip_abort_risk"] is None
    assert score["risk_line_reached"] is None


def test_separable_ledger_estimated_and_buildings_held_out():
    rows = separable_ledger()
    bundle = build_risk_bundle(_labels(rows), {})
    assert bundle["status"] == "estimated", bundle["reasons"]
    validation = bundle["validation"]
    held = set(validation["held_out_buildings"])
    trained = set(validation["training_buildings"])
    assert held and held.isdisjoint(trained)
    assert validation["held_out_first_trips"] >= 1
    # 逐栋留出：每栋楼都被整栋留出复核过。
    loo = validation["leave_one_building_out"]
    assert set(loo["buildings_held_out"]) == {f"B{i:02d}" for i in range(1, 7)}
    assert loo["roc_auc"] is not None and loo["roc_auc"] > 0.8
    assert validation["roc_auc"] is not None and validation["roc_auc"] > 0.8


def test_high_risk_candidate_crosses_leader_line_low_risk_does_not():
    rows = separable_ledger()
    bundle = build_risk_bundle(_labels(rows), {"abort_risk_threshold": 0.5})
    high = candidate("CH", furniture="sofa", stair="winder", detachable="no",
                     kg=90, flights=6, turn_cm=92, section_cm=80, volume=2.2, building="B06")
    low = candidate("CL", furniture="desk", stair="straight", detachable="yes",
                    kg=30, flights=1, turn_cm=130, section_cm=80, volume=0.5, building="B06")
    high_score = score_candidate(high, bundle)
    low_score = score_candidate(low, bundle)
    assert high_score["risk_status"] == "estimated"
    assert low_score["risk_status"] == "estimated"
    assert high_score["first_trip_abort_risk"] > 0.5
    assert low_score["first_trip_abort_risk"] < 0.5
    assert high_score["risk_line_reached"] is True
    assert low_score["risk_line_reached"] is False

    strict = build_risk_bundle(_labels(rows), {"abort_risk_threshold": 0.999})
    strict_high = score_candidate(high, strict)
    assert strict_high["risk_threshold"] == 0.999
    assert strict_high["risk_line_reached"] is False or high_score["first_trip_abort_risk"] >= 0.999


def test_unseen_combination_is_per_candidate_insufficient():
    rows = separable_ledger()
    bundle = build_risk_bundle(_labels(rows), {})
    piano = candidate("CP", furniture="piano", stair="dogleg", detachable="no",
                      kg=85, flights=3, turn_cm=105, section_cm=87, volume=1.5)
    gaps = candidate_support_gaps(piano, bundle)
    assert any("piano" in gap for gap in gaps)
    score = score_candidate(piano, bundle)
    assert score["risk_status"] == "insufficient_samples"
    assert score["first_trip_abort_risk"] is None


def test_numeric_out_of_range_is_insufficient():
    rows = separable_ledger()
    bundle = build_risk_bundle(_labels(rows), {})
    extreme = candidate("CE", kg=999, flights=20, turn_cm=500, section_cm=80, volume=90)
    score = score_candidate(extreme, bundle)
    assert score["risk_status"] == "insufficient_samples"
    assert score["risk_reasons"]


@pytest.mark.parametrize("options", [
    {"abort_risk_threshold": 1.5}, {"abort_risk_threshold": -0.1},
    {"abort_risk_threshold": "high"}, {"min_risk_samples": 0},
    {"min_risk_buildings": 1.5}, {"risk_random_state": "x"},
])
def test_invalid_risk_options(options):
    with pytest.raises(ValueError):
        risk_settings(options)


def test_alias_option_names_and_conflict():
    config = risk_settings({"risk_threshold": 0.7, "min_abort_samples": 30})
    assert config["abort_risk_threshold"] == 0.7
    assert config["min_risk_samples"] == 30
    with pytest.raises(ValueError):
        risk_settings({"abort_risk_threshold": 0.4, "risk_threshold": 0.8})


def test_defaults_match_brief():
    config = risk_settings({})
    assert config["abort_risk_threshold"] == RISK_OPTION_DEFAULTS["abort_risk_threshold"] == 0.5
    assert config["min_risk_samples"] >= 1
