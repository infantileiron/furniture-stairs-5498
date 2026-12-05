from src.business.risk import assess_first_trip_risk
from tests.factories import candidate, separable_ledger


def test_facade_assessment_shape_and_actions():
    rows = separable_ledger() + [
        candidate("C-HIGH", furniture="sofa", stair="winder", detachable="no",
                  kg=90, flights=6, turn_cm=92, section_cm=80, volume=2.2, building="B06"),
        candidate("C-LOW", furniture="desk", stair="straight", detachable="yes",
                  kg=30, flights=1, turn_cm=130, section_cm=80, volume=0.5, building="B06"),
    ]
    result = assess_first_trip_risk(rows, {"abort_risk_threshold": 0.5})
    assert result["metrics"]["status"] == "estimated"
    by_id = {item["case_id"]: item for item in result["items"]}
    assert by_id["C-HIGH"]["risk_action"] == "survey_staircase"
    assert by_id["C-HIGH"]["action"] == "survey_staircase"
    assert by_id["C-LOW"]["risk_action"] == "risk_below_line"
    # 概率字段的别名同时存在，方便不同调用方对接。
    assert by_id["C-HIGH"]["first_trip_abort_probability"] == by_id["C-HIGH"]["first_trip_abort_risk"]
    assert by_id["C-HIGH"]["abort_probability"] == by_id["C-HIGH"]["first_trip_abort_risk"]


def test_facade_insufficient_without_labels():
    rows = [candidate("C1")]
    result = assess_first_trip_risk(rows, {})
    assert result["metrics"]["status"] == "insufficient_samples"
    assert result["items"][0]["risk_status"] == "insufficient_samples"
    assert result["items"][0]["action"] == "manual_risk_samples"
