import csv
import io
import json

import pytest

from src.business.demo import roster_only_rows, rows as demo_rows
from src.business.model import calculate
from src.csv_input import parse_csv


def test_demo_full_ledger_separates_risk_and_insufficient():
    result = calculate(demo_rows(), {"abort_risk_threshold": 0.5})
    risk = result["metrics"]["risk"]
    assert risk["status"] == "estimated"
    assert risk["labeled_first_trips"] == 168
    assert risk["aborted_first_trips"] == 30
    # 整栋楼留出验证确实发生且有判别力。
    assert risk["validation"]["roc_auc"] > 0.8
    assert risk["validation"]["leave_one_building_out"]["roc_auc"] > 0.8

    by_id = {item["case_id"]: item for item in result["items"]}
    assert set(by_id) == {"YM-01", "YM-02", "YM-03", "YM-04", "YM-05", "YM-06"}
    for item in result["items"]:
        assert item["risk_status"] in ("estimated", "insufficient_samples")
        assert item["risk_threshold"] == 0.5
        if item["risk_status"] == "estimated":
            assert 0.0 <= item["first_trip_abort_risk"] <= 1.0
        else:
            assert item["first_trip_abort_risk"] is None and item["risk_reasons"]

    # YM-02 是高风险盘旋梯沙发不可拆：风险线命中 -> 踏勘，且不进车位/工时分配。
    ym02 = by_id["YM-02"]
    assert ym02["action"] == "survey_staircase"
    assert ym02["survey_basis"] == "first_trip_abort_risk"
    assert ym02["risk_line_reached"] is True
    assert "planned_crew_minutes" not in ym02
    assert "van_slot" not in ym02

    # YM-01/YM-05 低风险 -> 正常估时派车。
    assert by_id["YM-01"]["action"] == "dispatch_van"
    assert by_id["YM-01"]["first_trip_abort_risk"] < 0.5
    assert by_id["YM-05"]["action"] == "dispatch_van"

    # YM-04 钢琴是历史未见家具 -> 样本不足，走人工组合，不硬给概率。
    assert by_id["YM-04"]["risk_status"] == "insufficient_samples"
    assert by_id["YM-04"]["first_trip_abort_risk"] is None
    assert by_id["YM-04"]["action"] == "manual_unseen_combination"

    # 结果必须可严格 JSON 序列化（worker 的硬性要求）。
    json.dumps(result, allow_nan=False)


def test_roster_only_batch_reports_insufficient_and_keeps_legacy_dispatch():
    result = calculate(roster_only_rows(), {})
    risk = result["metrics"]["risk"]
    assert risk["status"] == "insufficient_samples"
    assert any("正样本" in reason for reason in risk["insufficient_reasons"])
    # 没有中止回执时，旧的工时排班行为保持不变（YM-02 回到正常排队）。
    by_id = {item["case_id"]: item for item in result["items"]}
    assert by_id["YM-02"]["risk_status"] == "insufficient_samples"
    assert by_id["YM-02"]["action"] in ("dispatch_van", "next_crew_shift", "next_vehicle")
    assert result["metrics"]["minute_model_status"] == "estimated"


def test_supplemented_receipts_enable_new_scoring_but_batch_digest_changes():
    partial = roster_only_rows()
    full = demo_rows()
    r_partial = calculate(partial, {})
    r_full_a = calculate(full, {})
    r_full_b = calculate(full, {})
    # 排队任务重试：同批输入重复计算结果完全一致。
    assert json.dumps(r_full_a, sort_keys=True, ensure_ascii=False) == \
        json.dumps(r_full_b, sort_keys=True, ensure_ascii=False)
    digest_partial = r_partial["metrics"]["risk"]["receipt_batch"]["batch_digest"]
    digest_full = r_full_a["metrics"]["risk"]["receipt_batch"]["batch_digest"]
    assert digest_partial != digest_full
    assert r_partial["metrics"]["risk"]["status"] == "insufficient_samples"
    assert r_full_a["metrics"]["risk"]["status"] == "estimated"
    # 新批次里 30 件家具的「第二趟完单 + 首趟中止」对账护栏事件被计数。
    assert r_full_a["metrics"]["risk"]["reconciliation"]["overwrite_guard_events"] == 30


def test_legacy_14_column_csv_still_parses_and_runs():
    """旧版 deck CSV（无任何趟次/回执/楼栋列）必须继续可用，风险显式样本不足。"""
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=[
        "case_id", "cohort", "batch", "furniture", "stair", "detachable",
        "kg", "flights", "turn_cm", "section_cm", "volume_m3", "priority", "crew_minutes"])
    writer.writeheader()
    for i in range(42):
        writer.writerow({
            "case_id": f"OLD-H{i:03d}", "cohort": "history", "batch": f"day-{i % 7:02d}",
            "furniture": ["cabinet", "sofa", "desk"][i % 3],
            "stair": ["straight", "dogleg", "winder"][i % 3],
            "detachable": ["yes", "no"][i % 2],
            "kg": 40 + i % 40, "flights": 1 + i % 5,
            "turn_cm": 90 + i % 30, "section_cm": 80,
            "volume_m3": round(0.6 + (i % 10) * 0.15, 3), "priority": 1,
            "crew_minutes": round(30 + i * 1.3, 2),
        })
    writer.writerow({
        "case_id": "OLD-C1", "cohort": "candidate", "batch": "today",
        "furniture": "sofa", "stair": "winder", "detachable": "no",
        "kg": 75, "flights": 4, "turn_cm": 105, "section_cm": 88,
        "volume_m3": 1.5, "priority": 1, "crew_minutes": ""})
    records = parse_csv(buf.getvalue().encode("utf-8"))
    assert all("building" in row for row in records)  # 新列以 None 补齐
    result = calculate(records, {})
    assert result["metrics"]["risk"]["status"] == "insufficient_samples"
    item = result["items"][0]
    assert item["risk_status"] == "insufficient_samples"
    # 工时模型在旧 schema 上照常出预测。
    assert item["action"] in {"dispatch_van", "next_crew_shift", "next_vehicle",
                              "manual_unseen_combination", "manual_outside_history",
                              "survey_staircase"}


def test_chinese_alias_csv_with_trip_receipt_columns():
    buf = io.StringIO(newline="")
    headers = ["工单编号", "队列", "班日", "家具类别", "楼梯形态", "可否拆装", "重量",
               "楼段", "转角净宽(cm)", "家具最窄横截面(cm)", "体积(m3)", "优先级",
               "实测人分钟", "楼栋", "家具编号", "趟次", "回执", "回执编号", "趟次结果", "中止"]
    writer = csv.DictWriter(buf, fieldnames=headers)
    writer.writeheader()
    for i in range(24):
        abort = i < 12
        writer.writerow({
            "工单编号": f"CN-H{i:03d}", "队列": "history", "班日": f"day-{i % 3:02d}",
            "家具类别": "sofa" if abort else "desk",
            "楼梯形态": "winder" if abort else "straight",
            "可否拆装": "no" if abort else "yes",
            "重量": 80 if abort else 35, "楼段": 5 if abort else 1,
            "转角净宽(cm)": 94 if abort else 130,
            "家具最窄横截面(cm)": 88 if abort else 80,
            "体积(m3)": 2.0 if abort else 0.6, "优先级": 1,
            "实测人分钟": 90 if not abort else "",
            "楼栋": f"B{i % 4 + 1:02d}",
            "家具编号": f"CNF{i:03d}", "趟次": 1 if abort else 1,
            "回执": "" if abort else "已回执",
            "回执编号": "" if abort else f"RC-CN{i}",
            "趟次结果": "中止" if abort else "完成",
            "中止": "是" if abort else "否",
        })
    writer.writerow({
        "工单编号": "CN-C1", "队列": "candidate", "班日": "today",
        "家具类别": "sofa", "楼梯形态": "winder", "可否拆装": "no",
        "重量": 80, "楼段": 5, "转角净宽(cm)": 94, "家具最窄横截面(cm)": 88,
        "体积(m3)": 2.0, "优先级": 1, "实测人分钟": "",
        "楼栋": "B01", "家具编号": "CNFC1", "趟次": 1,
        "回执": "", "回执编号": "", "趟次结果": "", "中止": ""})
    records = parse_csv(buf.getvalue().encode("utf-8"))
    result = calculate(records, {"abort_risk_threshold": 0.5})
    risk = result["metrics"]["risk"]
    assert risk["status"] == "estimated", risk["insufficient_reasons"]
    assert risk["aborted_first_trips"] == 12
    item = result["items"][0]
    assert item["case_id"] == "CN-C1"
    assert item["risk_status"] == "estimated"
    assert item["first_trip_abort_risk"] >= 0.5
    assert item["action"] == "survey_staircase"
    assert item["survey_basis"] == "first_trip_abort_risk"


def test_threshold_option_controls_gate():
    result_low = calculate(demo_rows(), {"abort_risk_threshold": 0.99})
    by_id = {i["case_id"]: i for i in result_low["items"]}
    # YM-02 的风险约 0.98 < 0.99 -> 不再走风险踏勘门（仍可能被其它规则分流）。
    assert by_id["YM-02"]["risk_line_reached"] is False
    assert by_id["YM-02"]["action"] != "survey_staircase" or \
        by_id["YM-02"].get("disposition_reason") != "first_trip_abort_risk_line_reached"


def test_unknown_option_still_rejected():
    with pytest.raises(ValueError):
        calculate(demo_rows(), {"not_a_real_option": 1})
