import json

import pytest

from src.business.trip_ledger import (
    receipt_batch_digest,
    receipt_present,
    reconcile_trips,
    parse_trip_no,
    classify_outcome,
    pick,
)
from tests.factories import ticket


def test_match_late_records_by_furniture_id_and_trip_no():
    rows = [
        ticket("R1", furniture_id="F-7", trip_no=1, receipt="", receipt_id="",
               trip_outcome="aborted", aborted="yes"),
        ticket("R2", furniture_id="F-7", trip_no=1, receipt="yes",
               receipt_id="RC-DUP", trip_outcome="completed"),
        ticket("R3", furniture_id="F-7", trip_no=2, receipt="yes",
               receipt_id="RC-2", trip_outcome="completed"),
    ]
    report = reconcile_trips(rows)
    keys = set(report["trip_keys"])
    assert ("F-7", 1) in keys and ("F-7", 2) in keys
    assert report["stats"]["multi_record_trip_keys"] == 1
    label = next(label for label in report["labels"] if label.furniture_id == "F-7")
    # 同一趟次的两条记录都被对上；首趟有中止证据 -> 中止标签。
    assert set(label.trip1_record_ids) == {"R1", "R2"}
    assert label.aborted == 1
    assert label.abort_evidence_ids == ["R1"]


def test_later_completion_never_overwrites_first_trip_abort():
    rows = [
        ticket("YM-L1", furniture_id="F-9", trip_no=1,
               turn_cm=94, section_cm=88, receipt="", receipt_id="",
               trip_outcome="aborted", aborted="yes"),
        ticket("YM-H1", furniture_id="F-9", trip_no=2,
               turn_cm=94, section_cm=88, crew_minutes=88.0,
               receipt="yes", receipt_id="RC-H1", trip_outcome="completed"),
    ]
    report = reconcile_trips(rows)
    label = report["labels"][0]
    assert label.furniture_id == "F-9"
    assert label.aborted == 1
    assert label.abort_evidence_ids == ["YM-L1"]
    assert label.later_trip_record_ids == ["YM-H1"]
    assert report["stats"]["overwrite_guard_events"] == 1
    assert report["stats"]["later_receipted_completions"] == 1
    # 标签载体必须是首趟记录，而不是第二趟完单行。
    assert label.representative_case_id == "YM-L1"


def test_completion_claim_without_receipt_does_not_count_as_moved():
    rows = [
        # 首趟：声称完成但没有回执、也没有复盘人分钟 -> 不能判负样本。
        ticket("C1", furniture_id="F-2", trip_no=1, receipt="no", receipt_id="",
               trip_outcome="completed", aborted="no", crew_minutes=None),
        # 第二趟：同样只有完单文本、无回执。
        ticket("C2", furniture_id="F-2", trip_no=2, receipt="", receipt_id="",
               trip_outcome="completed", crew_minutes=None),
    ]
    report = reconcile_trips(rows)
    label = report["labels"][0]
    assert label.aborted is None
    assert report["stats"]["unlabeled_first_trips"] == 1
    # 第二趟那条无回执完单文本计入「无回执声称完单」；首趟那条由标签留空体现。
    assert report["stats"]["receiptless_claim_completed"] == 1
    assert report["stats"]["later_receipted_completions"] == 0


def test_receipt_id_alone_is_receipt_evidence():
    row = ticket("X1", receipt="", receipt_id="RC-999")
    assert receipt_present(row) is True
    assert receipt_present(ticket("X2", receipt="no", receipt_id="")) is False
    assert receipt_present(ticket("X3", receipt="", receipt_id="")) is False


def test_reviewed_minutes_are_completion_evidence_for_roster():
    # 值班表完单行没有回执列，但有已复盘实测人分钟 -> 首趟判未中止。
    row = ticket("H9", receipt=None, receipt_id=None, trip_outcome=None,
                 aborted=None, crew_minutes=120.0)
    report = reconcile_trips([row])
    assert report["labels"][0].aborted == 0


def test_chinese_alias_headers_supported_by_pick():
    row = {"家具编号": "F-CN", "趟次": "2", "楼栋": "B8", "回执": "已回执",
           "趟次结果": "中止", "case_id": "CN1"}
    assert pick(row, "furniture_id") == "F-CN"
    assert parse_trip_no(pick(row, "trip_no")) == 2
    assert pick(row, "building") == "B8"
    assert receipt_present(row) is True
    assert classify_outcome(pick(row, "trip_outcome")) == "aborted"


def test_first_trip_abort_flag_column_with_zero_one_values():
    from src.business.trip_ledger import explicit_abort_flag
    assert explicit_abort_flag({"first_trip_abort": "1"}) is True
    assert explicit_abort_flag({"first_trip_abort": "0"}) is False
    assert explicit_abort_flag({"首趟中止": "是"}) is True


@pytest.mark.parametrize("value", ["0", "1.5", "-2", "abc", True])
def test_invalid_trip_no(value):
    with pytest.raises(ValueError):
        parse_trip_no(value)


def test_digest_stable_under_reorder_and_sensitive_to_supplements():
    rows_a = [ticket("A", furniture_id="FA"), ticket("B", furniture_id="FB")]
    rows_b = list(reversed(rows_a))
    assert receipt_batch_digest(rows_a) == receipt_batch_digest(rows_b)
    supplemented = rows_a + [ticket("C", furniture_id="FC", trip_no=1,
                                    receipt="", receipt_id="",
                                    trip_outcome="aborted", aborted="yes")]
    assert receipt_batch_digest(supplemented) != receipt_batch_digest(rows_a)
    # 指纹本身是稳定的十六进制 sha256。
    digest = receipt_batch_digest(rows_a)
    assert len(digest) == 64 and all(ch in "0123456789abcdef" for ch in digest)


def test_label_dict_is_json_serializable():
    report = reconcile_trips([ticket("A")])
    payload = [label.to_dict() for label in report["labels"]]
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
