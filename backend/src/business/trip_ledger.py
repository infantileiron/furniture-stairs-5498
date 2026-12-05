"""趟次与回执对账：把晚到的趟次记录按「家具编号 + 趟次」对齐。

业务铁律（派班前的首趟中止估分依赖这些规则）：

1. 晚到记录按 ``(furniture_id, trip_no)`` 与值班表/其它趟次记录对上，
   匹配键只有家具编号和趟次，不依赖 case_id 是否相同；
2. 同一家具第二趟及以后的完单、回执，不得覆盖首趟（trip_no == 1）的中止标签；
3. 没有回执的记录不算搬成：既不能作为完单负样本，也不能把首趟中止洗白；
4. 对账只产出标签与统计，不做任何估分；估分特征只允许派车前已知条件
   （见 :mod:`src.business.abort_risk` 的白名单）。

输入行是 ``csv_input.parse_csv`` 归一化后的字典（规范列名），也兼容直接传入
带中文/别名表头的原始字典。
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any

# 规范字段 -> 可接受的别名（全部按 strip().lower() 匹配，中文原样）。
FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "case_id": ("case id", "ticket_id", "ticket_no", "record_id", "工单编号", "工单号", "记录编号", "工单"),
    "cohort": ("cohort", "队列", "数据组"),
    "batch": ("batch", "batch_id", "day", "班日", "班次", "批次"),
    "furniture": ("furniture_type", "furniture_category", "家具类别", "家具类型", "家具"),
    "stair": ("stair_type", "stair_form", "楼梯形态", "楼梯类型", "楼梯"),
    "detachable": ("disassembly", "can_detach", "可否拆装", "可拆装", "能否拆装", "拆装"),
    "kg": ("weight_kg", "weight", "重量kg", "重量(kg)", "重量", "体重"),
    "flights": ("flight_count", "stair_flights", "flights_count", "楼段数", "楼层数", "梯段", "楼段"),
    "turn_cm": ("turn_clearance_cm", "turn_width_cm", "turning_cm", "转角净宽_cm", "转角净宽(cm)", "转角宽(cm)", "转角净宽", "转角宽度", "转角"),
    "section_cm": ("section_width_cm", "narrowest_cm", "cross_section_cm", "家具最窄横截面_cm", "家具最窄横截面(cm)", "最窄截面", "截面宽", "横截面"),
    "volume_m3": ("volume", "volume_cbm", "体积m3", "体积(m3)", "体积", "容积"),
    "priority": ("priority_level", "优先级", "优先"),
    "crew_minutes": ("crew_minute", "measured_minutes", "actual_minutes", "人分钟", "实测人分钟", "实际工时", "工时"),
    "building": ("building_id", "building_no", "building_code", "building_name", "block", "block_id", "楼栋编号", "楼栋号", "楼号", "楼栋", "楼宇", "楼"),
    "furniture_id": ("furniture_no", "furniture_code", "furniture_key", "furniture_ref", "item_id", "item_no", "家具编号", "家具ID", "家具号", "家具编码", "家具标识"),
    "trip_no": ("trip", "trip_index", "trip_number", "trip_seq", "trip_sequence", "attempt_no", "趟次号", "趟次", "第几趟", "运输趟次", "车次"),
    "receipt": ("has_receipt", "receipted", "receipt_status", "receipt_state", "回执状态", "是否有回执", "是否回执", "有无回执", "回执"),
    "receipt_id": ("receipt_no", "receipt_number", "receipt_ref", "回执编号", "回执号", "回执单号"),
    "trip_outcome": ("outcome", "trip_status", "trip_result", "record_status", "status", "result", "move_status", "趟次结果", "趟次状态", "结果", "状态", "运输结果"),
    "aborted": ("is_aborted", "abort_flag", "first_trip_aborted", "first_trip_abort",
                "first_trip_abort_flag", "first_trip_aborted_flag", "aborted_flag",
                "abort", "是否中止", "是否首趟中止", "首趟中止", "中止标记", "中止"),
    "record_type": ("source", "record_source", "type", "记录类型", "数据来源", "来源"),
}

_TRUTHY = {
    "yes", "y", "true", "t", "1", "have", "has", "received", "done",
    "有", "是", "真", "已回执", "有回执", "收到回执", "回执已收",
}
_FALSY = {
    "no", "n", "false", "f", "0", "none", "null", "missing",
    "无", "否", "没有", "未", "未回执", "无回执", "没有回执", "缺失",
}
_ABORT_EXACT = {
    "aborted", "abort", "failed", "failure", "fail", "stuck", "blocked",
    "interrupted", "cancelled", "canceled", "中止", "中断", "失败", "卡住",
    "卡梯", "卡在楼梯", "卡在转角", "未能搬成", "未搬成", "取消",
}
_COMPLETE_EXACT = {
    "completed", "complete", "done", "success", "succeeded", "successful",
    "finished", "moved", "delivered", "received", "完单", "完成", "搬成",
    "已搬成", "已完成", "已送达", "送达", "签收", "回执完成",
}
_ABORT_SUBSTR = ("abort", "stuck", "blocked", "fail", "中止", "中断", "卡住", "卡在", "失败", "未搬成", "未能")
_NEGATION_PREFIX = ("not_", "no_", "un", "non_")
_NEGATION_CN = ("未", "无", "没")


def _norm_key(key: Any) -> str:
    return str(key).strip().lower()


def pick(row: dict[str, Any], canonical: str) -> Any:
    """按规范名/别名从行里取值，兼容大小写与中文表头。"""
    if canonical in row and row[canonical] not in (None, ""):
        return row[canonical]
    wanted = {canonical.strip().lower()}
    for alias in FIELD_ALIASES.get(canonical, ()):  # pragma: no cover - trivial
        wanted.add(alias.strip().lower())
    for key, value in row.items():
        if value in (None, ""):
            continue
        if _norm_key(key) in wanted:
            return value
    return row.get(canonical)


def parse_trip_no(value: Any) -> int:
    """趟次号必须是 >=1 的整数；空值按第一趟处理。"""
    if value is None or value == "":
        return 1
    if isinstance(value, bool):
        raise ValueError("趟次号必须是正整数")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"趟次号无法解析: {value!r}") from exc
    if not math.isfinite(number) or number < 1 or int(number) != number:
        raise ValueError(f"趟次号必须是 >=1 的整数: {value!r}")
    return int(number)


def receipt_present(row: dict[str, Any]) -> bool:
    """该趟是否有回执：回执编号非空，或回执标记为肯定值。

    只有空白/明确否定才算「没回执」；一个非空的回执值视为回执凭证。
    """
    receipt_id = pick(row, "receipt_id")
    if receipt_id is not None and str(receipt_id).strip() and str(receipt_id).strip().lower() not in {"none", "null", "nan"}:
        return True
    raw = pick(row, "receipt")
    if raw is None or str(raw).strip() == "":
        return False
    text = str(raw).strip().lower()
    if text in _FALSY:
        return False
    if text in _TRUTHY:
        return True
    # 形如 "RC-2026-009" 的回执号，或「已收到回执」之类的自由文本。
    if any(word in text for word in ("回执", "receipt")) and not any(
        neg in text for neg in ("未回执", "无回执", "没有回执", "not receipt", "no receipt")
    ):
        return True
    return text not in _FALSY


def classify_outcome(value: Any) -> str | None:
    """把自由文本的趟次结果归一为 ``aborted`` / ``completed`` / ``None``。"""
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    if text in _ABORT_EXACT:
        return "aborted"
    if text in _COMPLETE_EXACT:
        return "completed"
    negated = text.startswith(_NEGATION_PREFIX) or any(neg in text for neg in _NEGATION_CN)
    has_abort_word = any(word in text for word in _ABORT_SUBSTR)
    has_complete_word = any(word in text for word in ("complete", "success", "done", "moved", "完成", "搬成", "完单", "送达", "签收"))
    if has_abort_word and not (negated and not has_complete_word):
        return "aborted"
    if has_complete_word and not negated:
        return "completed"
    return None


def explicit_abort_flag(row: dict[str, Any]) -> bool:
    raw = pick(row, "aborted")
    if raw is None or str(raw).strip() == "":
        return False
    text = str(raw).strip().lower()
    if text in _TRUTHY:
        return True
    if text in _FALSY:
        return False
    return classify_outcome(raw) == "aborted"


def is_completed_evidence(row: dict[str, Any]) -> bool:
    """该记录能否证明某一趟搬成：必须有回执，或它本身是已复盘的实测完单。

    ``crew_minutes`` 是历史已下运并复盘的实测人分钟，属于值班表保留的完单；
    晚到的状态文本若没有回执，则不算搬成。
    """
    if receipt_present(row):
        return True
    minutes = pick(row, "crew_minutes")
    if minutes not in (None, ""):
        try:
            if float(minutes) > 0:
                return True
        except (TypeError, ValueError):
            pass
    return False


@dataclass
class FirstTripLabel:
    furniture_id: str
    building: str | None
    aborted: int | None  # 1=首趟中止, 0=首趟已回执搬成, None=证据不足不打标
    representative_case_id: str
    feature_row: dict[str, Any]
    trip1_record_ids: list[str] = field(default_factory=list)
    abort_evidence_ids: list[str] = field(default_factory=list)
    later_trip_record_ids: list[str] = field(default_factory=list)
    receipt_on_trip1: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "furniture_id": self.furniture_id,
            "building": self.building,
            "aborted": self.aborted,
            "representative_case_id": self.representative_case_id,
            "feature_row": self.feature_row,
            "trip1_record_ids": self.trip1_record_ids,
            "abort_evidence_ids": self.abort_evidence_ids,
            "later_trip_record_ids": self.later_trip_record_ids,
            "receipt_on_trip1": self.receipt_on_trip1,
            "notes": self.notes,
        }


def _furniture_key(row: dict[str, Any]) -> str:
    furniture_id = pick(row, "furniture_id")
    if furniture_id is not None and str(furniture_id).strip():
        return str(furniture_id).strip()
    return str(pick(row, "case_id"))


def receipt_batch_digest(rows: list[dict[str, Any]]) -> str:
    """对入队批次的全部记录做稳定指纹（重试必须得到同一指纹）。"""
    canonical = json.dumps(
        sorted(rows, key=lambda row: str(row.get("case_id", ""))),
        ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def reconcile_trips(history_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """按家具编号+趟次对账，产出首趟标签与对账统计。

    返回字典包含：

    - ``labels``: :class:`FirstTripLabel` 列表（每家具一条，只描述首趟）；
    - ``stats``: 对账计数（含「后续完单未覆盖首趟中止」「无回执不算搬成」等）；
    - ``trip_keys``: 匹配到的 ``(furniture_id, trip_no)`` 键。
    """
    grouped: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for row in history_rows:
        key = _furniture_key(row)
        trip_no = parse_trip_no(pick(row, "trip_no"))
        grouped.setdefault(key, []).append((trip_no, row))

    labels: list[FirstTripLabel] = []
    trip_keys: set[tuple[str, int]] = set()
    matched_key_groups = 0
    multi_record_keys = 0
    receiptless_claim_completed = 0
    later_receipted_completions = 0
    overwrite_guard_events = 0
    receipt_records = 0
    abort_records = 0

    for furniture_id in sorted(grouped):
        trip_records = grouped[furniture_id]
        by_trip: dict[int, list[dict[str, Any]]] = {}
        for trip_no, row in trip_records:
            by_trip.setdefault(trip_no, []).append(row)
            trip_keys.add((furniture_id, trip_no))
        matched_key_groups += len(by_trip)
        if any(len(records) > 1 for records in by_trip.values()):
            multi_record_keys += sum(1 for records in by_trip.values() if len(records) > 1)

        trip1 = by_trip.get(1, [])
        later_ids: list[str] = []
        for trip_no, records in sorted(by_trip.items()):
            for row in records:
                if receipt_present(row):
                    receipt_records += 1
                outcome = classify_outcome(pick(row, "trip_outcome"))
                if outcome == "aborted" or explicit_abort_flag(row):
                    abort_records += 1
                if trip_no >= 2:
                    later_ids.append(str(pick(row, "case_id")))
                    # 晚到记录里声称完单、却没有回执、也没有复盘人分钟的，不计搬成。
                    if (outcome == "completed" or _has_completion_text(row)) and not receipt_present(row) and not _has_reviewed_minutes(row):
                        receiptless_claim_completed += 1
                    if is_completed_evidence(row):
                        later_receipted_completions += 1

        if not trip1:
            # 只有第二趟及以后的记录（例如值班表只留了完单且趟次标为 2）：
            # 首趟情况没有任何记录可对账，不能臆造首趟标签。
            all_rows = [row for _trip_no, row in trip_records]
            labels.append(FirstTripLabel(
                furniture_id=furniture_id,
                building=_building_of(all_rows),
                aborted=None,
                representative_case_id=str(pick(trip_records[0][1], "case_id")),
                feature_row=dict(trip_records[0][1]),
                later_trip_record_ids=later_ids,
                notes=["缺少 trip_no=1 的记录，首趟标签未知"],
            ))
            continue

        abort_evidence = [
            str(pick(row, "case_id")) for row in trip1
            if classify_outcome(pick(row, "trip_outcome")) == "aborted" or explicit_abort_flag(row)
        ]
        trip1_receipt = any(receipt_present(row) for row in trip1)
        trip1_completed = any(is_completed_evidence(row) for row in trip1)
        representative = _most_complete(trip1)
        notes: list[str] = []

        if abort_evidence:
            aborted: int | None = 1
            notes.append("首趟存在中止记录；后续趟次完单不覆盖该标签")
            if later_receipted_completions and later_ids:
                overwrite_guard_events += 1
        elif trip1_receipt or trip1_completed:
            aborted = 0
            if trip1_receipt:
                notes.append("首趟有回执，判为未中止")
            else:
                notes.append("首趟为已复盘完单（实测人分钟），判为未中止")
        else:
            aborted = None
            notes.append("首趟无中止证据且无回执/完单凭证，标签留空（不计负样本）")

        if len(abort_evidence) > 1:
            notes.append(f"首趟有 {len(abort_evidence)} 条中止记录")
        labels.append(FirstTripLabel(
            furniture_id=furniture_id,
            building=_building_of(trip1),
            aborted=aborted,
            representative_case_id=str(pick(representative, "case_id")),
            feature_row=dict(representative),
            trip1_record_ids=[str(pick(row, "case_id")) for row in trip1],
            abort_evidence_ids=abort_evidence,
            later_trip_record_ids=later_ids,
            receipt_on_trip1=trip1_receipt,
            notes=notes,
        ))

    labeled = [label for label in labels if label.aborted is not None]
    stats = {
        "history_records": len(history_rows),
        "furniture_count": len(grouped),
        "trip_key_count": len(trip_keys),
        "matched_trip_keys": matched_key_groups,
        "multi_record_trip_keys": multi_record_keys,
        "receipt_records": receipt_records,
        "abort_records": abort_records,
        "first_trip_labels": len(labels),
        "labeled_first_trips": len(labeled),
        "aborted_first_trips": sum(1 for label in labeled if label.aborted == 1),
        "completed_first_trips": sum(1 for label in labeled if label.aborted == 0),
        "unlabeled_first_trips": sum(1 for label in labels if label.aborted is None),
        "later_trip_records": sum(len(label.later_trip_record_ids) for label in labels),
        "later_receipted_completions": later_receipted_completions,
        "overwrite_guard_events": overwrite_guard_events,
        "receiptless_claim_completed": receiptless_claim_completed,
        "match_rule": "furniture_id + trip_no",
        "no_receipt_means_not_moved": True,
        "later_completion_does_not_overwrite_first_abort": True,
    }
    return {"labels": labels, "stats": stats, "trip_keys": sorted(trip_keys)}


def _has_completion_text(row: dict[str, Any]) -> bool:
    raw = pick(row, "trip_outcome")
    if raw is None:
        return False
    text = str(raw).lower()
    return any(word in text for word in ("complete", "success", "done", "moved", "完成", "搬成", "完单", "送达", "签收"))


def _has_reviewed_minutes(row: dict[str, Any]) -> bool:
    minutes = pick(row, "crew_minutes")
    if minutes in (None, ""):
        return False
    try:
        return float(minutes) > 0
    except (TypeError, ValueError):
        return False


def _building_of(records: list[dict[str, Any]]) -> str | None:
    for row in records:
        building = pick(row, "building")
        if building not in (None, ""):
            return str(building).strip()
    return None


def _most_complete(records: list[dict[str, Any]]) -> dict[str, Any]:
    """选条件字段最全的一条首趟记录作为特征载体（不引入任何结果字段）。"""
    required = ("furniture", "stair", "detachable", "kg", "flights", "turn_cm", "section_cm", "volume_m3")

    def score(row: dict[str, Any]) -> int:
        return sum(1 for key in required if pick(row, key) not in (None, ""))

    return max(records, key=score)


# 便于按业务语言调用的别名。
match_late_records = reconcile_trips
build_first_trip_labels = lambda rows: reconcile_trips(rows)["labels"]  # noqa: E731
