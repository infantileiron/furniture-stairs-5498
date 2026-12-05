"""首趟中止风险的门面接口（risk-only 视图）。

完整派班计算请用 :func:`src.business.model.calculate`（风险 + 工时 + 容量）；
本模块把「对账 -> 整栋楼留出验证 -> 估分 -> 风险线处置」串成一条独立链路，
便于脚本、测试或外部调用方直接使用。
"""

from __future__ import annotations

from typing import Any

from .abort_risk import (
    build_risk_bundle,
    risk_action,
    risk_metrics,
    risk_settings,
    score_candidate,
)
from .trip_ledger import receipt_batch_digest, reconcile_trips


def assess_first_trip_risk(rows: list[dict[str, Any]], options: dict[str, Any] | None = None) -> dict[str, Any]:
    """对一批工单执行首趟中止风险估分，返回 ``{"metrics": ..., "items": ...}``。"""
    config = risk_settings(options)
    history = [row for row in rows if row.get("cohort") == "history"]
    candidates = sorted(
        (row for row in rows if row.get("cohort") == "candidate"),
        key=lambda row: row.get("case_id", ""),
    )
    ledger = reconcile_trips(history)
    bundle = build_risk_bundle(ledger["labels"], config)
    digest = receipt_batch_digest(rows)
    metrics = risk_metrics(bundle, ledger["stats"], digest, None)

    items = []
    for row in candidates:
        score = score_candidate(row, bundle)
        items.append({
            "case_id": row["case_id"],
            **score,
            "risk_action": risk_action(score),
            "action": "survey_staircase" if score["risk_status"] == "estimated" and score["risk_line_reached"]
            else ("manual_risk_samples" if score["risk_status"] == "insufficient_samples"
                  else "risk_below_line"),
        })
    return {"metrics": metrics, "items": items}


# 便于按不同命名习惯调用。
run_risk_assessment = assess_first_trip_risk
evaluate_first_trip_risk = assess_first_trip_risk
