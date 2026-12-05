from math import ceil

from .abort_risk import build_risk_bundle, risk_metrics, risk_settings, score_candidate
from .dispatch import allocate, settings
from .estimator import features, fit as fit_minutes
from .trip_ledger import receipt_batch_digest, reconcile_trips


def _validate_rows(rows):
    for row in rows:
        if (not 0 < row["kg"] <= 1000 or row["flights"] not in range(1, 50)
                or not 0 < row["volume_m3"] < 100 or not 0 < row["turn_cm"] < 1000
                or not 0 < row["section_cm"] < 1000 or row["priority"] not in (1, 2, 3)
                or row["detachable"] not in ("yes", "no")):
            raise ValueError(f"工单 {row['case_id']} 的重量、楼段、尺寸、可拆标记或优先级无效")
        minutes = row.get("crew_minutes")
        if minutes is not None and not 0 < minutes <= 10080:
            raise ValueError(f"历史工单 {row['case_id']} 的实测人分钟须为正数且不超过 10080")
        trip_no = row.get("trip_no")
        if trip_no is not None and (float(trip_no) < 1 or int(float(trip_no)) != float(trip_no)):
            raise ValueError(f"工单 {row['case_id']} 的趟次号须为 >=1 的整数")
        for key in ("building", "furniture_id", "receipt_id", "receipt", "trip_outcome", "aborted"):
            value = row.get(key)
            if value is not None and len(str(value)) > 150:
                raise ValueError(f"工单 {row['case_id']} 的 {key} 超过 150 字符")


def _fit_minute_channel(minute_rows):
    """工时模型通道：只有带实测人分钟的完单行参与；样本不足时降级而不是拖垮风险估分。"""
    if len(minute_rows) < 36 or len({row["batch"] for row in minute_rows}) < 7:
        return None, (
            f"实测人分钟样本 {len(minute_rows)} 条、班日 "
            f"{len({row['batch'] for row in minute_rows})} 个，未达到 36 条/7 个班日的工时模型门槛"
        )
    try:
        hasher, model, reserve, metrics, support, combinations, limits = fit_minutes(minute_rows)
    except ValueError as error:
        return None, str(error)
    return {
        "hasher": hasher, "model": model, "reserve": reserve, "metrics": metrics,
        "support": support, "combinations": combinations, "limits": limits,
    }, None


def calculate(rows, options, dataset_checksum=None):
    crew_budget, vehicle_capacity = settings(options)
    risk_config = risk_settings(options)
    history = sorted((row for row in rows if row["cohort"] == "history"), key=lambda row: row["case_id"])
    candidates = sorted((row for row in rows if row["cohort"] == "candidate"),
                        key=lambda row: row["case_id"])
    if not candidates:
        raise ValueError("需要至少一条待派单家具记录")
    _validate_rows(rows)

    # —— 通道一：整单人分钟预测与排班（沿用原有岭回归/校准/容量分配）——
    minute_rows = [row for row in history if row.get("crew_minutes") is not None]
    minute_bundle, minute_reason = _fit_minute_channel(minute_rows)

    # —— 通道二：首趟中止风险（趟次/回执对账 -> 整栋楼留出验证 -> 估分）——
    ledger = reconcile_trips(history)
    risk_bundle = build_risk_bundle(ledger["labels"], risk_config)
    batch_digest = receipt_batch_digest(rows)
    risk_section = risk_metrics(risk_bundle, ledger["stats"], batch_digest, dataset_checksum)

    metrics = {"risk": risk_section}
    if minute_bundle is not None:
        metrics.update(minute_bundle["metrics"])
        metrics["minute_model_status"] = "estimated"
    else:
        metrics["minute_model_status"] = "insufficient_samples"
        metrics["minute_reason"] = minute_reason

    items = []
    pending = []
    for row in candidates:
        clearance = row["turn_cm"] - row["section_cm"]
        item = {"case_id": row["case_id"], "priority": row["priority"],
                "clearance_cm": clearance, "volume_m3": row["volume_m3"]}

        score = score_candidate(row, risk_bundle)
        item.update({
            "first_trip_abort_risk": score["first_trip_abort_risk"],
            "risk_status": score["risk_status"],
            "risk_reasons": score["risk_reasons"],
            "risk_threshold": score["risk_threshold"],
            "risk_line_reached": score["risk_line_reached"],
        })

        # 业务硬门线：转角净余不足 6 厘米且无法拆装，先踏勘（与风险概率无关）。
        if clearance < 6:
            item["action"] = "confirm_disassembly" if row["detachable"] == "yes" else "survey_staircase"
            item["disposition_reason"] = "turn_clearance_below_6cm"
            items.append(item)
            continue

        # 班长风险线：估出的首趟中止概率达标 -> 先踏勘，暂不占车位（不进入容量分配）。
        if score["risk_status"] == "estimated" and score["risk_line_reached"]:
            item["action"] = "survey_staircase"
            item["survey_basis"] = "first_trip_abort_risk"
            item["disposition_reason"] = "first_trip_abort_risk_line_reached"
            items.append(item)
            continue

        # 工时模型不可用时，风险通道也无法给出可排的人分钟：显式分流，不假装派车。
        if minute_bundle is None:
            if score["risk_status"] == "insufficient_samples":
                item["action"] = "manual_risk_samples"
                item["disposition_reason"] = "risk_and_minute_samples_insufficient"
            else:
                item["action"] = "awaiting_crew_minutes_model"
                item["disposition_reason"] = "minute_labels_insufficient"
            items.append(item)
            continue

        support = minute_bundle["support"]
        combinations = minute_bundle["combinations"]
        limits = minute_bundle["limits"]
        if (any(row[name] not in known for name, known in support.items())
                or (row["furniture"], row["stair"]) not in combinations):
            item["action"] = "manual_unseen_combination"
            item["disposition_reason"] = "furniture_or_stair_unseen_in_training"
            items.append(item)
            continue
        if any(not lower <= row[name] <= upper for name, (lower, upper) in limits.items()):
            item["action"] = "manual_outside_history"
            item["disposition_reason"] = "numeric_value_outside_history_range"
            items.append(item)
            continue

        predicted = max(1.0, float(minute_bundle["model"].predict(
            minute_bundle["hasher"].transform([features(row)]))[0]))
        item.update(predicted_crew_minutes=round(predicted, 2),
                    planned_crew_minutes=ceil(predicted + minute_bundle["reserve"]))
        if score["risk_status"] == "estimated":
            item["disposition_reason"] = "risk_below_line_proceed_to_crew_estimate"
        else:
            item["disposition_reason"] = "risk_samples_insufficient_but_minute_support_ok"
        pending.append(item)
        items.append(item)

    crew_left, volume_left = allocate(pending, crew_budget, vehicle_capacity)
    metrics.update(available_crew_minutes=crew_budget, unallocated_crew_minutes=crew_left,
                   unallocated_vehicle_m3=volume_left)
    metrics["disposition_counts"] = _count_actions(items)
    return {"metrics": metrics, "items": items}


def _count_actions(items):
    counts: dict[str, int] = {}
    for item in items:
        counts[item["action"]] = counts.get(item["action"], 0) + 1
    return counts
