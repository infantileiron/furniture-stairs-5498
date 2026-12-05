"""派车前首趟中止概率估分。

约束（对应值班规则）：

* 特征只允许使用派车前已知的工单条件：家具类别、楼梯形态、可否拆装、
  重量、楼段、转角净宽、家具最窄横截面、体积、优先级、楼栋。
  回执、趟次结果、实测人分钟等事后字段一律不进特征（见 :func:`risk_features`
  的白名单，``feature_row`` 本身只承载工单字段）。
* 验证按整栋楼留出（group = building）：单次分组留出 + 逐栋留出复核，
  同一栋楼的所有首趟记录不会同时出现在训练和验证两侧。
* 样本不足时不硬给概率：``risk_status="insufficient_samples"`` 且
  ``first_trip_abort_risk=None``，由编排层走人工/补录处置；
  只有支撑充分、且候选落在历史支撑范围内时才输出 ``estimated`` 概率。
* 班长风险线由选项 ``abort_risk_threshold`` 给出（0–1），达到即踏勘、
  不占车位；阈值是运行参数，不写死成业务结论。
"""

from __future__ import annotations

from math import isfinite
from typing import Any

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from .trip_ledger import FirstTripLabel

CATEGORIES = ("furniture", "stair", "detachable", "building")
NUMERIC_LIMIT_FIELDS = ("kg", "flights", "volume_m3", "turn_cm", "section_cm")

RISK_OPTION_DEFAULTS: dict[str, Any] = {
    "abort_risk_threshold": 0.5,
    "min_risk_samples": 20,
    "min_risk_buildings": 2,
    "min_risk_positive": 2,
    "min_risk_negative": 2,
    "risk_random_state": 46,
}

# 选项别名：测试/接线员可能用不同的参数名，统一收敛到规范键。
RISK_OPTION_ALIASES: dict[str, str] = {
    "risk_threshold": "abort_risk_threshold",
    "first_trip_abort_threshold": "abort_risk_threshold",
    "first_trip_risk_threshold": "abort_risk_threshold",
    "abort_threshold": "abort_risk_threshold",
    "risk_line": "abort_risk_threshold",
    "survey_risk_line": "abort_risk_threshold",
    "min_abort_samples": "min_risk_samples",
    "risk_min_samples": "min_risk_samples",
    "min_risk_building": "min_risk_buildings",
    "risk_random_seed": "risk_random_state",
}
RISK_OPTION_KEYS = tuple(RISK_OPTION_DEFAULTS) + tuple(RISK_OPTION_ALIASES)


def risk_settings(options: dict[str, Any] | None) -> dict[str, Any]:
    """解析并校验首趟风险参数；非风险参数（排班容量等）由 dispatch.settings 处理。"""
    options = options or {}
    config = dict(RISK_OPTION_DEFAULTS)
    provided: dict[str, tuple[Any, str]] = {}
    for key, value in options.items():
        canonical = RISK_OPTION_ALIASES.get(key, key)
        if canonical not in RISK_OPTION_DEFAULTS:
            continue
        if canonical in provided and provided[canonical][0] != value:
            raise ValueError(f"风险参数 {key} 与 {provided[canonical][1]} 给出的值冲突")
        provided[canonical] = (value, key)
    for canonical, (value, _source) in provided.items():
        config[canonical] = value

    threshold = config["abort_risk_threshold"]
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not isfinite(float(threshold)) \
            or not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("abort_risk_threshold 须为 0–1 之间的数值（班长风险线）")
    config["abort_risk_threshold"] = float(threshold)

    for key in ("min_risk_samples", "min_risk_buildings", "min_risk_positive", "min_risk_negative"):
        value = config[key]
        if isinstance(value, bool) or type(value) is not int or value < 1:
            raise ValueError(f"{key} 须为正整数")
    seed = config["risk_random_state"]
    if isinstance(seed, bool) or type(seed) is not int:
        raise ValueError("risk_random_state 须为整数")
    return config


def risk_features(row: dict[str, Any]) -> dict[str, Any]:
    """仅从派车前已知工单条件构造特征（白名单，禁止加入任何结果字段）。"""
    clearance = float(row["turn_cm"]) - float(row["section_cm"])
    features: dict[str, Any] = {
        "kg/10": float(row["kg"]) / 10.0,
        "flights": float(row["flights"]),
        "volume": float(row["volume_m3"]),
        "clearance/10": clearance / 10.0,
        "priority": float(row.get("priority", 1) or 1),
    }
    for name in CATEGORIES:
        value = row.get(name)
        if value is not None and str(value).strip() != "":
            features[f"{name}={value}"] = 1
    features[f"furniture={row['furniture']}|stair={row['stair']}"] = 1
    features[f"furniture={row['furniture']}|detachable={row['detachable']}"] = 1
    features[f"stair={row['stair']}|detachable={row['detachable']}"] = 1
    return features


def _hasher() -> FeatureHasher:
    return FeatureHasher(n_features=128, input_type="dict", alternate_sign=True)


def _fit_logistic(x, y, seed: int) -> LogisticRegression:
    return LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs", random_state=seed).fit(x, y)


def _safe_auc(y_true: np.ndarray, proba: np.ndarray) -> float | None:
    if len(set(y_true.tolist())) < 2:
        return None
    try:
        return round(float(roc_auc_score(y_true, proba)), 4)
    except ValueError:
        return None


def _grouped_holdout_metrics(labels: list[FirstTripLabel], config: dict[str, Any]) -> dict[str, Any]:
    """按楼栋分组留出的验证指标（整栋楼不跨训练/验证）。"""
    rows = [label.feature_row for label in labels]
    y = np.asarray([label.aborted for label in labels], dtype=int)
    groups = np.asarray([label.building or "unknown_building" for label in labels])
    hasher = _hasher()
    x = hasher.transform([risk_features(row) for row in rows])
    n = len(labels)
    metrics: dict[str, Any] = {
        "method": "GroupShuffleSplit by building (whole buildings held out)",
        "held_out_first_trips": 0,
        "held_out_buildings": [],
        "training_buildings": [],
        "roc_auc": None,
        "brier_score": None,
        "accuracy_at_0_5": None,
    }
    try:
        train_idx, test_idx = next(GroupShuffleSplit(
            n_splits=1, test_size=0.25, random_state=config["risk_random_state"]
        ).split(np.arange(n), y, groups=groups))
    except ValueError:
        return metrics

    model = _fit_logistic(x[train_idx], y[train_idx], config["risk_random_state"])
    proba = model.predict_proba(x[test_idx])[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics.update({
        "held_out_first_trips": int(len(test_idx)),
        "held_out_buildings": sorted(set(groups[test_idx].tolist())),
        "training_buildings": sorted(set(groups[train_idx].tolist())),
        "roc_auc": _safe_auc(y[test_idx], proba),
        "brier_score": round(float(brier_score_loss(y[test_idx], proba)), 4),
        "accuracy_at_0_5": round(float(np.mean(pred == y[test_idx])), 4),
    })

    # 逐栋留出复核：每次整栋楼留出，用其余楼栋拟合，汇总全部外推预测。
    loo_proba = np.full(n, np.nan)
    for building in sorted(set(groups.tolist())):
        test_mask = groups == building
        train_mask = ~test_mask
        if train_mask.sum() < config["min_risk_samples"] or len(set(y[train_mask].tolist())) < 2:
            continue
        loo_model = _fit_logistic(x[train_mask], y[train_mask], config["risk_random_state"])
        loo_proba[test_mask] = loo_model.predict_proba(x[test_mask])[:, 1]
    evaluated = ~np.isnan(loo_proba)
    loo: dict[str, Any] = {
        "method": "LeaveOneBuildingOut",
        "evaluated_first_trips": int(evaluated.sum()),
        "buildings_held_out": sorted(set(groups[evaluated].tolist())),
        "roc_auc": _safe_auc(y[evaluated], loo_proba[evaluated]) if evaluated.any() else None,
        "brier_score": round(float(brier_score_loss(y[evaluated], loo_proba[evaluated])), 4) if evaluated.any() else None,
        "accuracy_at_0_5": round(float(np.mean((loo_proba[evaluated] >= 0.5).astype(int) == y[evaluated])), 4) if evaluated.any() else None,
    }
    metrics["leave_one_building_out"] = loo
    return metrics


def _sufficiency_reasons(labels: list[FirstTripLabel], config: dict[str, Any]) -> list[str]:
    labeled = [label for label in labels if label.aborted in (0, 1)]
    reasons: list[str] = []
    n_pos = sum(1 for label in labeled if label.aborted == 1)
    n_neg = len(labeled) - n_pos
    buildings = {label.building or "unknown_building" for label in labeled}
    if len(labeled) < config["min_risk_samples"]:
        reasons.append(
            f"首趟回执标签仅 {len(labeled)} 条，低于最低样本量 {config['min_risk_samples']}")
    if len(buildings) < config["min_risk_buildings"]:
        reasons.append(
            f"覆盖楼栋仅 {len(buildings)} 栋，低于最少 {config['min_risk_buildings']} 栋（需整栋楼留出验证）")
    if n_pos < config["min_risk_positive"]:
        reasons.append(f"首趟中止正样本仅 {n_pos} 条，低于最少 {config['min_risk_positive']} 条")
    if n_neg < config["min_risk_negative"]:
        reasons.append(f"首趟未中止负样本仅 {n_neg} 条，低于最少 {config['min_risk_negative']} 条")
    return reasons


def build_risk_bundle(labels: list[FirstTripLabel], options: dict[str, Any] | None = None) -> dict[str, Any]:
    """拟合首趟中止风险模型；样本不足时返回 ``status=insufficient_samples``。"""
    config = risk_settings(options)
    labeled = [label for label in labels if label.aborted in (0, 1)]
    reasons = _sufficiency_reasons(labels, config)
    base = {
        "status": "insufficient_samples" if reasons else "estimated",
        "threshold": config["abort_risk_threshold"],
        "config": config,
        "labeled_first_trips": len(labeled),
        "aborted_first_trips": sum(1 for label in labeled if label.aborted == 1),
        "buildings": sorted({label.building or "unknown_building" for label in labeled}),
        "reasons": reasons,
        "model": None,
        "hasher": None,
        "validation": None,
        "support": None,
    }
    if reasons:
        return base

    validation = _grouped_holdout_metrics(labeled, config)
    hasher = _hasher()
    x = hasher.transform([risk_features(label.feature_row) for label in labeled])
    y = np.asarray([label.aborted for label in labeled], dtype=int)
    model = _fit_logistic(x, y, config["risk_random_state"])

    support_categories = {
        name: {str(label.feature_row.get(name)) for label in labeled
               if label.feature_row.get(name) not in (None, "")}
        for name in ("furniture", "stair", "detachable")
    }
    support = {
        "categories": support_categories,
        "furniture_stair_combinations": {
            (str(label.feature_row["furniture"]), str(label.feature_row["stair"])) for label in labeled
        },
        "furniture_detachable_combinations": {
            (str(label.feature_row["furniture"]), str(label.feature_row["detachable"])) for label in labeled
        },
        "numeric_limits": {
            name: (
                min(float(label.feature_row[name]) for label in labeled),
                max(float(label.feature_row[name]) for label in labeled),
            )
            for name in NUMERIC_LIMIT_FIELDS
        },
        "buildings": {label.building or "unknown_building" for label in labeled},
        "min_labeled_samples": config["min_risk_samples"],
    }
    base.update({
        "status": "estimated",
        "model": model,
        "hasher": hasher,
        "validation": validation,
        "support": support,
    })
    return base


# 语义别名，便于按业务语言调用。
fit_abort_risk = build_risk_bundle
fit_risk_model = build_risk_bundle


def candidate_support_gaps(row: dict[str, Any], bundle: dict[str, Any]) -> list[str]:
    """候选工单落在历史支撑范围之外的原因（空列表表示可估分）。"""
    if bundle.get("status") != "estimated" or bundle.get("support") is None:
        return ["风险模型样本不足，无法判断候选支撑范围"]
    support = bundle["support"]
    gaps: list[str] = []
    for name in ("furniture", "stair", "detachable"):
        if str(row.get(name)) not in support["categories"][name]:
            gaps.append(f"派车前条件 {name}={row.get(name)} 在首趟回执历史中未出现")
    if (str(row["furniture"]), str(row["stair"])) not in support["furniture_stair_combinations"]:
        gaps.append(f"家具×楼梯组合 {row['furniture']}×{row['stair']} 无首趟回执样本")
    if (str(row["furniture"]), str(row["detachable"])) not in support["furniture_detachable_combinations"]:
        gaps.append(f"家具×可拆状态组合 {row['furniture']}×{row['detachable']} 无首趟回执样本")
    for name in ("kg", "flights", "volume_m3"):
        lower, upper = support["numeric_limits"][name]
        value = float(row[name])
        if not lower <= value <= upper:
            gaps.append(f"{name}={value} 超出历史范围 [{lower:g}, {upper:g}]")
    return gaps


def score_candidate(row: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    """给一条当日候选工单打首趟中止概率；样本/支撑不足时显式返回不足状态。"""
    threshold = bundle.get("threshold", RISK_OPTION_DEFAULTS["abort_risk_threshold"])
    if bundle.get("status") != "estimated":
        return {
            "first_trip_abort_risk": None,
            "first_trip_abort_probability": None,
            "abort_probability": None,
            "risk_status": "insufficient_samples",
            "risk_state": "insufficient_samples",
            "risk_reasons": list(bundle.get("reasons", ["首趟风险模型样本不足"])),
            "risk_threshold": threshold,
            "risk_line_reached": None,
        }
    gaps = candidate_support_gaps(row, bundle)
    if gaps:
        return {
            "first_trip_abort_risk": None,
            "first_trip_abort_probability": None,
            "abort_probability": None,
            "risk_status": "insufficient_samples",
            "risk_state": "insufficient_samples",
            "risk_reasons": gaps,
            "risk_threshold": threshold,
            "risk_line_reached": None,
        }
    features = risk_features(row)
    probability = float(bundle["model"].predict_proba(bundle["hasher"].transform([features]))[0, 1])
    probability = min(1.0, max(0.0, probability))
    return {
        "first_trip_abort_risk": round(probability, 4),
        "first_trip_abort_probability": round(probability, 4),
        "abort_probability": round(probability, 4),
        "risk_status": "estimated",
        "risk_state": "estimated",
        "risk_reasons": [],
        "risk_threshold": threshold,
        "risk_line_reached": bool(probability >= threshold),
    }


def risk_action(score: dict[str, Any]) -> str:
    """风险线处置：达到班长风险线 -> 踏勘（不占车位）；估出且未达线 -> 放行估时。"""
    if score["risk_status"] != "estimated":
        return "manual_risk_samples"
    return "survey_staircase" if score["risk_line_reached"] else "risk_below_line"


def risk_metrics(bundle: dict[str, Any], ledger_stats: dict[str, Any],
                 batch_digest: str, dataset_checksum: str | None) -> dict[str, Any]:
    """组装进 run 结果 ``metrics.risk`` 的可 JSON 化摘要（不含模型对象）。"""
    validation = bundle.get("validation")
    return {
        "status": bundle["status"],
        "threshold": bundle["threshold"],
        "model": "FeatureHasher(128) + LogisticRegression；特征仅限派车前已知条件",
        "labeled_first_trips": bundle["labeled_first_trips"],
        "aborted_first_trips": bundle["aborted_first_trips"],
        "buildings": bundle["buildings"],
        "insufficient_reasons": bundle["reasons"],
        "validation": validation,
        "reconciliation": ledger_stats,
        "receipt_batch": {
            "dataset_checksum": dataset_checksum,
            "batch_digest": batch_digest,
            "snapshot_rule": "run 固定引用入队时的数据集版本；重试只重读同一不可变批次，补到的回执需导入新版本并提交新 run",
        },
        "policy": {
            "line_action": "survey_staircase",
            "line_action_occupies_vehicle_slot": False,
            "insufficient_action": "manual_risk_samples",
        },
    }
