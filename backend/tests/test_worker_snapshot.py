"""worker 层校验与入队批次快照语义（不依赖数据库/Redis 连接）。"""

import json

import pytest

from src.business.demo import rows as demo_rows


def _import_worker():
    try:
        from src import worker  # noqa: F401
        return worker
    except RuntimeError as error:  # 例如解释器版本不是 3.11.2
        pytest.skip(f"src.worker 无法在当前环境导入: {error}")


def test_worker_evaluate_passes_checksum_and_serializes():
    worker = _import_worker()
    rows = demo_rows()
    result = worker.evaluate(rows, {"abort_risk_threshold": 0.5},
                             dataset_checksum="a" * 64)
    assert result["metrics"]["risk"]["receipt_batch"]["dataset_checksum"] == "a" * 64
    # worker 的完整性校验：items 与候选 case_id 一一对应。
    case_ids = {row["case_id"] for row in rows}
    assert {item["case_id"] for item in result["items"]} <= case_ids
    assert len(result["items"]) == len({item["case_id"] for item in result["items"]})
    json.dumps(result, allow_nan=False)


def test_retry_uses_same_enqueued_batch_snapshot():
    """模拟排队任务被租约回收后重试：同一数据集行重复 evaluate，结果必须逐字节一致。"""
    worker = _import_worker()
    rows = demo_rows()
    first = worker.evaluate(rows, {})
    retry = worker.evaluate(rows, {})
    assert json.dumps(first, sort_keys=True, ensure_ascii=False) == \
        json.dumps(retry, sort_keys=True, ensure_ascii=False)
    assert first["metrics"]["risk"]["receipt_batch"]["batch_digest"] == \
        retry["metrics"]["risk"]["receipt_batch"]["batch_digest"]


def test_supplemented_receipts_are_a_new_batch_not_a_retry_swap():
    worker = _import_worker()
    from src.business.demo import roster_only_rows
    old_batch = roster_only_rows()
    new_batch = demo_rows()
    old_result = worker.evaluate(old_batch, {})
    new_result = worker.evaluate(new_batch, {})
    old_snapshot = old_result["metrics"]["risk"]["receipt_batch"]
    new_snapshot = new_result["metrics"]["risk"]["receipt_batch"]
    assert old_snapshot["batch_digest"] != new_snapshot["batch_digest"]
    assert old_result["metrics"]["risk"]["status"] == "insufficient_samples"
    assert new_result["metrics"]["risk"]["status"] == "estimated"
