#!/usr/bin/env python3
"""首趟中止风险报告命令行。

用法（在 backend/ 目录下）：

    python -I scripts/abort_risk_report.py --demo
    python -I scripts/abort_risk_report.py --csv /path/deck06_move_tickets.csv \
        --threshold 0.5 --out-json /tmp/risk.json --out-csv /tmp/items.csv
    python -I scripts/abort_risk_report.py --write-fixtures /tmp/yf-tickets

``--write-fixtures`` 会写出两份演示批次：完整台账（含晚到中止回执）与
仅值班表完单的旧批次，用于验证「补到的回执可用于新估分」。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.business.demo import roster_only_rows, rows as demo_rows  # noqa: E402
from src.business.model import calculate  # noqa: E402
from src.csv_input import FIELDS, parse_csv  # noqa: E402
from src.exports import as_csv  # noqa: E402


def write_csv(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(FIELDS), extrasaction="ignore")
        writer.writeheader()
        for record in records:
            writer.writerow({key: record.get(key) for key in FIELDS})


def render_summary(result: dict) -> str:
    risk = result["metrics"]["risk"]
    lines = [
        "== 首趟中止风险运行结果 ==",
        f"风险状态: {risk['status']}  (estimated=已估出概率; insufficient_samples=样本不足，未给概率)",
        f"班长风险线: {risk['threshold']}；达线动作: {risk['policy']['line_action']}（不占车位）",
        f"首趟标签: {risk['labeled_first_trips']} 条，其中中止 {risk['aborted_first_trips']} 条，"
        f"楼栋 {len(risk['buildings'])} 栋",
        f"对账: {json.dumps(risk['reconciliation'], ensure_ascii=False)}",
    ]
    if risk["insufficient_reasons"]:
        lines.append("样本不足原因: " + "；".join(risk["insufficient_reasons"]))
    validation = risk.get("validation") or {}
    if validation:
        lines.append(
            f"整栋楼留出: 留出楼栋 {validation.get('held_out_buildings')}，"
            f"AUC={validation.get('roc_auc')}，Brier={validation.get('brier_score')}，"
            f"准确率={validation.get('accuracy_at_0_5')}"
        )
        loo = validation.get("leave_one_building_out") or {}
        if loo:
            lines.append(
                f"逐栋留出复核: {loo.get('buildings_held_out')}，AUC={loo.get('roc_auc')}，"
                f"Brier={loo.get('brier_score')}，准确率={loo.get('accuracy_at_0_5')}"
            )
    lines.append(f"回执批次指纹: {risk['receipt_batch']['batch_digest']}")
    lines.append("")
    lines.append(f"{'case_id':10} {'action':28} {'risk_status':22} {'P(首趟中止)':12} reason")
    for item in result["items"]:
        probability = item.get("first_trip_abort_risk")
        probability_text = "样本不足" if probability is None else f"{probability:.4f}"
        reasons = ";".join(item.get("risk_reasons") or []) or item.get("disposition_reason", "")
        lines.append(
            f"{item['case_id']:10} {item['action']:28} {item['risk_status']:22} "
            f"{probability_text:12} {reasons}"
        )
    lines.append("")
    lines.append(f"处置计数: {json.dumps(result['metrics']['disposition_counts'], ensure_ascii=False)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="首趟中止风险估分与对账报告")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", help="工单/趟次 CSV 路径（UTF-8）")
    source.add_argument("--demo", action="store_true", help="使用内置演示台账")
    source.add_argument("--write-fixtures", metavar="DIR", help="把演示两批次 CSV 写到目录后退出")
    parser.add_argument("--threshold", type=float, default=0.5, help="班长风险线 0–1，默认 0.5")
    parser.add_argument("--min-risk-samples", type=int, default=None)
    parser.add_argument("--out-json", help="完整结果写 JSON")
    parser.add_argument("--out-csv", help="候选明细写 CSV")
    args = parser.parse_args(argv)

    if args.write_fixtures:
        directory = Path(args.write_fixtures)
        full = demo_rows()
        write_csv(directory / "deck06_move_tickets.csv", full)
        write_csv(directory / "deck06_roster_only.csv", roster_only_rows())
        print(f"wrote {len(full)} rows -> {directory / 'deck06_move_tickets.csv'}")
        print(f"wrote {len(roster_only_rows())} rows -> {directory / 'deck06_roster_only.csv'}")
        return 0

    options: dict = {"abort_risk_threshold": args.threshold}
    if args.min_risk_samples is not None:
        options["min_risk_samples"] = args.min_risk_samples

    if args.csv:
        records = parse_csv(Path(args.csv).read_bytes())
    else:
        records = demo_rows()

    result = calculate(records, options)
    print(render_summary(result))

    if args.out_json:
        Path(args.out_json).write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        print(f"\nJSON 结果已写入 {args.out_json}")
    if args.out_csv:
        response = as_csv(result["items"], "abort-risk-items.csv")
        Path(args.out_csv).write_bytes(response.body)
        print(f"明细 CSV 已写入 {args.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
