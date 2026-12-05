import csv
import io
import math

from src.business.profile import PROFILE
from src.business.trip_ledger import FIELD_ALIASES

MAX_BYTES = 1024 * 1024
MAX_ROWS = 5000

# 规范列 -> 解析类型。optional_* 列允许为空；旧版工单 CSV 不含新增列也能解析。
FIELDS = {
    "case_id": "category",
    "cohort": "category",
    "batch": "category",
    "furniture": "category",
    "stair": "category",
    "detachable": "category",
    "kg": "number",
    "flights": "number",
    "turn_cm": "number",
    "section_cm": "number",
    "volume_m3": "number",
    "priority": "number",
    "crew_minutes": "optional_number",
    # —— 首趟中止风险：趟次/回执/楼栋对账字段（全部可选，向后兼容）——
    "building": "optional_category",
    "furniture_id": "optional_category",
    "trip_no": "optional_number",
    "receipt": "optional_category",
    "receipt_id": "optional_category",
    "trip_outcome": "optional_category",
    "aborted": "optional_category",
    "record_type": "optional_category",
}

# 表头别名（规范化小写后）-> 规范列名；规范名自身也在表中。
HEADER_ALIASES: dict[str, str] = {name.strip().lower(): name for name in FIELDS}
for canonical, aliases in FIELD_ALIASES.items():
    HEADER_ALIASES[canonical.strip().lower()] = canonical
    for alias in aliases:
        HEADER_ALIASES[alias.strip().lower()] = canonical


def _parse_cell(value, kind):
    value = value.strip() if isinstance(value, str) else value
    if value is None or value == "":
        if kind.startswith("optional_"):
            return None
        raise ValueError("必填列不能为空")
    if kind.endswith("number"):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("nonfinite number")
        return 0.0 if number == 0 else number
    if not value or len(value) > 150:
        raise ValueError("expected 1–150 characters")
    return value


def resolve_headers(fieldnames):
    """把原始表头解析为规范列名，返回 (规范表头列表, 规范列->原始表头)。"""
    resolved, original_by_canonical = [], {}
    for raw in fieldnames or []:
        canonical = HEADER_ALIASES.get(str(raw).strip().lower(), str(raw).strip())
        resolved.append(canonical)
        original_by_canonical.setdefault(canonical, raw)
    if len(set(resolved)) != len(resolved):
        raise ValueError("CSV 表头存在重复列或别名指向同一规范列")
    return resolved, original_by_canonical


def parse_csv(raw):
    text = raw.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
    raw_keys = reader.fieldnames or []
    keys, original_by_canonical = resolve_headers(raw_keys)
    required = {key for key, kind in FIELDS.items() if not kind.startswith("optional_")}
    unknown = set(keys) - set(FIELDS.keys())
    if len(set(keys)) != len(keys) or unknown or required - set(keys):
        raise ValueError(
            f"unexpected or missing CSV columns; schema: {', '.join(FIELDS)}"
            + (f"; unknown columns: {', '.join(sorted(unknown))}" if unknown else "")
        )
    records, ids = [], set()
    for row in reader:
        if len(records) == MAX_ROWS:
            raise ValueError(f"at most {MAX_ROWS} data rows are accepted")
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"line {reader.line_num}: wrong number of cells")
        cells = {}
        for key, kind in FIELDS.items():
            raw_header = original_by_canonical.get(key)
            source_value = row.get(raw_header, "") if raw_header is not None else ""
            try:
                cells[key] = _parse_cell(source_value, kind)
            except ValueError as error:
                raise ValueError(f"line {reader.line_num}, {key}: {error}") from error
        if cells["case_id"] in ids or cells["cohort"] not in {"history", "candidate"}:
            raise ValueError(f"line {reader.line_num}: duplicate case_id or invalid cohort")
        ids.add(cells["case_id"])
        records.append(cells)
    if not records:
        raise ValueError("empty CSV")
    return records


def canonicalize(records):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(FIELDS), extrasaction="raise")
    writer.writeheader()
    writer.writerows(records)
    return parse_csv(buffer.getvalue().encode("utf-8"))
