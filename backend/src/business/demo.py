from random import Random


def _risk_heuristic(record):
    """生成演示数据时用来挑选首趟中止故事的确定性风险画像。

    与估分模型使用的派车前条件同源（窄转角、盘旋梯、大件、不可拆、高楼层/重量），
    但它只负责造数，不参与线上估分。
    """
    clearance = record["turn_cm"] - record["section_cm"]
    score = max(0, 30 - min(clearance, 30)) * 1.2
    if record["stair"] == "winder":
        score += 18
    if record["furniture"] == "sofa":
        score += 10
    if record["furniture"] == "cabinet":
        score += 6
    if record["detachable"] == "no":
        score += 8
    score += 1.5 * record["flights"] + 0.15 * record["kg"]
    return score


def rows():
    rng = Random(4640)
    records = []
    for index in range(168):
        batch = index // 12
        furniture = rng.choice(("cabinet", "sofa", "desk"))
        stair = rng.choice(("straight", "dogleg", "winder"))
        detachable = rng.choice(("yes", "no"))
        kg = rng.randint(28, 92)
        flights = rng.randint(1, 6)
        section = rng.randint(60, 95)
        clearance = rng.randint(6, 70)
        volume = round(rng.uniform(0.45, 2.5), 3)
        minutes = (12 + 0.45 * kg + 5.5 * flights + 2.5 * volume - 0.12 * clearance
                   + (19 if furniture == "sofa" and stair == "winder" else 0)
                   + (14 if furniture == "cabinet" and detachable == "yes" else 0)
                   + (-1 if batch % 2 else 1) * 2 + rng.gauss(0, 2.25))
        records.append({"case_id": f"YM-H{index:03d}", "cohort": "history", "batch": f"day-{batch:02d}",
                        "furniture": furniture, "stair": stair, "detachable": detachable, "kg": kg,
                        "flights": flights, "turn_cm": section + clearance, "section_cm": section,
                        "volume_m3": volume, "priority": 1, "crew_minutes": round(minutes, 3)})

    # 挑选 30 件「头一趟卡楼梯、第二趟凭回执搬成」的家具：
    # 值班表（上面的 YM-H* 完单行）只保留第二趟完单，晚到的 YM-L* 是首趟中止记录。
    ranked = sorted(
        ((_risk_heuristic(record), index) for index, record in enumerate(records)),
        key=lambda item: (-item[0], item[1]),
    )
    story_indices = {index for _score, index in ranked[:30]}
    late_records = []
    story_number = 0
    for index, record in enumerate(records):
        record["building"] = f"B{index % 8 + 1:02d}"
        record["furniture_id"] = f"F{index:04d}"
        record["receipt"] = "yes"
        record["receipt_id"] = f"RC-H{index:03d}"
        record["trip_outcome"] = "completed"
        if index in story_indices:
            # 值班表保留的是第二趟完单（有回执、有复盘人分钟）。
            record["trip_no"] = 2
            story_number += 1
            late_records.append({
                "case_id": f"YM-L{story_number:03d}", "cohort": "history", "batch": record["batch"],
                "furniture": record["furniture"], "stair": record["stair"], "detachable": record["detachable"],
                "kg": record["kg"], "flights": record["flights"], "turn_cm": record["turn_cm"],
                "section_cm": record["section_cm"], "volume_m3": record["volume_m3"], "priority": 1,
                "crew_minutes": None,
                "building": record["building"], "furniture_id": record["furniture_id"],
                "trip_no": 1, "receipt": "", "receipt_id": "",
                "trip_outcome": "aborted", "aborted": "yes",
            })
        else:
            record["trip_no"] = 1
            record["aborted"] = "no"

    records.extend(late_records)

    quotes = [
        ("cabinet", "dogleg", "yes", 70, 4, 110, 85, 1.5, 1, "B03", "FC-01"),
        ("sofa", "winder", "no", 81, 4, 111, 88, 1.4, 2, "B05", "FC-02"),
        ("sofa", "straight", "no", 59, 2, 83, 83, 1.1, 1, "B01", "FC-03"),
        ("piano", "dogleg", "no", 85, 3, 105, 87, 1.5, 1, "B07", "FC-04"),
        ("desk", "straight", "yes", 34, 1, 108, 72, 0.6, 3, "B02", "FC-05"),
        ("cabinet", "dogleg", "yes", 74, 4, 113, 89, 3.3, 2, "B04", "FC-06"),
    ]
    keys = ("furniture", "stair", "detachable", "kg", "flights", "turn_cm", "section_cm", "volume_m3", "priority")
    for index, values in enumerate(quotes, start=1):
        *ticket, building, furniture_id = values
        records.append({"case_id": f"YM-{index:02d}", "cohort": "candidate", "batch": "today",
                        **dict(zip(keys, ticket)), "crew_minutes": None,
                        "building": building, "furniture_id": furniture_id, "trip_no": 1,
                        "receipt": "", "receipt_id": "", "trip_outcome": "", "aborted": ""})
    return records


def roster_only_rows():
    """只有值班表完单、尚未补到晚到中止回执的批次（用于演示样本不足 → 新回执新估分）。"""
    return [row for row in rows() if str(row["case_id"]).startswith(("YM-H", "YM-"))
            and not str(row["case_id"]).startswith("YM-L")]
