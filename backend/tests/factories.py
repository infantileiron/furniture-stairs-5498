"""构造首趟风险测试台账的工厂函数。"""

from __future__ import annotations


def ticket(case_id, *, furniture="sofa", stair="winder", detachable="no",
           kg=80, flights=4, turn_cm=112, section_cm=88, volume=1.4,
           priority=1, batch="day-00", cohort="history", crew_minutes=None,
           building="B01", furniture_id=None, trip_no=1, receipt="yes",
           receipt_id=None, trip_outcome="completed", aborted=None):
    row = {
        "case_id": case_id, "cohort": cohort, "batch": batch,
        "furniture": furniture, "stair": stair, "detachable": detachable,
        "kg": kg, "flights": flights, "turn_cm": turn_cm, "section_cm": section_cm,
        "volume_m3": volume, "priority": priority, "crew_minutes": crew_minutes,
        "building": building,
        "furniture_id": furniture_id or case_id.replace("CASE", "F"),
        "trip_no": trip_no, "receipt": receipt,
        "receipt_id": receipt_id if receipt_id is not None else (f"RC-{case_id}" if receipt == "yes" else ""),
        "trip_outcome": trip_outcome,
        "aborted": aborted if aborted is not None else ("no" if trip_outcome == "completed" else ""),
    }
    return row


def separable_ledger(n_per_building=12, buildings=("B01", "B02", "B03", "B04", "B05", "B06"),
                      seed=7):
    """生成有明确信号的台账：窄转角+盘旋梯+不可拆 -> 首趟中止。

    每栋楼正负样本混合，保证整栋留出验证两侧都有类别。
    """
    import random

    rng = random.Random(seed)
    rows = []
    serial = 0
    for building in buildings:
        for i in range(n_per_building):
            serial += 1
            abort = i % 2 == 0  # 每栋一半中止
            if abort:
                clearance = rng.randint(6, 14)
                stair = "winder"
                furniture = rng.choice(("sofa", "cabinet"))
                detachable = "no"
                kg = rng.randint(70, 95)
                flights = rng.randint(4, 6)
                outcome, receipt, aborted = "aborted", "", "yes"
                trip_no = 1
                # 该家具第二趟凭回执搬成（值班表只留完单），不得覆盖首趟标签。
                rows.append(ticket(
                    f"YM-L{serial:04d}", furniture=furniture, stair=stair,
                    detachable=detachable, kg=kg, flights=flights,
                    turn_cm=80 + clearance, section_cm=80, volume=round(rng.uniform(1.2, 2.4), 3),
                    building=building, furniture_id=f"F{serial:04d}", trip_no=1,
                    receipt=receipt, receipt_id="", trip_outcome=outcome, aborted=aborted))
                rows.append(ticket(
                    f"YM-H{serial:04d}", furniture=furniture, stair=stair,
                    detachable=detachable, kg=kg, flights=flights,
                    turn_cm=80 + clearance, section_cm=80, volume=1.6,
                    crew_minutes=95.0, building=building, furniture_id=f"F{serial:04d}",
                    trip_no=2, receipt="yes", trip_outcome="completed"))
            else:
                clearance = rng.randint(28, 60)
                stair = rng.choice(("straight", "dogleg"))
                furniture = rng.choice(("desk", "cabinet", "sofa"))
                detachable = rng.choice(("yes", "no"))
                kg = rng.randint(28, 60)
                flights = rng.randint(1, 3)
                rows.append(ticket(
                    f"YM-H{serial:04d}", furniture=furniture, stair=stair,
                    detachable=detachable, kg=kg, flights=flights,
                    turn_cm=80 + clearance, section_cm=80, volume=round(rng.uniform(0.4, 1.4), 3),
                    crew_minutes=40.0, building=building, furniture_id=f"F{serial:04d}",
                    trip_no=1, receipt="yes", trip_outcome="completed"))
    return rows


def candidate(case_id="YM-C1", **overrides):
    base = ticket(case_id, cohort="candidate", batch="today", crew_minutes=None,
                  furniture_id="FC-01", trip_no=1, receipt="", receipt_id="",
                  trip_outcome="", aborted="", building="B01")
    base.update(overrides)
    return base
