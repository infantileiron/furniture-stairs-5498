PROFILE = {
    "title": "榆搬公益·大件家具楼梯下运派班",
    "direction": "首趟中止风险估分 + 特征哈希工时模型 + 分组留出验证",
    "summary": "榆搬公益家具共用站的 12 人班组接收捐赠大件。接线员手抄楼层和转角条件，班长往往低估窄转角拆装用时，临场中止的件又占着运输配额。本服务先把晚到的趟次/回执记录按家具编号和趟次对账，复原首趟中止标签（后续完单不覆盖、无回执不算搬成），再只用派车前已知条件估首趟中止概率：达到班长风险线即安排现场踏勘且暂不占车位，样本不足时明确标注而非硬给概率；同时从已完单学习下运人分钟，按搬运车和班组容量交接排班。",
    "workflow": [
        "07:40 接收 deck06_move_tickets.csv，分清已下运并复盘的历史工单、晚到趟次/回执记录与当日候选。",
        "07:45 按 (furniture_id, trip_no) 对齐晚到记录与值班表：首趟中止单独留标签，第二趟完单不覆盖；无回执记录不算搬成。",
        "07:50 按整栋楼留出验证首趟中止风险模型，并用独立校准组正残差 80% 分位估工时缓冲。",
        "08:00 派车前对当日候选估首趟中止概率，只用重量、楼段、转角净余、截面、体积、类别与楼栋等已知条件。",
        "08:05 风险达到班长定的 abort_risk_threshold（或转角净余不足 6 厘米且无法拆装）→ 现场踏勘，不进入车位/人分钟分配。",
        "08:10 未见家具/楼梯组合或首趟回执样本不足的候选，标记 insufficient_samples 退回接线员补录，不占用班次。",
        "08:15 值班负责人核对分车清单、风险标记和剩余人分钟，签发至司机和装卸队。",
        "回执补到后导入新数据集版本并提交新 run 重新估分；已排队 run 固定引用入队时那批回执，重试不换批。",
    ],
    "method": (
        "风险通道：对账后的首趟标签用白名单派车前特征（数值向量 + 家具类别×楼梯形态、"
        "家具类别×可拆状态、楼梯×可拆交叉，连同楼栋一起哈希至 128 维）训练 LogisticRegression；"
        "按 building 做 GroupShuffleSplit 整栋楼留出并附 LeaveOneBuildingOut 复核，"
        "样本量/楼栋数/正负样本不足或候选超出历史支撑时输出 insufficient_samples。"
        "工时通道：同样的哈希特征用岭回归预测整单人分钟，按历史班日分组留出，"
        "另用独立校准组正残差 80% 分位作储备。转角、车型与班次容量按业务门线计算；"
        "风险线命中的候选走 survey_staircase 且不进入容量分配。"
    ),
    "fields": {
        "batch": "category；历史班日（工时模型分组用）",
        "furniture": "category；家具类别（派车前已知）",
        "stair": "category；楼梯形态（派车前已知）",
        "detachable": "category；可否拆装 yes/no（派车前已知）",
        "kg": "number；重量 kg",
        "flights": "number；楼段/梯段数",
        "turn_cm": "number；转角处净宽 cm",
        "section_cm": "number；家具最窄横截面宽度 cm",
        "volume_m3": "number；体积 m³",
        "priority": "number；优先级 1–3",
        "crew_minutes": "optional_number；已复盘实测人分钟（仅历史完单）",
        "building": "optional_category；楼栋编号，风险验证按整栋楼留出",
        "furniture_id": "optional_category；家具编号，同一家具多趟共用",
        "trip_no": "optional_number；趟次号，首趟为 1，默认 1",
        "receipt": "optional_category；回执标记 yes/no 或回执状态",
        "receipt_id": "optional_category；回执编号，非空即有回执",
        "trip_outcome": "optional_category；趟次结果 aborted/completed 等（晚到记录）",
        "aborted": "optional_category；首趟/本趟中止标记 yes/no",
        "record_type": "optional_category；记录来源类型（值班表/晚到回执等，可选）",
    },
    "options": {
        "crew_budget_minutes": "班次总人分钟，正整数，默认 210。",
        "van_capacity_m3": "厢车可分配立方米，范围 0.001–100，向下保留三位小数，默认 3.4。",
        "abort_risk_threshold": "班长定的首趟中止风险线 0–1，默认 0.5；估出概率达到该值即踏勘且不占车位。别名 risk_threshold/risk_line。",
        "min_risk_samples": "首趟标签最少条数，默认 20；不足则风险结果判为样本不足。",
        "min_risk_buildings": "风险训练最少楼栋数，默认 2。",
        "min_risk_positive": "首趟中止正样本最少条数，默认 2。",
        "min_risk_negative": "首趟未中止负样本最少条数，默认 2。",
        "risk_random_state": "分组留出随机种子，默认 46，保证结果可复现。",
    },
}
