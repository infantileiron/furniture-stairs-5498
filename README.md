# 榆搬公益·大件家具楼梯下运派班

榆搬公益家具共用站的 12 人班组接收捐赠大件。接线员手抄楼层和转角条件，班长往往低估窄转角拆装用时，临场中止的件又占着运输配额。本服务从已完单学习下运人分钟，按搬运车和班组容量交接排班。

## 业务流程

1. 07:40 接收 deck06_move_tickets.csv，分清已下运并复盘的历史工单、晚到的趟次/回执记录与当日候选。
2. 07:45 按工单的楼梯转角净宽、家具最窄横截面、楼段和可否拆装核对派车前条件；晚到记录按 **家具编号 `furniture_id` + 趟次 `trip_no`** 对账，复原首趟中止标签。
3. 07:50 按历史**整栋楼 `building` 留出**验证首趟中止风险模型；工时模型按历史班日留出，并用独立校准组的正残差 80% 分位估缓冲。
4. 08:00 YM-01 按 210 人分钟预算优先排给厢车班，交接预测净工时与缓冲；同时给出每条候选的首趟中止概率。
5. 08:05 首趟中止概率达到班长定的 `abort_risk_threshold` 风险线（或转角净余不足 6 厘米且无法拆装），由现场踏勘先查可行路线，**暂不占车位、不进入人分钟分配**。
6. 08:10 对未见家具或楼梯组合、或首趟回执样本不足的 YM-04 类工单，结果标为 `insufficient_samples`（不给概率），退回接线员补录，不占用班次。
7. 08:15 值班负责人核对分车清单、风险标记和剩余人分钟，签发至司机和装卸队。
8. 回执补到后导入**新的数据集版本**并提交新 run 重新估分；已排队/重试的 run 固定引用入队时那批回执（数据集按内容哈希不可变，结果中记录 `receipt_batch.batch_digest` 与 `dataset_checksum`），重试不会换批。

### 首趟中止对账铁律

- 有些家具头一趟卡在楼梯、第二趟才搬成，而值班表只留了完单。晚到的中止记录与完单记录按 `(furniture_id, trip_no)` 对齐。
- **后续完单不盖掉首趟中止**：首趟标签只由 `trip_no=1` 的记录决定；第二趟凭回执完单只计入对账统计（`overwrite_guard_events`）。
- **没回执不算搬成**：`receipt` 非肯定值且 `receipt_id` 为空、又没有已复盘 `crew_minutes` 的记录，不能作为完单证据；首趟既无中止证据又无回执时标签留空（`aborted=null`），不充当负样本。
- **估分只用派车前已知条件**：家具类别、楼梯形态、可否拆装、`kg/flights/turn_cm/section_cm/volume_m3/priority/building` 及类别交叉；回执、趟次结果、实测人分钟不进风险特征。
- **验证整栋楼留出**：`GroupShuffleSplit` 按 `building` 分组留出，并附 LeaveOneBuildingOut 复核；同一栋楼不跨训练/验证。
- **风险与样本不足分开输出**：全局标签量/楼栋数/正负样本不足，或候选超出历史支撑（未见类别/组合、数值越界）时，`risk_status="insufficient_samples"`、`first_trip_abort_risk=null`、动作为 `manual_risk_samples`；支撑充分时才输出 `estimated` 概率。

命令行可直接跑报告（不需要数据库）：

```sh
cd backend
python -I scripts/abort_risk_report.py --demo                 # 内置 168 首趟标签演示台账
python -I scripts/abort_risk_report.py --write-fixtures /tmp/yf-tickets
python -I scripts/abort_risk_report.py --csv /path/deck06_move_tickets.csv \
    --threshold 0.5 --out-json risk.json --out-csv risk-items.csv
python -m pytest tests/                                        # 39 条对账/模型/API 语义测试
```

演示台账中 30 件家具为「首趟中止、第二趟凭回执搬成」，风险模型逐栋留出 AUC≈0.94；YM-02（沙发×盘旋梯×不可拆、净余 23cm）估出 P≈0.98 触线转踏勘，YM-04（钢琴，未见组合）与 YM-06（体积越界）明确报样本不足。

重量、楼段、体积与转角净余进入数值向量，家具类别 × 楼梯形态、家具类别 × 可拆状态同类别一起哈希至 128 维，用岭回归预测整单人分钟。按历史班日分组留出，另用独立校准组的正残差 80% 分位作储备。首趟中止风险用同一套 128 维哈希特征（含楼栋与楼梯×可拆交叉）训练 LogisticRegression，按楼栋整栋留出验证。转角、车型与班次容量按业务门线计算；风险线命中的候选改走 `survey_staircase` 且不参与容量分配。

## 启动

```sh
cp .env.example .env
docker compose up -d --build --wait
curl -fsS http://127.0.0.1:19540/healthz
```

示例配置启用模拟数据，适用于 localhost。API 文档位于
`http://127.0.0.1:19540/docs`。Python 必须为 **3.11.2**。
五个服务使用同一套 Compose，FastAPI 和计算 worker 共用 Python 镜像，
NGINX 提供本机 HTTP 入口，PostgreSQL 保存数据版本、计算和签审，Redis 提供 worker 唤醒与登录限流。

| 角色 | 演示账号 | 操作 |
|---|---|---|
| analyst | analyst@demo.local | 上传 CSV，提交异步计算 |
| reviewer | reviewer@demo.local | 查看审计，复核签发或退回 |
| viewer | viewer@demo.local | 查看数据、结果及签发清单 |

密码均为 `Yangfan-demo-2026`。通过 `POST /api/auth/login` 取得 JWT，
其余业务请求设置 `Authorization: Bearer <token>`。
`docker compose exec -T backend python -m scripts.seed_demo` 可重复初始化演示账号和快照。
独立部署时更新 `JWT_SECRET`、`DB_PASSWORD`，并将 `SEED_DEMO` 设为 `false`。

## 接口

| 流程 | 请求 |
|---|---|
| 读取字段与业务说明 | `GET /api/profile` |
| 读取样本版本和记录 | `GET /api/datasets`、`GET /api/datasets/{dataset_id}/rows` |
| 导入版本 | `POST /api/datasets`，请求体 UTF-8 CSV，头 `Content-Type: text/csv` 与 `X-Dataset-Name` |
| 提交计算 | `POST /api/runs`，JSON 为 `{"dataset_id":"…","options":{}}` |
| 轮询实算和查阅交接清单 | `GET /api/runs/{run_id}`、`GET /api/plans/{run_id}` |
| 记录复核 | `POST /api/plans/{run_id}/review`，JSON 为 `{"decision":"approved","note":"已核对明细"}`，退回用 `returned` |
| 导出已签发的工作清单 | `GET /api/plans/{run_id}/export` |

数据导入按内容哈希去重。CSV 须包含下列字段和唯一的 `case_id`。
`cohort` 接受 `history`（参考或训练）和 `candidate`（待计算）。
前 14 列为原有排班 schema；后 8 列为首趟中止风险的趟次/回执/楼栋字段，**全部可选**，
缺失时风险通道返回 `insufficient_samples`，原工时排班照常运行。表头同时接受
`furniture_id/家具编号`、`trip_no/趟次`、`building/楼栋`、`receipt/回执` 等别名
（见 `backend/src/csv_input.py` 的 `HEADER_ALIASES`）。

| 字段 | 类型 |
|---|---|
| `batch` | category |
| `furniture` | category |
| `stair` | category |
| `detachable` | category |
| `kg` | number |
| `flights` | number |
| `turn_cm` | number |
| `section_cm` | number |
| `volume_m3` | number |
| `priority` | number |
| `crew_minutes` | optional_number |
| `building` | optional_category；楼栋编号，风险验证按整栋留出 |
| `furniture_id` | optional_category；家具编号，同一家具多趟共用 |
| `trip_no` | optional_number；趟次号，首趟为 1，默认 1 |
| `receipt` | optional_category；回执标记（yes/no/已回执…） |
| `receipt_id` | optional_category；回执编号，非空即有回执 |
| `trip_outcome` | optional_category；趟次结果（aborted/completed/中止/完成…） |
| `aborted` | optional_category；中止标记 yes/no |
| `record_type` | optional_category；记录来源（值班表/晚到回执） |

## 模型参数

- `crew_budget_minutes` 班次总人分钟，正整数，默认 210。
- `van_capacity_m3` 厢车可分配立方米，范围 0.001–100，向下保留三位小数，默认 3.4。
- `abort_risk_threshold` 班长定的首趟中止风险线，0–1，默认 0.5；估出概率 `>=` 该线即
  `survey_staircase`（踏勘、不占车位）。别名 `risk_threshold`、`risk_line`、
  `first_trip_abort_threshold`；与规范键冲突时报错。
- `min_risk_samples`（默认 20）、`min_risk_buildings`（默认 2）、
  `min_risk_positive`（默认 2）、`min_risk_negative`（默认 2）：风险模型的样本充分性门线。
- `risk_random_state`（默认 46）：整栋楼分组留出的随机种子，保证可复现。

Run 结果中每个候选含 `first_trip_abort_risk`（0–1 或 `null`）、`risk_status`
（`estimated` / `insufficient_samples`）、`risk_reasons`、`risk_threshold`、
`risk_line_reached`；`metrics.risk` 含对账统计、整栋楼留出与逐栋留出指标、
样本不足原因和 `receipt_batch` 批次指纹。`GET /api/plans/{run_id}` 与签发后的
export CSV 均带这些列。

计算状态为 `queued`、`running`、`succeeded`、`failed`。
计算失败通过 run 的 `error` 返回，修正输入后可提交新 run。
种子由 `backend/src/business/demo.py` 生成，模型拟合与业务分流位于 `backend/src/business/`。
底层 API、存储和签审在 `backend/src/`，镜像启动与演示数据初始化位于 `backend/`。
本地开发可在 `backend/` 下安装 `requirements.txt`，设置 Compose 中的四个连接及认证变量并运行
`uvicorn src.main:app` 和 `python -m src.worker`。

停止栈用 `docker compose down`。项目采用 [MIT](LICENSE)。
