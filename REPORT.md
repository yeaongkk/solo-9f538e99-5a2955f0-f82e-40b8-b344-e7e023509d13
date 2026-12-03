# 交付核对报告：语音检索批量向量（超限拆组 + 排队 + 结果交付链路）

日期：2026-12-03　分支：`main`　工作区：`/workspace`

本报告对应两轮任务：

1. FastAPI 推理 API（`/docs` 一次最多 12 段帧特征、发批号）+ 独立 NumPy HTTP
   后端（按组内最长补齐算定长向量、超上限整组 OOM、可设延迟、单槽队列）+
   OOM 拆组重试且子组排队尾 + 成功片段不重算且向量与单段一致 + 单段超限才
   失败 + 批号原序进度/即时取向量 + 后端分组结果台账可查 + Docker Compose 启动。
2. **本轮修复：结果交付链路。** 台账只保留两条记录时，第三组入队会把
   “正在计算的第一组”从后端台账挤掉；调度端轮询该组得到 404 后无限重试，
   于是第一组算完仍显示处理中。修复后：排队/计算中的组可查；终态结果保留到
   调度端收妥（ack）为止；台账条数上限只限制已交付历史；交付前重发同一
   group_id 返回原记录；调度端暂时取不到结果时已入队组照常按序执行、新批
   照常领批号；恢复后凭原 group_id 逐段取向量；超限组照常拆组排队尾。

---

## 一、本轮修复（问题 → 改动 → 位置）

### 1.1 根因（已先复现）

后端 `GroupLedger._trim_ledger` 原实现是**按总条数无条件淘汰最旧记录**
（`while len(_order) > max_groups_ledger: pop(0)`）。台账上限设为 2 时：

- 第 1 组 OOM 拆组后，g02/g03 正在排队，此时 g01 已被淘汰；
- g04 成功入账后，仍在队列里的 g03 被挤掉；
- 调度端对 g03 轮询 `GET /groups/{id}` 得到 **404**，而
  `_wait_terminal` 把所有 `httpx.HTTPError` 都当“抖动”无限重试 →
  `_settle` 永不返回 → 批号永远 `processing`；同批另一批 B 也被同一路径卡住。

复现实测（修复前，`BACKEND_MAX_GROUPS_LEDGER=2`，A 12 段×400 帧）：

```
A status processing done 6 failed 0 dispatches 5
  dispatch 3 B-38c3...-g03 submitted [6..11]        ← 永远取不到结果
B processing                                        ← 被拖住
api.log: poll ...-g03 backend error: 404 Not Found; retrying（持续刷屏）
```

### 1.2 后端：交付保持 + 历史限额（`backend/app/queue.py`、`config.py`、`main.py`）

- 记录新增 `acked / acked_at / terminal_at / pending_delivery`。
  `pending_delivery = 非终态 或 (终态但未 ack 且未过自动宽限期)`。
- `_trim_ledger` 改为**只淘汰 `not pending_delivery` 的记录**，且按 `queue_seq`
 淘汰最旧；“排队中 / 计算中 / 结果未被取走”的记录任何情况下都不被条数上限挤掉。
  上限 `<= 0` 视为不限制。淘汰按 `queue_seq` 升序，不再依赖 `_order` 的
 顺序假设。
- 每个分组变成终态（`succeeded/oom/error`）时写入 `terminal_at`；worker 每处理
  完一组、`get`/`list_records` 查询时都会惰性重算一次淘汰。
- 新增 `POST /groups/{group_id}/ack`（`backend/app/main.py`）：调度端确认收妥；
  ack 后该记录才可能作为历史被淘汰。未 ack 的记录在
  `BACKEND_ACK_GRACE_SECONDS`（默认 30s）后自动视为已交付（防止调度端崩溃后
  台账无限增长）。`/health` 暴露 `max_groups_ledger`、`ack_grace_seconds`；
  分组记录暴露 `acked/acked_at/pending_delivery`。
- **幂等保持不变**：同一 `group_id` 重复 `POST /groups` 直接返回原记录
  （交付前重发同一组号不会重复入队/计算）。

### 1.3 调度端：结果交付链路（`api/app/scheduler.py`、`backend_client.py`、`store.py`、`models.py`、`main.py`）

- **404 不再无限重试**：`BackendClient.get_group` 把 404 转成 `GroupNotFound`；
  `_wait_terminal` 捕获后置 `dispatch.status="lost"`，该组片段明确 `failed`
  （错误码 `GROUP_LOST`），批号立即收敛。
- **收妥确认**：结果落地时（成功取到向量 / OOM 明细 / 单段失败）立即
  `POST /groups/{id}/ack`；`Dispatch` 增加 `acked` 并在 API 中暴露。
  ack 失败只告警，不丢已落地的结果。
- **传输中断有界**：轮询对连接失败/5xx 在 `BACKEND_RETRY_WINDOW`（默认 300s）
  内重试，到期置 `lost`（错误码 `BACKEND_UNAVAILABLE`）。恢复后凭原
  `group_id` 继续取回向量，不会漏段；也不会永久 `processing`。
- **提交容错**：`_submit_with_retry` 对连接失败/5xx 按幂等语义退避重试（同一
  `group_id` 重复提交只返回原记录）；4xx 直接判该组 `SUBMIT_REJECTED`。
  后端已受理但调度端超时的情况，组照常按序执行，恢复后可从原 `group_id` 取回。
- **排队/计算中可查且只读**：新增 `Scheduler.sync_batch`，`GET
  /api/batches/{id}` 与 `.../dispatches` 查询时把 `submitted` 对齐为
  `running`（后端台账真实状态），**不拆分、不重试、不写向量**。值班员轮询
  只读，不会触发副作用。
- 调度侧兜底异常时把残留 `submitted/running` 分发记录收敛为 `error`，
  不留悬空状态。

### 1.4 保持不变的关键语义（回归由自测覆盖）

- 单批 ≤12 段、批号 `B-<12hex>`、原序进度/即时取向量；
- OOM 多段组按原序二等分、左右子组**连续按序提交**排到单槽队尾；成功片段不重算；
- 单段仍超限才 failed，错误含 OOM 明细；
- 向量与单段推理逐位一致（确定性引擎）。

---

## 二、本轮实测（本沙箱内实际执行，附证据）

> 环境限制同前：**无 Docker 守护进程/CLI、无 `/var/run/docker.sock`、无 root**，
> 无法在此真正执行 `docker compose up`。以下实测用与 Dockerfile CMD 相同的
> `uvicorn app.main:app` 入口、相同环境变量契约运行；Compose 已扩展
> `ledger-test` profile 并用 PyYAML 解析校验。

### 2.1 单元/集成测试：17/17 通过

```bash
PYTHONPATH=backend python3 -m unittest discover -s tests -v
```

`Ran 17 tests ... OK`（`tests/test_engine.py` 7 项、`tests/test_ledger.py` 5 项、
`tests/test_scheduler.py` 5 项）。新增项：

- `test_queued_and_running_records_survive_ledger_cap`：上限 2、在途 4 组，
  排队/计算中记录不被挤掉；
- `test_unacked_terminal_result_survives_until_ack`：终态未 ack 前都可查，
  ack 后按条数淘汰最旧历史；
- `test_ack_keeps_result_queryable_until_cap_exceeded`：
  已交付历史仍按配置限量（上限 3，保留最近 3 条）；
- `test_auto_delivery_grace_releases_unacked_records`、
  `test_limit_zero_means_unbounded`；
- `test_poll_outage_then_recovery_keeps_batch_and_delivers_vectors`：
  轮询中断时批号仍可查/可领新批，恢复后全部段取到向量并 ack；
- `test_group_404_terminates_instead_of_polling_forever`：
  404 立即 `lost`，不再无限轮询；
- `test_retry_window_exhausted_converges`、
  `test_submit_failures_retried_then_delivered`、
  `test_oom_split_submits_children_in_order_and_all_succeed`。

### 2.2 端到端自测 · Compose 默认参数（上限 2048 / 延迟 0.15s）

`SELFTEST SUMMARY elapsed=5.6s passed=58 failed=0`
（后端台账上限**压到 2**，`BACKEND_ACK_GRACE_SECONDS=8`；日志见
`.local-run/selftest-run4-ledger-cap.log`）。其中“台账满”场景 9 项全 PASS：

```
PASS 台账满：调度端凭批号可看到排队/计算中的分组
PASS 台账满：后端台账可查排队/计算中的组（未被条数上限挤掉）
PASS 台账满：A 批号最终 completed（结果未被台账淘汰打断）  (done=8)
PASS 台账满：B/C 批号正常收敛
PASS 台账满：A 全部 8 段都取到向量                          (not_done=[])
PASS 台账满：后端台账只保留少量已交付历史，不因在途组数膨胀  (kept=2)
PASS 台账满：保留的台账记录均非“未收妥的终态结果”
PASS 台账满：在途/结果暂不可取时新批仍能领取批号            (B-a535ca36d7e1)
PASS 台账满：新批照常收敛（后端恢复后凭批号可查）
```

同一测试在**默认台账上限 1000**下回归：`passed=60 failed=0`（含严格排队
时序/后端台账重算核对）；在**上限 1000 + 严格配置 1000 帧**下同样 60 项全过。

### 2.3 修复前后对照（同一脚本、同一配置）

| 场景 | 修复前 | 修复后 |
| --- | --- | --- |
| 台账上限 2，A 拆组 12 段 | A `processing`（done=6）永不收敛 | A `completed`（done=12） |
| 同批 B | `processing` 被拖住 | `completed` |
| 被挤掉的组 | `g03 submitted`，404 无限轮询 | 结果保留到 ack，正常落地 |
| 已交付历史 | 无 ack 概念，只能按总数淘汰 | 只淘汰已交付历史，条数上限仍生效 |
| 调度端日志 | `404 Not Found; retrying` 无限刷屏 | 无 404；到期/404 明确 `lost` |

### 2.4 轮询中断 / 恢复实测（手工 TCP 代理断链）

用 TCP 代理切断调度端→后端路径 1.2s（后端进程与台账保持存活）：

```
dispatches before outage: [(1,'oom'), (2,'submitted'), (3,'submitted')]
backend ledger while scheduler is blind: [g02 succeeded, g03 succeeded]   ← 已入队组照常执行
proxy restored
A completed done 10 failed 0
   seq 1 oom acked True        ← 收妥确认
   seq 2 succeeded acked True  ← 恢复后凭原 group_id 取回向量
   seq 3 succeeded acked True
A all 10 vectors retrieved after recovery: True
new batch C accepted during/after outage: B-70bfcfe139d8 / completed
```

另做了**调度端进程中断**实测：A 的两个拆组子组在调度端离线期间于后端照常
执行完毕（`g02/g03 succeeded`）；调度端重启后（内存存储丢失）新批 B 仍
`completed`。

### 2.5 静态检查

- `python3 -m compileall api backend scripts tests` 全部通过；
- `docker-compose.yml` 经 PyYAML 解析：`backend/api/selftest` + 新增
  `ledger-backend/ledger-api/ledger-selftest`（profile `ledger-test`），
  端口、健康检查、`ledger-api` → `ledger-backend` 依赖均正确。

---

## 三、待补事项 / 已知限制

1. **仍未在本沙箱执行真实 `docker compose up --build`**（环境无 Docker/root）。
   请在具备 Docker 的环境执行：
   ```bash
   docker compose up --build                       # 从 /docs 演示
   docker compose --profile test run --rm --build selftest
   docker compose --profile ledger-test run --rm --build ledger-selftest
   ```
   预期：默认 60 项、台账压力 58 项全过（若宿主 8000/8001 被占用需改端口映射；
   `ledger-test` profile 中的 ledger 服务不占宿主端口，`/docs` 仅在容器网络内可访问）。
2. **状态仍为进程内存**：批号与后端台账不持久化，服务重启后历史丢失；本轮
   修复保证的是“运行期间交付链路不被条数上限/轮询中断打断”，不是跨重启恢复。
   生产化需接 Redis/DB，并把调度任务重建（`group_id` 设计已支持按 ID 重取）。
3. **ack 宽限期是兜底而非强一致**：调度端崩溃超过
   `BACKEND_ACK_GRACE_SECONDS` 后未取走的终态记录会被视为历史并可能淘汰。
   若要求“绝不丢结果”，应把宽限期设得足够大并配合持久化台账/重放。
4. **提交重试只覆盖可安全重放的错误**：连接失败/5xx 按幂等重试；4xx 直接判
   `SUBMIT_REJECTED`。生产化可加死信队列与人工重放。
5. **拆组仍为固定二等分**、无缝全局优先级；当前策略在 `G*Tmax > L` 下必然
   收敛到单段判定（严格 `>`）。
6. 向量引擎是可复现的 NumPy 样例，不是真实声学模型；替换
   `backend/app/engine.py` 即可，HTTP 契约不变。
7. 未引入 pytest/CI；README 中 curl 示例的向量为示意。
8. 改动目前在工作区未提交（初始仓库只有 `initial: platform archive` 提交）。

---

## 四、复现实验一键命令

```bash
# 方式 A：Docker（任务要求的启动方式）
docker compose up --build
docker compose --profile test run --rm --build selftest
docker compose --profile ledger-test run --rm --build ledger-selftest

# 方式 B：本机直跑（本报告的执行方式）
python3 -m pip install -r backend/requirements.txt -r api/requirements.txt
PYTHONPATH=backend python3 -m unittest discover -s tests -v

# 默认参数
BACKEND_MAX_PADDED_FRAMES=2048 BACKEND_PROCESS_DELAY_SECONDS=0.15 \
  SCHEDULER_POLL_INTERVAL=0.1 bash scripts/run_local.sh &
API_BASE=http://127.0.0.1:8000 python3 scripts/selftest.py

# 台账满（上限 2）
BACKEND_MAX_GROUPS_LEDGER=2 BACKEND_ACK_GRACE_SECONDS=8 \
BACKEND_MAX_PADDED_FRAMES=2048 BACKEND_PROCESS_DELAY_SECONDS=0.15 \
  bash scripts/run_local.sh &
API_BASE=http://127.0.0.1:8000 python3 scripts/selftest.py
```
