# 语音检索 · 批量帧特征向量推理（FastAPI 调度端 + 独立 NumPy 后端）

语音检索在批量算向量时，遇到超长片段导致整组补齐帧数超限时，也要让同批其余片段
拿到结果。本仓库实现了一套可运行的双服务样例：

- **调度 API（FastAPI，端口 8000）**：在 `/docs` 一次提交最多 **12 段**语音的
  帧特征（`T×D`），立即领取**批号**；后台编组、与后端 HTTP 交互、OOM 自动拆组
  重试、按原序暴露进度与向量、代理后端台账。
- **NumPy 样例后端（FastAPI + NumPy，端口 8001）**：独立进程，HTTP 接单，
  **单槽 FIFO 队列**串行处理，按组内最长片段零填充后用确定性 NumPy 流程算
  **定长向量**；补齐总帧数超过配置上限就整组报 `oom`；处理延迟可配置。

## 核心语义

| 规则 | 实现位置 |
| --- | --- |
| 一次最多 12 段，同批特征维 D 一致 | `api/app/models.py`（Pydantic `max_length=12` + 校验，422） |
| 按组内最长片段补齐，算定长向量 | `backend/app/engine.py`（零填充 + mask 均值池化 + 确定性投影 + tanh + L2 归一化） |
| 补齐总帧数 = 组内段数 × 最长帧数；超限整组 OOM | `backend/app/queue.py`（`total > BACKEND_MAX_PADDED_FRAMES` → `status=oom`） |
| 调度端事先不知道上限 | `api/app/config.py` 无任何帧数上限配置，只从后端 OOM 响应读取 `limit`/`padded_total_frames` |
| 后端可设置处理延迟 | `BACKEND_PROCESS_DELAY_SECONDS`，单槽 worker 每组分统一等待 |
| OOM 多段组按原序二等分拆组，子组排到同一单槽队尾 | `api/app/scheduler.py`：先连续提交左右子组（顺序入队），再并发等待 |
| 成功片段不重算 | 拆组只覆盖未成功下标；每段在整批中至多属于一个 `succeeded` 组（自测断言） |
| 向量与单段推理一致 | 同一引擎函数、按行同路径 matvec；自测黑盒比对 13 组向量 `max_abs_diff = 0` |
| 单段仍超限才标该段失败 | OOM 且组大小为 1 → 片段 `failed`（错误含 OOM 明细） |
| 凭批号按原序查进度，算完即可取向量 | `GET /api/batches/{id}`（segments 按提交序，done 即带 `vector`） |
| 查后端实际收到的分组和结果 | 后端 `GET /groups`（台账+时间线+向量）；API 代理 `GET /api/backend/groups` |
| 排队/计算中的组可查 | `GET /api/batches/{id}` 的 `dispatches` 实时对齐后端（`submitted/running`），值班员只读不触发重试 |
| 结果留到调度端收妥 | 后端终态记录在 `POST /groups/{id}/ack` 前不参与条数淘汰；调度端取到即 ack |
| 台账条数只限制已交付历史 | `BACKEND_MAX_GROUPS_LEDGER` 只淘汰已 ack（或超过 `BACKEND_ACK_GRACE_SECONDS`）的历史记录 |
| 交付前重发同一组号返回原记录 | 后端 `POST /groups` 对相同 `group_id` 幂等，不重复入队/计算 |
| 轮询中断不拖垮排队与领号 | 后端不可达时已入队组照常按序执行；新批照常发号；恢复后凭原 `group_id` 取回结果 |
| 取不到结果不再永久处理中 | 后端 404 → `dispatch.lost` + 片段 `failed`；超过 `BACKEND_RETRY_WINDOW` → 明确失败 |

### 拆组与排队的时序（自测实测，上限 2048 / 延迟 0.15s）

一批 A：1 个 1024 帧长片段 + 11 个 40 帧短片段（12 段）；另一批 B：3 个短片段；
批 C：1 个 2252 帧（单段即超限）+ 1 个短片段。后端实际处理顺序（台账 `queue_seq`）：

```
#1 A-g01  oom       12段 total=12288 (12×1024) > 2048   ← 整组超限
#2 B-g01  succeeded  3段 total=120                       ← 另一批正在等，先服务
#3 C-g01  oom        2段 total=4504
#4 A-g02  oom        6段 total=6144                     ← A 拆组子组排到队尾
#5 A-g03  succeeded 6段 total=240（A 的 6 个短段）
#6 C-g02  oom        1段 total=2252 > 2048               ← C 的超长单段 → 该段失败
#7 C-g03  succeeded  1段 total=40（C 的短段照常出向量）
#8 A-g04  oom        3段 total=3072（含长片段）
#9 A-g05  succeeded  3段 total=120
#10 A-g06 succeeded  1段 total=1024（长片段单独成组，未超限）
#11 A-g07 succeeded  2段 total=80
```

A 的 12 段最终全部成功；C 为 `partial_failed`（超长段 failed、短段 done）。

## 目录结构

```
.
├── docker-compose.yml          # backend + api + 可选 selftest（profile=test）
├── api/                        # FastAPI 调度 API
│   ├── Dockerfile / requirements.txt
│   └── app/
│       ├── main.py             # 路由：提交/进度/单段/分发记录/后端台账代理/health
│       ├── config.py           # 环境变量配置（不含帧数上限）
│       ├── models.py           # Pydantic 契约（12 段上限、维度校验、OpenAPI 示例）
│       ├── store.py            # 批号/片段/分发记录内存存储与序列化
│       ├── backend_client.py   # httpx 异步客户端
│       └── scheduler.py        # 编组、轮询、OOM 拆组递归、状态机
├── backend/                    # 独立 NumPy 样例后端
│   ├── Dockerfile / requirements.txt
│   └── app/
│       ├── main.py             # /groups 接单、/groups/{id}、/groups 台账、/health、/docs
│       ├── config.py           # 上限/延迟/向量维度/种子等配置
│       ├── engine.py           # 补齐 + mask 池化 + 确定性定长向量
│       ├── queue.py            # 单槽 asyncio FIFO worker + 分组台账（交付保持 + 历史淘汰）
│       └── models.py
├── scripts/
│   ├── selftest.py             # 端到端黑盒自测（58~60 项断言，含排队时序证明与台账满场景）
│   └── run_local.sh            # 无 Docker 时用本机 Python 直跑同一套服务
├── tests/
│   ├── test_engine.py          # 引擎单测（一致性/确定性/核算/校验）
│   ├── test_ledger.py          # 台账保留/淘汰、ack 收妥、宽限期
│   └── test_scheduler.py       # 调度交付链路：轮询中断/404/重试窗口/提交重试/拆组
└── REPORT.md                   # 交付核对：已实现 / 已验证 / 待补事项
```

## 快速开始（Docker Compose，推荐）

```bash
docker compose up --build
```

启动后：

- 调度 API 文档（提交入口）：<http://localhost:8000/docs>
- 后端文档（可直接查分组台账）：<http://localhost:8001/docs>
- 健康检查：`curl http://localhost:8000/health`（`backend_reachable: true`）

运行容器内端到端自测（`--build` 确保 api/selftest 镜像已构建，
`--profile test` 启用一次性 selftest 服务）：

```bash
docker compose --profile test run --rm --build selftest
```

只跑单元/集成测试（本机有 Python、fastapi 与 numpy 时）：

```bash
PYTHONPATH=backend python3 -m unittest discover -s tests -v
```

### 不用 Docker 的本地直跑

需要 Python 3.11+ 并安装依赖：

```bash
python3 -m pip install -r backend/requirements.txt -r api/requirements.txt
# 若系统 Python 受 PEP 668 限制，可加 --user --break-system-packages，或使用 venv
bash scripts/run_local.sh
# 另开终端：
API_BASE=http://127.0.0.1:8000 python3 scripts/selftest.py
```

`run_local.sh` 默认用自测友好的配置（上限 1000、延迟 0.5s、轮询 0.05s），
可用环境变量覆盖，例如 `BACKEND_MAX_PADDED_FRAMES=2048 BACKEND_PROCESS_DELAY_SECONDS=0.15`。

## 配置项

| 环境变量 | 作用域 | 默认（Compose） | 说明 |
| --- | --- | --- | --- |
| `BACKEND_MAX_PADDED_FRAMES` | 后端 | `2048` | 补齐总帧数上限；`段数 × 最长帧数 > 该值` 整组 OOM |
| `BACKEND_PROCESS_DELAY_SECONDS` | 后端 | `0.15` | 单槽 worker 每组分处理延迟（秒） |
| `BACKEND_VECTOR_DIM` | 后端 | `32` | 输出定长向量维度 |
| `BACKEND_ENGINE_SEED` | 后端 | `20261202` | 确定性投影种子（同 D/V/seed 结果不变） |
| `BACKEND_MAX_GROUPS_LEDGER` | 后端 | `1000` | 内存台账保留的**已交付历史**条数；在途/未收妥记录不占此额度（`<=0` 不限制） |
| `BACKEND_ACK_GRACE_SECONDS` | 后端 | `30` | 调度端未显式 ack 时，终态结果自动视为已交付的宽限期（秒） |
| `BACKEND_URL` | API | `http://backend:8001` | 后端基址（本地直跑设 `http://127.0.0.1:8001`） |
| `SCHEDULER_POLL_INTERVAL` | API | `0.1` | 轮询后端分组终态间隔（秒） |
| `BACKEND_REQUEST_TIMEOUT` | API | `10` | 调用后端超时（秒） |
| `BACKEND_RETRY_WINDOW` | API | `300` | 后端不可达时提交/轮询的最长重试窗口（秒）；到期明确判 `lost` |
| `API_MAX_SEGMENTS` | API | `12` | 单批段数硬上限（模型层同样为 12） |

## API 用法示例

### 1) 提交一批（≤12 段），领批号

```bash
curl -s -X POST http://localhost:8000/api/batches \
  -H 'Content-Type: application/json' \
  -d '{
    "segments": [
      {"id": "utt-1", "frames": [[0.10,0.20,0.30,0.40],[0.11,0.21,0.31,0.41]]},
      {"id": "utt-2", "frames": [[0.90,-0.10,0.05,0.70],[0.80,-0.20,0.15,0.60],[0.70,-0.30,0.25,0.50]]}
    ]
  }'
# {"batch_id":"B-018e21d83828","status":"queued","segment_count":2,"order":["utt-1","utt-2"]}
```

在 `/docs` 页面点 **POST /api/batches → Try it out** 可直接填表提交；
超过 12 段、空批、同批维度不一致均返回 `422`。

### 2) 凭批号按原序查进度与向量（算完即可取）

```bash
curl -s http://localhost:8000/api/batches/B-018e21d83828 | python3 -m json.tool
```

每个 segment 包含：`index`（原序）、`id`、`status`（`pending/running/done/failed`）、
`vector`（done 即有）、`vector_dim`、`group_id`、`succeeded_group_id`、`attempts`、`error`。
批状态：`queued / processing / completed / partial_failed / failed`。

也可取单段：`GET /api/batches/{batch_id}/segments/{index}`；
看调度端拆组记录：`GET /api/batches/{batch_id}/dispatches`。

### 3) 查后端实际收到的分组和结果

```bash
# 经调度 API 代理（推荐，主机只暴露 8000 时也能用）
curl -s "http://localhost:8000/api/backend/groups?include_vectors=true"
curl -s "http://localhost:8000/api/backend/groups?batch_id=B-018e21d83828"
curl -s "http://localhost:8000/api/backend/groups/B-018e21d83828-g01"

# 或直连后端
curl -s http://localhost:8001/groups
curl -s http://localhost:8001/health
```

每条后端分组记录含：`group_id`、`batch_id`、`queue_seq`（全局入队顺序）、
`items`（每段 key/帧数/维度）、`lengths`、`t_max`、`padded_total_frames`、`limit`、
`submitted_at/started_at/finished_at/latency_s`、`status`、`vectors`（与 items 同序）、
`error`（OOM 时含 `code=OUT_OF_MEMORY` 与核算明细）、`acked/acked_at/pending_delivery`
（是否已被调度端收妥、是否还在交付保持期）。

调度端取到终态结果后会调用 `POST /groups/{group_id}/ack` 确认收妥；收妥前后端
不会因台账条数上限淘汰该记录。台账 `/groups` 只展示已交付历史的最近
`BACKEND_MAX_GROUPS_LEDGER` 条，而在途与未收妥的记录始终可见。

### 4) 排队/计算中的组怎么查

```bash
# 凭批号看调度端每一组分发：status=submitted/running/succeeded/oom/error/lost
curl -s http://localhost:8000/api/batches/B-018e21d83828/dispatches
# 或直接看后端在途记录
curl -s "http://localhost:8001/groups?status=running"
```

`GET /api/batches/{id}` 是只读的：逐步实时对齐后端 `queued/running/oom/...`
状态，但不会触发拆分、重试或补算，适合值班员轮询。

## 向量算法与一致性说明

`backend/app/engine.py` 的流程：

1. 各段转 float64 `(T_i, D)`，校验非空、有限、D 一致；
2. 零填充到 `T_max = max(T_i)` 得 `(G, T_max, D)`，构造合法帧 mask；
3. masked mean 池化（补齐帧权重 0）→ `(G, D)`；
4. 用 `np.random.default_rng(seed + D*7919 + V*104729)` 生成确定性缩放高斯
   投影矩阵 `W(D,V)`，逐行 `pooled @ W` → `tanh` → L2 归一化得 `(G, V)`。

由于填充不参与池化、投影/归一化按行独立且与单段调用同一条 matvec 路径，
**同一段在混批组中的向量与单独推理逐位一致**（本机 NumPy 2.4 实测
`max_abs_diff = 0.0`；自测黑盒经 HTTP/JSON 比对同样为 0）。

## 自测

`scripts/selftest.py` 是纯黑盒客户端（仅需 httpx），自适应后端上限构造场景，
覆盖：文档/OpenAPI 约束、422/404、长短混批超限拆组全成功、另一批排队与队尾
时序（时间戳 + 全局入队序号双重证明）、单段超限判失败、增量可取向量、
成功片段不重算（调度记录与后端台账双重核对）、13 组单段一致性 + 确定性。

另有**台账满**场景（`SELFTEST_LEDGER_SCENARIO=1`）：后端设
`BACKEND_MAX_GROUPS_LEDGER=2` 时多批并发，验证在途组可查、结果不被淘汰打断、
批号全部收敛、已交付历史仍按配置限量。启动方式：

```bash
docker compose --profile ledger-test run --rm --build ledger-selftest
```

```bash
API_BASE=http://localhost:8000 python3 scripts/selftest.py
# Docker 内：
docker compose --profile test run --rm selftest
```

最近实测结果与环境限制见 [REPORT.md](REPORT.md)。
