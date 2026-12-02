# 交付核对报告：语音检索批量向量（超限拆组 + 排队）

日期：2026-12-02　分支：`main`　工作区：`/workspace`

本报告对应任务：FastAPI 推理 API（`/docs` 一次最多 12 段帧特征、发批号）+
独立 NumPy HTTP 后端（按组内最长补齐算定长向量、超上限整组 OOM、可设延迟、
单槽队列）+ OOM 拆组重试且子组排队尾 + 成功片段不重算且向量与单段一致 +
单段超限才失败 + 批号原序进度/即时取向量 + 后端分组结果台账可查 +
Docker Compose 启动 + 长短混批超限与另一批等待的自测。

---

## 一、已实现（代码均在仓库内）

### 1. 调度 API（`api/`，FastAPI，端口 8000）

- `POST /api/batches`：请求体 `segments` 1..12 段（Pydantic `max_length=12`，
  超限/空批/段内维度不齐/同批 D 不一致/NaN 均 `422`）；返回 `202` 与批号
  `B-<12hex>`、段数、原序标识 `order`。Swagger `/docs` 与 `/openapi.json`
  自动展示 `maxItems: 12` 和可 Try-it 示例。
- `GET /api/batches/{batch_id}`：按提交原序返回每段
  `index/id/status/frame_count/vector_dim/vector/group_id/succeeded_group_id/
  attempts/error`，以及整批 `status`（queued/processing/completed/
  partial_failed/failed）、成功/失败计数、全部分发记录 `dispatches`。
  片段 `done` 的瞬间向量即写入存储，轮询即可取到（已实测增量可见）。
- `GET /api/batches/{batch_id}/segments/{index}`：单段状态+向量。
- `GET /api/batches/{batch_id}/dispatches`：调度端发出的每组
  `group_id/indices/parent_group_id/status/时间戳/总帧数/limit/error`，
  完整保留拆组父子树。
- `GET /api/backend/health`、`GET /api/backend/groups`、
  `GET /api/backend/groups/{group_id}`：代理后端，用于核查**后端实际收到的
  分组与结果**（含全局入队序号、时间线、OOM 明细、向量）。
- `GET /health`：同时探测后端，返回后端配置（上限/延迟/维度）与队列统计；
  后端不可达时返回 `degraded`（不拖垮 API 健康检查语义）。
- 后台调度器 `api/app/scheduler.py`：
  - 每批号一个 asyncio 任务，初始整批（≤12）一个组，组 ID
    `{batch_id}-g01,g02,...`；
  - 轮询后端分组终态（间隔 `SCHEDULER_POLL_INTERVAL`，传输抖动重试）；
  - 收到 `oom`/`error` 且组内 >1 段：按原序 `mid = n//2` 二等分，
    **先按左、右顺序连续提交两个子组**（保证在后端 FIFO 中按序排到队尾），
    再 `asyncio.gather` 并发收敛两个子树；
  - 组内只剩 1 段仍失败 → 该段 `failed`，错误携带后端 OOM 明细；
  - 只有 `succeeded` 组会把对应下标置 `done` 并写向量；拆组只覆盖未成功
    下标，结构上保证成功片段不重算；
  - 整批终态聚合：全成功 `completed`；有成功有失败 `partial_failed`；
    全失败 `failed`；调度侧异常兜底把未终态段置失败，批号不会永久挂起。
- 调度端配置中**没有**帧数上限项（`api/app/config.py` 仅有段数上限 12），
  上限只能从后端 OOM 响应得知，符合“调度端事先不知道上限”。

### 2. NumPy 样例后端（`backend/`，FastAPI + NumPy，端口 8001）

- `POST /groups`：接单（可带调度端 `group_id`/`batch_id`，同 ID 幂等返回
  原记录），入 `asyncio.Queue`；`GET /groups`（可按 `batch_id/status` 过滤、
  `include_vectors`）、`GET /groups/{id}`、`GET /health`、自带 `/docs`。
- **单槽**：唯一 worker 串行处理；每组先等待 `BACKEND_PROCESS_DELAY_SECONDS`
  （可设处理延迟），CPU 计算经 `asyncio.to_thread` 执行，不阻塞轮询。
- OOM 口径：`padded_total = 段数 × 组内最长帧数 T_max`
  （即补齐张量 `(G,T_max,D)` 的帧行数）；`padded_total >
  BACKEND_MAX_PADDED_FRAMES` 时整组置 `oom`，返回
  `code=OUT_OF_MEMORY` 与 `padded_total_frames/limit/group_size/t_max/
  message`，**不计算任何向量**。
- 引擎 `backend/app/engine.py`：float64 → 零填充到 `T_max` + 合法帧 mask →
  masked mean 池化 → 由 `(D,V,seed)` 确定性生成的缩放高斯投影 → `tanh` →
  L2 归一化，输出 `(G, V)` 定长向量；校验二维、非空、有限、同 D。
- 台账记录每个分组实际收到的片段 key/帧数/维度、尺寸核算、
  `queue_seq` 全局入队序、`submitted/started/finished/latency`、
  状态与向量（与 items 同序）/错误；内存保留最近 `BACKEND_MAX_GROUPS_LEDGER`
  条。

### 3. 部署与自测

- `docker-compose.yml`：`backend`（构建 `./backend`，健康检查）+
  `api`（构建 `./api`，`depends_on: backend/service_healthy`，健康检查）+
  可选 `selftest`（`profiles: ["test"]`，挂载 `scripts/`，对
  `http://api:8000` 跑自测）；端口 `8000/8001`；环境变量全部可调。
- 两个 `Dockerfile` 均基于 `python:3.11-slim`，分别安装各自
  `requirements.txt`，CMD 与本地直跑命令一致。
- `scripts/selftest.py`：纯 httpx+标准库黑盒自测，场景尺寸随后端上限自适应；
  `scripts/run_local.sh`：无 Docker 时以本机 Python 拉起同一套服务。
- `tests/test_engine.py`：7 个引擎单测。
- `README.md`：架构、时序、配置表、curl 示例、算法与一致性说明。

---

## 二、已验证（本沙箱内实际执行，附证据）

> 本沙箱**没有 Docker 守护进程/CLI、无 `/var/run/docker.sock`、
> 禁止 user namespace、无 root/sudo**（已逐项检查），因此无法在此真正执行
> `docker compose up`。作为等价验证，使用与 Dockerfile CMD 相同的
> `uvicorn app.main:app` 入口、相同的环境变量契约，在本机 Python 3.11 +
> 已安装的 fastapi 0.165 / uvicorn 0.55 / numpy 2.4.6 / httpx 0.29 /
> pydantic 2.14 上启动双服务并完成全部自测；Compose YAML 已用 YAML 解析
> 校验（3 个服务、构建上下文、端口、profile、健康检查齐备）。

### V1. 引擎单测 —— 7/7 通过

命令：`PYTHONPATH=backend python3 -m unittest discover -s tests -v`

```
test_deterministic_across_calls ... ok
test_dimension_mismatch_rejected ... ok
test_group_vector_matches_single_inference ... ok
test_nan_rejected ... ok
test_output_shape_dim_and_norm ... ok
test_padded_total_frames_accounting ... ok
test_padding_does_not_drag_short_segment ... ok
Ran 7 tests in 0.041s — OK
[consistency] long segment exact bitwise match: True, maxdiff=0.000e+00
```

### V2. 端到端自测 · 严格配置（上限 1000、延迟 0.5s、轮询 0.05s）

命令：`API_BASE=http://127.0.0.1:8000 python3 scripts/selftest.py`
结果：**`SELFTEST SUMMARY elapsed=13.1s passed=58 failed=0`**（日志
`.local-run/selftest-run2.log`，该目录已 gitignore）。

场景：A=1 个 500 帧长段 + 11 个 20 帧短段（根组补齐 12×500=6000>1000）；
B=3 个 20 帧短段（A 根组运行期间提交）；C=1 个 1100 帧（单段>1000）+
1 个 20 帧短段。关键断言全部 PASS：

- `/docs` 200、OpenAPI `segments.maxItems=12`；13 段/0 段/异维均 422；
  未知批号 404。
- A 经 7 个分组（根 OOM → 两次二等分树）后 `completed`，12 段全部
  done、32 维单位向量；根分发记录 `('oom', 6000, 1000)`；存在拆组父子链。
- B `completed`（3/3）；C `partial_failed`：C0
  `failed: OUT_OF_MEMORY: 补齐后总帧数 1100（1 段 × 最长 1100 帧）超过
  后端上限 1000`，C1 正常出向量。
- 排队时序（时间戳断言）：
  `B.submitted=...190.327 < A.root.finished=...190.814`（B 在 A 处理期间
  已在队）；`B.start=...190.814 >= A.fin=...190.814`；
  `earliest_A_kid_start=...191.817 >= B.finished=...191.317`
  （A 子组不早于 B 完成，子组确实排到队尾）；全局入队序号
  `A0=2 < B=3 < C=4 < A-g02=5`。
- 不重算：A 的 12 个下标在调度记录的成功组中各出现一次、无重复；
  后端台账中 `{B-A:0..11}` 12 个 key 各被成功计算一次、无重复。
- 一致性：12 个 A 段 + C 短段分别提交单段参考批，HTTP/JSON 黑盒比对
  `max_abs_diff = 0.000e+00`（全部 13 项）；A0 两次单段推理结果完全相同
  （确定性 `diff=0`）。

### V3. 端到端自测 · Compose 默认参数（上限 2048、延迟 0.15s、轮询 0.1s）

命令同上（重启本地服务并注入 Compose 同款环境变量）。
结果：**`SELFTEST SUMMARY elapsed=4.3s passed=60 failed=0`**
（`.local-run/selftest-run3-compose-like.log`）。新增的增量观测断言通过：
**A 尚未终态时已观察到 6 个片段 done，且当时即可从批号详情取到向量**
（对应“某段算完即能取到向量”）。严格排队/队尾断言在更快延迟下依然全部
PASS，入队序号 `A0=1 < B=2 < C=3 < A-g02=4`。实测后端时间线：

```
#1 A-g01  oom       12段 total=12288 limit=2048 lat=0.150
#2 B-g01  succeeded  3段 total=120   lat=0.163   ← 另一批在等，先被服务
#3 C-g01  oom        2段 total=4504
#4 A-g02  oom        6段 total=6144               ← A 子组排队尾
#5 A-g03  succeeded  6段 total=240
#6 C-g02  oom        1段 total=2252              ← C 超长单段失败
#7 C-g03  succeeded  1段 total=40
#8 A-g04  oom        3段 total=3072
#9 A-g05  succeeded  3段 total=120
#10 A-g06 succeeded  1段 total=1024              ← A 长片段单组成功
#11 A-g07 succeeded  2段 total=80
```

### V4. 手工 curl 走查

按 README 示例提交 2 段小批 `B-018e21d83828`：`POST /api/batches` →
`GET /api/batches/{id}` 显示 `completed 2/2`、两段均带 32 维向量与
`succeeded_group_id=B-018e21d83828-g01`；`GET /api/backend/groups?batch_id=...`
可见后端实际组 `succeeded items=[(key:0,3帧),(key:1,2帧)] total=6`。
后端 `/docs`、`/openapi.json` 均 HTTP 200；两轮运行的 `api.log`/`backend.log`
中无 traceback/500（预期内的 OOM WARNING 与 httpx 200 日志除外）。

### V5. 静态检查

- `python3 -m compileall api backend scripts tests` 全部通过；
- `docker-compose.yml` 经 PyYAML 解析，服务 `backend/api/selftest`、
  构建上下文 `./backend`、`./api`、端口映射、`test` profile、两个
  healthcheck 均符合预期；
- 修复过一个自测首跑暴露的真实缺陷：后端 `GroupRecord.to_dict` 误引用
  不存在的 `self.settings.vector_dim` 导致 `POST /groups` 与
  `GET /groups` 500；已改为记录字段 `vector_dim` 并在接单时写入，
  修复后 V2/V3 全绿。

---

## 三、待补事项 / 已知限制

1. **未在本沙箱执行真实 `docker compose up --build`**：环境无 Docker
   守护进程/CLI、无 user namespace、无 root。Compose 与 Dockerfile 已按
   标准编写并通过 YAML/静态核对，运行时行为由同入口 uvicorn 双服务 +
   全量自测覆盖。**待有 Docker 的环境执行**：
   `docker compose up --build` 与
   `docker compose --profile test run --rm --build selftest`（预期 60 项全过；
   若宿主 8000/8001 被占用需改端口映射）。
2. **状态均为进程内存**：批号存储与后端台账不持久化，服务重启后进度/台账
   丢失（样例定位）。生产化需接 Redis/DB 与后端台账持久化，并为调度任务
   增加重启恢复。
3. **提交/轮询的网络容错较简化**：轮询对 httpx 传输错误无限重试；提交
   `POST /groups` 遇到 5xx 会让该批号进入兜底失败（首跑缺陷场景）。
   生产化应加提交重试、幂等键（后端已支持同 `group_id` 幂等）与死信。
4. **拆组策略为固定二等分**（保证原序与终止性）；未做“按帧数启发式切分”
   或跨批号全局调度优先级。当前策略在 `G*Tmax > L` 下必然收敛到单段
   判定（每拆一次组大小减半），自测覆盖了边界值（2×500=1000=L 判成功、
   2×1024=2048=L 判成功，判定为严格 `>`）。
5. **向量引擎为可复现的 NumPy 样例**（mask 均值池化 + 固定种子投影 +
   归一化），不是真实语音模型；接入真实声学模型时只需替换
   `backend/app/engine.py` 的 `embed_segments`，HTTP 契约与调度/拆组逻辑
   不变。
6. 未引入 pytest（用标准库 `unittest`）；未写 Docker 内镜像的自动化构建
   测试与 CI；README 中 curl 示例的向量为示意，实际以运行为准。
7. 本任务未要求 git 提交，改动目前在工作区未提交（仓库初始只有空的
   `initial: platform archive` 提交）；如需我可以按规范创建提交。

---

## 四、复现实验一键命令

```bash
# 方式 A：Docker（推荐，任务要求的启动方式）
docker compose up --build
docker compose --profile test run --rm --build selftest

# 方式 B：本机直跑（本报告 V2/V3 的执行方式）
python3 -m pip install --user --break-system-packages -r backend/requirements.txt -r api/requirements.txt
PYTHONPATH=backend python3 -m unittest discover -s tests -v
BACKEND_MAX_PADDED_FRAMES=2048 BACKEND_PROCESS_DELAY_SECONDS=0.15 \
  SCHEDULER_POLL_INTERVAL=0.1 bash scripts/run_local.sh &
API_BASE=http://127.0.0.1:8000 python3 scripts/selftest.py
```
