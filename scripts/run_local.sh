#!/usr/bin/env bash
# 在没有 Docker / Docker 守护进程的环境里，用本机 Python 直接拉起同一套服务。
# 依赖：python3 -m pip install --user -r backend/requirements.txt -r api/requirements.txt
#
# 可调环境变量：BACKEND_MAX_PADDED_FRAMES / BACKEND_PROCESS_DELAY_SECONDS /
#               API_PORT / BACKEND_PORT / SCHEDULER_POLL_INTERVAL
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="${RUN_DIR:-$ROOT/.local-run}"
mkdir -p "$RUN_DIR"
PY="${PYTHON:-python3}"

export BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
export BACKEND_PORT="${BACKEND_PORT:-8001}"
export BACKEND_MAX_PADDED_FRAMES="${BACKEND_MAX_PADDED_FRAMES:-1000}"
export BACKEND_PROCESS_DELAY_SECONDS="${BACKEND_PROCESS_DELAY_SECONDS:-0.5}"
export BACKEND_VECTOR_DIM="${BACKEND_VECTOR_DIM:-32}"
export BACKEND_ENGINE_SEED="${BACKEND_ENGINE_SEED:-20261202}"

export API_HOST="${API_HOST:-127.0.0.1}"
export API_PORT="${API_PORT:-8000}"
export BACKEND_URL="http://127.0.0.1:${BACKEND_PORT}"
export SCHEDULER_POLL_INTERVAL="${SCHEDULER_POLL_INTERVAL:-0.05}"

echo "==> starting NumPy backend on http://127.0.0.1:${BACKEND_PORT} (docs /docs)"
"$PY" -m uvicorn app.main:app --app-dir "$ROOT/backend" \
  --host "$BACKEND_HOST" --port "$BACKEND_PORT" \
  >"$RUN_DIR/backend.log" 2>&1 &
BPID=$!

echo "==> starting FastAPI scheduler on http://127.0.0.1:${API_PORT} (docs /docs)"
"$PY" -m uvicorn app.main:app --app-dir "$ROOT/api" \
  --host "$API_HOST" --port "$API_PORT" \
  >"$RUN_DIR/api.log" 2>&1 &
APID=$!

cleanup() {
  echo "==> stopping local services"
  kill "$BPID" "$APID" 2>/dev/null || true
  wait "$BPID" "$APID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "==> logs: $RUN_DIR/backend.log , $RUN_DIR/api.log"
echo "==> run self-test in another shell: API_BASE=http://127.0.0.1:${API_PORT} python3 $ROOT/scripts/selftest.py"
wait -n "$BPID" "$APID"
