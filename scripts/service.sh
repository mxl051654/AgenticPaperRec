#!/usr/bin/env bash
# ── 个性化论文推荐服务 · 进程管理脚本 ──
#
# 用法:
#   ./scripts/service.sh start    # 前台启动（开发调试）
#   ./scripts/service.sh serve    # 后台启动（生产，nohup）
#   ./scripts/service.sh stop
#   ./scripts/service.sh restart
#   ./scripts/service.sh status
#   ./scripts/service.sh logs       # tail 日志
#
# 配置: 复制 .env.example 为 .env 并填值；脚本会自动 source .env。
# 依赖: Python 3.11 + 已 pip install -r requirements.txt（见 DEPLOY.md）。

set -euo pipefail

# ── 定位项目根目录 ──
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

# ── 加载配置 ──
if [ -f "$PROJECT_DIR/.env" ]; then
  set -a; . "$PROJECT_DIR/.env"; set +a
fi

export PYTHONPATH="$PROJECT_DIR/src:${PYTHONPATH:-}"
export PAPER_SERVICE_DATA_DIR="${PAPER_SERVICE_DATA_DIR:-$PROJECT_DIR/data}"
export TZ="${TZ:-Asia/Shanghai}"

# ── Python 解释器（优先用 $PYTHON_BIN，否则which python3/python）──
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
PY_VERSION_OK=$("$PYTHON_BIN" -c 'import sys; print(1 if sys.version_info >= (3,10) else 0)' 2>/dev/null || echo 0)
if [ "$PY_VERSION_OK" != "1" ]; then
  echo "❌ 需要 Python >= 3.10，当前: $("$PYTHON_BIN" --version 2>&1)"; exit 1
fi

HOST="${PAPER_SERVICE_HOST:-0.0.0.0}"
PORT="${PAPER_SERVICE_PORT:-8001}"
LOG_DIR="$PROJECT_DIR/logs"; mkdir -p "$LOG_DIR" "$PAPER_SERVICE_DATA_DIR"
LOG_FILE="$LOG_DIR/paper_service_${PORT}.log"
PID_FILE="$LOG_DIR/paper_service_${PORT}.pid"

RUN_CMD=( "$PYTHON_BIN" "$PROJECT_DIR/src/paper_service/run.py" --host "$HOST" --port "$PORT" --log-level "${PAPER_LOG_LEVEL:-info}" )

is_running() { [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }

case "${1:-}" in
  start)   # 前台
    if is_running; then echo "已在运行 PID=$(cat "$PID_FILE")"; exit 0; fi
    echo "▶ 前台启动 (host=$HOST port=$PORT)  python=$PYTHON_BIN"
    exec "${RUN_CMD[@]}"
    ;;
  serve)   # 后台
    if is_running; then echo "已在运行 PID=$(cat "$PID_FILE")"; exit 0; fi
    echo "▶ 后台启动 → $LOG_FILE"
    nohup "${RUN_CMD[@]}" >> "$LOG_FILE" 2>&1 &
    echo $! > "$PID_FILE"
    sleep 3
    if is_running; then echo "✅ 已启动 PID=$(cat "$PID_FILE")"; echo "   日志: tail -f $LOG_FILE"
    else echo "❌ 启动失败，见日志:"; tail -15 "$LOG_FILE"; exit 1; fi
    ;;
  stop)
    if is_running; then PID=$(cat "$PID_FILE"); echo "■ 停止 PID=$PID"; kill "$PID"; sleep 2
      kill -0 "$PID" 2>/dev/null && kill -9 "$PID" 2>/dev/null || true; rm -f "$PID_FILE"; echo "✅ 已停止"
    else echo "未在运行"; rm -f "$PID_FILE"; fi
    ;;
  restart) "$0" stop || true; "$0" serve;;
  status)  is_running && echo "✅ 运行中 PID=$(cat "$PID_FILE")  port=$PORT" || echo "❌ 未运行";;
  logs)    tail -n "${2:-100}" -f "$LOG_FILE";;
  *) echo "用法: $0 {start|serve|stop|restart|status|logs}"; exit 1;;
esac
