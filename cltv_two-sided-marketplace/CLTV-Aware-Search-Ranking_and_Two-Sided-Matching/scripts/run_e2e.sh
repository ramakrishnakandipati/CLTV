#!/usr/bin/env bash
# Install, train, test, serve and screenshot. Works in Git Bash (Windows) and Linux/macOS.
# Options: --skip-install  --keep-servers     Env: VENV_DIR, TORCH_INDEX_URL
set -euo pipefail
cd "$(dirname "$0")/.."

# Re-run ourselves through tee so the log is complete and the exit code survives.
if [ -z "${E2E_LOGGING:-}" ]; then
  mkdir -p outputs/logs
  set +e
  E2E_LOGGING=1 bash scripts/run_e2e.sh "$@" 2>&1 | tee outputs/logs/e2e_execution.log
  exit "${PIPESTATUS[0]}"
fi

SKIP_INSTALL=0; KEEP=0
for arg in "$@"; do
  case "$arg" in
    --skip-install) SKIP_INSTALL=1 ;;
    --keep-servers) KEEP=1 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

# Windows limits paths to 260 characters by default and torch nests deeply,
# so the virtual environment lives in a short path there.
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) VENV_DIR="${VENV_DIR:-$HOME/.venvs/ltv-rank}"; BIN=Scripts; SYS_PY="py -3.12" ;;
  *) VENV_DIR="${VENV_DIR:-.venv}"; BIN=bin; SYS_PY="python3" ;;
esac


if [ ! -d "$VENV_DIR" ]; then $SYS_PY -m venv "$VENV_DIR"; SKIP_INSTALL=0; fi
PY="$VENV_DIR/$BIN/python"

if [ "$SKIP_INSTALL" -eq 0 ]; then
  echo "== installing dependencies"
  if command -v nvidia-smi >/dev/null 2>&1; then
    "$PY" -m pip install -q torch --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
  fi
  "$PY" -m pip install -q -r requirements.txt
  "$PY" -m playwright install chromium
fi

echo "== training"
"$PY" scripts/train_pipeline.py
"$PY" scripts/compare_models.py

echo "== tests"
"$PY" -m pytest -q

API_PORT=$("$PY" -c "from src.utils.config import load_config as c; print(c()['serving']['api_port'])")
UI_PORT=$("$PY" -c "from src.utils.config import load_config as c; print(c()['serving']['ui_port'])")
for port in "$API_PORT" "$UI_PORT"; do
  if "$PY" -c "import socket,sys; sys.exit(socket.socket().connect_ex(('127.0.0.1',$port)) != 0)"; then
    echo "port $port is already in use; stop that process or change configs/config.yaml" >&2; exit 1
  fi
done

echo "== starting servers"
"$PY" -m src.api.app > outputs/logs/api_server.log 2>&1 &
API_PID=$!
"$PY" -m streamlit run src/ui/streamlit_app.py --server.headless true --server.address 127.0.0.1 \
  --server.port "$UI_PORT" --browser.gatherUsageStats false > outputs/logs/ui_server.log 2>&1 &
UI_PID=$!
cleanup() { kill "$API_PID" "$UI_PID" 2>/dev/null || true; wait "$API_PID" "$UI_PID" 2>/dev/null || true; }
trap cleanup EXIT

wait_for() {
  for _ in $(seq 1 120); do
    if "$PY" -c "import urllib.request; urllib.request.urlopen('$1', timeout=2)" 2>/dev/null; then return 0; fi
    sleep 1
  done
  echo "server did not become ready: $1" >&2; return 1
}
wait_for "http://127.0.0.1:$API_PORT/api/v1/health"
wait_for "http://127.0.0.1:$UI_PORT/_stcore/health"

echo "== screenshots"
"$PY" scripts/capture_screenshots.py

echo "== done. API: http://127.0.0.1:$API_PORT/apidocs/  UI: http://127.0.0.1:$UI_PORT/"
if [ "$KEEP" -eq 1 ]; then echo "servers running; Ctrl+C to stop"; wait; fi
