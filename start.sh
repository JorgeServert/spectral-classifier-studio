#!/usr/bin/env bash
# Start Miyan's Lab Spectral Classifier Studio: Python backend (port 8000) + React frontend (port 5173).
# First run installs dependencies. Press Ctrl+C to stop both.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
BACKEND_PORT=8000
FRONTEND_PORT=5173
BACK=""
FRONT=""

cleanup() {
  [ -n "$BACK$FRONT" ] && echo && echo "Stopping…"
  [ -n "$FRONT" ] && kill "$FRONT" 2>/dev/null || true
  [ -n "$BACK" ] && kill "$BACK" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

port_busy() { lsof -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1; }
# Already running (e.g. started twice)? Just bring the app up in the browser.
if curl -sf "http://127.0.0.1:$BACKEND_PORT/api/health" >/dev/null 2>&1 && curl -sf "http://localhost:$FRONTEND_PORT" >/dev/null 2>&1; then
  echo "Miyan's Lab Spectral Classifier Studio is already running → http://localhost:$FRONTEND_PORT"
  command -v open >/dev/null && open "http://localhost:$FRONTEND_PORT" || true
  exit 0
fi
for p in $BACKEND_PORT $FRONTEND_PORT; do
  if port_busy "$p"; then
    echo "Port $p is already in use — the app (or another program) is probably already running." >&2
    echo "Open http://localhost:$FRONTEND_PORT, or stop it with:  kill \$(lsof -ti tcp:$p)" >&2
    exit 1
  fi
done

# ---------------------------------------------------------------- backend
cd "$ROOT/backend"
if [ ! -x .venv/bin/python ]; then
  PY=""
  for c in python3.13 python3.12 python3.11 python3.10 python3; do command -v "$c" >/dev/null && { PY="$c"; break; }; done
  [ -z "$PY" ] && { echo "Python 3.10+ is required (https://www.python.org/downloads/)." >&2; exit 1; }
  echo "Creating the Python environment with $PY…"
  "$PY" -m venv .venv
  .venv/bin/pip install --quiet --upgrade pip
fi
if ! .venv/bin/python -c "import importlib.util as u, sys; sys.exit(any(u.find_spec(m) is None for m in ['fastapi', 'uvicorn', 'numpy', 'scipy', 'sklearn', 'pandas', 'openpyxl', 'docx', 'matplotlib', 'orjson']) or not (u.find_spec('python_multipart') or u.find_spec('multipart')))" 2>/dev/null; then
  echo "Installing Python packages (first run only)…"
  .venv/bin/pip install --quiet -r requirements.txt
fi
echo "Starting the analysis engine…"
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port $BACKEND_PORT --log-level warning &
BACK=$!
for _ in $(seq 1 120); do
  curl -sf "http://127.0.0.1:$BACKEND_PORT/api/health" >/dev/null 2>&1 && break
  if ! kill -0 "$BACK" 2>/dev/null; then
    echo "The Python backend failed to start — see the error above." >&2
    BACK=""
    exit 1
  fi
  sleep 0.5
done

# ---------------------------------------------------------------- frontend
cd "$ROOT/frontend"
if [ ! -d node_modules ]; then
  command -v npm >/dev/null || { echo "Node.js 18+ is required (https://nodejs.org)." >&2; exit 1; }
  echo "Installing frontend packages (first run only)…"
  npm install --no-audit --no-fund
fi
npx vite --port $FRONTEND_PORT --strictPort --logLevel warn &
FRONT=$!
for _ in $(seq 1 60); do curl -sf "http://localhost:$FRONTEND_PORT" >/dev/null 2>&1 && break; sleep 0.5; done

echo
echo "  Miyan's Lab Spectral Classifier Studio is running →  http://localhost:$FRONTEND_PORT"
echo "  Keep this window open while you use it. Press Ctrl+C to stop."
echo
command -v open >/dev/null && open "http://localhost:$FRONTEND_PORT" || true
wait
