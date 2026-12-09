#!/usr/bin/env bash
# Start (or restart) the DiagramDigest web interface on http://localhost:${PORT:-8000}
cd "$(dirname "$0")"
[ -f .server.pid ] && kill "$(cat .server.pid)" 2>/dev/null && sleep 1
nohup .venv/bin/uvicorn app.server:app --host 127.0.0.1 --port "${PORT:-8000}" > server.log 2>&1 &
echo $! > .server.pid
sleep 3 && curl -s -o /dev/null -w "DiagramDigest on http://localhost:${PORT:-8000} (HTTP %{http_code})\n" "localhost:${PORT:-8000}/"
