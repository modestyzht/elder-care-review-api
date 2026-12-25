#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")/.."
exec .venv/bin/python -m uvicorn app:app --app-dir review-api \
  --host "${1:-127.0.0.1}" --port 8010 --no-proxy-headers >> logs/review-api.log 2>&1
