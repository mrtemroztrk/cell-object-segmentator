#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
echo "Starting CellDetect server..."
python3 -m uvicorn api.main:app --host 127.0.0.1 --port 8560
