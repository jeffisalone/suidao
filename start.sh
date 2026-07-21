#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir"

python_bin="${PYTHON_BIN:-$script_dir/venv/bin/python}"
uvicorn_bin="${UVICORN_BIN:-$script_dir/venv/bin/uvicorn}"
server_host="${HOST:-0.0.0.0}"
server_port="${PORT:-8000}"

if [[ ! -x "$python_bin" ]]; then
    echo "错误：找不到 Python 虚拟环境：$python_bin" >&2
    echo "请先执行：python3 -m venv venv && venv/bin/pip install -r requirements.txt" >&2
    exit 1
fi

if [[ ! -x "$uvicorn_bin" ]]; then
    echo "错误：找不到 Uvicorn：$uvicorn_bin" >&2
    echo "请先执行：$python_bin -m pip install -r requirements.txt" >&2
    exit 1
fi

export ZONE_MODE="${ZONE_MODE:-semantic}"
export SHOW_YOLODET_BOXES="${SHOW_YOLODET_BOXES:-1}"
export SHOW_ZONE_BOUNDARIES="${SHOW_ZONE_BOUNDARIES:-0}"
export SHOW_TOP_EDGE="${SHOW_TOP_EDGE:-0}"

default_yolodet_model="models/Hansung-Cho__yolov8-ppe-detection/best.pt"
if [[ -z "${YOLODET_MODEL_PATH:-}" && -f "$default_yolodet_model" ]]; then
    export YOLODET_MODEL_PATH="$default_yolodet_model"
fi

echo "启动隧道检测服务：http://${server_host}:${server_port}"
echo "区域模式：${ZONE_MODE}"

exec "$uvicorn_bin" main:app \
    --host "$server_host" \
    --port "$server_port" \
    --workers 1
