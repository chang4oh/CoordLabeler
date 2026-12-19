#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Use an activated local SDK when available; Vercel installs this pinned SDK otherwise.
if ! command -v em++ >/dev/null 2>&1; then
    SDK="${TMPDIR:-/tmp}/coordlabeler-emsdk-4.0.10"
    if [[ ! -f "$SDK/emsdk" ]]; then
        git clone --depth 1 --branch 4.0.10 https://github.com/emscripten-core/emsdk.git "$SDK"
    fi
    "$SDK/emsdk" install 4.0.10
    "$SDK/emsdk" activate 4.0.10
    source "$SDK/emsdk_env.sh"
fi
mkdir -p dist
em++ engine.cpp -std=c++17 -O2 --no-entry \
    -sMODULARIZE=1 -sEXPORT_NAME=createCoordEngine -sENVIRONMENT=worker \
    -sEXPORTED_RUNTIME_METHODS='["HEAPU8","HEAPF32"]' \
    -sALLOW_MEMORY_GROWTH=1 \
    -sEXPORTED_FUNCTIONS='["_malloc","_free","_cl_reset","_cl_add_frame","_cl_begin","_cl_step","_cl_drone_count","_cl_drones","_cl_region_count","_cl_regions","_cl_edges"]' \
    -o dist/engine.js
cp index.html app.js worker.js style.css dist/
