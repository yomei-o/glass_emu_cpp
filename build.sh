#!/bin/bash
# Build Glass OS to wasmdist/<name>/  (usage: ./build.sh <name>)
# ABI / EXPORT_NAME(createSim) / 出力名(sim.js) は umi_emu_cpp・hanabi_emu_cpp と共通。
#
# ★2つ作る。
#     sim.js    / sim.wasm     1スレッド版。どこでも動く
#     sim-mt.js / sim-mt.wasm  スレッド版。SharedArrayBuffer が要る
#   ページ側（index.html）が crossOriginIsolated を見て切り替える。
#   GitHub Pages は COOP/COEP ヘッダを付けられないので、coi.js が
#   サービスワーカとして自分で付け直す。
set -e; cd "$(dirname "$0")"
EMSDK="${EMSDK:-$HOME/emsdk}"
export EM_CONFIG="$EMSDK/.emscripten"
export PATH="$EMSDK/upstream/emscripten:$EMSDK/upstream/bin:$PATH"
NAME="${1:-glass_os}"
OUT="wasmdist/$NAME"
mkdir -p "$OUT"

COMMON=(-O3 -std=c++17 -msimd128 -I. "src/$NAME.cpp"
  -sMODULARIZE=1 -sEXPORT_NAME=createSim -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=1GB
  -sEXPORTED_FUNCTIONS=_sim_init,_sim_w,_sim_h,_sim_reset,_sim_step,_sim_render,_sim_click,_sim_set,_sim_action,_sim_get,_malloc,_free
  -sEXPORTED_RUNTIME_METHODS=cwrap,HEAPU8)

echo "--- 1スレッド版 ---"
em++ "${COMMON[@]}" -sENVIRONMENT=web -o "$OUT/sim.js"

echo "--- スレッド版 ---"
em++ "${COMMON[@]}" -pthread -sPTHREAD_POOL_SIZE=8 -sENVIRONMENT=web,worker -o "$OUT/sim-mt.js"

echo "built $OUT/{sim.js,sim-mt.js} (+.wasm)"
