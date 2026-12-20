#!/usr/bin/env bash
# KILL 85 (~3-6 min, bound 10): mujoco 3.9.0 + libosmesa6 install into the container (private --target dir), the pinned
# Menagerie Franka Panda scene loads (sha256-checked, ~138k triangles; builtin capsule arm if the download fails),
# render83's Triton raster compiles on gfx942, and env 0 (2 cameras) at 64x64 agrees with MuJoCo's OSMesa renderer:
# seg >= 97% off-edge and depth median < 2 mm (kill gate; the run gate is stricter: 99% / 1 mm / p99 5 mm / cov 1%).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"
V="$VZ_OUT/85_render.log"; exec > >(tee -a "$V") 2>&1
D="$VZ_ROOT/85_mujoco_render"
S="${VZ85_SCRATCH:-/shared-docker/scratch/85_mujoco}"
PYENV="cd /tmp && export VZ_ROOT=$VZ_ROOT VZ85_SCRATCH=$S PYTHONPATH=$S/py MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa"
vz_eta "85 mujoco render kill" "~3-6 min (bound 10)"
docker exec "$VZ_CONTAINER" pkill -f "[v]llm serve" 2>/dev/null; sleep 3
docker exec "$VZ_CONTAINER" bash -lc "VZ85_SCRATCH=$S timeout 270 bash $D/install85.sh" 2>&1 | tail -3 | tee "$VZ_OUT/85_install.txt"
docker exec "$VZ_CONTAINER" bash -lc "$PYENV && timeout 270 python3 $D/render85.py kill $VZ_OUT/85_kill.json" \
  > "$VZ_OUT/85_kill_full.log" 2>&1
grep -E "KILL85|VZ85_KILL|Error|Traceback" "$VZ_OUT/85_kill_full.log" | tail -20 | tee "$VZ_OUT/85_kill.txt"
ST=$(cd "$HERE/85_mujoco_render" && timeout 60 python3 summarize_85.py selftest 2>&1 | tail -1)
if grep -q "VZ85_KILL OK" "$VZ_OUT/85_kill.txt" && echo "$ST" | grep -q OK; then
  vz_verdict 85_mujoco_render "kill: MuJoCo Panda scene through Triton raster agrees with OSMesa at 64x64 ($(grep -o 'T=[0-9]*' "$VZ_OUT/85_kill.txt" | tail -1), $(grep -o 'atomic=[0-9A-Za-z]*' "$VZ_OUT/85_kill.txt" | tail -1)) -> GO"; exit 0
fi
vz_verdict 85_mujoco_render "kill: install/scene/Triton/agreement failed (see 85_kill.txt, 85_install.txt), summarize selftest '$ST' -> STOP"; exit 1
