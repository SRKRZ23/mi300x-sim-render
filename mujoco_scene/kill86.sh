#!/usr/bin/env bash
# KILL 86 (~3-6 min, bound 10): idea 84's HIP rasterizer builds for gfx942 (hipcc, else torch load_inline), mujoco 3.9.0 +
# OSMesa install (85's install85.sh, same private --target dir), the pinned Menagerie Franka Panda scene loads, and env 0
# (2 cameras) at 64x64 agrees with MuJoCo's OSMesa renderer for BOTH accel modes (full / fixed Morton order):
# seg >= 97% off-edge and depth median < 2 mm (85's kill gate; the run gate is 85's stricter one).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"
V="$VZ_OUT/86_render.log"; exec > >(tee -a "$V") 2>&1
D="$VZ_ROOT/86_hip_mujoco"
S85="${VZ85_SCRATCH:-/shared-docker/scratch/85_mujoco}"
S="${VZ86_SCRATCH:-/shared-docker/scratch/86_hip_mujoco}"
PYENV="cd /tmp && export VZ_ROOT=$VZ_ROOT VZ_OUT=$VZ_OUT/86_lib VZ86_SCRATCH=$S PYTHONPATH=$S85/py MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa"
vz_eta "86 hip mujoco kill" "~3-6 min (bound 10)"
docker exec "$VZ_CONTAINER" pkill -f "[v]llm serve" 2>/dev/null; sleep 3
docker exec "$VZ_CONTAINER" bash -lc "mkdir -p $VZ_OUT/86_lib $S && VZ85_SCRATCH=$S85 timeout 270 bash $VZ_ROOT/85_mujoco_render/install85.sh" 2>&1 | tail -3 | tee "$VZ_OUT/86_install.txt"
docker exec "$VZ_CONTAINER" bash -lc "$PYENV && timeout 420 python3 $D/render86.py kill $VZ_OUT/86_kill.json" \
  > "$VZ_OUT/86_kill_full.log" 2>&1
grep -E "KILL86|VZ86_KILL|Error|Traceback" "$VZ_OUT/86_kill_full.log" | tail -20 | tee "$VZ_OUT/86_kill.txt"
ST=$(cd "$HERE/86_hip_mujoco" && timeout 60 python3 summarize_86.py selftest 2>&1 | tail -1)
if grep -q "VZ86_KILL OK" "$VZ_OUT/86_kill.txt" && echo "$ST" | grep -q OK; then
  vz_verdict 86_hip_mujoco "kill: HIP raster on the MuJoCo Panda scene agrees with OSMesa at 64x64, both accel modes ($(grep -o 'T=[0-9]*' "$VZ_OUT/86_kill.txt" | tail -1)) -> GO"; exit 0
fi
vz_verdict 86_hip_mujoco "kill: build/install/scene/agreement failed (see 86_kill.txt, 86_install.txt), summarize selftest '$ST' -> STOP"; exit 1
