#!/usr/bin/env bash
# RUN 83 (~25-28 min, hard bound 30): compute-only batched RGB-D + segmentation rasterizer on 1x MI300X.
#   1. fetch the Khronos Duck GLB (sha256-checked, skip on failure)                         <= 1.5 min
#   2. optional Mesa/pyrender reference into /tmp/83_pyr (pip --target, no container deps)  <= 3 min (VZ83_PYR=0 skips)
#   3. render83.py run: edge cases + procedural rooms vs float64 CPU reference, config tune, throughput sweep
#      (64x64, 128x128, 192x256, 480x640; T 1k..1M; B 1..16384), torch fallback, CPU context  budget 23 min
#   4. summarize_83.py -> 83_report.md (VERDICT GO = mismatch < 0.1% AND >= 10k RGB-D frames/s @192x256, ~10k tris)
# FAST variant: VZ83_QUICK=1 (smaller sweep, ~8 min).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"
V="$VZ_OUT/83_render.log"; exec > >(tee -a "$V") 2>&1
D="$VZ_ROOT/83_compute_render"
vz_eta "83 compute render" "~25-28 min (VZ83_QUICK=1: ~8 min)"
docker exec "$VZ_CONTAINER" pkill -f "[v]llm serve" 2>/dev/null; sleep 3
GLB=""
docker exec "$VZ_CONTAINER" bash -lc "timeout 90 python3 $D/render83.py fetchglb /tmp/83_duck.glb" 2>&1 | tail -1
docker exec "$VZ_CONTAINER" test -s /tmp/83_duck.glb && GLB="--glb /tmp/83_duck.glb"
PYR=""
if [ "${VZ83_PYR:-1}" = 1 ]; then
  docker exec "$VZ_CONTAINER" bash -lc "timeout 180 bash -c '(apt-get install -y -q libosmesa6 >/dev/null 2>&1 || (apt-get update -q >/dev/null 2>&1 && apt-get install -y -q libosmesa6 >/dev/null 2>&1)); pip install -q --no-deps --target /tmp/83_pyr pyrender==0.1.45 trimesh PyOpenGL==3.1.7 \"pyglet<2\" freetype-py imageio six >/dev/null 2>&1'; ls /tmp/83_pyr/pyrender >/dev/null 2>&1 && echo PYR83 installed || echo PYR83 not installed"
  docker exec "$VZ_CONTAINER" test -d /tmp/83_pyr/pyrender && PYR="--pyr-dir /tmp/83_pyr"
fi
Q=""; BUD=1380; [ "${VZ83_QUICK:-0}" = 1 ] && { Q="--quick"; BUD=480; }
python3 "$HERE/common/power.py" idle "$VZ_OUT/83_power_idle.json" 10 || true
rm -f "$VZ_OUT/.83.pstop"; python3 "$HERE/common/power.py" sample "$VZ_OUT/83_power.csv" "$VZ_OUT/.83.pstop" >/dev/null 2>&1 & P0=$!
docker exec "$VZ_CONTAINER" bash -lc "cd /tmp && timeout $((BUD + 180)) python3 $D/render83.py run $VZ_OUT/83_render.json $Q $GLB $PYR --budget-s $BUD" 2>&1 \
  | grep -E "RUN83|Error|Traceback" | tail -200
touch "$VZ_OUT/.83.pstop"; sleep 1; kill $P0 2>/dev/null
docker exec "$VZ_CONTAINER" bash -lc "python3 $D/summarize_83.py $VZ_OUT/83_render.json $VZ_OUT/83_power.csv $VZ_OUT/83_power_idle.json" > "$VZ_OUT/83_report.md" 2>&1
cat "$VZ_OUT/83_report.md"
vz_verdict 83_compute_render "run: $(grep -m1 '^VERDICT' "$VZ_OUT/83_report.md" || echo 'NO VERDICT (see 83_render.log)')"
exit 0
