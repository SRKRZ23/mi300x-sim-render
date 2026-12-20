#!/usr/bin/env bash
# KILL 83 (~1-3 min, bound 5 min): the Triton rasterizer compiles on gfx942 and renders a 1-triangle scene and a cube
# (culled + unculled) at 32x32 and 192x256 matching the float64 CPU reference (depth within 1e-4, zero non-ambiguous
# coverage/RGB/seg mismatches). Tries the 64-bit atomic-min z-buffer first, then the two-pass 32-bit variant.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"
V="$VZ_OUT/83_render.log"; exec > >(tee -a "$V") 2>&1
D="$VZ_ROOT/83_compute_render"
docker exec "$VZ_CONTAINER" pkill -f "[v]llm serve" 2>/dev/null; sleep 3
docker exec "$VZ_CONTAINER" bash -lc "cd /tmp && timeout 300 python3 $D/render83.py kill $VZ_OUT/83_kill.json" 2>&1 \
  | grep -E "KILL83|VZ83_KILL|Error|Traceback" | tail -20 | tee "$VZ_OUT/83_kill.txt"
ST=$(cd "$HERE/83_compute_render" && timeout 60 python3 summarize_83.py selftest 2>&1 | tail -1)
if grep -q "VZ83_KILL OK" "$VZ_OUT/83_kill.txt" && echo "$ST" | grep -q OK; then
  vz_verdict 83_compute_render "kill: Triton raster compiles on gfx942, tri+cube match CPU reference ($(grep -o 'atomic=[0-9]*' "$VZ_OUT/83_kill.txt")) -> GO"; exit 0
fi
vz_verdict 83_compute_render "kill: Triton raster failed or mismatched (see 83_kill.txt), summarize selftest '$ST' -> STOP"; exit 1
