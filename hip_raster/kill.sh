#!/usr/bin/env bash
# KILL 84 (~2-5 min, mostly the hipcc build): render84.hip compiles for gfx942 (/opt/rocm/bin/hipcc, else any hipcc,
# else torch.utils.cpp_extension.load_inline), a kernel writes into a torch tensor (zero-copy path works), and a
# 1-triangle + 1-cube scene matches the numpy references (depth within 1e-4, <=0.2% pixel mismatch) for the tile
# rasterizer (tile 8/16 x reg/lds fine stage) AND the BVH ray caster, at 32x32 and 192x256.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"; source "$HERE/common/serve_lib.sh"
V="$VZ_OUT/84_hip_render.log"; exec > >(tee -a "$V") 2>&1
D="$VZ_ROOT/84_hip_render"
vz_eta "84 kill" "~2-5 min"
vz_stop
HC=$(docker exec "$VZ_CONTAINER" bash -lc 'ls /opt/rocm/bin/hipcc 2>/dev/null || command -v hipcc || ls /opt/rocm-*/bin/hipcc 2>/dev/null | head -1' 2>/dev/null | head -1)
echo "VZ84 hipcc: ${HC:-NONE -> torch cpp_extension fallback}"
ST=$(cd "$HERE/84_hip_render" && timeout 120 python3 summarize_84.py selftest 2>&1 | tail -1)
echo "VZ84 summarize selftest: $ST"
rm -f "$VZ_OUT/84_kill.json"
docker exec "$VZ_CONTAINER" bash -lc "cd /tmp && VZ_OUT=$VZ_OUT timeout 1200 python3 $D/bench84.py kill $VZ_OUT/84_kill.json" > "$VZ_OUT/84_kill.txt" 2>&1
tail -25 "$VZ_OUT/84_kill.txt"
if grep -q "^VZ84_KILL OK" "$VZ_OUT/84_kill.txt" && echo "$ST" | grep -q OK; then
  BLD=$(grep -o '"how": "[a-z_]*"' "$VZ_OUT/84_kill.json" 2>/dev/null | head -1 | cut -d'"' -f4)
  vz_verdict 84_hip_render "kill: built for gfx942 via ${BLD:-?}, zero-copy into torch OK, raster + raycast match numpy refs (depth <= 1e-4) -> GO"; exit 0
fi
vz_verdict 84_hip_render "kill: build/zero-copy/reference check failed (see 84_kill.txt) -> STOP"; exit 1
