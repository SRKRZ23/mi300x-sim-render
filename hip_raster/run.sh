#!/usr/bin/env bash
# RUN 84 (~20-35 min GPU, hard cap VZ84_BUDGET_S=1800 s inside + 2700 s timeout): HIP software renderer for robot-sim
# sensors on one MI300X. Correctness suite (12 unit scenes + watertight sheet/fan + 83-style procedural rooms vs numpy
# references, raster vs ray-cast at full size), raster variant pick, then throughput: RGB-D+seg frames/s and Mtri/s vs
# B (1..16384) x {64x64, 128x128, 192x256, 480x640} at ~10k tris, scene size 1k..1M, pinhole ray-cast and 1x1024 lidar
# Mrays/s, GPU board power sampled on the host. Output 84_report.md (+ Triton-vs-HIP table if 83_*.json exists).
# FAST variant: VZ84_QUICK=1 (~8 min).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"; source "$HERE/common/serve_lib.sh"
V="$VZ_OUT/84_hip_render.log"; exec > >(tee -a "$V") 2>&1
D="$VZ_ROOT/84_hip_render"
BUD="${VZ84_BUDGET_S:-1800}"; Q=""; [ "${VZ84_QUICK:-0}" = "1" ] && { Q="--quick"; BUD=600; }
vz_eta "84 run" "~$((BUD / 60 + 5)) min (budget ${BUD}s + build/report)"
vz_stop
PW="$VZ_OUT/84_power.csv"; STOP="$VZ_OUT/84_power.stop"; rm -f "$STOP" "$PW"
if python3 "$HERE/common/power.py" probe >/dev/null 2>&1; then
  python3 "$HERE/common/power.py" idle "$VZ_OUT/84_power_idle.json" 10 || true
  python3 "$HERE/common/power.py" sample "$PW" "$STOP" & PPID84=$!
else echo "VZ84 no power source"; PPID84=""; fi
docker exec "$VZ_CONTAINER" bash -lc "cd /tmp && VZ_OUT=$VZ_OUT timeout $((BUD + 900)) python3 $D/bench84.py run $VZ_OUT/84_run.json --budget-s $BUD $Q" > "$VZ_OUT/84_run.txt" 2>&1
echo "VZ84 bench exit $?"
touch "$STOP"; [ -n "$PPID84" ] && { sleep 2; kill "$PPID84" 2>/dev/null; }
grep -E "^RUN84 (device|edge|watertight|proc|lidar|agree|tune|raster|raycast|DONE)|ERROR|Traceback" "$VZ_OUT/84_run.txt" | tail -150
docker exec "$VZ_CONTAINER" bash -lc "cd /tmp && timeout 300 python3 $D/summarize_84.py $VZ_OUT/84_run.json $VZ_OUT/84_kill.json $PW $VZ_OUT/84_power_idle.json" > "$VZ_OUT/84_report.md" 2>&1
cat "$VZ_OUT/84_report.md"
vz_verdict 84_hip_render "run: $(grep -m1 '^VERDICT' "$VZ_OUT/84_report.md" || echo 'NO VERDICT (see 84_run.txt)')"
exit 0
