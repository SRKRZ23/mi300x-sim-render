#!/usr/bin/env bash
# RUN 85 (ETA ~25-28 min, hard bound 30): real MuJoCo scene (Menagerie Franka Panda @ c78175e2, ~138k tris, 2 cameras)
# through idea 83's compute-only Triton rasterizer vs MuJoCo's own CPU renderer (OSMesa) and the ROCm MuJoCo Warp
# ray tracer, on 1x MI300X.
#   0. install85.sh (idempotent; ~10 s after kill.sh)                                                    <= 4.5 min
#   1. DETACHED + nice 19: build_mjwarp85.sh = ROCm Warp @ c5bac6df + mujoco_warp @ 6b6f5c9a from source  cap 17 min
#   2. render85.py run: scene + 4096 random poses, correctness vs OSMesa (64/128/256/96x128, both cams) and vs
#      mj_ray, ours throughput 64/128/256 x B {1,16,256,1024,4096} (+cull=on at the GO shape)           budget 9.5 min
#   3. wait for the build to finish (up to its cap) and kill leftovers, so the CPU baseline runs on a quiet CPU
#   4. osmesa85.py cpu: single process (B 1/16/64), 1-thread process, spawn pool min(nproc,32)            budget 5 min
#   5. mjwarp85.py (only if the build succeeded and < 25 min elapsed)                                     budget 4 min
#   6. summarize_85.py -> 85_report.md with one 'VERDICT GO|STOP' line
# FAST variant: VZ85_QUICK=1 (~10-13 min: B <= 1024, fewer cases/sizes, mujoco_warp arm off unless VZ85_MJW=1).
# VZ85_MJW=0 skips the mujoco_warp arm in the full run (~20 min, no build).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"
V="$VZ_OUT/85_render.log"; exec > >(tee -a "$V") 2>&1
D="$VZ_ROOT/85_mujoco_render"
S="${VZ85_SCRATCH:-/shared-docker/scratch/85_mujoco}"
J="$VZ_OUT/85_render.json"
PYENV="cd /tmp && export VZ_ROOT=$VZ_ROOT VZ85_SCRATCH=$S PYTHONPATH=$S/py MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa"
Q=""; GBUD=570; OBUD=300; MBUD=240; BCAP=1020; MJW="${VZ85_MJW:-1}"
if [ "${VZ85_QUICK:-0}" = 1 ]; then Q="--quick"; GBUD=300; OBUD=150; MBUD=180; MJW="${VZ85_MJW:-0}"; fi
vz_eta "85 mujoco render" "~25-28 min (VZ85_QUICK=1: ~10-13 min; VZ85_MJW=0: ~20 min)"
T0=$(date +%s); el() { echo $(( $(date +%s) - T0 )); }
docker exec "$VZ_CONTAINER" pkill -f "[v]llm serve" 2>/dev/null; sleep 3
rm -f "$J"
docker exec "$VZ_CONTAINER" bash -lc "VZ85_SCRATCH=$S timeout 270 bash $D/install85.sh" 2>&1 | tail -3 | tee "$VZ_OUT/85_install.txt"

# 1. background build of the optional mujoco_warp arm
if [ "$MJW" = 1 ]; then
  docker exec "$VZ_CONTAINER" bash -lc "mkdir -p $S && rm -f $S/mjw_ok $S/mjw_fail && date +%s > $S/mjw_building"
  docker exec -d "$VZ_CONTAINER" bash -lc "VZ85_SCRATCH=$S timeout $BCAP nice -n 19 bash $D/build_mjwarp85.sh > $VZ_OUT/85_mjwarp_build.log 2>&1"
  echo "RUN85 mujoco_warp build started in background (cap ${BCAP}s, log 85_mjwarp_build.log)"
fi
TB=$(date +%s)

# 2. GPU phase (correctness + ours throughput)
docker exec "$VZ_CONTAINER" bash -lc "$PYENV && timeout $((GBUD + 240)) python3 $D/render85.py run $J $Q --budget-s $GBUD" \
  > "$VZ_OUT/85_gpu_full.log" 2>&1
RC=$?; echo "RUN85 gpu phase exit $RC at $(el)s"
docker exec "$VZ_CONTAINER" bash -lc "$PYENV && python3 $D/scene85.py exit $J gpu $RC $VZ_OUT/85_gpu_full.log"
grep -E "RUN85|Error|Traceback" "$VZ_OUT/85_gpu_full.log" | tail -80

# 3. wait for the build, then make sure nothing of it is left running
if [ "$MJW" = 1 ]; then
  while docker exec "$VZ_CONTAINER" test -f "$S/mjw_building" && [ $(( $(date +%s) - TB )) -lt "$BCAP" ]; do sleep 10; done
  docker exec "$VZ_CONTAINER" bash -lc "pkill -f '[b]uild_mjwarp85.sh'; pkill -f '[b]uild_lib.py'; pkill -f '[8]5_mujoco/warp/'; rm -f $S/mjw_building" 2>/dev/null
  echo "RUN85 build wait done at $(el)s: $(docker exec "$VZ_CONTAINER" bash -lc "test -f $S/mjw_ok && echo OK || (cat $S/mjw_fail 2>/dev/null || echo 'no marker: timed out at cap') | tail -c 300")"
  grep -E "MJW85_BUILD" "$VZ_OUT/85_mjwarp_build.log" 2>/dev/null | tail -8
fi

# 4. CPU baseline on a quiet CPU
docker exec "$VZ_CONTAINER" bash -lc "$PYENV && timeout $((OBUD + 120)) python3 $D/osmesa85.py cpu $J --scratch $S $Q --budget-s $OBUD" \
  > "$VZ_OUT/85_cpu_full.log" 2>&1
RC=$?; echo "RUN85 cpu phase exit $RC at $(el)s"
docker exec "$VZ_CONTAINER" bash -lc "$PYENV && python3 $D/scene85.py exit $J cpu $RC $VZ_OUT/85_cpu_full.log"
grep -E "RUN85|Error|Traceback" "$VZ_OUT/85_cpu_full.log" | tail -40

# 5. optional mujoco_warp arm
MPY="cd /tmp && export VZ_ROOT=$VZ_ROOT VZ85_SCRATCH=$S PYTHONPATH=$S/warp:$S/mujoco_warp:$S/py MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa"
if [ "$MJW" != 1 ]; then
  docker exec "$VZ_CONTAINER" bash -lc "$PYENV && python3 $D/mjwarp85.py skip $J 'disabled for this run: VZ85_MJW=0 or QUICK'"
elif ! docker exec "$VZ_CONTAINER" test -f "$S/mjw_ok"; then
  docker exec "$VZ_CONTAINER" bash -lc "$PYENV && (test -f $S/mjw_fail && python3 $D/mjwarp85.py skip $J @$S/mjw_fail || python3 $D/mjwarp85.py skip $J 'build did not finish within ${BCAP}s')"
elif [ "$(el)" -gt 1440 ]; then
  docker exec "$VZ_CONTAINER" bash -lc "$PYENV && python3 $D/mjwarp85.py skip $J 'built OK but skipped: run time budget, 30 min bound'"
else
  MB=$(( 1680 - $(el) )); [ "$MB" -gt "$MBUD" ] && MB=$MBUD          # keep the whole run inside ~29 min
  docker exec "$VZ_CONTAINER" bash -lc "$MPY && timeout $((MB + 60)) python3 $D/mjwarp85.py $J --scratch $S $Q --budget-s $MB" \
    > "$VZ_OUT/85_mjwarp_full.log" 2>&1
  RC=$?
  echo "RUN85 mjwarp exit $RC at $(el)s"
  grep -E "RUN85|Error|Traceback" "$VZ_OUT/85_mjwarp_full.log" | tail -30
  if [ "$RC" != 0 ]; then
    docker exec "$VZ_CONTAINER" bash -lc "$PYENV && python3 $D/mjwarp85.py note $J 'process exit $RC: 124 = timeout, above 128 = signal or crash, see 85_mjwarp_full.log'"
  fi
fi

# 6. report
docker exec "$VZ_CONTAINER" bash -lc "python3 $D/summarize_85.py $J" > "$VZ_OUT/85_report.md" 2>&1
cat "$VZ_OUT/85_report.md"
echo "RUN85 total $(el)s"
vz_verdict 85_mujoco_render "run: $(grep -m1 '^VERDICT' "$VZ_OUT/85_report.md" || echo 'NO VERDICT (see 85_render.log)')"
exit 0
