#!/usr/bin/env bash
# RUN 86 (ETA ~20-25 min, hard bound 30): idea 84's HIP tile rasterizer on idea 85's real MuJoCo scene (Menagerie Franka
# Panda @ c78175e2, ~138k triangles, 2 cameras), same pose recipe as 85, on 1x MI300X.
#   render86.py run: correctness vs OSMesa (64/128/256/96x128; extra modes at 128) + vs mj_ray (64x64),
#   A/B at 128x128 B=1024 (accel full/fixed, tile 8/16, fine reg/lds, cull), then the picked config over
#   res {128,64,256} x B {1,16,256,1024,4096}                                                    budget 25 min
#   summarize_86.py -> 86_report.md with one 'VERDICT GO|STOP' line (GO = correctness gate + beats 85's Triton 1,021 fps)
# FAST variant: VZ86_BUDGET=600 (~12 min: the sweep is cut by the budget, the A/B and correctness still run).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)/.."
source "$HERE/common/env.sh"
V="$VZ_OUT/86_render.log"; exec > >(tee -a "$V") 2>&1
D="$VZ_ROOT/86_hip_mujoco"
S85="${VZ85_SCRATCH:-/shared-docker/scratch/85_mujoco}"
S="${VZ86_SCRATCH:-/shared-docker/scratch/86_hip_mujoco}"
J="$VZ_OUT/86_render.json"; BUD="${VZ86_BUDGET:-1500}"
# reuse the library the kill test built and pointer-tested (path from 86_kill.json), else render86 builds again
LIB=$(python3 -c "import json;b=json.load(open('$VZ_OUT/86_kill.json')).get('build',{});print(b.get('path') or '')" 2>/dev/null)
PYENV="cd /tmp && export VZ_ROOT=$VZ_ROOT VZ_OUT=$VZ_OUT/86_lib R84_LIB=$LIB VZ86_SCRATCH=$S PYTHONPATH=$S85/py MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa"
vz_eta "86 hip mujoco run" "~20-25 min (VZ86_BUDGET=600: ~12 min)"
T0=$(date +%s)
docker exec "$VZ_CONTAINER" pkill -f "[v]llm serve" 2>/dev/null; sleep 3
rm -f "$J"
docker exec "$VZ_CONTAINER" bash -lc "VZ85_SCRATCH=$S85 timeout 270 bash $VZ_ROOT/85_mujoco_render/install85.sh" 2>&1 | tail -1
docker exec "$VZ_CONTAINER" bash -lc "$PYENV && timeout $((BUD + 240)) python3 $D/render86.py run $J --budget-s $BUD" \
  > "$VZ_OUT/86_run_full.log" 2>&1
RC=$?; echo "RUN86 exit $RC at $(( $(date +%s) - T0 ))s"
grep -E "RUN86|Error|Traceback" "$VZ_OUT/86_run_full.log" | tail -60
if [ -f "$J" ]; then python3 "$HERE/86_hip_mujoco/summarize_86.py" "$J" > "$VZ_OUT/86_report.md" 2>&1
else echo "VERDICT STOP: no 86_render.json (exit $RC, see 86_run_full.log)" > "$VZ_OUT/86_report.md"; fi
cat "$VZ_OUT/86_report.md"
vz_verdict 86_hip_mujoco "run: $(grep -m1 '^VERDICT' "$VZ_OUT/86_report.md" || echo 'NO VERDICT (see 86_render.log)')"
exit 0
