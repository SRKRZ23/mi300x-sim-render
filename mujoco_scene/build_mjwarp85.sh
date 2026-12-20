#!/usr/bin/env bash
# Runs INSIDE the container (run.sh starts it detached, niced, under `timeout`). Builds the ROCm fork of Warp from
# source and puts it + MuJoCo Warp (ROCm fork) on a private PYTHONPATH under $S. Nothing is pip-installed into the
# container's site-packages (torch untouched). Markers: $S/mjw_building while running, then $S/mjw_ok or $S/mjw_fail.
# Pins (GitHub API, 2026-12-19; github.com/ROCm/{warp,mujoco_warp} redirect to AMD-Ecosystem/*):
#   AMD-Ecosystem/warp        amd-integration @ c5bac6df09ed8f0a8d50e4f4712fad60a4e41a2a (1.13.0+amd0)
#   AMD-Ecosystem/mujoco_warp amd-integration @ 6b6f5c9adcaea72ee0bb4906d1a1de630df47353 (3.8.1+amd0)
# Build flags = the fork's docker/rocm/Dockerfile (--hip-arch=gfx942 --hipcc-options="-Xarch_device -fno-inline") plus
# --no-standalone (no CPU/LLVM warp-clang download; HIP device only) and --no-use-libmathdx (CUDA-only).
set -u
S="${VZ85_SCRATCH:-/shared-docker/scratch/85_mujoco}"
WARP_SHA=c5bac6df09ed8f0a8d50e4f4712fad60a4e41a2a
MJW_SHA=6b6f5c9adcaea72ee0bb4906d1a1de630df47353
JOBS="${VZ85_BUILD_JOBS:-8}"
mkdir -p "$S"; rm -f "$S/mjw_ok" "$S/mjw_fail"; date +%s > "$S/mjw_building"
T0=$(date +%s)
fail() { echo "MJW85_BUILD FAIL after $(( $(date +%s) - T0 ))s: $*"; echo "$*" > "$S/mjw_fail"; rm -f "$S/mjw_building"; exit 1; }
trap 'rm -f "$S/mjw_building"' EXIT
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export GIT_LFS_SKIP_SMUDGE=1
echo "MJW85_BUILD start ROCM_PATH=$ROCM_PATH hipcc=$(command -v hipcc || ls $ROCM_PATH/bin/hipcc 2>/dev/null || echo none) jobs=$JOBS"
command -v hipcc >/dev/null 2>&1 || [ -x "$ROCM_PATH/bin/hipcc" ] || fail "no hipcc in the container (ROCm dev toolchain missing)"
export PATH="$ROCM_PATH/bin:$PATH"
ls "$ROCM_PATH"/lib/libhiprtc.so* >/dev/null 2>&1 || echo "MJW85_BUILD warn: no libhiprtc under $ROCM_PATH/lib"
command -v git >/dev/null 2>&1 || fail "no git in the container"
clone() {   # url dir sha
  if [ ! -d "$2/.git" ]; then rm -rf "$2"; git clone -q --filter=blob:none --no-checkout "$1" "$2" || return 1; fi
  git -C "$2" fetch -q origin "$3" 2>/dev/null || true
  git -C "$2" checkout -q --force "$3" || return 1
  [ "$(git -C "$2" rev-parse HEAD)" = "$3" ]
}
clone https://github.com/AMD-Ecosystem/warp.git "$S/warp" "$WARP_SHA" || fail "clone/checkout warp $WARP_SHA"
clone https://github.com/AMD-Ecosystem/mujoco_warp.git "$S/mujoco_warp" "$MJW_SHA" || fail "clone/checkout mujoco_warp $MJW_SHA"
echo "MJW85_BUILD cloned in $(( $(date +%s) - T0 ))s"
if ! ls "$S"/warp/warp/bin/libwarp*.so >/dev/null 2>&1 && ! ls "$S"/warp/warp/bin/warp*.so >/dev/null 2>&1; then
  ( cd "$S/warp" && python3 build_lib.py --hip-arch=gfx942 --quick --no-standalone --no-use-libmathdx \
      --hipcc-options="-Xarch_device -fno-inline" -j "$JOBS" ) > "$S/warp_build.log" 2>&1 \
    || fail "warp build_lib.py failed: $(tail -c 1200 "$S/warp_build.log" | tr '\n' ' ')"
fi
echo "MJW85_BUILD warp built in $(( $(date +%s) - T0 ))s: $(ls "$S"/warp/warp/bin/ 2>/dev/null | tr '\n' ' ')"
PP="$S/warp:$S/mujoco_warp:$S/py"
CHK=$(cd /tmp && PYTHONPATH="$PP" MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa timeout 300 python3 -c "
import warp as wp; wp.init(); d = wp.get_device(); print('device', d, 'is_hip', getattr(d, 'is_hip', None), 'warp', wp.__version__)
import mujoco, mujoco_warp; print('mujoco', mujoco.__version__, 'mujoco_warp ok')" 2>&1 | tail -5)
echo "MJW85_BUILD import check: $CHK"
echo "$CHK" | grep -q "mujoco_warp ok" || fail "import check failed: $CHK"
echo "$CHK" > "$S/mjw_ok"
echo "MJW85_BUILD OK in $(( $(date +%s) - T0 ))s"
