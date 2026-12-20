#!/usr/bin/env bash
# Runs INSIDE the container. Idempotent. mujoco 3.9.0 (+ its pure-python deps) into a private --target dir (no numpy,
# no torch touched) and libosmesa6 via apt (same pattern as 83 run.sh). Prints INSTALL85 OK|FAIL <reason>.
set -u
S="${VZ85_SCRATCH:-/shared-docker/scratch/85_mujoco}"; PY="$S/py"
mkdir -p "$PY"
chk() { (cd /tmp && PYTHONPATH="$PY" MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa timeout 120 python3 -c "
import mujoco, OpenGL
assert mujoco.__version__ == '3.9.0', mujoco.__version__
r = mujoco.Renderer(mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size=\"1\"/></worldbody></mujoco>'), 16, 16)
r.render(); r.close(); print('mujoco', mujoco.__version__, 'osmesa render ok')" 2>&1 | tail -3); }
if ! ldconfig -p 2>/dev/null | grep -q libOSMesa; then
  timeout 150 bash -c '(apt-get install -y -q libosmesa6 >/dev/null 2>&1 || (apt-get update -q >/dev/null 2>&1 && apt-get install -y -q libosmesa6 >/dev/null 2>&1))' \
    || echo "INSTALL85 warn: apt libosmesa6 failed or timed out"
fi
OUT=$(chk)
if ! echo "$OUT" | grep -q "osmesa render ok"; then
  PKGS="mujoco==3.9.0 PyOpenGL==3.1.9 glfw==2.9.0 absl-py==2.1.0 etils==1.12.2 importlib-resources==6.5.2"
  timeout 150 pip install -q --no-deps --target "$PY" $PKGS >/dev/null 2>&1 \
    || timeout 150 pip install -q --no-deps --break-system-packages --target "$PY" $PKGS >/dev/null 2>&1 \
    || echo "INSTALL85 warn: pip install failed or timed out"
  OUT=$(chk)
  if echo "$OUT" | grep -qE "No module named '(fsspec|zipp|typing_extensions)'"; then   # etils[epath] extras, only if missing
    timeout 60 pip install -q --no-deps --target "$PY" fsspec==2025.3.0 zipp==3.21.0 typing_extensions==4.12.2 >/dev/null 2>&1
    OUT=$(chk)
  fi
fi
if echo "$OUT" | grep -q "osmesa render ok"; then echo "INSTALL85 OK $OUT"; exit 0; fi
echo "INSTALL85 FAIL $(echo "$OUT" | tr '\n' ' ' | tail -c 600)"; exit 1
