#!/usr/bin/env bash
# Mac-only validation of idea 84 (no GPU, no ssh): shell syntax, py_compile, numpy reference selftest, summarize
# selftest, clang syntax check of the host side + full gfx942 device compile (resource usage printed), mock dry run of
# the kill flow. Leaves no build artifacts in the bundle.
set -u
D="$(cd "$(dirname "$0")/.." && pwd)"
T="${TMPDIR:-/tmp}/maccheck84.$$"; mkdir -p "$T"
CL="${CLANGXX:-$(command -v /opt/homebrew/opt/llvm/bin/clang++ || command -v clang++)}"
fail=0
bash -n "$D/kill.sh" && bash -n "$D/run.sh" && echo "OK bash -n" || fail=1
(cd "$D" && python3 -m py_compile bench84.py lib84.py scene84.py ref84.py summarize_84.py mock84.py) && echo "OK py_compile" || fail=1
(cd "$D" && nice -n 10 timeout 600 python3 ref84.py selftest | tail -1) || fail=1
(cd "$D" && python3 summarize_84.py selftest) || fail=1
if "$CL" --version 2>/dev/null | grep -q -i clang; then
  "$CL" -x hip --offload-arch=gfx942 -nogpulib -nogpuinc --cuda-host-only -std=c++17 -I"$D/maccheck" -fsyntax-only "$D/render84.hip" \
    && echo "OK clang host syntax" || fail=1
  "$CL" -x hip --offload-arch=gfx942 -nogpulib -nogpuinc --cuda-device-only -O3 -ffp-contract=off -std=c++17 -I"$D/maccheck" \
    -S -o "$T/r84.s" "$D/render84.hip" && echo "OK clang gfx942 device compile" || fail=1
  [ -f "$T/r84.s" ] && grep -E "^\s+\.(name|vgpr_count|sgpr_count|group_segment_fixed_size|private_segment_fixed_size):" "$T/r84.s" \
    | paste - - - - - | awk '{printf "  %-60s LDS %s VGPR %s scratch %s\n", $4, $2, $10, $6}'
else
  echo "SKIP clang (not found)"
fi
(cd "$D" && R84_MOCK=1 nice -n 10 timeout 900 python3 bench84.py kill "$T/84_kill.json" | tail -1) || fail=1
rm -rf "$T" "$D/__pycache__"
[ $fail = 0 ] && echo "MACCHECK84 OK" || { echo "MACCHECK84 FAIL"; exit 1; }
