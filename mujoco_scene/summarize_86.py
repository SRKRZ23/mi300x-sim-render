#!/usr/bin/env python3
"""Summarize 86_render.json -> markdown report with exactly one 'VERDICT GO|STOP' line.

GO  = every primary correctness case (fixed accel, cull off, vs OSMesa) passes 85's run gate AND the best cull-off
      config at 128x128, B=1024 beats 85's Triton number (1,021 fps) end to end.
The mujoco_warp comparison (14,045 fps) is reported as a ratio, never as a gate.
usage: summarize_86.py <86_render.json> | selftest
"""
import json
import sys


def verdict(R):
    ref = R.get("ref85", {})
    prim = [c for c in R.get("correct", []) if c.get("primary")]
    cok = bool(prim) and all(c.get("gate_pass") for c in prim)
    ab = [r for r in R.get("ab", []) if "fps_e2e" in r and r.get("cull") == 0]
    best = max(ab, key=lambda r: r["fps_e2e"]) if ab else None
    fast = bool(best) and best["fps_e2e"] > ref.get("triton_fps_128_b1024", 1021.0)
    why = []
    if not prim:
        why.append("no primary correctness case ran")
    elif not cok:
        why.append("correctness gate failed: " + ", ".join(c["res"] for c in prim if not c.get("gate_pass")))
    if not best:
        why.append("no 128x128 B=1024 throughput number")
    elif not fast:
        why.append(f"best e2e {best['fps_e2e']} fps <= Triton 85 {ref.get('triton_fps_128_b1024')}")
    return ("GO" if cok and fast else "STOP"), best, why


def report(R):
    v, best, why = verdict(R)
    ref = R.get("ref85", {})
    out = ["# 86: HIP tile rasterizer on the MuJoCo Franka Panda scene (MI300X)", ""]
    sc = R.get("scene", {})
    out.append(f"scene: {sc.get('source')} T={sc.get('T')} triangles, geoms {sc.get('ngeom_sel')}; "
               f"build {R.get('build', {}).get('how')}; elapsed {R.get('elapsed_s')} s")
    out += ["", "## Correctness (gate = 85's: seg >= 99% off-edge, depth median < 1 mm, p99 < 5 mm, coverage < 1%)", "",
            "| res | mode | cull | ref | seg % | depth med m | depth p99 m | cov % | gate |", "|---|---|---|---|---|---|---|---|---|"]
    for c in R.get("correct", []):
        out.append(f"| {c.get('res')} | {c.get('mode')} | {c.get('cull')} | {c.get('ref')} | {c.get('seg_match_offedge_pct')} | "
                   f"{c.get('depth_med_m')} | {c.get('depth_p99_m')} | {c.get('cov_mismatch_offedge_pct')} | "
                   f"{'PASS' if c.get('gate_pass') else 'FAIL'}{' (primary)' if c.get('primary') else ''} |")
    out += ["", "## A/B at 128x128, B=1024 (one camera per env, end to end incl. H2D + transform + accel)", "",
            "| mode | tile | fine | cull | e2e fps | raster-only fps | ms build/accel/raster | x Triton 85 | x mujoco_warp 85 |",
            "|---|---|---|---|---|---|---|---|---|"]
    for r in R.get("ab", []):
        if "fps_e2e" in r:
            out.append(f"| {r['mode']} | {r['tile']} | {r['fine']} | {r['cull']} | {r['fps_e2e']} | {r['fps_raster_only']} | "
                       f"{r['ms_build']}/{r['ms_accel']}/{r['ms_raster']} | {r.get('vs_triton85')} | {r.get('vs_mjwarp85')} |")
        else:
            out.append(f"| {r.get('mode')} | {r.get('tile')} | {r.get('fine')} | {r.get('cull')} | "
                       f"{r.get('error') or r.get('skipped')} | | | | |")
    out += ["", f"## Sweep with picked config {R.get('picked')}", "", "| res | B | e2e fps | raster-only fps | ms accel | peak GB |",
            "|---|---|---|---|---|---|"]
    for r in R.get("ours", []):
        if "fps_e2e" in r:
            out.append(f"| {r.get('res')} | {r.get('B')} | {r['fps_e2e']} | {r['fps_raster_only']} | {r.get('ms_accel')} | {r.get('peak_gb')} |")
        else:
            out.append(f"| {r.get('res')} | {r.get('B')} | {r.get('error') or r.get('skipped')} | | | |")
    out += ["", f"reference (85, same scene and pose recipe): Triton {ref.get('triton_fps_128_b1024')} fps, mujoco_warp "
            f"{ref.get('mjwarp_fps_128_b1024')} fps, OSMesa 20-proc pool {ref.get('osmesa_pool20_fps_128')} fps"]
    if R.get("notes"):
        out += ["", "notes: " + "; ".join(R["notes"])]
    if R.get("errors"):
        out += ["", "errors: " + "; ".join(R["errors"])]
    head = (f"best e2e {best['fps_e2e']} fps at 128x128 B=1024 ({best['mode']} tile{best['tile']} fine{best['fine']}), "
            f"x{best.get('vs_triton85')} vs Triton 85, x{best.get('vs_mjwarp85')} vs mujoco_warp") if best else "no throughput"
    out += ["", f"VERDICT {v}: {head}" + (f" ({'; '.join(why)})" if why else "")]
    return "\n".join(out)


def selftest():
    c = dict(res="64x64", mode="fixed", cull=0, ref="osmesa", seg_match_offedge_pct=99.6, depth_med_m=1e-5,
             depth_p99_m=1e-3, cov_mismatch_offedge_pct=0.1, gate_pass=True, primary=True)
    ab = dict(mode="fixed", tile=16, fine=0, cull=0, fps_e2e=5000.0, fps_raster_only=9000.0, ms_build=1, ms_accel=2,
              ms_raster=3, vs_triton85=4.9, vs_mjwarp85=0.36)
    R = dict(ref85=dict(triton_fps_128_b1024=1021.0), correct=[c], ab=[ab], ours=[])
    assert verdict(R)[0] == "GO", verdict(R)
    R2 = json.loads(json.dumps(R)); R2["correct"][0]["gate_pass"] = False
    assert verdict(R2)[0] == "STOP"
    R3 = json.loads(json.dumps(R)); R3["ab"][0]["fps_e2e"] = 900.0
    assert verdict(R3)[0] == "STOP"
    assert verdict(dict(correct=[], ab=[]))[0] == "STOP"
    assert report(R).splitlines()[-1].startswith("VERDICT GO")
    print("SUMMARIZE86 selftest OK")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
    else:
        print(report(json.load(open(sys.argv[1]))))
