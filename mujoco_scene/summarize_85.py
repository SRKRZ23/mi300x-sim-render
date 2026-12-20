#!/usr/bin/env python3
"""Idea 85 report from 85_render.json (stdlib only). usage: summarize_85.py <85_render.json> | selftest

GO  = correctness PASS AND ours >= 100x MuJoCo OSMesa single-process frames/s at 128x128 (ours at B=1024).
  correctness PASS: every primary case (ours cull=False vs OSMesa, same qpos + cameras, both cameras) has
    seg agreement >= 99.0 % (pixels hit by either side, excluding pixels within 1 px of an OSMesa seg boundary),
    depth |err| median < 1 mm and p99 < 5 mm (off-edge pixels both hit), coverage mismatch < 1.0 % (off-edge),
    and a 128x128 case exists.
  speed: ours = fps_e2e (H2D poses + triangle build + setup/raster/resolve, outputs GPU-resident) at 128x128, B=1024,
    one camera per env; OSMesa = single process, default llvmpipe threads, 128x128, largest B measured; one OSMesa frame
    = kinematics + update_scene + RGB, depth and segmentation passes. The ratio vs the LP_NUM_THREADS=1 pool
    (min(nproc,32) workers) is reported, not gated.
STOP otherwise, with the reason (GPU path failure -> STOP with the error; the OSMesa numbers are still reported).
Thresholds were fixed before any droplet result.
"""
import json, os, sys, tempfile

SEG_MIN, DMED_MAX, DP99_MAX, COV_MAX = 99.0, 1e-3, 5e-3, 1.0
RATIO_MIN = 100.0
GO_RES, GO_B = "128x128", 1024


def f(x, nd=1):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return f"{x:,.{nd}f}"
    if isinstance(x, int):
        return f"{x:,}"
    return str(x)


def mm(x):
    return "-" if x is None else f"{1e3 * x:.3f}"


def case_pass(c):
    return bool(c.get("seg_match_offedge_pct", 0) >= SEG_MIN and c.get("depth_med_m") is not None
                and c["depth_med_m"] < DMED_MAX and c.get("depth_p99_m") is not None and c["depth_p99_m"] < DP99_MAX
                and c.get("cov_mismatch_offedge_pct", 100) < COV_MAX)


def decide(R):
    gpu, osm = R.get("gpu", {}) or {}, R.get("osmesa", {}) or {}
    reasons = []
    prim = [c for c in gpu.get("correct", []) if c.get("primary") and c.get("ref") == "osmesa" and "seg_match_offedge_pct" in c]
    corr = bool(prim) and all(case_pass(c) for c in prim) and any(c.get("res") == GO_RES for c in prim)
    if not prim:
        reasons.append("no ours-vs-OSMesa correctness case" + (f" (GPU errors: {'; '.join(gpu.get('errors', []))[:300]})"
                                                               if gpu.get("errors") else ""))
    elif not corr:
        bad = [c for c in prim if not case_pass(c)]
        reasons.append("correctness FAIL: " + "; ".join(
            f"{c.get('res')} seg {c.get('seg_match_offedge_pct')}% dmed {mm(c.get('depth_med_m'))} mm p99 "
            f"{mm(c.get('depth_p99_m'))} mm cov {c.get('cov_mismatch_offedge_pct')}%" for c in bad)
            + ("" if any(c.get("res") == GO_RES for c in prim) else f"; no {GO_RES} case"))
    ours = [r for r in gpu.get("ours", []) if r.get("res") == GO_RES and r.get("B") == GO_B and r.get("cull") is False
            and r.get("fps_e2e")]
    ours_fps = ours[0]["fps_e2e"] if ours else None
    if ours_fps is None:
        er = [r.get("error") for r in gpu.get("ours", []) if r.get("res") == GO_RES and r.get("B") == GO_B and r.get("error")]
        reasons.append(f"no ours fps at {GO_RES} B={GO_B}" + (f": {er[0][:200]}" if er else "") +
                       (f" (GPU errors: {'; '.join(gpu.get('errors', []))[:300]})" if gpu.get("errors") else ""))
    single = [r for r in osm.get("single", []) if r.get("res") == GO_RES and r.get("fps")]
    osm_row = max(single, key=lambda r: r["B"]) if single else None
    osm_fps = osm_row["fps"] if osm_row else None
    if osm_fps is None:
        reasons.append(f"no OSMesa single-process fps at {GO_RES}" + (f" ({'; '.join(osm.get('errors', []))[:200]})"
                                                                     if osm.get("errors") else ""))
    pool = [r for r in osm.get("pool", []) if r.get("res") == GO_RES and r.get("fps")]
    pool_fps = pool[0]["fps"] if pool else None
    ratio = ours_fps / osm_fps if ours_fps and osm_fps else None
    ratio_pool = ours_fps / pool_fps if ours_fps and pool_fps else None
    if ratio is not None and ratio < RATIO_MIN:
        reasons.append(f"speed: ours {ours_fps:,.0f} fps = {ratio:.1f}x OSMesa single-process ({osm_fps:,.1f} fps) < {RATIO_MIN:.0f}x")
    for ph in ("gpu", "cpu"):
        ex = R.get(f"exit_{ph}") or {}
        if ex.get("rc") not in (None, 0):
            tail = " ".join(str(ex.get("log_tail", "")).split())[-240:]
            reasons.append(f"{ph} phase exit code {ex['rc']} (log tail: {tail})")
    go = corr and ratio is not None and ratio >= RATIO_MIN
    return dict(go=go, corr=corr, ours_fps=ours_fps, osm_fps=osm_fps, osm_B=osm_row["B"] if osm_row else None,
                pool_fps=pool_fps, pool_workers=pool[0].get("workers") if pool else None, ratio=ratio,
                ratio_pool=ratio_pool, reasons=reasons)


def report(R):
    L = []
    P = L.append
    gpu, osm, mjw, sc = R.get("gpu", {}) or {}, R.get("osmesa", {}) or {}, R.get("mjwarp", {}) or {}, R.get("scene", {}) or {}
    e = gpu.get("env", {})
    price = gpu.get("price_per_h", 1.99)
    v = decide(R)
    P("# Idea 85: real MuJoCo scene through the compute-only Triton rasterizer (83) vs MuJoCo OSMesa on MI300X\n")
    P(f"Device {e.get('device')} ({e.get('arch')}, {e.get('cus')} CUs), torch {e.get('torch')}, triton {e.get('triton')}, "
      f"HIP {e.get('hip')}; host nproc {e.get('nproc')}. Ours: backend {gpu.get('backend')}, atomic {gpu.get('atomic')}"
      f"{' (QUICK)' if gpu.get('quick') else ''}, raster cfg from {gpu.get('cfg_source')}: `{json.dumps(gpu.get('cfg'))}`. "
      f"GPU phase {gpu.get('elapsed_s')} s.\n")
    P(f"Scene: {sc.get('source')} (menagerie {sc.get('menagerie_repo')} @ {str(sc.get('menagerie_sha'))[:12]}, files "
      f"sha256-checked, manifest {str(sc.get('manifest_sha256'))[:12]}), mujoco {sc.get('mujoco')}. "
      f"{f(sc.get('T'))} triangles from {sc.get('ngeom_sel')} visible geoms (groups {sc.get('geom_groups')}): "
      f"{sc.get('tris_by_type')}; skipped {sc.get('skipped')}. Cameras: "
      + ", ".join(f"{c.get('name')} (fovy {c.get('fovy')}, mode {c.get('mode')})" for c in sc.get("cams", []))
      + f". Poses: {sc.get('qpos_B')} envs, random joint/object qpos + 5 mj_step; CPU pose extraction "
        f"{sc.get('pose_extract_cpu_us_per_env')} us/env." + (f" FALLBACK reason: {sc.get('fallback_reason')}" if sc.get("fallback_reason") else "") + "\n")
    P("## Correctness (same qpos, same MuJoCo cameras)\n")
    P(f"Gate per primary case (ours cull=off vs OSMesa): seg >= {SEG_MIN}% off-edge, depth median < {DMED_MAX * 1e3:.0f} mm, "
      f"p99 < {DP99_MAX * 1e3:.0f} mm, coverage mismatch < {COV_MAX}%. Edge = within 1 px of an OSMesa seg boundary. "
      "mj_ray = MuJoCo's exact CPU ray caster through the same pinhole (GL-free third reference). RGB not scored.\n")
    P("| res | ours | ref | frames | seg match % | worst frame % | depth med mm | p99 mm | max mm | cov mismatch % | edge px % | best flip | pass |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in gpu.get("correct", []):
        P(f"| {c.get('res')} | {c.get('ours')} | {c.get('ref')} | {c.get('frames')} | {c.get('seg_match_offedge_pct')} | "
          f"{c.get('worst_frame_seg_pct')} | {mm(c.get('depth_med_m'))} | {mm(c.get('depth_p99_m'))} | {mm(c.get('depth_max_m'))} | "
          f"{c.get('cov_mismatch_offedge_pct')} | {c.get('edge_px_pct')} | {c.get('best_flip')} | "
          f"{'PASS' if case_pass(c) else 'FAIL'}{' (gated)' if c.get('primary') and c.get('ref') == 'osmesa' else ''} |")
    if mjw.get("correct"):
        c = mjw["correct"]
        P(f"| {c.get('res')} | mujoco_warp | osmesa | {c.get('frames')} | {c.get('seg_match_offedge_pct')} | "
          f"{c.get('worst_frame_seg_pct')} | {mm(c.get('depth_med_m'))} | {mm(c.get('depth_p99_m'))} | {mm(c.get('depth_max_m'))} | "
          f"{c.get('cov_mismatch_offedge_pct')} | {c.get('edge_px_pct')} | {c.get('best_flip')} | info |")
    P(f"\nCorrectness: {'PASS' if v['corr'] else 'FAIL'}\n")
    P("## Throughput: ours (one camera per env, RGB u8 + depth f32 + seg i32, GPU-resident)\n")
    P("e2e = H2D(poses, extrinsics) + triangle build + setup/raster/resolve; +cpu pose = e2e plus serial CPU "
      "mj_kinematics/mj_camlight per env (a CPU-sim pipeline); render-only = setup+raster+resolve.\n")
    P("| res | B | cull | fps e2e | fps render-only | fps +cpu pose | Mtri/s | ms h2d / build / setup / raster / resolve (per batch) | peak GB | frames/$ | build bg |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in gpu.get("ours", []):
        if "fps_e2e" not in r:
            P(f"| {r.get('res')} | {r.get('B')} | {r.get('cull')} | {r.get('error') or r.get('skipped')} | | | | | | | |"); continue
        P(f"| {r['res']} | {f(r['B'])} | {'on' if r['cull'] else 'off'} | {f(r['fps_e2e'])} | {f(r['fps_render_only'])} | "
          f"{f(r['fps_e2e_incl_cpu_pose'])} | {f(r['mtri_s'])} | {r['ms_h2d']} / {r['ms_build']} / {r['ms_setup']} / "
          f"{r['ms_raster']} / {r['ms_resolve']} | {r.get('peak_gb')} | {f(r['frames_per_dollar'])} | "
          f"{'yes' if r.get('mjw_build_running') else 'no'} |")
    P(f"\n## Baseline: MuJoCo renderer on CPU via OSMesa ({osm.get('gl')})\n")
    P(f"nproc {osm.get('nproc')} (affinity {osm.get('affinity')}), LP_NUM_THREADS env {osm.get('lp_num_threads_env')}, "
      f"mujoco {osm.get('mujoco')}, load at start {osm.get('loadavg_at_start')}. One frame = kinematics + update_scene + "
      "RGB + depth + segmentation passes.\n")
    P("| mode | res | B | workers | fps | ms/frame | ms kin / scene / rgb / depth / seg | frames/$ (same droplet) |")
    P("|---|---|---|---|---|---|---|---|")
    for r in osm.get("single", []):
        P(f"| single (default llvmpipe threads) | {r['res']} | {r['B']} | 1 | {f(r['fps'], 2)} | {r['ms_per_frame']} | "
          f"{r.get('ms_kin')} / {r.get('ms_scene')} / {r.get('ms_rgb')} / {r.get('ms_depth')} / {r.get('ms_seg')} | {f(r.get('frames_per_dollar'))} |")
    for k, lab in (("single_1thread", "1 process, LP_NUM_THREADS=1"), ("pool", "spawn pool, LP_NUM_THREADS=1")):
        for r in osm.get(k, []):
            P(f"| {lab} | {r['res']} | {r['B']} | {r['workers']} | {f(r['fps'], 2)} | {round(1e3 / r['fps'], 3) if r.get('fps') else '-'} | "
              f"init {r.get('init_s')} s | {f(r.get('frames_per_dollar'))} |")
    if osm.get("errors"):
        P(f"\nOSMesa notes: {'; '.join(osm['errors'])[:600]}")
    P("\n## MuJoCo Warp, ROCm port (optional arm)\n")
    P(f"Repo {mjw.get('repo')} @ {str(mjw.get('mjw_sha'))[:10]}, Warp {mjw.get('warp_repo', 'AMD-Ecosystem/warp')} @ "
      f"{str(mjw.get('warp_sha'))[:10]}; status **{mjw.get('status', 'not run')}**"
      + (f"; reason: {mjw.get('reason')}" if mjw.get("reason") else "") + (f"; note: {mjw.get('note')}" if mjw.get("note") else "")
      + (f"; device {mjw.get('device')} hip={mjw.get('is_hip')} warp {mjw.get('warp')}" if mjw.get("device") else "") + "\n")
    if mjw.get("rows"):
        P("| res | B | fps render-only (refit+render) | fps e2e (+kinematics) | first call s (compile) | ctx s | hit % | frames/$ | error |")
        P("|---|---|---|---|---|---|---|---|---|")
        for r in mjw["rows"]:
            P(f"| {r.get('res')} | {r.get('B')} | {f(r.get('fps_render_only'))} | {f(r.get('fps_e2e'))} | {r.get('compile_s', '-')} | "
              f"{r.get('ctx_s', '-')} | {r.get('hit_pct', '-')} | {f(r.get('frames_per_dollar'))} | {(r.get('error') or r.get('skipped') or '')[:120]} |")
    for er in mjw.get("errors", []):
        P(f"\nmujoco_warp error: {er[:500]}")
    P("\n## Ratios at the GO shape\n")
    rows = [f"ours {GO_RES} B={GO_B} e2e: {f(v['ours_fps'])} fps ({f(round(v['ours_fps'] * 3600 / price)) if v['ours_fps'] else '-'} frames/$ at ${price}/h)",
            f"OSMesa single process {GO_RES} (B={v['osm_B']}): {f(v['osm_fps'], 2)} fps -> ratio {f(v['ratio'])}x (gate >= {RATIO_MIN:.0f}x)",
            f"OSMesa pool ({v['pool_workers']} workers, 1 llvmpipe thread each) {GO_RES}: {f(v['pool_fps'], 2)} fps -> ratio {f(v['ratio_pool'])}x"]
    if v["pool_fps"] and v["pool_workers"]:
        rows.append(f"OSMesa per core (pool / workers): {v['pool_fps'] / v['pool_workers']:.2f} fps/core")
    mj_go = [r for r in mjw.get("rows", []) if r.get("res") == GO_RES and r.get("B") == GO_B and r.get("fps_e2e")]
    if mj_go and v["ours_fps"]:
        rows.append(f"mujoco_warp {GO_RES} B={GO_B}: {f(mj_go[0]['fps_e2e'])} fps e2e -> ours / mujoco_warp = {v['ours_fps'] / mj_go[0]['fps_e2e']:.2f}x")
    for r in rows:
        P(f"- {r}")
    P("")
    if v["go"]:
        P(f"VERDICT GO: correctness PASS and ours {v['ratio']:.0f}x OSMesa single-process at {GO_RES} B={GO_B} "
          f"({f(v['ours_fps'])} vs {f(v['osm_fps'], 2)} fps; {f(v['ratio_pool'])}x the {v['pool_workers']}-worker pool)")
    else:
        P("VERDICT STOP: " + "; ".join(v["reasons"] or ["unknown"]))
    return "\n".join(L), v


def main(p):
    if not os.path.exists(p):
        print(f"# Idea 85\n\nVERDICT STOP: {p} missing (run produced no JSON; see 85_render.log)")
        return 0
    try:
        R = json.load(open(p))
    except Exception as e:
        print(f"# Idea 85\n\nVERDICT STOP: unreadable {p}: {e}")
        return 0
    try:
        txt, _ = report(R)
    except Exception as e:
        import traceback
        txt = f"# Idea 85\n\nreport error {e}\n```\n{traceback.format_exc()[-1500:]}\n```\n" \
              f"VERDICT STOP: summarizer crashed on the JSON (see above)"
    print(txt)
    return 0


def _synthetic(ours_fps=20000.0, osm_fps=100.0, seg=99.6, gpu_err=False):
    corr = [dict(res=r, ours="cull_off", ref="osmesa", primary=True, frames=16, seg_match_offedge_pct=seg,
                 worst_frame_seg_pct=seg - 0.3, depth_med_m=2e-5, depth_p99_m=8e-4, depth_max_m=0.01,
                 cov_mismatch_offedge_pct=0.2, edge_px_pct=12.0, best_flip="none") for r in ("64x64", "128x128", "256x256")]
    corr.append(dict(res="64x64", ours="cull_off", ref="mj_ray", primary=False, frames=4, seg_match_offedge_pct=99.9,
                     depth_med_m=1e-6, depth_p99_m=1e-5, cov_mismatch_offedge_pct=0.0, best_flip="none"))
    ours = [dict(res="128x128", B=b, C=1, T=138000, cull=False, fps_e2e=ours_fps * b / 1024 if b < 1024 else ours_fps,
                 fps_render_only=ours_fps * 1.3, fps_build_render=ours_fps * 1.2, fps_e2e_incl_cpu_pose=ours_fps / 2,
                 ms_h2d=0.1, ms_build=1.0, ms_setup=10.0, ms_raster=20.0, ms_resolve=1.0, mtri_s=ours_fps * 0.138,
                 hit_pct=40.0, peak_gb=20.0, frames_per_dollar=round(ours_fps * 3600 / 1.99), mjw_build_running=False)
            for b in (1, 1024)]
    gpu = dict(env=dict(device="AMD Instinct MI300X", arch="gfx942", cus=304, torch="x", triton="y", hip="z", nproc=20),
               backend="triton", atomic=64, correct=corr, ours=[] if gpu_err else ours, errors=["GPU path failed: boom"] if gpu_err else [],
               price_per_h=1.99, elapsed_s=500)
    if gpu_err:
        gpu["correct"] = []
    osm = dict(nproc=20, affinity=20, gl="Mesa | llvmpipe", single=[dict(res="128x128", B=b, frames=64, fps=osm_fps, ms_per_frame=1e3 / osm_fps,
                                                                        ms_kin=0.01, ms_scene=0.5, ms_rgb=3.0, ms_depth=3.0, ms_seg=3.0,
                                                                        frames_per_dollar=1) for b in (1, 16, 64)],
               single_1thread=[dict(res="128x128", B=16, workers=1, fps=osm_fps / 3, init_s=2.0)],
               pool=[dict(res="128x128", B=80, workers=20, fps=osm_fps * 8, init_s=5.0)], errors=[])
    return dict(scene=dict(source="menagerie_panda", T=138000, ngeom_sel=65, cams=[dict(name="vz85_front", fovy=55.0, mode=0)]),
                gpu=gpu, osmesa=osm, mjwarp=dict(status="skipped", reason="synthetic"))


def selftest():
    fails = []
    cases = [("GO", _synthetic(), "VERDICT GO"),
             ("STOP slow", _synthetic(ours_fps=5000.0), "VERDICT STOP: speed"),
             ("STOP seg", _synthetic(seg=97.0), "VERDICT STOP: correctness FAIL"),
             ("STOP gpu", _synthetic(gpu_err=True), "VERDICT STOP: no ours-vs-OSMesa")]
    d = tempfile.mkdtemp(prefix="s85_")
    for name, R, want in cases:
        p = os.path.join(d, "r.json")
        json.dump(R, open(p, "w"))
        txt, v = report(json.load(open(p)))
        line = [ln for ln in txt.splitlines() if ln.startswith("VERDICT")]
        ok = len(line) == 1 and line[0].startswith(want)
        print(f"SELFTEST85 {name:10s} -> {line[0][:150] if line else 'NO VERDICT'} {'ok' if ok else 'FAIL'}")
        if not ok:
            fails.append(name)
    # missing file / empty json must still give one STOP line
    import io, contextlib
    for content in (None, "{}"):
        p = os.path.join(d, "m.json")
        if os.path.exists(p):
            os.remove(p)
        if content is not None:
            open(p, "w").write(content)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(p)
        n = [ln for ln in buf.getvalue().splitlines() if ln.startswith("VERDICT STOP")]
        if len(n) != 1:
            fails.append(f"degenerate json {content!r}")
    import shutil
    shutil.rmtree(d, ignore_errors=True)
    print("SELFTEST85 SUMMARY", "OK" if not fails else "FAIL " + ", ".join(fails))
    return 0 if not fails else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        sys.exit(selftest())
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(2)
    sys.exit(main(sys.argv[1]))
