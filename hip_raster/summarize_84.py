#!/usr/bin/env python3
"""Idea 84 report (stdlib only). usage: summarize_84.py <84_run.json> [84_kill.json] [84_power.csv] [84_power_idle.json]
       summarize_84.py selftest
Adds a Triton(83)-vs-HIP(84) table when 83_*.json files sit next to 84_run.json."""
import glob
import json
import os
import sys

GO_FPS = 10000.0          # RGB-D frames/s at 192x256, ~10k triangles
PRICE_H = 1.99            # $/GPU-hour


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def power_rows(csv):
    rows = []
    if csv and os.path.exists(csv):
        for ln in open(csv):
            try:
                t, w = ln.split(",")
                rows.append((float(t), float(w)))
            except ValueError:
                pass
    return rows


def watts(rows, t0, t1):
    w = [x for t, x in rows if t0 <= t <= t1]
    return sum(w) / len(w) if w else None


def fmt(x, nd=1):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:,.{nd}f}"
    return f"{x:,}" if isinstance(x, int) else str(x)


def find83(run_path):
    d = os.path.dirname(os.path.abspath(run_path))
    rows = []
    for p in sorted(glob.glob(os.path.join(d, "83_*.json"))):
        j = load(p)
        if not isinstance(j, dict):
            continue
        for r in j.get("bench", []):
            if isinstance(r, dict) and r.get("fps") and r.get("res") and r.get("B"):
                rows.append(dict(r, src=os.path.basename(p)))
    return rows


def correct_summary(res):
    bad = []
    for r in res.get("correct", []):
        if not r.get("ok"):
            bad.append(f"{r.get('name')}@{r.get('res')}" + (" (error)" if r.get("error") else ""))
    for r in res.get("agree", []):
        if r.get("error"):
            bad.append(f"agree T={r.get('T')} B={r.get('B')} (error)")
            continue
        c = r.get("raster_vs_raycast", {})
        if c.get("depth_mismatch_pct", 100) > 1.0 or c.get("dmax_same", 1) > 1e-3:
            bad.append(f"agree {r['res']} T={r['T']} depth_mismatch {c.get('depth_mismatch_pct')}%")
        for k, v in r.items():
            if k.endswith("_ids_equal_t16reg") and not v:
                bad.append(f"agree {r['res']} variant {k} differs")
    n = len(res.get("correct", [])) + len(res.get("agree", []))
    return n, bad


def main(run_p, kill_p=None, csv=None, idle_p=None, out=print):
    res = load(run_p) or {}
    kill = load(kill_p) if kill_p else None
    pw = power_rows(csv)
    idle = (load(idle_p) or {}).get("idle_w") if idle_p else None
    out("# Idea 84: HIP software renderer (tile rasterizer + BVH ray caster) for robot-sim sensors, 1x MI300X\n")
    dv = res.get("device") or (kill or {}).get("device") or {}
    out(f"Device: {dv.get('name', '?')} {dv.get('arch', '?')}, {dv.get('cus', '?')} CUs, warp {dv.get('warp', '?')}; "
        f"build: {(res.get('build') or (kill or {}).get('build') or {}).get('how', '?')}; torch {res.get('torch', '?')}; "
        f"zero-copy torch tensors: {res.get('zero_copy', (kill or {}).get('zero_copy'))}; price ${PRICE_H}/GPU-h; "
        f"idle board power {fmt(idle)} W; elapsed {res.get('elapsed_s', '?')} s of budget {res.get('budget_s', '?')} s.\n")
    out("Pipeline: per-view cluster frustum cull (64-tri clusters = 1 wave64) -> near clip -> 4-bit subpixel snap -> "
        "tile binning (count, scan, bin) -> fine raster per tile ('reg': lane per pixel, triangles staged in LDS; 'lds': "
        "lane per triangle, packed 64-bit atomicMin(~invz|tri) in an LDS z-buffer) -> resolve (double-precision depth, "
        "flat color x headlight, seg = object id). Ray caster: implicit BVH over Morton-sorted triangles (built on the GPU "
        "with torch sort + segmented min/max), ordered stack traversal, double refine of the winner. Outputs written in "
        "place into torch tensors. Scenes follow 83's make_scene semantics (room + robot + 3 people + 8 boxes, per-env "
        "poses and cameras); every env has its own copy of the geometry in memory unless noted (shared16).\n")
    if kill:
        out(f"## Kill-test: {'PASS' if kill.get('ok') else 'FAIL'}\n")
        for r in kill.get("checks", []):
            cells = [f"{k}: dmax {v['dmax_same']:.1e}, depth/hit mismatch {v.get('depth_mismatch', '?')}/{v['px']}" for k, v in r.items()
                     if isinstance(v, dict) and "dmax_same" in v]
            out(f"- {r.get('res')}: " + "; ".join(cells))
        if kill.get("error"):
            out("- error: " + kill["error"][-600:].replace("\n", " | "))
        out("")
    n, bad = correct_summary(res)
    out(f"## Correctness: {n - len(bad)}/{n} checks pass\n")
    out("Cells: pixels with hit/miss or >1 mm depth difference / pixels with a different triangle id, max depth error "
        "where both pick the same triangle.\n")
    out("| case | res | ok | raster vs exact mirror | raster vs float64 rays | raycast vs float64 rays |")
    out("|---|---|---|---|---|---|")
    for r in res.get("correct", []):
        if r.get("error"):
            out(f"| {r.get('name')} | {r.get('res')} | ERROR | {r['error'][-120:].replace(chr(10), ' ')} | | |")
            continue
        if r.get("name", "").startswith("watertight"):
            out(f"| {r['name']} | {r['res']} | {r.get('ok')} | coverage t8 {r.get('t8')} t16 {r.get('t16')} | | |")
            continue
        m = r.get("raster_t16_reg_vs_mirror") or r.get("raster_vs_mirror") or {}
        y = r.get("raster_t16_reg_vs_ray") or r.get("raster_vs_ray") or {}
        c = r.get("raycast_vs_ray") or {}
        out(f"| {r.get('name')} | {r.get('res')} | {r.get('ok')} | {m.get('depth_mismatch', '-')}/{m.get('id_mismatch', '-')} | "
            f"{y.get('depth_mismatch', '-')}/{y.get('id_mismatch', '-')}, {y.get('dmax_same', 0):.1e} | "
            f"{c.get('depth_mismatch', '-')}/{c.get('id_mismatch', '-')}, {c.get('dmax_same', 0):.1e} |")
    if res.get("agree"):
        out("\nFull-size raster vs ray-cast (two independent GPU paths, same scenes):\n")
        out("| T | B | res | id mismatch % | depth mismatch % (>1 mm or hit/miss) | dmax same tri | seg mismatch % | variants identical |")
        out("|---|---|---|---|---|---|---|---|")
        for r in res["agree"]:
            if r.get("error"):
                out(f"| {r.get('T')} | {r.get('B')} | - | ERROR | | | | |")
                continue
            c = r["raster_vs_raycast"]
            eq = all(v for k, v in r.items() if k.endswith("_ids_equal_t16reg"))
            out(f"| {r['T']} | {r['B']} | {r['res']} | {c['id_mismatch_pct']} | {c['depth_mismatch_pct']} | "
                f"{c['dmax_same']:.1e} | {r.get('seg_mismatch_pct')} | {eq} |")
    if bad:
        out("\nFailing: " + ", ".join(bad))
    if res.get("tune"):
        out("\n## Raster variant pick (192x256, ~10k tris)\n")
        out("| tile | fine | chunk | B | frames/s | ms/batch | recs/view | tile entries/view |")
        out("|---|---|---|---|---|---|---|---|")
        for r in res["tune"]:
            out(f"| {r['tile']} | {'lds' if r['fine'] else 'reg'} | {r['chunk']} | {r['B']} | {fmt(r['fps'])} | {r['ms']} | "
                f"{r['recs'] // max(r['B'], 1)} | {r['entries'] // max(r['B'], 1)} |")
        out(f"\nPicked: {res.get('best')}")
    ray = {(r["label"], r["res"], r["B"], r["T"], r.get("E")): r for r in res.get("raycast", []) if "fps" in r}

    def table(label, title):
        rows = [r for r in res.get("raster", []) if r.get("label") == label]
        if not rows:
            return
        out(f"\n## {title}\n")
        out("| res | T | B | E | raster RGB-D+seg frames/s | Mtri/s | frames per $ | W | frames/J | ray-cast depth frames/s | Mrays/s |")
        out("|---|---|---|---|---|---|---|---|---|---|---|")
        order = {"64x64": 0, "128x128": 1, "192x256": 2, "480x640": 3}
        for r in sorted(rows, key=lambda r: (order.get(r.get("res"), 9), r.get("T", 0), r.get("B", 0))):
            if r.get("error"):
                out(f"| {r.get('res')} | {r.get('T')} | {r.get('B')} | | ERROR {r['error'][-100:].replace(chr(10), ' ')} | | | | | | |")
                continue
            w = watts(pw, r["t0"], r["t1"]) if pw else None
            y = ray.get((label, r["res"], r["B"], r["T"], r.get("E")), {})
            out(f"| {r['res']} | {r['T']} | {r['B']} | {r.get('E')} | {fmt(r['fps'])} | {fmt(r['mtri_s'])} | "
                f"{fmt(r['fps'] * 3600 / PRICE_H, 0)} | {fmt(w, 0)} | {fmt(r['fps'] / w if w else None)} | "
                f"{fmt(y.get('fps'))} | {fmt(y.get('mrays_s'))} |")
    table("headline", "Throughput vs batch and resolution (~10k triangles per env)")
    table("scene_size", "Scene size sweep (1k..1M triangles per env)")
    for lb, tt in (("shared16", "Shared geometry (16 unique envs reused by 4096 views; cache-friendly upper bound)"),
                   ("nocull", "Back-face culling off (two-sided)"), ("two_cams", "Two cameras per env")):
        table(lb, tt)
    if res.get("lidar"):
        out("\n## Lidar 1x1024 (360 deg, 2D scan)\n")
        out("| T | B | scans/s | Mrays/s |\n|---|---|---|---|")
        for r in sorted(res["lidar"], key=lambda r: (r["T"], r["B"])):
            out(f"| {r['T']} | {r['B']} | {fmt(r['scans_s'])} | {fmt(r['mrays_s'])} |")
    st = [r for r in res.get("raster", []) if r.get("stage_ms")]
    if st:
        out("\n## Raster stage breakdown (ms per batch, profiled pass with per-stage syncs)\n")
        out("| res | T | B | setup+cull+count | scan | bin | fine+resolve | total |\n|---|---|---|---|---|---|---|---|")
        for r in st:
            s = r["stage_ms"]
            out(f"| {r['res']} | {r['T']} | {r['B']} | {s['setup']} | {s['scan']} | {s['bin']} | {s['fine']} | {s['total']} |")
    if res.get("build_accel"):
        b = max(res["build_accel"], key=lambda r: r["E"] * r["T"])
        out(f"\nGPU scene build (posing + Morton sort + BVH + clusters, torch): largest {b['E']} envs x {b['T']} tris in "
            f"{b['secs']} s ({b['mtri_per_s']} Mtri/s).")
    r83 = find83(run_p)
    if r83:
        out("\n## Triton (83) vs HIP (84) raster, matched resolution and B (T within 1.5x)\n")
        out("| res | B | C | T 83 | 83 Triton frames/s | T 84 | 84 HIP frames/s | HIP / Triton |\n|---|---|---|---|---|---|---|---|")
        for a in sorted(r83, key=lambda r: (r["res"], r["B"])):
            m = [r for r in res.get("raster", []) if r.get("fps") and r.get("res") == a["res"] and r.get("B") * r.get("C", 1)
                 == a["B"] * a.get("C", 1) and r.get("E") == r.get("B") and 1 / 1.5 <= r["T"] / max(a.get("T", 1), 1) <= 1.5]
            if m:
                b = max(m, key=lambda r: r["fps"])
                out(f"| {a['res']} | {a['B']} | {a.get('C', 1)} | {a.get('T')} | {fmt(a['fps'])} | {b['T']} | {fmt(b['fps'])} | "
                    f"{b['fps'] / a['fps']:.2f}x |")
    else:
        out("\n(No 83_*.json next to the run json: Triton-vs-HIP table skipped.)")
    out("\nPrior art on AMD: AMD-Ecosystem/IsaacLab PR #1 HiprtRenderer (HIPRT ray tracing, RGB only, depth on CPU, "
        "<=64 envs, 128x128) and ROCm/mujoco_warp's ray-trace renderer. The 128x128 rows above (ray-cast depth and raster "
        "RGB-D+seg, up to 16384 envs) are the like-for-like comparison points.")
    if res.get("notes"):
        out("\nNotes: " + " | ".join(n[:200] for n in res["notes"][:30]))
    head = [r for r in res.get("raster", []) if r.get("label") == "headline" and r.get("res") == "192x256" and r.get("fps")]
    hb = max(head, key=lambda r: r["fps"]) if head else None
    yb = [r for r in res.get("raycast", []) if r.get("label") == "headline" and r.get("res") == "192x256" and r.get("fps")]
    yb = max(yb, key=lambda r: r["mrays_s"]) if yb else None
    lb = max(res.get("lidar", []), key=lambda r: r["mrays_s"]) if res.get("lidar") else None
    kill_ok = kill.get("ok") if kill else None
    correct_ok = n > 0 and not bad and kill_ok is not False
    fast = hb is not None and hb["fps"] >= GO_FPS
    msg = (f"raster {fmt(hb['fps']) if hb else '-'} RGB-D+seg frames/s at 192x256 T={hb['T'] if hb else '-'} B={hb['B'] if hb else '-'} "
           f"(gate {GO_FPS:,.0f}; {fmt(hb['fps'] * 3600 / PRICE_H, 0) if hb else '-'} frames/$), ray-cast "
           f"{fmt(yb['mrays_s']) if yb else '-'} Mrays/s ({fmt(yb['fps']) if yb else '-'} depth frames/s), lidar "
           f"{fmt(lb['mrays_s']) if lb else '-'} Mrays/s; correctness {n - len(bad)}/{n}" + (f" (fails: {', '.join(bad[:6])})" if bad else ""))
    out(f"\nVERDICT {'GO' if correct_ok and fast else 'STOP'}: {msg}")


def selftest():
    import io
    import contextlib
    import tempfile
    d = tempfile.mkdtemp()
    run = dict(device=dict(name="MI300X", arch="gfx942", cus=304, warp=64), build=dict(how="hipcc"), zero_copy=True,
               budget_s=1800, elapsed_s=900, torch="x",
               correct=[dict(name="kill", res="64x64", ok=True, raster_t16_reg_vs_mirror=dict(id_mismatch=0, dmax_same=0.0, px=4096),
                             raster_t16_reg_vs_ray=dict(id_mismatch=2, dmax_same=1e-7, px=4096),
                             raycast_vs_ray=dict(id_mismatch=0, dmax_same=1e-8, px=4096)),
                        dict(name="watertight_grid", res="64x64", ok=True, t8=dict(min=1, max=1), t16=dict(min=1, max=1))],
               agree=[dict(T=10180, B=64, res="192x256", raster_vs_raycast=dict(id_mismatch_pct=0.1, depth_mismatch_pct=0.05,
                                                                              dmax_same=2e-6), t8_reg_ids_equal_t16reg=True)],
               tune=[dict(tile=16, fine=0, chunk=1024, B=1024, fps=20000.0, ms=51.2, recs=1024 * 900, entries=1024 * 2000)],
               best=dict(tile=16, fine=0, chunk=1024),
               raster=[dict(label="headline", res="192x256", T=10180, B=1024, C=1, E=1024, fps=21000.5, mtri_s=213.8, t0=10, t1=20,
                            stage_ms=dict(setup=10, scan=1, bin=5, fine=30, total=46)),
                       dict(label="headline", res="128x128", T=10180, B=64, C=1, E=64, fps=9000.0, mtri_s=90.0, t0=21, t1=22)],
               raycast=[dict(label="headline", res="192x256", T=10180, B=1024, E=1024, fps=5000.0, mrays_s=245.8)],
               lidar=[dict(T=10180, B=1024, scans_s=90000.0, mrays_s=92.2)],
               build_accel=[dict(T=10180, E=1024, secs=0.5, mtri_per_s=20.0)], notes=["x"])
    json.dump(run, open(os.path.join(d, "84_run.json"), "w"))
    json.dump(dict(bench=[dict(label="headline", res="192x256", B=1024, C=1, T=10000, fps=7000.0)]),
              open(os.path.join(d, "83_run.json"), "w"))
    json.dump(dict(ok=True, checks=[dict(res="32x32", a=dict(dmax_same=0.0, id_mismatch=0, px=1024))]),
              open(os.path.join(d, "84_kill.json"), "w"))
    open(os.path.join(d, "p.csv"), "w").write("10.5,600\n15,700\n30,100\n")
    b = io.StringIO()
    with contextlib.redirect_stdout(b):
        main(os.path.join(d, "84_run.json"), os.path.join(d, "84_kill.json"), os.path.join(d, "p.csv"))
    s = b.getvalue()
    assert "VERDICT GO" in s and "3.00x" in s and "| 650 |" in s and "frames per $" in s, s
    run["raster"][0]["fps"] = 9000.0
    json.dump(run, open(os.path.join(d, "84_run.json"), "w"))
    b = io.StringIO()
    with contextlib.redirect_stdout(b):
        main(os.path.join(d, "84_run.json"))
    assert "VERDICT STOP" in b.getvalue(), b.getvalue()
    run["raster"][0]["fps"] = 50000.0
    run["correct"][0]["ok"] = False
    json.dump(run, open(os.path.join(d, "84_run.json"), "w"))
    b = io.StringIO()
    with contextlib.redirect_stdout(b):
        main(os.path.join(d, "84_run.json"))
    assert "VERDICT STOP" in b.getvalue() and "kill@64x64" in b.getvalue(), b.getvalue()
    print("SELFTEST SUMMARIZE84 OK")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        print(__doc__); sys.exit(2)
    if a[0] == "selftest":
        selftest()
    else:
        main(*(a + [None] * (4 - len(a)))[:4])
