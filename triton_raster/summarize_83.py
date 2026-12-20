"""Idea 83 report from 83_render.json. usage: summarize_83.py <83_render.json> [83_power.csv] [83_power_idle.json] | selftest
GO = correct (every 192x256 correctness case < 0.1% non-ambiguous pixel mismatch, kill shapes exact) AND
     >= 10,000 RGB-D(+seg) frames/s at 192x256 for a ~10k-triangle scene on one MI300X (Triton path)."""
import json, os, sys

TARGET_FPS = 10000
MISMATCH_MAX = 0.1


def load_power(csv):
    rows = []
    if csv and os.path.exists(csv):
        for ln in open(csv):
            try:
                t, w = ln.split(","); rows.append((float(t), float(w)))
            except ValueError:
                pass
    return rows


def avg_w(rows, t0, t1):
    win = [w for t, w in rows if t0 <= t <= t1]
    return (sum(win) / len(win), len(win)) if len(win) >= 2 else (None, len(win))


def fmt(x, nd=1):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:,.{nd}f}"
    return f"{x:,}" if isinstance(x, int) else str(x)


def main(p, pcsv=None, pidle=None):
    R = json.load(open(p))
    price = R.get("price_per_h", 1.99)
    pw = load_power(pcsv)
    idle = None
    if pidle and os.path.exists(pidle):
        try:
            idle = json.load(open(pidle)).get("idle_w")
        except Exception:
            pass
    e = R.get("env", {})
    print("# Idea 83: compute-only batched RGB-D + segmentation rasterizer on AMD Instinct MI300X\n")
    print(f"Device {e.get('device')} ({e.get('arch')}, {e.get('cus')} CUs, {e.get('mem_gb')} GB), torch {e.get('torch')}, "
          f"triton {e.get('triton')}, HIP {e.get('hip')}. Z-buffer path: "
          f"{'64-bit atomic min' if R.get('atomic') == 64 else ('two-pass 32-bit atomics' if R.get('atomic') == 32 else 'NONE (Triton failed, torch fallback)')}. "
          f"Run {R.get('elapsed_s')} s{' (QUICK)' if R.get('quick') else ''}.")
    print(f"Chosen raster config: `{json.dumps(R.get('cfg'))}`\n")
    print("Design: triangle-parallel compute rasterizer (no tile binning yet): torch setup (transform, near-plane clip into <= 2 "
          "triangles, project, back-face cull, pack) -> Triton raster (one lane per small triangle walking its bbox; large "
          "triangles split over NSPLIT programs of TH x TW pixel tiles) with atomic min of (depth bits << 32 | triangle id) -> "
          "Triton resolve (depth, perspective-correct RGB with a procedural checker texture, instance id). Outputs stay "
          "GPU-resident torch tensors (depth f32, RGB u8, seg i32). One host sync per render chunk (big-triangle list size).\n")

    # ---------------- correctness
    corr = R.get("correct", [])
    print("## Correctness vs float64 CPU reference (independent clipper + rasterizer)\n")
    print("Mismatch = coverage differs, or |depth err| > 1e-4 + 1e-5 z, or any RGB channel differs by > 2, or seg differs; "
          "'ambiguous' pixels (center within 2e-3 px of a relevant edge, or a z-tie within 2e-5 z between different "
          "surfaces) are excluded and reported.\n")
    print("| case | res | tris | frames | ref hit % | ambiguous % | mismatch % | incl. ambiguous % | max depth err (m) | seg bad | vs torch path |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in corr:
        if "error" in c:
            print(f"| {c['name']} | - | - | - | - | - | ERROR {c['error'][:60]} | - | - | - | - |"); continue
        vt = c.get("vs_torch") or {}
        vts = f"depth bit-exact {vt.get('depth_bitexact_pct', 0):.2f}%, cov diff {vt.get('cov_diff')}, seg diff {vt.get('seg_diff')}" if vt else "-"
        print(f"| {c['name']} | {c.get('res')} | {c.get('T')} | {c.get('frames')} | {c.get('hit_pct', 0):.1f} | {c.get('amb_pct', 0):.3f} | "
              f"{c.get('mismatch_pct', 0):.4f} | {c.get('mismatch_all_pct', 0):.4f} | {c.get('dmax_na', 0):.2e} | {c.get('sbad_na', '-')} | {vts} |")
    gate = [c for c in corr if c.get("res") == "192x256" or "error" in c]
    scenes = [c for c in corr if c.get("kind") == "scene" and "error" not in c]
    kill_ok = all(c.get("bad_na", 1) == 0 and c.get("dmax_na", 1) <= 1e-4 for c in corr
                  if c.get("name") in ("tri1", "cube", "cube_nocull") and "error" not in c) and \
        any(c.get("name") == "cube" for c in corr)
    worst = max([c.get("mismatch_pct", 100.0) if "error" not in c else 100.0 for c in gate] or [100.0])
    correct = bool(gate) and bool(scenes) and kill_ok and worst < MISMATCH_MAX and R.get("atomic") is not None
    print(f"\nWorst 192x256 mismatch {worst:.4f}% (gate < {MISMATCH_MAX}%), kill shapes exact: {kill_ok}, "
          f"scene cases: {len(scenes)} -> correctness {'PASS' if correct else 'FAIL'}\n")

    # ---------------- tune
    if R.get("tune"):
        print("## Raster config tune (192x256, ~10k tris)\n")
        print("| config | fps | vs torch cov diff |\n|---|---|---|")
        for t in R["tune"]:
            if "error" in t:
                print(f"| `{json.dumps(t['cfg'])}` | ERROR {t['error'][:80]} | - |")
            else:
                print(f"| `{json.dumps(t['cfg'])}` | {fmt(t['fps'])} | {t['vs_torch'].get('cov_diff')} |")
        print()

    # ---------------- throughput
    bench = [b for b in R.get("bench", []) if "fps" in b]
    print(f"## Throughput (1x MI300X; frames = envs x cameras; RGB-D + seg per frame; $/h = {price})\n")
    print("Timing = full pipeline per step (transform + clip + raster + resolve) on GPU-resident tensors, synchronized each "
          "step; scene generation excluded. Geometry is re-transformed every step, so moving objects cost nothing extra.\n")
    print("| label | res | B | C | tris | frames/s | Mtri/s | frames per $ | setup / raster / resolve ms | bbox px/frame | big tris/frame | peak GB | avg W | frames/J |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for b in sorted(bench, key=lambda x: (x.get("label") != "headline", x.get("res", ""), x.get("T", 0), x.get("B", 0) * x.get("C", 1))):
        w, n = avg_w(pw, b.get("t0", 0), b.get("t1", 0)) if pw else (None, 0)
        fpj = b["fps"] / w if w else None
        print(f"| {b.get('label')}{' (' + b['setup'] + ')' if b.get('setup') not in (None, 'torch') else ''}{' [torch]' if b.get('backend') == 'torch' else ''} | "
              f"{b.get('res')} | {b['B']} | {b['C']} | {b['T']:,} | {fmt(b['fps'])} | {fmt(b['mtri_s'], 2)} | "
              f"{fmt(b.get('frames_per_dollar', round(b['fps'] * 3600 / price)))} | {b['ms_setup']} / {b['ms_raster']} / {b['ms_resolve']} | "
              f"{fmt(b.get('bbox_px_per_frame'))} | {fmt(b.get('big_tris_per_frame'))} | {b.get('peak_gb', '-')} | "
              f"{fmt(w, 0) if w else '-'} | {fmt(fpj, 1) if fpj else '-'} |")
    skipped = [b for b in R.get("bench", []) if "fps" not in b]
    for b in skipped:
        print(f"\n- not measured: {b.get('label')} {b.get('res')} B={b.get('B')} T={b.get('T')}: {b.get('skipped') or b.get('error', '')[:160]}")
    if idle:
        print(f"\nIdle board power {idle} W (board power includes idle; frames/J uses total board power).")
    gpu_res = sorted({b.get("out_device") for b in bench if b.get("out_device")})
    print(f"\nOutput tensor device(s): {', '.join(gpu_res) or '-'} (no host copy in the render path).")
    head = [b for b in bench if b.get("res") == "192x256" and b.get("backend") == "triton" and 5000 <= b["T"] <= 20000]
    best = max(head, key=lambda b: b["fps"]) if head else None
    best_fps = best["fps"] if best else 0.0
    fast = best_fps >= TARGET_FPS
    if best:
        tot = best["ms_setup"] + best["ms_raster"] + best["ms_resolve"]
        share = {k: round(100 * best[f"ms_{k}"] / tot) for k in ("setup", "raster", "resolve")} if tot else {}
        print(f"\nHeadline: {best_fps:,.0f} RGB-D+seg frames/s at 192x256, {best['T']:,} tris, B={best['B']} C={best['C']} "
              f"({best_fps / TARGET_FPS * 100:.0f}% of the {TARGET_FPS:,} target; {best_fps * 3600 / price:,.0f} frames per $). "
              f"Time split setup/raster/resolve %: {share}.")
    by_res = {}
    for b in bench:
        if b.get("backend") == "triton":
            k = (b.get("res"), b["T"] // 1000 * 1000 if b["T"] < 20000 else b["T"])
            if k not in by_res or b["fps"] > by_res[k]["fps"]:
                by_res[k] = b
    if by_res:
        print("\nBest frames/s per resolution and scene size (Triton):\n")
        print("| res | ~tris | best frames/s | at B x C | frames per $ |\n|---|---|---|---|---|")
        for (rs, t), b in sorted(by_res.items(), key=lambda kv: (int(kv[0][0].split('x')[0]) * int(kv[0][0].split('x')[1]), kv[0][1])):
            print(f"| {rs} | {t:,} | {fmt(b['fps'])} | {b['B']} x {b['C']} | {fmt(round(b['fps'] * 3600 / price))} |")

    # ---------------- context
    print("\n## CPU context (not a gate)\n")
    for c in R.get("cpu", []):
        print(f"- {c['impl']}: {c['fps']} frames/s at {c['res']}, {c['T']:,} tris")
    pr = R.get("pyrender") or {}
    print("\n## Mesa (OSMesa via pyrender) depth cross-check (optional)\n")
    if "frames" in pr:
        for i, f in enumerate(pr["frames"]):
            print(f"- frame {i}: coverage agreement {f['cov_agree_pct']}%, depth err median {f['depth_med']}, p99 {f['depth_p99']}, "
                  f"max {f['depth_max']} m (vertical flip {f['flip']})")
    else:
        print(f"- skipped: {pr.get('skipped', 'n/a')}")
    g = R.get("glb") or {}
    print(f"\nReal mesh: {('Khronos glTF sample Duck, ' + str(g.get('tris')) + ' tris (sha256-verified)') if 'tris' in g else g}")
    print("\n## vs prior art (values from idea 85; empty here on purpose)\n")
    print("| renderer | hardware | modality | res | envs | frames/s | frames per $ | source |\n|---|---|---|---|---|---|---|---|")
    hb = f"{best_fps:,.0f}" if best else "-"
    print(f"| this (idea 83, Triton compute raster) | 1x MI300X | RGB + depth + seg | 192x256 | {best['B'] * best['C'] if best else '-'} | {hb} | "
          f"{fmt(round(best_fps * 3600 / price)) if best else '-'} | 83_render.json |")
    for k in ("64x64", "128x128"):
        b = max([x for x in bench if x.get("res") == k and x.get("backend") == "triton"], key=lambda x: x["fps"], default=None)
        if b:
            print(f"| this (idea 83) | 1x MI300X | RGB + depth + seg | {k} | {b['B'] * b['C']} | {fmt(b['fps'])} | {fmt(round(b['fps'] * 3600 / price))} | 83_render.json (T={b['T']:,}) |")
    print("| OSMesa / lavapipe (CPU software GL/Vulkan) | droplet CPU | RGB-D | | | | | idea 85 |")
    print("| ROCm mujoco_warp ray-trace renderer (use_textures=False) | 1x MI300X | RGB-D | | | | | idea 85 |")
    print("| Madrona batch renderer (published) | H100 | RGB-D | | | | | idea 85 |")
    print("| AMD-Ecosystem/IsaacLab PR #1 HiprtRenderer | AMD Instinct | RGB only, <= 64 envs | 128x128 | | | | idea 85 |")

    print("\n## What this does NOT give a simulator yet\n")
    print("- Physics (contacts, articulations): needs MuJoCo-Warp/Genesis/Newton-class GPU physics on ROCm; this is a sensor only.")
    print("- Assets: no USD/URDF/MJCF loading, materials, PBR textures from files, LODs or instancing; one shared template per env.")
    print("- Sensor realism: no lighting/shadows (baked flat shading), no anti-aliasing, no depth noise/holes, no far clip, "
          "no lens distortion, no LiDAR; pinhole only.")
    print("- Integration: no zero-copy hand-off to a physics state buffer or to Isaac Lab / ManiSkill camera APIs yet.\n")
    if R.get("notes"):
        print("Notes: " + " | ".join(R["notes"]) + "\n")
    if correct and fast:
        print(f"VERDICT GO: correct (worst mismatch {worst:.4f}%) and {best_fps:,.0f} frames/s >= {TARGET_FPS:,} at 192x256 "
              f"~10k tris on one MI300X ({best_fps * 3600 / price:,.0f} frames per $)")
    else:
        why = []
        if not correct:
            why.append(f"correctness FAIL (worst mismatch {worst:.4f}%, kill shapes exact {kill_ok}, atomic {R.get('atomic')})")
        if not fast:
            why.append(f"speed {best_fps:,.0f} frames/s = {best_fps / TARGET_FPS * 100:.0f}% of {TARGET_FPS:,} target "
                       f"(gap {max(TARGET_FPS - best_fps, 0):,.0f} frames/s)")
        print("VERDICT STOP: " + "; ".join(why))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        import tempfile, io, contextlib
        base = dict(env=dict(device="MI300X", arch="gfx942"), atomic=64, cfg={}, price_per_h=1.99,
                    correct=[dict(name="cube", kind="edge", res="192x256", T=12, frames=1, hit_pct=10.0, amb_pct=0.0,
                                  mismatch_pct=0.0, mismatch_all_pct=0.0, dmax_na=1e-6, bad_na=0, sbad_na=0),
                             dict(name="room10k@192x256", kind="scene", res="192x256", T=10020, frames=4, hit_pct=100.0,
                                  amb_pct=0.02, mismatch_pct=0.01, mismatch_all_pct=0.02, dmax_na=1e-5, bad_na=2, sbad_na=0,
                                  vs_torch=dict(depth_bitexact_pct=99.9, cov_diff=0, seg_diff=0))],
                    bench=[dict(label="headline", res="192x256", B=4096, C=1, T=10020, fps=25000.0, mtri_s=250.5, ms_setup=50,
                                ms_raster=80, ms_resolve=20, t0=100.0, t1=102.0, backend="triton", out_device="cuda:0"),
                           dict(label="sweep", res="64x64", B=16384, C=1, T=1002, fps=90000.0, mtri_s=90.2, ms_setup=5,
                                ms_raster=8, ms_resolve=2, t0=0, t1=0, backend="triton"),
                           dict(label="sweep", res="480x640", B=16384, C=1, T=10020, skipped="budget")],
                    cpu=[dict(impl="numpy", fps=3.0, res="192x256", T=10020)], pyrender=dict(skipped="x"), glb=dict(tris=4212))
        d = tempfile.mkdtemp(); p = os.path.join(d, "r.json"); pc = os.path.join(d, "p.csv")
        open(pc, "w").write("100.5,650\n101.0,660\n101.5,670\n")
        outs = []
        for fps, mis in ((25000.0, 0.01), (4000.0, 0.01), (25000.0, 0.5)):
            r = json.loads(json.dumps(base)); r["bench"][0]["fps"] = fps; r["correct"][1]["mismatch_pct"] = mis
            json.dump(r, open(p, "w"))
            b = io.StringIO()
            with contextlib.redirect_stdout(b):
                main(p, pc)
            outs.append(b.getvalue())
        assert "VERDICT GO" in outs[0] and "frames/J" in outs[0] and "| 660 |" in outs[0], outs[0][-800:]
        assert "VERDICT STOP" in outs[1] and "40% of 10,000" in outs[1], outs[1][-400:]
        assert "VERDICT STOP: correctness FAIL" in outs[2], outs[2][-400:]
        assert "Madrona" in outs[0] and "64x64" in outs[0]
        print("SELFTEST SUMMARIZE83 OK")
    else:
        main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None, sys.argv[3] if len(sys.argv) > 3 else None)
