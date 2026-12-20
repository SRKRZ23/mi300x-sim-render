#!/usr/bin/env python3
"""Idea 84 GPU harness (runs inside the ROCm container; torch + numpy + the HIP library).

  bench84.py build <dir>                     compile render84.hip for gfx942 (hipcc, else torch cpp_extension)
  bench84.py kill <out.json>                 compile + zero-copy check + 1-triangle-and-cube scene vs numpy refs
  bench84.py run <out.json> [--budget-s S] [--quick]
                                             correctness suite, variant pick, throughput sweeps (raster RGB-D+seg,
                                             pinhole ray-cast depth, 1x1024 lidar) vs B (1..16384), resolution
                                             (64x64, 128x128, 192x256, 480x640) and scene size (1k..1M triangles)
Env: R84_LIB=<path> reuses a built library; VZ_OUT for the default build dir.
"""
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ref84 as R   # noqa: E402
import scene84 as S  # noqa: E402

ZN, ZF = 0.05, 100.0
MOCK = os.environ.get("R84_MOCK") == "1"      # Mac dry run: CPU tensors + numpy mock of the library (mock84.py)
DEV = "cpu" if MOCK else "cuda"
RES = [(64, 64), (128, 128), (192, 256), (480, 640)]
PRICE_H = 1.99


# ------------------------------------------------------------------------------------------ build
def find_hipcc():
    c = ["/opt/rocm/bin/hipcc", shutil.which("hipcc") or ""]
    c += sorted(glob.glob("/opt/rocm-*/bin/hipcc"))
    for k in ("ROCM_HOME", "ROCM_PATH", "HIP_PATH"):
        if os.environ.get(k):
            c.append(os.path.join(os.environ[k], "bin", "hipcc"))
    return [x for x in c if x and os.path.exists(x)]


def build(outdir, force_torch=False):
    os.makedirs(outdir, exist_ok=True)
    src = os.path.join(HERE, "render84.hip")
    so = os.path.join(outdir, "librender84.so")
    log = []
    for hc in ([] if force_torch else find_hipcc()):
        cmd = [hc, "-O3", "--offload-arch=gfx942", "-ffp-contract=off", "-std=c++17", "-fPIC", "-shared", "-o", so, src]
        t0 = time.time()
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            log.append(dict(cmd=" ".join(cmd), rc=r.returncode, secs=round(time.time() - t0, 1),
                            err=(r.stderr or "")[-3000:]))
            if r.returncode == 0 and os.path.exists(so):
                return so, "hipcc", log
        except Exception as e:
            log.append(dict(cmd=" ".join(cmd), error=str(e)[:500]))
    # fallback: torch cpp_extension (links torch's own HIP runtime); plain shared library, no Python module
    try:
        import torch.utils.cpp_extension as ce
        t0 = time.time()
        p = ce.load_inline(name="render84_ext", cpp_sources="", cuda_sources=open(src).read(), functions=None,
                           extra_cuda_cflags=["-O3", "--offload-arch=gfx942", "-ffp-contract=off"],
                           build_directory=outdir, is_python_module=False, verbose=False)
        log.append(dict(cmd="torch load_inline", secs=round(time.time() - t0, 1), path=str(p)))
        cand = [str(p)] if p else []
        cand += glob.glob(os.path.join(outdir, "*.so"))
        for c in cand:
            if os.path.exists(c):
                return c, "torch_load_inline", log
    except Exception as e:
        log.append(dict(cmd="torch load_inline", error=str(e)[-2000:]))
    return None, "none", log


def L84():
    if MOCK:
        import mock84
        return mock84
    import lib84
    return lib84


def sync():
    import torch
    if not MOCK:
        torch.cuda.synchronize()


def get_lib(res):
    import torch  # noqa: F401  (load torch's HIP runtime before the library)
    lib84 = L84()
    if MOCK:
        res["build"] = dict(path=None, how="MOCK")
        lib = lib84.Lib(None)
        res["device"] = lib.info()
        res["zero_copy"] = lib.ptr_test()
        return lib
    path = os.environ.get("R84_LIB")
    how = "R84_LIB"
    if not path or not os.path.exists(path):
        path, how, log = build(os.path.join(os.environ.get("VZ_OUT", "/tmp"), "84_build"))
        res["build_log"] = log
    res["build"] = dict(path=path, how=how)
    if not path:
        raise RuntimeError("build failed: " + json.dumps(res.get("build_log"))[:1500])
    lib = lib84.Lib(path)
    res["device"] = lib.info()
    try:
        res["zero_copy"] = lib.ptr_test()
    except Exception as e:   # library bound a different HIP runtime than torch: rebuild through torch's extension
        res["zero_copy_error"] = str(e)[:500]
        res["zero_copy"] = False
    if not res["zero_copy"] and how == "hipcc":
        path2, how2, log2 = build(os.path.join(os.environ.get("VZ_OUT", "/tmp"), "84_build_torch"), force_torch=True)
        res["build_log"] = res.get("build_log", []) + log2
        if path2:
            lib = lib84.Lib(path2)
            res["build"] = dict(path=path2, how=how2, note="hipcc build failed the torch pointer test")
            res["zero_copy"] = lib.ptr_test()
    return lib


# ------------------------------------------------------------------------------------------ helpers
def edge_gpu(name, H, W):
    import torch
    t, cam, cull = S.edge_scene(name, H, W)
    obj = np.arange(len(t), dtype=np.int32) % 13
    col = np.array([S.rgba(((k * 37) % 255 / 255, (k * 91) % 255 / 255, 0.5)) for k in range(len(t))], np.uint32)
    sc = S.build_accel(torch, torch.from_numpy(t)[None].to(DEV), obj, col)
    cams = torch.from_numpy(cam[None].copy()).to(DEV)
    ve = torch.zeros(1, dtype=torch.int32, device=DEV)
    return sc, cams, ve, t, cam, cull


def gpu_raster(lib, sc, cams, ve, H, W, tile=16, fine=0, cull=1, count=False, chunk=1024, rs=None):
    lib84 = L84()
    rs = rs or lib84.Raster(lib)
    out = lib84.alloc_out(cams.shape[0], H, W, tri=True)
    rs.prepare(sc, cams, ve, H, W, ZN, ZF, tile, cull, chunk)
    rs.run(sc, cams, ve, H, W, out, ZN, ZF, tile, cull, fine, 1 if count else 0)
    of, st = rs.check()
    if of:
        raise RuntimeError(f"raster overflow flag {of} {st}")
    return out


def gpu_ray(lib, sc, cams, ve, H, W, lidar=0, cull=1):
    lib84 = L84()
    out = lib84.alloc_out(cams.shape[0], H, W, tri=True)
    lib84.raycast(lib, sc, cams, ve, H, W, out, lidar=lidar, zn=ZN, zf=ZF, cull=cull)
    sync()
    return out


def empty_cache():
    import torch
    if not MOCK:
        torch.cuda.empty_cache()


def np_(t):
    return t.detach().cpu().numpy()


def timed(fn, min_s=0.3, max_iters=200):
    import torch
    if MOCK:
        fn(); t = time.perf_counter(); fn(); u0 = time.time(); ms = (time.perf_counter() - t) * 1e3
        return max(ms, 1e-3), 1, u0, time.time()
    fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record(); fn(); e1.record(); torch.cuda.synchronize()
    t1 = max(e0.elapsed_time(e1), 1e-3)
    iters = int(min(max_iters, max(2 if t1 > 2000 else 3, math.ceil(min_s * 1000 / t1))))
    u0 = time.time()
    e0.record()
    for _ in range(iters):
        fn()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters, iters, u0, time.time()


# ------------------------------------------------------------------------------------------ kill
def edge_check(lib, name, H, W, variants=((16, 0),), ray=True):
    sc, cams, ve, t, cam, cull = edge_gpu(name, H, W)
    dr, tr, _ = R.raster_ref(t, cam, H, W, ZN, ZF, cull)
    dy, ty = R.ray_ref(t, cam, H, W, ZN, ZF, cull)
    row = dict(name=name, res=f"{H}x{W}", T=len(t), ref_raster_vs_ray=R.compare(dr, tr, dy, ty))
    first = None
    for tile, fine in variants:
        o = gpu_raster(lib, sc, cams, ve, H, W, tile, fine, cull)
        gd, gt = np_(o["depth"][0]), np_(o["tri"][0])
        k = f"raster_t{tile}_{'lds' if fine else 'reg'}"
        row[k + "_vs_mirror"] = R.compare(gd, gt, dr, tr)
        row[k + "_vs_ray"] = R.compare(gd, gt, dy, ty)
        if first is None:
            first = gt
        else:
            row[k + "_ids_equal_first"] = bool(np.array_equal(first, gt))
    if ray:
        o = gpu_ray(lib, sc, cams, ve, H, W, cull=cull)
        row["raycast_vs_ray"] = R.compare(np_(o["depth"][0]), np_(o["tri"][0]), dy, ty)
    return row


def row_ok(row, frac=0.002):
    """Depth within 1e-4 where both pick the same triangle; pixels whose hit/miss differs or whose depth differs by
    >1 mm limited to `frac` (vs the exact mirror / float64 rays) or 3% (raster vs rays: 1/16 px snapping at edges).
    Triangle ids alone may differ on equal-depth pixels (shared diagonals, interpenetration lines)."""
    ok = True
    for k, c in row.items():
        if not isinstance(c, dict) or "dmax_same" not in c or k == "ref_raster_vs_ray":
            continue
        lim = max(2, frac * c["px"]) if (k.endswith("_vs_mirror") or k == "raycast_vs_ray") else max(4, 0.03 * c["px"])
        ok &= c["dmax_same"] <= 1e-4 and c["depth_mismatch"] <= lim
    for k, v in row.items():
        if k.endswith("_ids_equal_first"):
            ok &= bool(v)
    return bool(ok)


def main_kill(out):
    res = dict(stage="kill", t_start=time.time())
    try:
        lib = get_lib(res)
        rows = []
        for H, W in ((32, 32), (192, 256)):
            rows.append(edge_check(lib, "kill", H, W, variants=((16, 0), (8, 0), (16, 1), (8, 1))))
        res["checks"] = rows
        res["ok"] = bool(all(row_ok(r) for r in rows) and res["zero_copy"] and
                         all(r["raster_t16_reg_vs_ray"]["hits_a"] > 0 for r in rows))
    except Exception as e:
        res["ok"] = False
        res["error"] = traceback.format_exc()[-3000:]
    res["secs"] = round(time.time() - res["t_start"], 1)
    json.dump(res, open(out, "w"), indent=1, default=str)
    for r in res.get("checks", []):
        print("VZ84_KILL", r["res"], {k: (f"{v['dmax_same']:.1e}", v["depth_mismatch"], v["id_mismatch"]) for k, v in r.items()
                                      if isinstance(v, dict)})
    print("VZ84_KILL zero_copy", res.get("zero_copy"), "build", res.get("build"), "device", res.get("device"))
    if res.get("error"):
        print("VZ84_KILL ERROR", res["error"][-1500:])
    print("VZ84_KILL", "OK" if res["ok"] else "BAD")
    return 0 if res["ok"] else 1


# ------------------------------------------------------------------------------------------ run
def est_bytes(E, T, V, H, W):
    L = 1
    while L < (T + 3) // 4:
        L *= 2
    scene = E * T * 48 + E * (2 * L - 1) * 32 + E * ((T + 63) // 64) * 32
    gen_peak = E * T * 160
    outs = V * H * W * 12
    return scene, gen_peak, outs


def main_run(out, budget_s=1800, quick=False):
    import torch
    lib84 = L84()
    T0 = time.time()
    res = dict(stage="run", quick=quick, budget_s=budget_s, price_per_h=PRICE_H, correct=[], agree=[], tune=[],
               raster=[], raycast=[], lidar=[], build_accel=[], notes=[], t_start=T0)

    def save():
        res["elapsed_s"] = round(time.time() - T0, 1)
        json.dump(res, open(out, "w"), indent=1, default=str)

    def left():
        return budget_s - (time.time() - T0)

    lib = get_lib(res)
    res["torch"] = torch.__version__
    print("RUN84 device", res["device"], "zero_copy", res["zero_copy"], "build", res["build"])
    save()
    # ---- 1. correctness: unit scenes vs numpy references (both GPU paths, all raster variants)
    names = ["kill", "tri1", "cube", "inside_cube", "behind", "near_cross1", "near_cross2", "near_slice", "degenerate",
             "quad", "tiny", "overlap"]
    for name in names:
        for H, W in ((64, 64), (192, 256)):
            try:
                r = edge_check(lib, name, H, W, variants=((16, 0), (8, 0), (16, 1), (8, 1)))
                r["ok"] = row_ok(r)
                res["correct"].append(r)
                print(f"RUN84 edge {name:12s} {H}x{W} ok={r['ok']} raster/mirror {r['raster_t16_reg_vs_mirror']['id_mismatch']} "
                      f"raster/ray {r['raster_t16_reg_vs_ray']['id_mismatch']} ray/ray {r['raycast_vs_ray']['id_mismatch']} "
                      f"dmax {r['raster_t16_reg_vs_ray']['dmax_same']:.1e}/{r['raycast_vs_ray']['dmax_same']:.1e}")
            except Exception as e:
                res["correct"].append(dict(name=name, res=f"{H}x{W}", ok=False, error=traceback.format_exc()[-1500:]))
                print("RUN84 edge ERROR", name, e)
    # watertight: coverage counts on the GPU
    for name in ("grid", "fan"):
        for H, W in ((64, 64), (192, 256), (480, 640)):
            try:
                sc, cams, ve, t, cam, cull = edge_gpu(name, H, W)
                row = dict(name="watertight_" + name, res=f"{H}x{W}", T=len(t))
                for tile in (8, 16):
                    o = gpu_raster(lib, sc, cams, ve, H, W, tile, 0, 0, count=True)
                    cnt = np_(o["tri"][0])
                    _, _, cref = R.raster_ref(t, cam, H, W, ZN, ZF, 0)
                    row[f"t{tile}"] = dict(min=int(cnt.min()), max=int(cnt.max()), eq_mirror=bool(np.array_equal(cnt, cref)))
                good = all(row[f"t{k}"]["eq_mirror"] and row[f"t{k}"]["max"] == 1 for k in (8, 16))
                if name == "grid":
                    good &= all(row[f"t{k}"]["min"] == 1 for k in (8, 16))
                row["ok"] = bool(good)
                res["correct"].append(row)
                print("RUN84 watertight", name, H, W, row)
            except Exception as e:
                res["correct"].append(dict(name="watertight_" + name, res=f"{H}x{W}", ok=False, error=str(e)[:800]))
    save()
    # procedural scenes (83 semantics) vs numpy refs at small size; GPU raster vs GPU ray-cast at full size
    try:
        sc = S.make_batch(torch, 4, 10000, 1, DEV, seed=5)
        for H, W in ((64, 64), (128, 128)):
            cams = torch.from_numpy(S.cams_for(sc["cp"], H, W)).to(DEV)
            orr = gpu_raster(lib, sc, cams, sc["view_env"], H, W, 16, 0, 1)
            ory = gpu_ray(lib, sc, cams, sc["view_env"], H, W)
            for e in range(2 if H == 64 else 1):
                tw = S.env_world_tris(sc, e)
                c = np_(cams[e])
                t0 = time.time(); dy, ty = R.ray_ref(tw, c, H, W, ZN, ZF, True, chunk=1024); tref = time.time() - t0
                dr, tr, _ = R.raster_ref(tw, c, H, W, ZN, ZF, True)
                row = dict(name=f"proc10k_env{e}", res=f"{H}x{W}", T=sc["T"], ref_s=round(tref, 2),
                           raster_vs_mirror=R.compare(np_(orr["depth"][e]), np_(orr["tri"][e]), dr, tr),
                           raster_vs_ray=R.compare(np_(orr["depth"][e]), np_(orr["tri"][e]), dy, ty),
                           raycast_vs_ray=R.compare(np_(ory["depth"][e]), np_(ory["tri"][e]), dy, ty))
                ref_seg = np.where(ty >= 0, sc["tmpl_obj"][np.maximum(ty, 0)], -1)
                row["seg_raster_vs_ref_mismatch"] = int((np_(orr["seg"][e]) != ref_seg).sum())
                row["ok"] = row_ok(row, frac=0.005)
                res["correct"].append(row)
                print(f"RUN84 proc {row['name']} {H}x{W} ok={row['ok']} raster/mirror {row['raster_vs_mirror']['id_mismatch']} "
                      f"raster/ray {row['raster_vs_ray']['id_mismatch']} ray/ray {row['raycast_vs_ray']['id_mismatch']} ref {tref:.1f}s")
        # lidar 1x1024 vs brute force
        cams = torch.from_numpy(S.cams_for(sc["cp"], 192, 256)).to(DEV)
        ol = gpu_ray(lib, sc, cams, sc["view_env"], 1, 1024, lidar=1)
        for e in range(2):
            dl, tl = R.ray_ref(S.env_world_tris(sc, e), np_(cams[e]), 1, 1024, ZN, ZF, True, lidar=True, chunk=1024)
            c = R.compare(np_(ol["depth"][e]), np_(ol["tri"][e]), dl, tl)
            row = dict(name=f"lidar1x1024_env{e}", res="1x1024", T=sc["T"], raycast_vs_ray=c)
            row["ok"] = row_ok(row)
            res["correct"].append(row)
            print("RUN84 lidar", row)
        del sc
    except Exception:
        res["correct"].append(dict(name="proc10k", ok=False, error=traceback.format_exc()[-2000:]))
        print("RUN84 proc ERROR", res["correct"][-1]["error"][-600:])
    save()
    # full size: GPU raster vs GPU ray-cast (both independent paths), + raster variants identical
    for T, B in ((10000, 64), (100000, 16)):
        try:
            sc = S.make_batch(torch, B, T, 1, DEV, seed=6)
            for H, W in RES:
                if T > 10000 and (H, W) != (192, 256):
                    continue
                cams = torch.from_numpy(S.cams_for(sc["cp"], H, W)).to(DEV)
                ory = gpu_ray(lib, sc, cams, sc["view_env"], H, W)
                ref = None
                row = dict(T=sc["T"], B=B, res=f"{H}x{W}")
                for tile, fine in ((16, 0), (8, 0), (16, 1), (8, 1)):
                    o = gpu_raster(lib, sc, cams, sc["view_env"], H, W, tile, fine, 1)
                    k = f"t{tile}_{'lds' if fine else 'reg'}"
                    if ref is None:
                        ref = o
                        row["raster_vs_raycast"] = R.compare(np_(o["depth"]), np_(o["tri"]), np_(ory["depth"]), np_(ory["tri"]))
                        row["seg_mismatch_pct"] = round(100.0 * float((o["seg"] != ory["seg"]).float().mean()), 5)
                    else:
                        row[k + "_ids_equal_t16reg"] = bool(torch.equal(o["tri"], ref["tri"]))
                        row[k + "_depth_maxdiff"] = float((o["depth"] - ref["depth"]).abs().max())
                    del o
                res["agree"].append(row)
                c = row["raster_vs_raycast"]
                print(f"RUN84 agree T={row['T']} B={B} {H}x{W} id_mis {c['id_mismatch_pct']}% depth_mis {c['depth_mismatch_pct']}% "
                      f"dmax_same {c['dmax_same']:.2e} variants_equal {[v for k, v in row.items() if k.endswith('_ids_equal_t16reg')]}")
                del ory, ref
            del sc
            empty_cache()
        except Exception:
            res["agree"].append(dict(T=T, B=B, error=traceback.format_exc()[-1500:]))
        save()
    # ---- 2. pick the raster variant on the headline shape (192x256, T~10k)
    best = dict(tile=16, fine=0, chunk=1024)
    try:
        Bt = 256 if quick else 1024
        sc = S.make_batch(torch, Bt, 10000, 1, DEV, seed=7)
        H, W = 192, 256
        cams = torch.from_numpy(S.cams_for(sc["cp"], H, W)).to(DEV)
        outb = lib84.alloc_out(Bt, H, W)
        bfps = 0
        for tile in (8, 16):
            for fine in (0, 1):
                for chunk in ((256, 1024) if not quick else (1024,)):
                    rs = lib84.Raster(lib)
                    rs.prepare(sc, cams, sc["view_env"], H, W, ZN, ZF, tile, 1, chunk)
                    ms, it, u0, u1 = timed(lambda: rs.run(sc, cams, sc["view_env"], H, W, outb, ZN, ZF, tile, 1, fine))
                    of, st = rs.check()
                    fps = Bt / (ms / 1e3)
                    row = dict(tile=tile, fine=fine, chunk=chunk, B=Bt, T=sc["T"], res=f"{H}x{W}", ms=round(ms, 3),
                               fps=round(fps, 1), overflow=of, **st)
                    res["tune"].append(row)
                    print("RUN84 tune", row)
                    if not of and fps > bfps:
                        bfps, best = fps, dict(tile=tile, fine=fine, chunk=chunk)
                    del rs
        del sc, outb
        empty_cache()
    except Exception:
        res["notes"].append("tune error: " + traceback.format_exc()[-1500:])
    res["best"] = best
    save()

    # ---- 3. sweeps
    def bench_scene(T, B, resl, label, E=None, C=1, cull=1, lidar=True, prof=False):
        if left() < 45:
            res["notes"].append(f"budget: skipped {label} T={T} B={B}")
            return
        V = B * C
        Ee = E or B
        sb, gp, _ = est_bytes(Ee, T, V, 1, 1)
        if sb + gp > 120e9:
            res["notes"].append(f"memory: skipped {label} T={T} B={B} (scene+build est {(sb + gp) / 1e9:.0f} GB)")
            return
        try:
            sync(); t0 = time.time()
            sc = S.make_batch(torch, B, T, C, DEV, seed=T + B, unique=E)
            sync()
            bsec = time.time() - t0
            res["build_accel"].append(dict(T=sc["T"], E=sc["E"], secs=round(bsec, 3),
                                           mtri_per_s=round(sc["E"] * sc["T"] / max(bsec, 1e-9) / 1e6, 1),
                                           note="posing + Morton sort + BVH + clusters on GPU (torch), incl. template on CPU"))
        except Exception as e:
            res["notes"].append(f"scene build failed T={T} B={B}: {str(e)[:300]}")
            empty_cache()
            return
        for H, W in resl:
            if left() < 30:
                res["notes"].append(f"budget: skipped {label} T={T} B={B} {H}x{W}")
                continue
            if V * H * W * 12 > 70e9:
                res["notes"].append(f"memory: skipped outputs {label} B={B} {H}x{W}")
                continue
            base = dict(label=label, T=sc["T"], B=B, C=C, V=V, E=sc["E"], res=f"{H}x{W}", cull=cull)
            try:
                cams = torch.from_numpy(S.cams_for(sc["cp"], H, W)).to(DEV)
                o = lib84.alloc_out(V, H, W)
                rs = lib84.Raster(lib)
                tp = time.time()
                chunk = int(min(best["chunk"], max(16, 8e9 // (sc["T"] * 60))))   # bound record scratch for huge T
                rs.prepare(sc, cams, sc["view_env"], H, W, ZN, ZF, best["tile"], cull, chunk)
                prep = time.time() - tp
                ms, it, u0, u1 = timed(lambda: rs.run(sc, cams, sc["view_env"], H, W, o, ZN, ZF, best["tile"], cull,
                                                      best["fine"]))
                of, st = rs.check()
                row = dict(base, kind="raster", ms=round(ms, 4), iters=it, fps=round(V / (ms / 1e3), 1),
                           mtri_s=round(V * sc["T"] / (ms / 1e3) / 1e6, 1), overflow=of, prepare_s=round(prep, 2),
                           t0=u0, t1=u1, **st, tile=best["tile"], fine=best["fine"], chunk=chunk)
                if prof:
                    row["stage_ms"] = rs.run(sc, cams, sc["view_env"], H, W, o, ZN, ZF, best["tile"], cull, best["fine"],
                                             profile=True)
                res["raster"].append(row)
                print(f"RUN84 raster {label} T={sc['T']} B={B} {H}x{W} fps {row['fps']} Mtri/s {row['mtri_s']} ms {row['ms']} "
                      f"recs/view {st['recs'] // V} entries/view {st['entries'] // V} of={of} {row.get('stage_ms', '')}")
                del rs
                ms, it, u0, u1 = timed(lambda: lib84.raycast(lib, sc, cams, sc["view_env"], H, W, o, zn=ZN, zf=ZF, cull=cull))
                row = dict(base, kind="raycast", ms=round(ms, 4), iters=it, fps=round(V / (ms / 1e3), 1),
                           mrays_s=round(V * H * W / (ms / 1e3) / 1e6, 1), t0=u0, t1=u1)
                res["raycast"].append(row)
                print(f"RUN84 raycast {label} T={sc['T']} B={B} {H}x{W} fps {row['fps']} Mrays/s {row['mrays_s']}")
                del o
            except Exception:
                res["raster"].append(dict(base, error=traceback.format_exc()[-1200:]))
                print("RUN84 bench ERROR", label, T, B, H, W, res["raster"][-1]["error"][-400:])
            empty_cache()
            save()
        if lidar and left() > 30:
            try:
                ol = lib84.alloc_out(V, 1, 1024)
                cams = torch.from_numpy(S.cams_for(sc["cp"], 192, 256)).to(DEV)
                ms, it, u0, u1 = timed(lambda: lib84.raycast(lib, sc, cams, sc["view_env"], 1, 1024, ol, lidar=1, zn=ZN,
                                                             zf=ZF, cull=cull))
                row = dict(label=label, T=sc["T"], B=B, V=V, res="1x1024", kind="lidar", ms=round(ms, 4), iters=it,
                           scans_s=round(V / (ms / 1e3), 1), mrays_s=round(V * 1024 / (ms / 1e3) / 1e6, 1), t0=u0, t1=u1)
                res["lidar"].append(row)
                print(f"RUN84 lidar T={sc['T']} B={B} scans/s {row['scans_s']} Mrays/s {row['mrays_s']}")
                del ol
            except Exception as e:
                res["notes"].append(f"lidar error T={T} B={B}: {str(e)[:300]}")
        del sc
        empty_cache()
        save()

    Bs = [1024, 4096, 16384, 256, 16, 1] if not quick else [256, 16]
    for B in Bs:
        bench_scene(10000, B, RES, "headline", prof=B in (1024, 4096))
    for T in ([1000, 100000, 1000000] if not quick else [1000, 100000]):
        for B in ([4096, 1024, 256, 16] if not quick else [256]):
            if B * T > (1 << 28):
                res["notes"].append(f"cap: skipped T={T} B={B} (B*T > 2^28)")
                continue
            bench_scene(T, B, [(128, 128), (192, 256)], "scene_size", lidar=False, prof=(B == 1024))
    bench_scene(10000, 4096, [(192, 256)], "shared16", E=16, lidar=False)
    bench_scene(10000, 4096, [(192, 256)], "nocull", cull=0, lidar=False)
    bench_scene(10000, 2048, [(192, 256)], "two_cams", C=2, lidar=False)
    res["done"] = True
    save()
    print("RUN84 DONE", round(time.time() - T0), "s")
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        print(__doc__); sys.exit(2)
    if a[0] == "build":
        p, how, log = build(a[1])
        print("BUILD84", how, p)
        for l in log:
            print(json.dumps(l)[:2000])
        sys.exit(0 if p else 1)
    if a[0] == "kill":
        sys.exit(main_kill(a[1]))
    if a[0] == "run":
        bud = float(a[a.index("--budget-s") + 1]) if "--budget-s" in a else 1800
        sys.exit(main_run(a[1], budget_s=bud, quick="--quick" in a))
    print(__doc__); sys.exit(2)
