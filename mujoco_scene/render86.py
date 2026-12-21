#!/usr/bin/env python3
"""Idea 86: idea 84's HIP tile rasterizer on idea 85's real MuJoCo scene (menagerie Franka Panda + table + objects).

Question: on the scene where 85's Triton path did 1,021 frames/s (128x128, 1,024 envs) and AMD's MuJoCo Warp ROCm
port did 14,045, how fast is the HIP path, and does it still match MuJoCo's own renderer (OSMesa)?

usage:
  render86.py kill <out.json>                    GPU: build lib, env 0 at 64x64 vs OSMesa (seg / depth gate)
  render86.py run <86_render.json> [--budget-s S] correctness vs OSMesa + mj_ray, accel-mode A/B, throughput sweep
  render86.py dev                                Mac dry run (R84_MOCK=1, VZ86_DEV=cpu): builtin scene, mock library
                                                 (= ref84's independent float64 rasterizer) vs MuJoCo mj_ray

Per step (e2e): H2D poses + extrinsics -> world triangles (einsum, as 85) -> acceleration structure -> raster.
Acceleration modes:
  full  = 84's build_accel every step (Morton sort per env + BVH + 64-triangle clusters)
  fixed = Morton order computed ONCE from env 0's first pose and reused; bounds are recomputed every step from the
          real vertices, so results stay exact, only culling efficiency can change as links move.
prepare() (host sync that sizes scratch buffers) runs once per shape with margin 2.0 and is reported separately; an
overflow check after timing guards the result. The timed loop re-renders the same poses each iteration (as 85 did).
Thresholds are 85's, fixed before any 86 result.
"""
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VZ_ROOT = os.environ.get("VZ_ROOT") or os.path.dirname(HERE)
sys.path.insert(0, os.path.join(VZ_ROOT, "85_mujoco_render"))
sys.path.insert(0, os.path.join(VZ_ROOT, "84_hip_render"))
# repo layout (mi300x-sim-render): this file sits in mujoco_scene/ next to scene85.py; the HIP renderer is in hip_raster/
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "hip_raster"))
import scene85 as S  # noqa: E402  (sets MUJOCO_GL before mujoco is imported)
import torch  # noqa: E402
import bench84 as B84  # noqa: E402  (R84_MOCK=1 -> mock library)
import scene84 as S84  # noqa: E402

DEV = os.environ.get("VZ86_DEV", "cuda")
SCRATCH = os.environ.get("VZ86_SCRATCH", "/shared-docker/scratch/86_hip_mujoco")
ZN, ZF = 0.05, 100.0
SEG_MIN, DMED_MAX, DP99_MAX, COV_MAX = 99.0, 1e-3, 5e-3, 1.0          # = 85's run gate
KILL_SEG_MIN, KILL_DMED_MAX = 97.0, 2e-3                              # = 85's kill gate
REF85 = dict(triton_fps_128_b1024=1021.0, mjwarp_fps_128_b1024=14045.0, osmesa_pool20_fps_128=254.49,
             osmesa_single_fps_128=22.31, source="85_report.md, session 16 (2026-12-20), same scene and poses recipe")


def sync():
    if DEV.startswith("cuda"):
        torch.cuda.synchronize()


def gate(c, seg_min=SEG_MIN, dmed=DMED_MAX, dp99=DP99_MAX, cov=COV_MAX):
    return bool(c["seg_match_offedge_pct"] >= seg_min and c["depth_med_m"] is not None and c["depth_med_m"] < dmed
                and (dp99 is None or c["depth_p99_m"] < dp99) and (cov is None or c["cov_mismatch_offedge_pct"] < cov))


def rgba_u32(c):
    c = np.clip(np.asarray(c, np.float64), 0, 1)
    r, g, b = (np.round(c[..., k] * 255).astype(np.uint64) for k in range(3))
    return (r | (g << 8) | (b << 16) | (np.uint64(255) << 24)).astype(np.uint32)


def accel_fixed(verts, perm, obj_s, col_s):
    """Same layout as scene84.build_accel but with a given triangle order perm [T] (shared by all envs)."""
    E, T = verts.shape[:2]
    dev = verts.device
    BIG = 3.0e38
    sv = verts.reshape(E, T, 9)[:, perm].contiguous()
    v3 = sv.view(E, T, 3, 3)
    bmin, bmax = v3.amin(2), v3.amax(2)
    nl = (T + 3) // 4
    L = 1
    while L < nl:
        L *= 2
    pad = L * 4 - T
    if pad:
        bmin = torch.cat([bmin, torch.full((E, pad, 3), BIG, device=dev)], 1)
        bmax = torch.cat([bmax, torch.full((E, pad, 3), -BIG, device=dev)], 1)
    mn, mx = bmin.view(E, L, 4, 3).amin(2), bmax.view(E, L, 4, 3).amax(2)
    levels = [(mn, mx)]
    while mn.shape[1] > 1:
        mn, mx = mn.view(E, -1, 2, 3).amin(2), mx.view(E, -1, 2, 3).amax(2)
        levels.append((mn, mx))
    allmn = torch.cat([l[0] for l in reversed(levels)], 1)
    allmx = torch.cat([l[1] for l in reversed(levels)], 1)
    z = torch.zeros((E, allmn.shape[1], 1), device=dev)
    nodes = torch.cat([allmn, z, allmx, z], -1).contiguous()
    NCL = (T + 63) // 64
    cpad = NCL * 64 - T
    cmn, cmx = v3.amin(2), v3.amax(2)
    if cpad:
        cmn = torch.cat([cmn, torch.full((E, cpad, 3), BIG, device=dev)], 1)
        cmx = torch.cat([cmx, torch.full((E, cpad, 3), -BIG, device=dev)], 1)
    cmn, cmx = cmn.view(E, NCL, 64, 3).amin(2), cmx.view(E, NCL, 64, 3).amax(2)
    zc = torch.zeros((E, NCL, 1), device=dev)
    clus = torch.cat([(cmn + cmx) * 0.5, zc, (cmx - cmn) * 0.5, zc], -1).contiguous()
    return dict(verts=sv, tri_id=perm.int()[None].expand(E, T).contiguous(), obj=obj_s.expand(E, T).contiguous(),
                color=col_s.expand(E, T).contiguous(), nodes=nodes, clus=clus, E=E, T=T, L=L, NCL=NCL)


class Ours:
    """GPU-resident template; per call: world triangles -> acceleration structure -> 84 raster (RGB-D + seg)."""

    def __init__(self, tm, lib, dev, mode="fixed", cull=0, tile=16, fine=0):
        self.tm, self.lib, self.dev, self.mode, self.cull, self.tile, self.fine = tm, lib, dev, mode, cull, tile, fine
        self.L84 = B84.L84()
        self.local = torch.from_numpy(tm["local"]).to(dev)
        self.tg = torch.from_numpy(tm["tg"]).to(dev)
        self.oid = torch.from_numpy(tm["oid"].astype(np.int32)).to(dev)
        col = rgba_u32(tm["color"]).astype(np.int64)
        col = np.where(col >= 2**31, col - 2**32, col)
        self.col = torch.from_numpy(col).to(dev)
        self.T = tm["T"]
        self.perm = None
        self.rs = {}

    def build(self, G):
        b = G.shape[0]
        R = G[..., 3:].reshape(b, -1, 3, 3)[:, self.tg]
        p = G[..., :3][:, self.tg]
        return torch.einsum("btij,tvj->btvi", R, self.local) + p[:, :, None, :]

    def accel(self, V):
        if self.mode == "full":
            return S84.build_accel(torch, V, self.oid, self.col)
        if self.perm is None:                      # Morton order of env 0's first pose, then fixed
            sc0 = S84.build_accel(torch, V[:1], self.oid, self.col)
            self.perm = sc0["tri_id"][0].long()
        return accel_fixed(V, self.perm, self.oid[self.perm][None], self.col[self.perm][None])

    @staticmethod
    def cams(K, Rt):
        """K [b,C,4] (fx,fy,cx,cy), Rt [b,C,3,4] OpenCV world->camera -> 84 cams [b*C,16]."""
        b, C = K.shape[:2]
        out = torch.zeros((b * C, 16), dtype=torch.float32, device=K.device)
        out[:, :9] = Rt[..., :3].reshape(b * C, 9)
        out[:, 9:12] = Rt[..., 3].reshape(b * C, 3)
        out[:, 12:16] = K.reshape(b * C, 4)
        return out

    def raster(self, key):
        if key not in self.rs:
            self.rs[key] = self.L84.Raster(self.lib)
        return self.rs[key]

    def render(self, G, K, Rt, H, W, prof=None, prepare=True, check=True):
        """G [b,Gs,12], K [b,C,4], Rt [b,C,3,4] on device -> out dict (depth, rgba, seg) for b*C views."""
        b, C = K.shape[:2]
        t = time.perf_counter
        if prof is not None:
            sync(); t0 = t()
        V = self.build(G)
        if prof is not None:
            sync(); t1 = t(); prof["build"] = prof.get("build", 0.0) + t1 - t0
        sc = self.accel(V)
        del V
        if prof is not None:
            sync(); t2 = t(); prof["accel"] = prof.get("accel", 0.0) + t2 - t1
        cams = self.cams(K, Rt)
        ve = (torch.arange(b * C, device=self.dev, dtype=torch.int32) // C).contiguous()
        rs = self.raster((b * C, H, W))
        out = self.L84.alloc_out(b * C, H, W, tri=False)
        if prepare:
            if prof is not None:
                sync(); tp = t()
            rs.prepare(sc, cams, ve, H, W, ZN, ZF, self.tile, self.cull, 1024, 2.0)
            if prof is not None:
                sync(); prof["prepare"] = prof.get("prepare", 0.0) + t() - tp
        if prof is not None:
            sync(); t3 = t()
        st = rs.run(sc, cams, ve, H, W, out, ZN, ZF, self.tile, self.cull, self.fine, 0, profile=prof is not None)
        if prof is not None:
            sync(); prof["raster"] = prof.get("raster", 0.0) + t() - t3
            if st:
                prof["raster_split_ms"] = st
        if check:
            of, cst = rs.check()
            if of:
                raise RuntimeError(f"raster overflow {of} {cst}")
            if prof is not None:
                prof["recs_per_view"] = round(cst["recs"] / max(1, b * C), 1)
                prof["entries_per_view"] = round(cst["entries"] / max(1, b * C), 1)
        return out


def KRt(m, Cposes, cams, H, W):
    K = np.stack([S.cam_intrinsics(m, c, H, W) for c in cams])[None].repeat(len(Cposes), 0)
    Rt = S.cam_extrinsics(Cposes[:, cams])
    return K.astype(np.float32), Rt.astype(np.float32)


def ours_frames(o, m, G, Cp, cams, H, W):
    K, Rt = KRt(m, Cp, cams, H, W)
    dv = o.dev
    out = o.render(torch.from_numpy(G.astype(np.float32)).to(dv), torch.from_numpy(K).to(dv),
                   torch.from_numpy(Rt).to(dv), H, W)
    sync()
    return out["depth"].cpu().numpy(), out["seg"].cpu().numpy()


def osmesa_refs(m, qpos, cams, H, W):
    import osmesa85
    d, s, secs = osmesa85.ref_frames(m, qpos, cams, H, W)
    return d, s, secs, "osmesa"


def mjray_refs(m, qpos, cams, H, W):
    t0 = time.time(); D, Sg = [], []
    for q in qpos:
        for c in cams:
            d, s = S.mjray_frame(m, q, c, H, W); D.append(d); Sg.append(s)
    return np.stack(D), np.stack(Sg), time.time() - t0, "mj_ray"


def setup_scene(scratch, B, seed=85, allow_fetch=True, force_builtin=False):
    t0 = time.time()
    m, info = S.load_scene(scratch, allow_fetch=allow_fetch, force_builtin=force_builtin)
    tm = S.build_template(m)
    q = S.make_qpos(m, B, seed=seed)
    G, C, us = S.extract_poses(m, q, tm["sel"])
    info.update(T=tm["T"], ngeom_sel=tm["ngeom_sel"], tris_by_type=tm["tris_by_type"], qpos_B=B,
                pose_extract_cpu_us_per_env=round(us, 2), setup_s=round(time.time() - t0, 1))
    return m, tm, q, G, C, info


def bench(o, m, Gpin, Rtpin, H, W, B, us_pose, min_time=1.5, min_iters=3):
    dv = o.dev
    K = torch.from_numpy(S.cam_intrinsics(m, 0, H, W).astype(np.float32)).to(dv).reshape(1, 1, 4).expand(B, 1, 4)

    def once(prof=None, prepare=False, check=False):
        if prof is not None:
            sync(); t0 = time.perf_counter()
        G = Gpin[:B].to(dv, non_blocking=True); Rt = Rtpin[:B].to(dv, non_blocking=True)
        if prof is not None:
            sync(); prof["h2d"] = time.perf_counter() - t0
        return o.render(G, K, Rt, H, W, prof=prof, prepare=prepare, check=check)
    if DEV.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    o.rs.pop((B, H, W), None)
    pp = {}
    out = once(prof=pp, prepare=True, check=True)          # sizes scratch buffers (host sync), checked
    del out
    once(); sync()
    n = 0; t0 = time.perf_counter()
    while True:
        out = once(); sync(); n += 1
        del out
        if n >= min_iters and time.perf_counter() - t0 >= min_time:
            break
    dt = time.perf_counter() - t0
    of, cst = o.raster((B, H, W)).check()
    prof = {}
    out = once(prof=prof, check=True)
    hit = float((out["depth"] > 0).float().mean().item())
    fps = B * n / dt
    rend = prof.get("raster", 0)
    row = dict(res=f"{H}x{W}", B=B, T=o.T, mode=o.mode, cull=o.cull, tile=o.tile, fine=o.fine, iters=n,
               secs=round(dt, 3), fps_e2e=round(fps, 1), fps_raster_only=round(B / max(rend, 1e-9), 1),
               fps_accel_raster=round(B / max(rend + prof.get("accel", 0), 1e-9), 1),
               fps_e2e_incl_cpu_pose=round(B / (dt / n + B * us_pose * 1e-6), 1),
               ms_h2d=round(1e3 * prof.get("h2d", 0), 3), ms_build=round(1e3 * prof.get("build", 0), 3),
               ms_accel=round(1e3 * prof.get("accel", 0), 3), ms_raster=round(1e3 * rend, 3),
               ms_prepare_once=round(1e3 * pp.get("prepare", 0), 3), raster_split_ms=prof.get("raster_split_ms"),
               recs_per_view=prof.get("recs_per_view"), entries_per_view=prof.get("entries_per_view"),
               overflow_after_timing=int(of), hit_pct=round(100 * hit, 2), out_device=str(out["depth"].device),
               frames_per_dollar=round(fps * 3600 / S.PRICE_H), vs_triton85=round(fps / REF85["triton_fps_128_b1024"], 2),
               vs_mjwarp85=round(fps / REF85["mjwarp_fps_128_b1024"], 3))
    if DEV.startswith("cuda"):
        row["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    del out
    return row


def main_kill(out):
    res = dict(errors=[], thresholds=dict(seg_min=KILL_SEG_MIN, dmed_max_m=KILL_DMED_MAX))
    ok = False
    try:
        lib = B84.get_lib(res)
        print("KILL86 lib", res.get("build"), "zero_copy", res.get("zero_copy"), flush=True)
        m, tm, q, G, C, info = setup_scene(SCRATCH, 2)
        res["scene"] = info
        print(f"KILL86 scene {info['source']} T={info['T']} geoms={info['ngeom_sel']}", flush=True)
        cams = list(range(m.ncam))
        for mode in ("full", "fixed"):
            o = Ours(tm, lib, DEV, mode=mode, cull=0)
            od, os_ = ours_frames(o, m, G[:1], C[:1], cams, 64, 64)
            rd, rs, secs, kind = (osmesa_refs if DEV.startswith("cuda") else mjray_refs)(m, q[:1], cams, 64, 64)
            c = S.compare_frames(od, os_, rd, rs); c.update(ref=kind, mode=mode)
            res[f"kill_{mode}"] = c
            print(f"KILL86 {mode} vs {kind} 64x64 seg {c['seg_match_offedge_pct']}% depth med {c['depth_med_m']} "
                  f"p99 {c['depth_p99_m']} cov {c['cov_mismatch_offedge_pct']}% flips {c['best_flip']}", flush=True)
        ok = all(gate(res[f"kill_{k}"], KILL_SEG_MIN, KILL_DMED_MAX, None, None) for k in ("full", "fixed"))
    except Exception as e:
        res["errors"].append("".join(traceback.format_exception_only(type(e), e))[-600:])
        print("KILL86 ERROR", res["errors"][-1], flush=True); traceback.print_exc()
    res["verdict"] = "GO" if ok else "STOP"
    json.dump(res, open(out, "w"), indent=1, default=float)
    print(f"VZ86_KILL {'OK' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 1


def main_run(out, budget_s=1500, scratch=SCRATCH, dev_small=False, force_builtin=False):
    T0 = time.time(); dl = T0 + budget_s
    res = dict(ref85=REF85, price_per_h=S.PRICE_H, notes=[], errors=[], correct=[], ab=[], ours=[],
               thresholds=dict(seg_min_pct=SEG_MIN, depth_med_max_m=DMED_MAX, depth_p99_max_m=DP99_MAX,
                               cov_mismatch_max_pct=COV_MAX))

    def save():
        res["elapsed_s"] = round(time.time() - T0, 1)
        json.dump(res, open(out, "w"), indent=1, default=float)
    Bmax = 4 if dev_small else 4096
    try:
        lib = B84.get_lib(res)
        m, tm, q, G, C, info = setup_scene(scratch, Bmax, allow_fetch=True, force_builtin=force_builtin)
    except Exception as e:
        res["errors"].append("setup: " + str(e)[:400]); save(); print("RUN86 ERROR setup", e, flush=True); return 1
    res["scene"] = info
    print(f"RUN86 scene {info['source']} T={info['T']} B={Bmax} pose {info['pose_extract_cpu_us_per_env']} us/env",
          flush=True)
    cams = list(range(m.ncam))
    refs = osmesa_refs if DEV.startswith("cuda") else mjray_refs

    # 1. correctness: both accel modes, cull off (primary, as 85) and back-face cull on (info)
    cases = [(32, 32, 2)] if dev_small else [(64, 64, 8), (128, 128, 16), (256, 256, 4), (96, 128, 4)]
    for H, W, nb in cases:
        if time.time() > dl - 300:
            res["notes"].append(f"correctness {H}x{W} skipped: budget"); continue
        try:
            rd, rs, secs, kind = refs(m, q[:nb], cams, H, W)
            for mode, cull in (("fixed", 0), ("full", 0), ("fixed", 1)):
                if (mode, cull) != ("fixed", 0) and (H, W) != (128, 128) and not dev_small:
                    continue
                o = Ours(tm, lib, DEV, mode=mode, cull=cull)
                od, os_ = ours_frames(o, m, G[:nb], C[:nb], cams, H, W)
                c = S.compare_frames(od, os_, rd, rs)
                c.update(res=f"{H}x{W}", envs=nb, cams=len(cams), ref=kind, mode=mode, cull=cull, gate_pass=gate(c),
                         primary=(mode, cull) == ("fixed", 0))
                res["correct"].append(c)
                print(f"RUN86 correct {H}x{W} {mode} cull={cull} vs {kind}: seg {c['seg_match_offedge_pct']}% depth med "
                      f"{c['depth_med_m']} p99 {c['depth_p99_m']} cov {c['cov_mismatch_offedge_pct']}% -> "
                      f"{'PASS' if c['gate_pass'] else 'FAIL'}", flush=True)
        except Exception as e:
            res["errors"].append(f"correct {H}x{W}: {str(e)[:300]}"); traceback.print_exc()
        save()
    try:
        H = W = 32 if dev_small else 64
        md, ms, msecs, _ = mjray_refs(m, q[:2], cams, H, W)
        od, os_ = ours_frames(Ours(tm, lib, DEV, mode="fixed", cull=0), m, G[:2], C[:2], cams, H, W)
        c = S.compare_frames(od, os_, md, ms)
        c.update(res=f"{H}x{W}", envs=2, ref="mj_ray", mode="fixed", cull=0, gate_pass=gate(c), primary=False)
        res["correct"].append(c)
        print(f"RUN86 correct mj_ray {H}x{W}: seg {c['seg_match_offedge_pct']}% depth med {c['depth_med_m']}", flush=True)
    except Exception as e:
        res["errors"].append(f"mj_ray ref: {str(e)[:300]}")
    save()

    # 2. throughput, cam0, one camera per env
    Gpin = torch.from_numpy(G.astype(np.float32)); Rtpin = torch.from_numpy(S.cam_extrinsics(C[:, :1]).astype(np.float32))
    if DEV.startswith("cuda"):
        Gpin, Rtpin = Gpin.pin_memory(), Rtpin.pin_memory()
    us = info["pose_extract_cpu_us_per_env"]
    mt, mi = (0.1, 1) if dev_small else (1.5, 3)
    H0, B0 = (32, 2) if dev_small else (128, 1024)
    # 2a. A/B at the comparison shape (128x128, B=1024): accel mode x tile x fine x cull
    ab = [("full", 16, 0, 0), ("fixed", 16, 0, 0), ("fixed", 8, 0, 0), ("fixed", 16, 1, 0), ("fixed", 16, 0, 1)]
    for mode, tile, fine, cull in ab:
        if time.time() > dl - 120:
            res["ab"].append(dict(mode=mode, tile=tile, fine=fine, cull=cull, skipped="budget")); continue
        try:
            o = Ours(tm, lib, DEV, mode=mode, cull=cull, tile=tile, fine=fine)
            row = bench(o, m, Gpin, Rtpin, H0, H0, B0, us, mt, mi)
            res["ab"].append(row)
            print(f"RUN86 ab {mode} tile{tile} fine{fine} cull{cull}: e2e {row['fps_e2e']} fps (raster-only "
                  f"{row['fps_raster_only']}) ms build/accel/raster {row['ms_build']}/{row['ms_accel']}/{row['ms_raster']} "
                  f"recs/view {row['recs_per_view']} x mjwarp {row['vs_mjwarp85']}", flush=True)
        except Exception as e:
            res["ab"].append(dict(mode=mode, tile=tile, fine=fine, cull=cull, error=str(e)[:300]))
            print("RUN86 ab ERROR", mode, tile, fine, cull, e, flush=True)
        if DEV.startswith("cuda"):
            torch.cuda.empty_cache()
        save()
    okab = [r for r in res["ab"] if "fps_e2e" in r and r["cull"] == 0]
    best = max(okab, key=lambda r: r["fps_e2e"]) if okab else dict(mode="fixed", tile=16, fine=0)
    res["picked"] = dict(mode=best["mode"], tile=best["tile"], fine=best["fine"], cull=0)
    # 2b. sweep with the picked config (cull off = the configuration whose correctness is gated)
    RES = [(32, 32)] if dev_small else [(128, 128), (64, 64), (256, 256)]
    BS = [1, 2] if dev_small else [1, 16, 256, 1024, 4096]
    for H, W in RES:
        for B in BS:
            if B > Bmax or (H, B) == (H0, B0):
                continue
            if time.time() > dl - 60:
                res["ours"].append(dict(res=f"{H}x{W}", B=B, skipped="budget")); continue
            try:
                o = Ours(tm, lib, DEV, mode=best["mode"], cull=0, tile=best["tile"], fine=best["fine"])
                row = bench(o, m, Gpin, Rtpin, H, W, B, us, mt, mi)
                res["ours"].append(row)
                print(f"RUN86 ours {H}x{W} B={B}: e2e {row['fps_e2e']} fps raster-only {row['fps_raster_only']} "
                      f"accel {row['ms_accel']} ms peak {row.get('peak_gb')} GB", flush=True)
            except Exception as e:
                res["ours"].append(dict(res=f"{H}x{W}", B=B, error=str(e)[:300]))
                print("RUN86 ours ERROR", H, B, e, flush=True)
            if DEV.startswith("cuda"):
                torch.cuda.empty_cache()
            save()
    save()
    print("RUN86 DONE", round(time.time() - T0), "s", flush=True)
    return 0


def main_dev():
    """Mac: mock library (ref84's float64 rasterizer) on the builtin scene vs MuJoCo mj_ray -> checks the MuJoCo ->
    84 camera / triangle conversion and both accel modes; then the run orchestration at toy sizes."""
    global DEV
    DEV = "cpu"
    import tempfile
    import shutil
    tmp = tempfile.mkdtemp(prefix="vz86_dev_")
    fails = []
    res = {}
    lib = B84.get_lib(res)
    m, tm, q, G, C, info = setup_scene(tmp, 2, allow_fetch=False, force_builtin=True)
    print(f"DEV86 scene {info['source']} T={info['T']} geoms={info['ngeom_sel']}", flush=True)
    cams = list(range(m.ncam))
    H, W = 24, 32
    md, ms, _, _ = mjray_refs(m, q, cams, H, W)
    for mode in ("full", "fixed"):
        od, os_ = ours_frames(Ours(tm, lib, "cpu", mode=mode, cull=0), m, G, C, cams, H, W)
        c = S.compare_frames(od, os_, md, ms)
        print(f"DEV86 {mode} (mock = ref84 raster) vs mj_ray {H}x{W} x{len(q) * len(cams)}: seg "
              f"{c['seg_match_offedge_pct']}% depth med {c['depth_med_m']} p99 {c['depth_p99_m']} cov "
              f"{c['cov_mismatch_offedge_pct']}% hit-px {c['either_hit_offedge_px']} flip {c['best_flip']}", flush=True)
        if c["best_flip"] != "none" or c["seg_match_offedge_pct"] < 97.0 or c["either_hit_offedge_px"] < 50:
            fails.append(f"{mode} vs mj_ray")
    # fixed-perm accel must hold the same triangles as full accel (as a set, per env)
    o = Ours(tm, lib, "cpu", mode="fixed")
    V = o.build(torch.from_numpy(G.astype(np.float32)))
    a, b = S84.build_accel(torch, V, o.oid, o.col), o.accel(V)
    for e in range(V.shape[0]):
        ta = S84.env_world_tris(a, e); tb = S84.env_world_tris(b, e)
        if not np.array_equal(ta, tb):
            fails.append(f"accel_fixed env {e} triangles differ")
    print("DEV86 accel fixed == full (template order):", "OK" if not any("accel_fixed" in f for f in fails) else "FAIL")
    outj = os.path.join(tmp, "86_render.json")
    rc = main_run(outj, budget_s=600, scratch=tmp, dev_small=True, force_builtin=True)
    R = json.load(open(outj))
    print(f"DEV86 run rc={rc} correct={len(R['correct'])} ab={len(R['ab'])} ours={len(R['ours'])} errors={R['errors']}",
          flush=True)
    if rc != 0 or R["errors"] or not R["ab"] or any("error" in r for r in R["ab"] + R["ours"]):
        fails.append("run orchestration")
    shutil.rmtree(tmp, ignore_errors=True)
    print("DEV86", "OK" if not fails else "FAIL " + "; ".join(fails))
    return 0 if not fails else 1


if __name__ == "__main__":
    op = sys.argv[1] if len(sys.argv) > 1 else ""
    a = sys.argv[2:]

    def opt(k, d=None):
        return a[a.index(k) + 1] if k in a else d
    if op == "kill":
        sys.exit(main_kill(a[0]))
    if op == "run":
        sys.exit(main_run(a[0], budget_s=float(opt("--budget-s", 1500))))
    if op == "dev":
        sys.exit(main_dev())
    print(__doc__); sys.exit(2)
