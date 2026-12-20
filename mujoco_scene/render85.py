#!/usr/bin/env python3
"""Idea 85: a real MuJoCo scene (Menagerie Franka Panda + table + objects) through idea 83's compute-only Triton
rasterizer, vs MuJoCo's own CPU renderer (OSMesa) on the same poses and cameras.

usage:
  render85.py kill <out.json>                          GPU: scene loads, env 0 at 64x64: ours vs OSMesa seg/depth agree
  render85.py run <85_render.json> [--quick] [--budget-s S]
                                                       GPU phase: scene + poses, correctness (vs OSMesa and vs MuJoCo
                                                       mj_ray), throughput sweep of ours; writes refs for mjwarp85.py
  render85.py dev [--scene-dir DIR] [--builtin]        Mac CPU dry run (VZ85_DEV=cpu): 83 torch backend + ref_render +
                                                       mj_ray reference; the run orchestration at toy sizes

env: VZ_ROOT (bundle root, default = parent of this dir), VZ85_SCRATCH (default /shared-docker/scratch/85_mujoco),
     VZ85_DEV=cpu (torch backend on CPU, mj_ray stands in for OSMesa).
Ours = render83.Renderer (pick_atomic, cull=False primary: z-buffer gives the nearest surface whatever the mesh winding;
cull=True is reported as info). Triangle build on the GPU: world = geom_xmat @ local + geom_xpos, gathered per
triangle (render83 never sees MuJoCo). RGB is produced but not scored (lighting models differ); seg + depth are.
"""
import json, os, sys, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VZ_ROOT = os.environ.get("VZ_ROOT") or os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(VZ_ROOT, "triton_raster"))
import scene85 as S  # noqa: E402  (sets MUJOCO_GL before mujoco is imported)
import torch  # noqa: E402
import render83  # noqa: E402

DEV = os.environ.get("VZ85_DEV", "cuda")
SCRATCH = os.environ.get("VZ85_SCRATCH", "/shared-docker/scratch/85_mujoco")
# thresholds fixed BEFORE any droplet result (do not tune after seeing numbers)
SEG_MIN, DMED_MAX, DP99_MAX, COV_MAX = 99.0, 1e-3, 5e-3, 1.0          # run gate (per correctness case)
KILL_SEG_MIN, KILL_DMED_MAX = 97.0, 2e-3                              # kill gate (one env, 2 cams, 64x64)


def sync():
    if DEV.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


# ------------------------------------------------------------------------------------------------ ours
class Ours:
    """GPU-resident template + per-env triangle build + render83.Renderer."""

    def __init__(self, tm, dev, backend, atomic, cull=False, cfg=None):
        self.tm, self.dev, self.backend, self.atomic, self.cull, self.cfg = tm, dev, backend, atomic, cull, cfg
        self.local = torch.from_numpy(tm["local"]).to(dev)                         # [T,3,3] geom frame
        self.tg = torch.from_numpy(tm["tg"]).to(dev)                               # [T] -> selected geom index
        self.oid = torch.from_numpy(tm["oid"]).to(dev)                             # [T] geom id
        A = np.zeros((tm["T"], 3, render83.NATTR), np.float32)
        for k in range(tm["ngeom_sel"]):
            ix = np.nonzero(tm["tg"] == k)[0]
            A[ix] = render83.shade_attrs(tm["local"][ix].astype(np.float64), tm["color"][ix[0]], jitter=0.0)
        self.attrs = torch.from_numpy(A).to(dev)
        self.T = tm["T"]
        self.rds = {}

    def rd(self, H, W):
        if (H, W) not in self.rds:
            self.rds[(H, W)] = render83.Renderer(H, W, backend=self.backend, atomic=self.atomic or 64, cull=self.cull,
                                                 texture=False, cfg=self.cfg)
        return self.rds[(H, W)]

    def build(self, G):
        """G [b,Gs,12] (xpos, xmat row-major) on device -> world verts [b,T,3,3]."""
        b = G.shape[0]
        R = G[..., 3:].reshape(b, -1, 3, 3)[:, self.tg]                          # [b,T,3,3]
        p = G[..., :3][:, self.tg]                                                 # [b,T,3]
        return torch.einsum("btij,tvj->btvi", R, self.local) + p[:, :, None, :]

    def chunk(self, H, W, C=1):
        r = self.rd(H, W)
        return max(1, min(r.max_tris // (self.T * C), r.max_px // (H * W * C)))

    def render(self, G, K, Rt, H, W, prof=None):
        """G [B,Gs,12], K [B,C,4], Rt [B,C,3,4] (device) -> list of (depth, rgb, seg) per env chunk."""
        r = self.rd(H, W); B, C = K.shape[:2]
        eb = self.chunk(H, W, C)
        outs = []
        for b0 in range(0, B, eb):
            b1 = min(B, b0 + eb)
            if prof is not None:
                sync(); t0 = time.perf_counter()
            V = self.build(G[b0:b1])
            if prof is not None:
                sync(); prof["build"] = prof.get("build", 0.0) + time.perf_counter() - t0
            outs.append(r.render(V, self.attrs, K[b0:b1], Rt[b0:b1], self.oid, prof=prof))
            del V
        return outs


def KRt(m, Cposes, cams, H, W):
    """-> K [B,C,4], Rt [B,C,3,4] float32 numpy for the given MuJoCo camera ids."""
    K = np.stack([S.cam_intrinsics(m, c, H, W) for c in cams])[None].repeat(len(Cposes), 0)
    Rt = S.cam_extrinsics(Cposes[:, cams])
    return K.astype(np.float32), Rt.astype(np.float32)


def ours_frames(ours, m, G, Cp, cams, H, W):
    K, Rt = KRt(m, Cp, cams, H, W)
    dv = ours.dev
    outs = ours.render(torch.from_numpy(G.astype(np.float32)).to(dv), torch.from_numpy(K).to(dv),
                       torch.from_numpy(Rt).to(dv), H, W)
    d = torch.cat([o[0] for o in outs]).cpu().numpy(); s = torch.cat([o[2] for o in outs]).cpu().numpy()
    return d, s


def bench_ours(ours, m, Gpin, Rtpin, H, W, B, us_pose, min_time=1.5, min_iters=3, build_flag=None):
    """e2e = H2D(poses, extrinsics) + triangle build + setup/raster/resolve, outputs left on the GPU."""
    dv = ours.dev
    K = torch.from_numpy(S.cam_intrinsics(m, 0, H, W).astype(np.float32)).to(dv).reshape(1, 1, 4)

    def once(prof=None):
        if prof is not None:
            sync(); t0 = time.perf_counter()
        G = Gpin[:B].to(dv, non_blocking=True); Rt = Rtpin[:B].to(dv, non_blocking=True)
        if prof is not None:
            sync(); prof["h2d"] = time.perf_counter() - t0
        return ours.render(G, K.expand(B, 1, 4), Rt, H, W, prof=prof)
    if DEV.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    for _ in range(1 if B >= 4096 else 2):
        once()
    sync()
    n = 0; t0 = time.perf_counter()
    while True:
        once(); sync(); n += 1
        if n >= min_iters and time.perf_counter() - t0 >= min_time:
            break
    dt = time.perf_counter() - t0
    prof = {}
    outs = once(prof)
    rend = prof.get("setup", 0) + prof.get("raster", 0) + prof.get("resolve", 0)
    hit = float(sum((o[0] > 0).float().sum().item() for o in outs)) / (B * H * W)
    fps = B * n / dt
    row = dict(res=f"{H}x{W}", B=B, C=1, T=ours.T, cull=ours.cull, backend=ours.backend, iters=n, secs=round(dt, 3),
               fps_e2e=round(fps, 1), fps_render_only=round(B / max(rend, 1e-9), 1),
               fps_build_render=round(B / max(rend + prof.get("build", 0), 1e-9), 1),
               fps_e2e_incl_cpu_pose=round(B / (dt / n + B * us_pose * 1e-6), 1),
               ms_h2d=round(1e3 * prof.get("h2d", 0), 3), ms_build=round(1e3 * prof.get("build", 0), 3),
               ms_setup=round(1e3 * prof.get("setup", 0), 3), ms_raster=round(1e3 * prof.get("raster", 0), 3),
               ms_resolve=round(1e3 * prof.get("resolve", 0), 3), mtri_s=round(fps * ours.T / 1e6, 1),
               hit_pct=round(100 * hit, 2), out_device=str(outs[0][0].device),
               frames_per_dollar=round(fps * 3600 / S.PRICE_H),
               mjw_build_running=bool(build_flag and os.path.exists(build_flag)))
    if "bbox_pixels" in prof:
        row["bbox_px_per_frame"] = round(prof["bbox_pixels"] / B)
        row["valid_tris_per_frame"] = round(prof["valid_tris"] / B)
    if DEV.startswith("cuda"):
        row["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    del outs
    return row


# ------------------------------------------------------------------------------------------------ references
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


def gate(c, seg_min=SEG_MIN, dmed=DMED_MAX, dp99=DP99_MAX, cov=COV_MAX):
    return bool(c["seg_match_offedge_pct"] >= seg_min and c["depth_med_m"] is not None and c["depth_med_m"] < dmed
                and (dp99 is None or c["depth_p99_m"] < dp99) and (cov is None or c["cov_mismatch_offedge_pct"] < cov))


def env_info():
    e = render83.env_info() if DEV.startswith("cuda") else dict(torch=torch.__version__, dev=DEV)
    e.update(nproc=os.cpu_count(), python=sys.version.split()[0])
    return e


def setup_scene(scratch, B, seed=85, allow_fetch=True, force_builtin=False, robot_dir=None):
    t0 = time.time()
    m, info = S.load_scene(scratch, allow_fetch=allow_fetch, force_builtin=force_builtin, robot_dir=robot_dir)
    tm = S.build_template(m)
    t1 = time.time()
    q = S.make_qpos(m, B, seed=seed)
    t2 = time.time()
    G, C, us = S.extract_poses(m, q, tm["sel"])
    info.update(T=tm["T"], ngeom_sel=tm["ngeom_sel"], tris_by_type=tm["tris_by_type"], skipped=tm["skipped"],
                cams=[dict(id=i, name=m.camera(i).name, fovy=float(m.cam_fovy[i]), mode=int(m.cam_mode[i]))
                      for i in range(m.ncam)],
                load_build_s=round(t1 - t0, 2), qpos_B=B, qpos_gen_s=round(t2 - t1, 2),
                pose_extract_cpu_us_per_env=round(us, 2), geom_groups=list(S.GEOM_GROUPS))
    return m, tm, q, G, C, info


def pick_backend():
    if not DEV.startswith("cuda"):
        return "torch", None
    a = render83.pick_atomic()
    return ("triton", a) if a else (None, None)


# ------------------------------------------------------------------------------------------------ kill
def main_kill(out):
    res = dict(env=env_info(), errors=[], thresholds=dict(seg_min=KILL_SEG_MIN, dmed_max_m=KILL_DMED_MAX))
    print("KILL85 env", res["env"], flush=True)
    ok = False
    try:
        m, tm, q, G, C, info = setup_scene(SCRATCH, 2)
        res["scene"] = info
        print(f"KILL85 scene {info['source']} T={info['T']} geoms={info['ngeom_sel']} by_type={info['tris_by_type']} "
              f"compile {info.get('compile_s')}s fetch {info.get('fetch')}", flush=True)
        backend, atomic = pick_backend()
        res["backend"], res["atomic"] = backend, atomic
        if backend is None:
            raise RuntimeError("render83 Triton path failed for both atomics (pick_atomic None)")
        ours = Ours(tm, DEV, backend, atomic, cull=False)
        cams = list(range(m.ncam))
        t0 = time.time(); od, os_ = ours_frames(ours, m, G[:1], C[:1], cams, 64, 64); sync()
        res["ours_first_s"] = round(time.time() - t0, 2)
        refs = osmesa_refs if not DEV.startswith("cpu") else mjray_refs
        rd, rs, secs, kind = refs(m, q[:1], cams, 64, 64)
        c = S.compare_frames(od, os_, rd, rs); c.update(ref=kind, ref_s=round(secs, 2))
        res["kill_vs_ref"] = c
        md, ms, msecs, _ = mjray_refs(m, q[:1], cams, 64, 64)
        res["kill_ours_vs_mjray"] = S.compare_frames(od, os_, md, ms)
        res["kill_ref_vs_mjray"] = S.compare_frames(rd, rs, md, ms)
        ok = gate(c, KILL_SEG_MIN, KILL_DMED_MAX, None, None)
        print(f"KILL85 ours vs {kind} 64x64 seg {c['seg_match_offedge_pct']}% depth med {c['depth_med_m']} "
              f"p99 {c['depth_p99_m']} cov {c['cov_mismatch_offedge_pct']}% flips {c['flip_diag_seg_pct']}", flush=True)
        print(f"KILL85 ours vs mj_ray seg {res['kill_ours_vs_mjray']['seg_match_offedge_pct']}%  {kind} vs mj_ray seg "
              f"{res['kill_ref_vs_mjray']['seg_match_offedge_pct']}%", flush=True)
    except Exception as e:
        res["errors"].append("".join(traceback.format_exception_only(type(e), e))[-600:])
        print("KILL85 ERROR", res["errors"][-1], flush=True); traceback.print_exc()
    res["verdict"] = "GO" if ok else "STOP"
    json.dump(res, open(out, "w"), indent=1, default=float)
    print(f"VZ85_KILL {'OK' if ok else 'FAIL'} backend={res.get('backend')} atomic={res.get('atomic')} "
          f"T={res.get('scene', {}).get('T')}", flush=True)
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ run (GPU phase)
def main_run(out, quick=False, budget_s=600, scratch=SCRATCH, dev_small=False, robot_dir=None, force_builtin=False):
    T0 = time.time(); dl = T0 + budget_s
    res = dict(env=env_info(), quick=quick, price_per_h=S.PRICE_H, notes=[], errors=[], correct=[], ours=[],
               thresholds=dict(seg_min_pct=SEG_MIN, depth_med_max_m=DMED_MAX, depth_p99_max_m=DP99_MAX,
                               cov_mismatch_max_pct=COV_MAX, edge="within 1 px of an OSMesa seg boundary excluded"))
    build_flag = os.path.join(scratch, "mjw_building")

    def save():
        res["elapsed_s"] = round(time.time() - T0, 1)
        S.jmerge(out, "gpu", res)
    print("RUN85 env", res["env"], flush=True)
    Bmax = 4 if dev_small else (1024 if quick else 4096)
    try:
        m, tm, q, G, C, info = setup_scene(scratch, Bmax, allow_fetch=True, robot_dir=robot_dir,
                                           force_builtin=force_builtin)
    except Exception as e:
        res["errors"].append("scene: " + str(e)[:400]); save(); print("RUN85 ERROR scene", e, flush=True); return 1
    S.jmerge(out, "scene", info)
    np.savez(os.path.join(scratch, "poses.npz"), qpos=q, G=G.astype(np.float32), C=C.astype(np.float32))
    print(f"RUN85 scene {info['source']} T={info['T']} geoms={info['ngeom_sel']} qpos B={Bmax} gen {info['qpos_gen_s']}s "
          f"pose extract {info['pose_extract_cpu_us_per_env']} us/env", flush=True)
    backend, atomic = pick_backend()
    res["backend"], res["atomic"] = backend, atomic
    if backend is None:
        res["errors"].append("GPU path failed: render83 Triton raster failed for both atomics -> STOP")
        save(); print("RUN85 ERROR no triton backend", flush=True); return 1
    cams = list(range(m.ncam))
    refs = mjray_refs if DEV.startswith("cpu") else osmesa_refs
    # raster config: idea 83's tuned config from this session if its JSON sits next to ours, else render83 defaults
    cfg, res["cfg_source"] = None, "render83.DEFAULT_CFG"
    j83 = os.path.join(os.path.dirname(os.path.abspath(out)), "83_render.json")
    try:
        if os.path.exists(j83) and isinstance(json.load(open(j83)).get("cfg"), dict):
            cfg = json.load(open(j83))["cfg"]; res["cfg_source"] = "83_render.json (tuned by idea 83 run)"
    except Exception as e:
        res["notes"].append(f"83_render.json unreadable: {str(e)[:120]}")
    res["cfg"] = dict(render83.DEFAULT_CFG, **(cfg or {}))
    try:
        ours = Ours(tm, DEV, backend, atomic, cull=False, cfg=cfg)
        ours_c = Ours(tm, DEV, backend, atomic, cull=True, cfg=cfg)
    except Exception as e:
        res["errors"].append("GPU path init: " + str(e)[:400]); save(); return 1

    # 1. correctness on the same poses + cameras (both cameras, cam1 tracks the hand so its pose differs per env)
    cases = [(32, 32, 2)] if dev_small else ([(64, 64, 4), (128, 128, 8), (96, 128, 2)] if quick else
                                             [(64, 64, 8), (128, 128, 16), (256, 256, 4), (96, 128, 4)])
    for H, W, nb in cases:
        if time.time() > dl - 120:
            res["notes"].append(f"correctness {H}x{W} skipped: budget"); continue
        try:
            rd, rs, secs, kind = refs(m, q[:nb], cams, H, W)
            for o, lab in ((ours, "cull_off"), (ours_c, "cull_on")):
                if lab == "cull_on" and (H, W) != (128, 128) and not dev_small:
                    continue
                t0 = time.time(); od, os_ = ours_frames(o, m, G[:nb], C[:nb], cams, H, W); sync(); t_o = time.time() - t0
                c = S.compare_frames(od, os_, rd, rs)
                c.update(res=f"{H}x{W}", envs=nb, cams=len(cams), ref=kind, ours=lab, ref_s_per_frame=round(secs / (nb * len(cams)), 4),
                         ours_s=round(t_o, 3), gate_pass=gate(c), primary=lab == "cull_off")
                res["correct"].append(c)
                print(f"RUN85 correct {H}x{W} {lab} vs {kind}: seg {c['seg_match_offedge_pct']}% (worst frame "
                      f"{c['worst_frame_seg_pct']}%) depth med {c['depth_med_m']} p99 {c['depth_p99_m']} cov "
                      f"{c['cov_mismatch_offedge_pct']}% edge {c['edge_px_pct']}% best_flip {c['best_flip']} -> "
                      f"{'PASS' if c['gate_pass'] else 'FAIL'}", flush=True)
            if (H, W) == (128, 128) and kind == "osmesa":
                k0 = np.arange(nb) * len(cams)                  # cam0 frames of each env
                np.savez(os.path.join(scratch, "refs128.npz"), depth=rd[k0], seg=rs[k0], envs=np.arange(nb))
        except Exception as e:
            res["errors"].append(f"correct {H}x{W}: {str(e)[:300]}"); print("RUN85 correct ERROR", e, flush=True)
            traceback.print_exc()
        save()
    # 1b. MuJoCo's exact geometry via mj_ray (CPU) as a third, GL-free reference at 64x64
    try:
        H = W = 32 if dev_small else 64
        nb = 2
        md, ms, msecs, _ = mjray_refs(m, q[:nb], cams, H, W)
        od, os_ = ours_frames(ours, m, G[:nb], C[:nb], cams, H, W)
        c = S.compare_frames(od, os_, md, ms); c.update(res=f"{H}x{W}", envs=nb, ref="mj_ray", ours="cull_off",
                                                      primary=False, gate_pass=gate(c), ref_s_per_frame=round(msecs / (2 * nb), 3))
        res["correct"].append(c)
        if not DEV.startswith("cpu"):
            rd, rs, _, _ = osmesa_refs(m, q[:nb], cams, H, W)
            c2 = S.compare_frames(rd, rs, md, ms); c2.update(res=f"{H}x{W}", envs=nb, ref="mj_ray", ours="OSMESA (ref vs ref)",
                                                             primary=False, gate_pass=gate(c2))
            res["correct"].append(c2)
        print(f"RUN85 correct mj_ray {H}x{W}: ours seg {c['seg_match_offedge_pct']}% depth med {c['depth_med_m']}", flush=True)
    except Exception as e:
        res["errors"].append(f"mj_ray ref: {str(e)[:300]}")
    save()

    # 2. throughput (cam0, one camera per env)
    Gpin = torch.from_numpy(G.astype(np.float32)); Rtpin = torch.from_numpy(S.cam_extrinsics(C[:, :1]).astype(np.float32))
    if DEV.startswith("cuda"):
        Gpin, Rtpin = Gpin.pin_memory(), Rtpin.pin_memory()
    us_pose = info["pose_extract_cpu_us_per_env"]
    RES = [(32, 32)] if dev_small else [(128, 128), (64, 64), (256, 256)]
    BS = [1, 2] if dev_small else ([1024, 1, 16, 256] if quick else [1024, 1, 16, 256, 4096])
    plan = [(ours, H, W, B) for H, W in RES for B in BS if B <= Bmax]
    plan.insert(1, (ours_c, RES[0][0], RES[0][1], BS[0]))      # cull=True at the GO shape, info only
    for o, H, W, B in plan:
        if time.time() > dl - 40:
            res["ours"].append(dict(res=f"{H}x{W}", B=B, cull=o.cull, skipped="budget")); continue
        try:
            row = bench_ours(o, m, Gpin, Rtpin, H, W, B, us_pose, min_time=0.2 if dev_small else 1.5,
                             min_iters=1 if dev_small else 3, build_flag=build_flag)
            res["ours"].append(row)
            print(f"RUN85 ours {H}x{W} B={B} cull={o.cull} fps e2e {row['fps_e2e']} render-only {row['fps_render_only']} "
                  f"(+cpu pose {row['fps_e2e_incl_cpu_pose']}) ms h2d/build/setup/raster/resolve {row['ms_h2d']}/{row['ms_build']}/"
                  f"{row['ms_setup']}/{row['ms_raster']}/{row['ms_resolve']} hit {row['hit_pct']}% peak {row.get('peak_gb')} GB "
                  f"mjw_build_running={row['mjw_build_running']}", flush=True)
        except Exception as e:
            res["ours"].append(dict(res=f"{H}x{W}", B=B, cull=o.cull, error=str(e)[:300]))
            print("RUN85 ours ERROR", H, B, e, flush=True)
        if DEV.startswith("cuda"):
            torch.cuda.empty_cache()
        save()
    save()
    print("RUN85 gpu DONE", round(time.time() - T0), "s", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ Mac dry run
def main_dev(scene_dir=None, builtin=False):
    """CPU dry run: triangle extraction + camera conversion checked against MuJoCo's own mj_ray (exact geometry) and,
    for a small scene, against render83.ref_render on the same triangles; then the run orchestration at toy sizes."""
    global DEV
    DEV = "cpu"
    import tempfile
    torch.set_num_threads(2)
    tmp = tempfile.mkdtemp(prefix="vz85_dev_")
    fails = []
    for force_b in ([True] if builtin or not scene_dir else [True, False]):
        m, tm, q, G, C, info = setup_scene(tmp, 2, allow_fetch=False, force_builtin=force_b, robot_dir=scene_dir)
        print(f"DEV85 scene {info['source']} T={info['T']} geoms={info['ngeom_sel']} {info['tris_by_type']} "
              f"pose extract {info['pose_extract_cpu_us_per_env']} us/env", flush=True)
        ours = Ours(tm, "cpu", "torch", None, cull=False)
        cams = list(range(m.ncam))
        H, W = 48, 64
        t0 = time.time(); od, os_ = ours_frames(ours, m, G, C, cams, H, W); t_ours = time.time() - t0
        t0 = time.time(); md, ms, _, _ = mjray_refs(m, q, cams, H, W); t_ray = time.time() - t0
        c = S.compare_frames(od, os_, md, ms)
        print(f"DEV85 ours(torch cpu) vs mj_ray {H}x{W} x{len(q) * len(cams)} frames: seg {c['seg_match_offedge_pct']}% "
              f"(worst {c['worst_frame_seg_pct']}%) depth med {c['depth_med_m']} p99 {c['depth_p99_m']} cov "
              f"{c['cov_mismatch_offedge_pct']}% hit-px {c['either_hit_offedge_px']} best_flip {c['best_flip']} "
              f"[ours {t_ours:.1f}s, mj_ray {t_ray:.1f}s]", flush=True)
        if c["best_flip"] != "none" or c["seg_match_offedge_pct"] < 97.0 or c["either_hit_offedge_px"] < 100:
            fails.append(f"{info['source']} vs mj_ray")
        if force_b:      # small scene: also the float64 reference rasterizer on the very same world triangles
            K, Rt = KRt(m, C, cams, H, W)
            wt = S.world_tris_np(tm, G[0].astype(np.float64))
            ref = render83.ref_render(wt, ours.attrs.double().numpy(), K[0, 0], Rt[0, 0], H, W, cull=False, texture=False,
                                      oid=tm["oid"])
            c2 = S.compare_frames(od[:1], os_[:1], ref["depth"][None], ref["seg"][None])
            print(f"DEV85 ours vs render83.ref_render (same triangles): seg {c2['seg_match_offedge_pct']}% depth max "
                  f"{c2['depth_max_m']}", flush=True)
            if c2["seg_match_offedge_pct"] < 99.9 or (c2["depth_max_m"] or 0) > 1e-4:
                fails.append("ref_render")
    # orchestration of the GPU phase at toy sizes (torch CPU, mj_ray as the stand-in reference)
    outj = os.path.join(tmp, "85_render.json")
    rc = main_run(outj, quick=True, budget_s=300, scratch=tmp, dev_small=True, force_builtin=True)
    R = json.load(open(outj))
    g = R.get("gpu", {})
    print(f"DEV85 run(dev_small) rc={rc} correct={len(g.get('correct', []))} ours={len(g.get('ours', []))} "
          f"errors={g.get('errors')}", flush=True)
    if rc != 0 or not g.get("ours") or any("error" in r for r in g["ours"]) or g.get("errors"):
        fails.append("run orchestration")
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    print("DEV85", "OK" if not fails else "FAIL " + "; ".join(fails))
    return 0 if not fails else 1


if __name__ == "__main__":
    op = sys.argv[1] if len(sys.argv) > 1 else ""
    a = sys.argv[2:]

    def opt(k, d=None):
        return a[a.index(k) + 1] if k in a else d
    if op == "kill":
        sys.exit(main_kill(a[0]))
    if op == "run":
        sys.exit(main_run(a[0], quick="--quick" in a, budget_s=float(opt("--budget-s", 600))))
    if op == "dev":
        sys.exit(main_dev(opt("--scene-dir"), builtin="--builtin" in a))
    print(__doc__); sys.exit(2)
