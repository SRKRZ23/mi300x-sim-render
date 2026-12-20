#!/usr/bin/env python3
"""Idea 85 (optional arm): the ROCm port of the MuJoCo Warp batch ray tracer on the same scene / poses / camera.

usage: mjwarp85.py <85_render.json> --scratch DIR [--quick] [--budget-s S]

Pinned: AMD-Ecosystem/mujoco_warp (github ROCm/mujoco_warp redirects there) branch amd-integration @ 6b6f5c9a
(version 3.8.1+amd0), AMD-Ecosystem/warp amd-integration @ c5bac6df (1.13.0+amd0), mujoco 3.9.0 (the fork's
Dockerfile pin). Built by build_mjwarp85.sh; this process only runs with that PYTHONPATH.
On HIP the fork disables Warp textures itself (hipArrayCreate unsupported), we pass use_textures=False anyway.
API used (verified in the pinned source): put_model, put_data(nworld), kinematics, camlight, create_render_context
(cam_res=(W,H), render_rgb/depth/seg, cam_active), refit_bvh, render; rc.depth_data/depth_adr (planar depth, 0 = miss),
rc.seg_data/seg_adr ((geom id, objtype), -1 = miss), rows top-first (compute_ray: py=0 -> top).
Timings: render-only = refit_bvh + render; e2e = kinematics + camlight + refit_bvh + render (poses already on GPU).
First call per config includes Warp's HIP kernel compile, reported separately (compile_s) and excluded from fps.
"""
import os, sys, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scene85 as S  # noqa: E402

MJW_SHA = "6b6f5c9adcaea72ee0bb4906d1a1de630df47353"
WARP_SHA = "c5bac6df09ed8f0a8d50e4f4712fad60a4e41a2a"


def main(out, scratch, quick=False, budget_s=300):
    T0 = time.time(); dl = T0 + budget_s
    res = dict(status="started", repo="AMD-Ecosystem/mujoco_warp", mjw_sha=MJW_SHA, warp_repo="AMD-Ecosystem/warp",
               warp_sha=WARP_SHA, rows=[], errors=[], quick=quick)

    def save():
        res["elapsed_s"] = round(time.time() - T0, 1)
        S.jmerge(out, "mjwarp", res)
    save()
    try:
        import warp as wp
        import mujoco_warp as mjw
        M = S.mj()
        wp.init()
        dev = wp.get_device()
        res.update(warp=getattr(wp, "__version__", None), mujoco=M.__version__, device=str(dev),
                   is_hip=bool(getattr(dev, "is_hip", False)), device_name=getattr(dev, "name", None),
                   arch=str(getattr(dev, "arch", None)))
        mjm = M.MjModel.from_binary_path(os.path.join(scratch, "scene85.mjb"))
        mjd = M.MjData(mjm); M.mj_forward(mjm, mjd)
        qpos = np.load(os.path.join(scratch, "poses.npz"))["qpos"]
        t0 = time.time(); m = mjw.put_model(mjm); wp.synchronize(); res["put_model_s"] = round(time.time() - t0, 2)
    except Exception as e:
        res["status"] = "error"; res["errors"].append("init: " + "".join(traceback.format_exception_only(type(e), e))[-800:])
        save(); print("RUN85 mjwarp init ERROR", res["errors"][-1], flush=True); return 1
    refs = None
    rp = os.path.join(scratch, "refs128.npz")
    if os.path.exists(rp):
        refs = np.load(rp)
    ncam = mjm.ncam
    cfgs = [(128, 16), (128, 1024), (64, 1024), (256, 1024), (128, 1), (128, 256)]
    if not quick:
        cfgs.append((128, 4096))
    for H, B in cfgs:
        W = H
        if B > len(qpos):
            continue
        if time.time() > dl - 60:
            res["rows"].append(dict(res=f"{H}x{W}", B=B, skipped="budget")); continue
        row = dict(res=f"{H}x{W}", B=B)
        try:
            d = mjw.put_data(mjm, mjd, nworld=B)
            d.qpos.assign(qpos[:B].astype(np.float32))
            mjw.kinematics(m, d); mjw.camlight(m, d)
            t0 = time.time()
            rc = mjw.create_render_context(mjm, nworld=B, cam_res=(W, H), render_rgb=True, render_depth=True,
                                           render_seg=True, use_textures=False,
                                           cam_active=[True] + [False] * (ncam - 1))
            wp.synchronize(); row["ctx_s"] = round(time.time() - t0, 2)
            t0 = time.time(); mjw.refit_bvh(m, d, rc); mjw.render(m, d, rc); wp.synchronize()
            row["compile_s"] = round(time.time() - t0, 2)

            def loop(e2e, d, rc, min_time=1.0, min_iters=3):
                n = 0; t0 = time.perf_counter()
                while True:
                    if e2e:
                        mjw.kinematics(m, d); mjw.camlight(m, d)
                    mjw.refit_bvh(m, d, rc); mjw.render(m, d, rc)
                    wp.synchronize(); n += 1
                    if n >= min_iters and time.perf_counter() - t0 >= min_time:
                        return B * n / (time.perf_counter() - t0)
            fr = loop(False, d, rc); fe = loop(True, d, rc)
            row.update(fps_render_only=round(fr, 1), fps_e2e=round(fe, 1), frames_per_dollar=round(fe * 3600 / S.PRICE_H))
            dadr = int(rc.depth_adr.numpy()[0]); sadr = int(rc.seg_adr.numpy()[0])
            dep = rc.depth_data.numpy()[:, dadr:dadr + H * W].reshape(B, H, W)
            sg = rc.seg_data.numpy()[:, sadr:sadr + H * W].reshape(B, H, W, 2)
            seg = np.where(sg[..., 1] == int(M.mjtObj.mjOBJ_GEOM), sg[..., 0], -1)
            dep = np.where(seg >= 0, dep, 0.0)
            row["hit_pct"] = round(100.0 * float((seg >= 0).mean()), 2)
            if refs is not None and H == 128 and B >= len(refs["envs"]) and "correct" not in res:
                n = len(refs["envs"])
                c = S.compare_frames(dep[:n], seg[:n], refs["depth"], refs["seg"])
                c.update(res="128x128", envs=n, ref="osmesa", what="mujoco_warp vs OSMesa (cam0)")
                res["correct"] = c
                print(f"RUN85 mjwarp correct vs osmesa seg {c['seg_match_offedge_pct']}% depth med {c['depth_med_m']} "
                      f"p99 {c['depth_p99_m']} flips {c['flip_diag_seg_pct']}", flush=True)
            rc = d = None
        except Exception as e:
            row["error"] = "".join(traceback.format_exception_only(type(e), e))[-500:]
            print("RUN85 mjwarp ERROR", H, B, row["error"], flush=True)
        res["rows"].append(row)
        print(f"RUN85 mjwarp {H}x{W} B={B} {row}", flush=True)
        save()
    ok_rows = [r for r in res["rows"] if "fps_e2e" in r]
    res["status"] = "ok" if ok_rows else "error"
    save()
    print("RUN85 mjwarp DONE", round(time.time() - T0), "s", res["status"], flush=True)
    return 0 if ok_rows else 1


if __name__ == "__main__":
    a = sys.argv[1:]

    def opt(k, d=None):
        return a[a.index(k) + 1] if k in a else d
    if not a:
        print(__doc__); sys.exit(2)
    if a[0] in ("skip", "note"):  # skip|note <85_render.json> <text | @file>: why the arm did not run / how it ended
        txt = " ".join(a[2:])
        if txt.startswith("@"):
            try:
                txt = open(txt[1:]).read()
            except Exception as e:
                txt = f"(reason file unreadable: {e})"
        txt = txt.strip()[-1500:]
        if a[0] == "skip":
            S.jmerge(a[1], "mjwarp", dict(status="skipped", reason=txt, repo="AMD-Ecosystem/mujoco_warp",
                                          mjw_sha=MJW_SHA, warp_sha=WARP_SHA))
        else:
            import json
            cur = {}
            try:
                cur = json.load(open(a[1])).get("mjwarp", {}) or {}
            except Exception:
                pass
            cur["note"] = txt
            if cur.get("status") in (None, "started"):
                cur["status"] = "error"
            S.jmerge(a[1], "mjwarp", cur)
        sys.exit(0)
    sys.exit(main(a[0], opt("--scratch"), quick="--quick" in a, budget_s=float(opt("--budget-s", 300))))
