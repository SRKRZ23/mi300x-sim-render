#!/usr/bin/env python3
"""Idea 85: MuJoCo's own renderer on CPU (MUJOCO_GL=osmesa) = the baseline people use on Instinct today.

usage:
  osmesa85.py cpu <85_render.json> --scratch DIR [--quick] [--budget-s S]   throughput: single process + spawn pool
  osmesa85.py selftest                                                       Mac: pool orchestration with a stub GL

One RGB-D+seg frame = set qpos + mj_kinematics + mj_camlight + update_scene + 3 render passes (RGB, depth, segmentation:
mujoco.Renderer can only produce one of them per pass). Geom groups 0-2, sites hidden (same set as ours / mujoco_warp).
Single process uses the default llvmpipe thread count (what a user gets); pool workers set LP_NUM_THREADS=1 before the
GL context exists, one worker per core (min(nproc, 32)), as the realistic CPU baseline.
"""
import os, sys, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import scene85 as S  # noqa: E402

_STUB = os.environ.get("VZ85_STUB_GL") == "1"


class MjGL:
    """One mujoco.Renderer (one OSMesa context) at a fixed resolution, reused for every frame."""

    def __init__(self, m, H, W):
        self.m, self.H, self.W = m, H, W
        M = S.mj()
        self.M = M
        self.d = M.MjData(m)
        self.opt = M.MjvOption()
        self.opt.geomgroup[:] = 0
        self.opt.geomgroup[list(S.GEOM_GROUPS)] = 1
        self.opt.sitegroup[:] = 0
        self.r = None if _STUB else M.Renderer(m, height=H, width=W)

    def gl_info(self):
        if self.r is None:
            return "stub"
        try:
            self.r._gl_context.make_current()
            from OpenGL import GL
            return " | ".join(str(GL.glGetString(k), "utf-8", "replace") for k in (GL.GL_VENDOR, GL.GL_RENDERER, GL.GL_VERSION))
        except Exception as e:
            return f"unknown ({str(e)[:80]})"

    def set_pose(self, qpos):
        self.d.qpos[:] = qpos
        self.M.mj_kinematics(self.m, self.d)
        self.M.mj_camlight(self.m, self.d)

    def frame(self, cam, rgb=True, depth=True, seg=True, tm=None):
        """-> dict(rgb [H,W,3] u8, depth [H,W] m (0 = background), seg [H,W] geom id (-1 = background))."""
        out = {}
        t0 = time.perf_counter()
        if self.r is None:
            z = np.zeros((self.H, self.W))
            return dict(rgb=np.zeros((self.H, self.W, 3), np.uint8), depth=z, seg=np.full((self.H, self.W), -1))
        r = self.r
        r.update_scene(self.d, camera=cam, scene_option=self.opt)
        t1 = time.perf_counter()
        if rgb:
            out["rgb"] = r.render()
        t2 = time.perf_counter()
        if depth:
            r.enable_depth_rendering(); dd = r.render(); r.disable_depth_rendering()
            out["depth"] = dd
        t3 = time.perf_counter()
        if seg or depth:
            r.enable_segmentation_rendering(); sg = r.render(); r.disable_segmentation_rendering()
            geom = np.where(sg[..., 1] == int(self.M.mjtObj.mjOBJ_GEOM), sg[..., 0], -1)
            if seg:
                out["seg"] = geom
            if depth:
                out["depth"] = np.where(geom >= 0, out["depth"], 0.0)
        t4 = time.perf_counter()
        if tm is not None:
            for k, v in (("scene", t1 - t0), ("rgb", t2 - t1), ("depth", t3 - t2), ("seg", t4 - t3)):
                tm[k] = tm.get(k, 0.0) + v
        return out

    def close(self):
        # mujoco Renderer.close() frees the CURRENT context's framebuffers: make ours current first
        if self.r is not None:
            try:
                if getattr(self.r, "_gl_context", None):
                    self.r._gl_context.make_current()
                self.r.close()
            except Exception:
                pass
            self.r = None


def ref_frames(m, qpos, cams, H, W):
    """OSMesa reference, frame order env-major (b * C + c) like render83. -> depth [N,H,W], seg [N,H,W], secs."""
    g = MjGL(m, H, W)
    D, Sg = [], []
    t0 = time.time()
    try:
        for q in qpos:
            g.set_pose(q)
            for c in cams:
                f = g.frame(c, rgb=False)
                D.append(f["depth"]); Sg.append(f["seg"])
    finally:
        g.close()
    return np.stack(D).astype(np.float32), np.stack(Sg).astype(np.int32), time.time() - t0


def bench_single(m, qpos, H, W, B, cam=0, min_time=1.0, g=None):
    own = g is None
    g = g or MjGL(m, H, W)
    try:
        g.set_pose(qpos[0]); g.frame(cam)                     # warm (VBO upload, shader compile)
        tm = {}; n = 0; t0 = time.perf_counter()
        while True:
            for b in range(B):
                tk = time.perf_counter()
                g.set_pose(qpos[b % len(qpos)])
                tm["kin"] = tm.get("kin", 0.0) + time.perf_counter() - tk
                g.frame(cam, tm=tm)
            n += 1
            if time.perf_counter() - t0 >= min_time:
                break
        dt = time.perf_counter() - t0
    finally:
        if own:
            g.close()
    fr = B * n
    return dict(res=f"{H}x{W}", B=B, frames=fr, secs=round(dt, 3), fps=round(fr / dt, 2),
                ms_per_frame=round(1e3 * dt / fr, 3), **{f"ms_{k}": round(1e3 * v / fr, 3) for k, v in tm.items()},
                frames_per_dollar=round(fr / dt * 3600 / S.PRICE_H))


# ------------------------------------------------------------------------------------------------ spawn pool
_W = {}


def _pinit(mjb, qpos, H, W, lp_threads):
    if lp_threads:
        os.environ["LP_NUM_THREADS"] = str(lp_threads)     # before the first GL context exists in this process
    M = S.mj()
    m = M.MjModel.from_binary_path(mjb)
    g = MjGL(m, H, W)
    g.set_pose(qpos[0]); g.frame(0)                        # warm inside the initializer: excluded from timing
    _W.update(g=g, q=qpos)


def _pping(_):
    time.sleep(0.05)
    return os.getpid()


def _pwork(idx):
    g, q = _W["g"], _W["q"]
    for b in idx:
        g.set_pose(q[b % len(q)]); g.frame(0)
    return len(idx)


def bench_pool(mjb, qpos, H, W, B, nw, lp_threads=1):
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    t0 = time.time()
    with ctx.Pool(nw, initializer=_pinit, initargs=(mjb, qpos[:max(B, 1)], H, W, lp_threads)) as pool:
        pids = set(pool.map(_pping, range(4 * nw), chunksize=1))
        t_init = time.time() - t0
        chunks = [list(range(i, B, 4 * nw)) for i in range(4 * nw)]
        chunks = [c for c in chunks if c]
        t1 = time.perf_counter()
        n = sum(pool.map(_pwork, chunks, chunksize=1))
        dt = time.perf_counter() - t1
    return dict(res=f"{H}x{W}", B=B, frames=n, workers=nw, lp_threads=lp_threads, workers_seen=len(pids),
                secs=round(dt, 3), fps=round(n / dt, 2), init_s=round(t_init, 1),
                frames_per_dollar=round(n / dt * 3600 / S.PRICE_H))


# ------------------------------------------------------------------------------------------------ cpu phase
def main_cpu(out, scratch, quick=False, budget_s=420):
    T0 = time.time(); dl = T0 + budget_s
    res = dict(nproc=os.cpu_count(), affinity=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
               lp_num_threads_env=os.environ.get("LP_NUM_THREADS"), mujoco_gl=os.environ.get("MUJOCO_GL"),
               single=[], single_1thread=[], pool=[], errors=[], quick=quick)
    try:
        la = os.getloadavg(); res["loadavg_at_start"] = [round(x, 2) for x in la]
    except Exception:
        pass
    M = S.mj()
    mjb = os.path.join(scratch, "scene85.mjb")
    m = M.MjModel.from_binary_path(mjb)
    qpos = np.load(os.path.join(scratch, "poses.npz"))["qpos"]
    res["mujoco"] = M.__version__

    def save():
        res["elapsed_s"] = round(time.time() - T0, 1)
        S.jmerge(out, "osmesa", res)
    RES = [(128, 128), (64, 64), (256, 256)]
    BS = [1, 16] if quick else [1, 16, 64]
    for H, W in RES:
        g = None
        try:
            g = MjGL(m, H, W)
            if "gl" not in res:
                res["gl"] = g.gl_info()
            for B in BS:
                if time.time() > dl - 30:
                    res["errors"].append(f"single {H}x{W} B={B} skipped: budget"); continue
                row = bench_single(m, qpos, H, W, B, g=g)
                res["single"].append(row)
                print(f"RUN85 osmesa single {H}x{W} B={B} fps {row['fps']} ms/frame {row['ms_per_frame']} "
                      f"(kin {row.get('ms_kin')} scene {row.get('ms_scene')} rgb {row.get('ms_rgb')} depth {row.get('ms_depth')} "
                      f"seg {row.get('ms_seg')})", flush=True)
                save()
        except Exception as e:
            res["errors"].append(f"single {H}x{W}: {str(e)[:300]}"); print("RUN85 osmesa ERROR", e, flush=True)
            traceback.print_exc()
        finally:
            if g is not None:
                g.close()
    nproc = res["affinity"] or res["nproc"] or 1
    nw = max(1, min(nproc, 32))
    plan = [("single_1thread", 128, 16, 1)] + [("pool", H, max(128, 8 * nw), nw) for H in (128, 64, 256)]
    for kind, H, B, w in plan:
        if time.time() > dl - 45:
            res["errors"].append(f"{kind} {H} skipped: budget"); continue
        try:
            row = bench_pool(mjb, qpos, H, H, min(B, len(qpos)), w, lp_threads=1)
            res[kind].append(row)
            print(f"RUN85 osmesa {kind} {H}x{H} B={row['B']} workers={w} fps {row['fps']} init {row['init_s']}s", flush=True)
        except Exception as e:
            res["errors"].append(f"{kind} {H}: {str(e)[:300]}"); print("RUN85 osmesa pool ERROR", e, flush=True)
        save()
    save()
    print("RUN85 osmesa DONE", round(time.time() - T0), "s", flush=True)
    return 0


def selftest():
    """Mac: stub GL (no context) through the spawn pool + single loop + json merge, with a tiny builtin scene."""
    import tempfile
    os.environ["VZ85_STUB_GL"] = "1"
    global _STUB
    _STUB = True
    tmp = tempfile.mkdtemp(prefix="vz85_os_")
    m, info = S.load_scene(tmp, force_builtin=True)
    q = S.make_qpos(m, 8, seed=3, nsteps=2)
    np.savez(os.path.join(tmp, "poses.npz"), qpos=q)
    row = bench_single(m, q, 32, 32, 4, min_time=0.05)
    prow = bench_pool(info["mjb"], q, 32, 32, 8, 2, lp_threads=1)
    out = os.path.join(tmp, "x.json")
    S.jmerge(out, "a", 1); R = S.jmerge(out, "b", dict(c=2))
    ok = row["frames"] >= 4 and prow["frames"] == 8 and R == dict(a=1, b=dict(c=2))
    print("SELFTEST85 osmesa single", row, "\nSELFTEST85 osmesa pool", prow)
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    print("SELFTEST85 OSMESA", "OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    op = sys.argv[1] if len(sys.argv) > 1 else ""
    a = sys.argv[2:]

    def opt(k, d=None):
        return a[a.index(k) + 1] if k in a else d
    if op == "cpu":
        sys.exit(main_cpu(a[0], opt("--scratch"), quick="--quick" in a, budget_s=float(opt("--budget-s", 420))))
    if op == "selftest":
        sys.exit(selftest())
    print(__doc__); sys.exit(2)
