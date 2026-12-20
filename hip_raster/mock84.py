"""TEST ONLY (Mac dry run, R84_MOCK=1): same interface as lib84 but CPU torch tensors and the numpy references instead
of the HIP library, so bench84.py's plumbing (shapes, keys, comparisons, JSON, report) runs without a GPU. Large calls
are zero-filled (plumbing only). Never used on the droplet."""
import numpy as np
import torch

import ref84 as R

BIG = 60000   # max V*H*W the mock actually renders


class Lib:
    def __init__(self, path):
        pass

    def info(self):
        return dict(name="MOCK", arch="none", cus=0, warp=64)

    def ptr_test(self, n=4096):
        return True


def alloc_out(V, H, W, tri=False, seg=True):
    o = dict(depth=torch.empty((V, H, W), dtype=torch.float32), rgba=torch.empty((V, H, W), dtype=torch.int32),
             seg=torch.empty((V, H, W), dtype=torch.int32))
    o["tri"] = torch.empty((V, H, W), dtype=torch.int32) if tri else None
    return o


def _env_tris(sc, e):
    sv = sc["verts"][e].numpy().reshape(-1, 3, 3)
    perm = sc["tri_id"][e].numpy()
    t = np.empty_like(sv); t[perm] = sv
    ob = np.empty(len(perm), np.int64); ob[perm] = sc["obj"][e].numpy()
    return t, ob


def _fill(sc, cams, view_env, H, W, out, fn):
    V = cams.shape[0]
    if V * H * W > BIG:
        out["depth"].zero_(); out["rgba"].zero_(); out["seg"].fill_(-1)
        if out["tri"] is not None:
            out["tri"].fill_(-1)
        return
    for v in range(V):
        t, ob = _env_tris(sc, int(view_env[v]))
        d, tr = fn(t, cams[v].numpy())
        out["depth"][v] = torch.from_numpy(d.astype(np.float32))
        out["seg"][v] = torch.from_numpy(np.where(tr >= 0, ob[np.maximum(tr, 0)], -1).astype(np.int32))
        out["rgba"][v] = 0
        if out["tri"] is not None:
            out["tri"][v] = torch.from_numpy(tr.astype(np.int32))


class Raster:
    def __init__(self, lib):
        self.st = dict(recs=0, entries=0, rec_cap=0, ent_cap=0)

    def prepare(self, sc, cams, view_env, H, W, zn=0.05, zf=100.0, tile=16, cull=1, chunk=1024, margin=1.25):
        self.st = dict(recs=cams.shape[0] * 10, entries=cams.shape[0] * 20, rec_cap=1, ent_cap=1)

    def run(self, sc, cams, view_env, H, W, out, zn=0.05, zf=100.0, tile=16, cull=1, fine=0, count_mode=0, profile=False):
        if count_mode:
            def fn(t, c):
                _, _, cnt = R.raster_ref(t, c, H, W, zn, zf, cull)
                return np.zeros((H, W)), cnt
            _fill(sc, cams, view_env, H, W, out, fn)
        else:
            _fill(sc, cams, view_env, H, W, out, lambda t, c: R.raster_ref(t, c, H, W, zn, zf, cull)[:2])
        return dict(setup=1.0, scan=0.1, bin=0.5, fine=2.0, total=3.6) if profile else None

    def check(self):
        return 0, dict(self.st)


def raycast(lib, sc, cams, view_env, H, W, out, lidar=0, elev=0.0, zn=0.05, zf=100.0, cull=1, chunk=65535):
    if lidar:
        _fill(sc, cams, view_env, H, W, out, lambda t, c: R.ray_ref(t, c, H, W, zn, zf, cull, lidar=True, elev=elev))
    else:   # raster mirror stands in for speed (same answers up to edge pixels)
        _fill(sc, cams, view_env, H, W, out, lambda t, c: R.raster_ref(t, c, H, W, zn, zf, cull)[:2])
