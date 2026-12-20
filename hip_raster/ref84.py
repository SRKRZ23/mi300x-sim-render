#!/usr/bin/env python3
"""Idea 84 numpy references (CPU, small sizes) + Mac selftest.

  ray_ref     float64 brute force: one ray per pixel center (or lidar direction) vs every triangle (Moller-Trumbore),
              first hit with t in [near, far]; t = camera z for pinhole rays (direction (u, v, 1)), range for lidar.
              Independent ground truth for BOTH GPU paths.
  raster_ref  mirror of the HIP rasterizer's math (float32 transform/clip/project in the same op order, 4-bit subpixel
              snap, exact int64 edge functions with the same tie rule, depth from the double plane): the GPU raster
              must match it pixel for pixel (up to exact-depth ties).
  bvh_trace   Python mirror of the HIP traversal loop (implicit heap BVH, ordered descent, re-test on pop).
  cluster_keep mirror of the cluster frustum test (must never drop a cluster that the reference sees).
usage: ref84.py selftest
"""
import math
import sys
import numpy as np

SUB, HALF = 16, 8
SNAPLIM = np.float32(16777216.0)


# ------------------------------------------------------------------------------------------ helpers
def cam_parts(cam):
    cam = np.asarray(cam, np.float32)
    return cam[:9].reshape(3, 3), cam[9:12], cam[12], cam[13], cam[14], cam[15]


def ray_dirs(cam, H, W, lidar=False, elev=0.0):
    """float64 camera-frame directions [H*W,3] in the GPU's order (row-major py, px)."""
    R, t, fx, fy, cx, cy = cam_parts(cam)
    py, px = np.mgrid[0:H, 0:W]
    px = px.reshape(-1).astype(np.float64); py = py.reshape(-1).astype(np.float64)
    if not lidar:
        return np.stack([(px + 0.5 - float(cx)) / float(fx), (py + 0.5 - float(cy)) / float(fy), np.ones_like(px)], -1)
    th = 2 * math.pi * (px + 0.5) / W
    ph = elev * ((py + 0.5) / H - 0.5) if H > 1 else np.zeros_like(px)
    return np.stack([np.cos(ph) * np.sin(th), -np.sin(ph), np.cos(ph) * np.cos(th)], -1)


def ray_ref(tris, cam, H, W, zn, zf, cull=False, lidar=False, elev=0.0, chunk=4096):
    """-> depth [H,W] f64 (0 = none), tri [H,W] i64 (-1). tris: world [T,3,3] f32."""
    R, t, *_ = cam_parts(cam)
    Rd, td = R.astype(np.float64), t.astype(np.float64)
    o = -Rd.T @ td
    d = ray_dirs(cam, H, W, lidar, elev) @ Rd          # world dirs = R^T r  (row vectors: r @ R)
    V = np.asarray(tris, np.float64)
    v0, e1, e2 = V[:, 0], V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]
    n = len(d)
    best = np.full(n, np.inf); bid = np.full(n, -1, np.int64)
    s = o[None, :] - v0                                  # [T,3]
    for a in range(0, len(V), chunk):
        b = min(len(V), a + chunk)
        E1, E2, S = e1[a:b], e2[a:b], s[a:b]
        for p0 in range(0, n, 2048):
            D = d[p0:p0 + 2048]                          # [P,3]
            q = np.cross(D[:, None, :], E2[None])        # [P,T,3]
            det = (E1[None] * q).sum(-1)
            ok = det > 0 if cull else det != 0
            inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
            u = (S[None] * q).sum(-1) * inv
            r = np.cross(S, E1)                          # [T,3]
            w = (D[:, None, :] * r[None]).sum(-1) * inv
            tt = (E2 * r).sum(-1)[None] * inv
            hit = ok & (u >= 0) & (u <= 1) & (w >= 0) & (u + w <= 1) & (tt >= zn) & (tt <= zf)
            tt = np.where(hit, tt, np.inf)
            j = tt.argmin(1)
            tm = tt[np.arange(len(D)), j]
            upd = tm < best[p0:p0 + 2048]
            best[p0:p0 + 2048] = np.where(upd, tm, best[p0:p0 + 2048])
            bid[p0:p0 + 2048] = np.where(upd, j + a, bid[p0:p0 + 2048])
    depth = np.where(bid >= 0, best, 0.0)
    return depth.reshape(H, W), bid.reshape(H, W)


def xform32(tris, cam):
    """float32 world->camera in the HIP op order ((r0*x + r1*y) + r2*z) + t (compiled with -ffp-contract=off)."""
    R, t, *_ = cam_parts(cam)
    w = np.asarray(tris, np.float32)
    x, y, z = w[..., 0], w[..., 1], w[..., 2]
    out = np.empty_like(w)
    for k in range(3):
        out[..., k] = ((R[k, 0] * x + R[k, 1] * y) + R[k, 2] * z) + t[k]
    return out


def snap(v):
    v = np.minimum(np.maximum(np.float32(v), -SNAPLIM), SNAPLIM)
    return int(np.rint(np.float32(v * np.float32(16.0))))


def is_tl(A, B):
    return A > 0 or (A == 0 and B < 0)


def setup_ref(X, cam, zn, zf, W, H, cull):
    """Mirror of setup_tri for one camera-space triangle X [3,3] f32 -> list of (xs[3], ys[3], bbox) + plane (n, d)."""
    R, t, fx, fy, cx, cy = cam_parts(cam)
    zn32 = np.float32(zn)
    inn = [bool(X[i, 2] >= zn32) for i in range(3)]
    if not any(inn) or all(X[i, 2] > np.float32(zf) for i in range(3)):
        return [], None
    Xd = X.astype(np.float64)
    n = np.cross(Xd[1] - Xd[0], Xd[2] - Xd[0])
    d = float(n @ Xd[0])
    if not abs(d) > 0 or (cull and d > 0):
        return [], None
    poly = []
    for i in range(3):
        j = (i + 1) % 3
        if inn[i]:
            poly.append(X[i].copy())
        if inn[i] != inn[j]:
            o, m = (j, i) if inn[i] else (i, j)
            s = np.float32((zn32 - X[o, 2]) / np.float32(X[m, 2] - X[o, 2]))
            p = np.array([X[o, 0] + s * np.float32(X[m, 0] - X[o, 0]), X[o, 1] + s * np.float32(X[m, 1] - X[o, 1]), zn32],
                         np.float32)
            poly.append(p)
    sx = [snap(np.float32(fx * np.float32(p[0] / p[2])) + cx) for p in poly]
    sy = [snap(np.float32(fy * np.float32(p[1] / p[2])) + cy) for p in poly]
    recs = []
    fans = [(0, 1, 2)] + ([(0, 2, 3)] if len(poly) == 4 else [])
    for a, b, c in fans:
        xs, ys = [sx[a], sx[b], sx[c]], [sy[a], sy[b], sy[c]]
        area = (xs[1] - xs[0]) * (ys[2] - ys[0]) - (xs[2] - xs[0]) * (ys[1] - ys[0])
        if area == 0:
            continue
        if area < 0:
            xs[1], xs[2] = xs[2], xs[1]; ys[1], ys[2] = ys[2], ys[1]
        bx0, bx1 = -((HALF - min(xs)) >> 4), (max(xs) - HALF) >> 4
        by0, by1 = -((HALF - min(ys)) >> 4), (max(ys) - HALF) >> 4
        bx0, by0, bx1, by1 = max(bx0, 0), max(by0, 0), min(bx1, W - 1), min(by1, H - 1)
        if bx0 > bx1 or by0 > by1:
            continue
        recs.append((xs, ys, (bx0, by0, bx1, by1)))
    return recs, (n, d)


def cover(xs, ys, bbox):
    """Exact coverage mask over the bbox (int64 edge functions + tie bias) -> (mask [h,w], px grid, py grid)."""
    bx0, by0, bx1, by1 = bbox
    py, px = np.mgrid[by0:by1 + 1, bx0:bx1 + 1].astype(np.int64)
    sx, sy = px * SUB + HALF, py * SUB + HALF
    m = np.ones(px.shape, bool)
    for k in range(3):
        i, j = k, (k + 1) % 3
        A, B = ys[i] - ys[j], xs[j] - xs[i]
        m &= A * (sx - xs[i]) + B * (sy - ys[i]) + (0 if is_tl(A, B) else -1) >= 0
    return m, px, py


def raster_ref(tris, cam, H, W, zn, zf, cull=False):
    """-> depth [H,W] f64, tri [H,W] i64, count [H,W] (coverage count, depth ignored)."""
    R, t, fx, fy, cx, cy = cam_parts(cam)
    X = xform32(tris, cam)
    biz = np.full((H, W), 1.0 / zf); bid = np.full((H, W), -1, np.int64); cnt = np.zeros((H, W), np.int64)
    planes = {}
    for ti in range(len(X)):
        recs, pl = setup_ref(X[ti], cam, zn, zf, W, H, cull)
        if not recs:
            continue
        n, d = pl
        planes[ti] = pl
        for xs, ys, bb in recs:
            m, px, py = cover(xs, ys, bb)
            if not m.any():
                continue
            cnt[py[m], px[m]] += 1
            u = (px[m] + 0.5 - float(cx)) / float(fx); v = (py[m] + 0.5 - float(cy)) / float(fy)
            iz = (n[0] * u + n[1] * v + n[2]) / d
            cur = biz[py[m], px[m]]
            upd = (iz > cur) | ((iz == cur) & (bid[py[m], px[m]] > ti))
            upd &= iz >= 1.0 / zf
            biz[py[m][upd], px[m][upd]] = iz[upd]
            bid[py[m][upd], px[m][upd]] = ti
    # final depth like resolve_px: double transform of the winner's world vertices, ray-plane intersection
    Xd = np.asarray(tris, np.float64) @ R.astype(np.float64).T + t.astype(np.float64)
    nd = np.cross(Xd[:, 1] - Xd[:, 0], Xd[:, 2] - Xd[:, 0])
    dd = (nd * Xd[:, 0]).sum(-1)
    py, px = np.mgrid[0:H, 0:W]
    u = (px + 0.5 - float(cx)) / float(fx); v = (py + 0.5 - float(cy)) / float(fy)
    b = np.maximum(bid, 0)
    nr = nd[b, 0] * u + nd[b, 1] * v + nd[b, 2]
    depth = np.where(bid >= 0, dd[b] / np.where(bid >= 0, nr, 1.0), 0.0)
    return depth, bid, cnt


def compare(dA, tA, dB, tB, tol=1e-3):
    """Stats between two depth/tri images (any shape). Depth errors on pixels where both hit the SAME triangle."""
    hA, hB = tA >= 0, tB >= 0
    same = hA & hB & (tA == tB)
    both = hA & hB
    dd = np.abs(dA.astype(np.float64) - dB.astype(np.float64))
    n = tA.size
    return dict(px=int(n), hits_a=int(hA.sum()), hits_b=int(hB.sum()), hit_mismatch=int((hA != hB).sum()),
                id_mismatch=int((tA != tB).sum()), id_mismatch_pct=round(100.0 * (tA != tB).sum() / n, 5),
                depth_mismatch=int(((hA != hB) | (both & (dd > tol))).sum()),
                depth_mismatch_pct=round(100.0 * ((hA != hB) | (both & (dd > tol))).sum() / n, 5),
                dmax_same=float(dd[same].max()) if same.any() else 0.0,
                dp999_both=float(np.quantile(dd[both], 0.999)) if both.any() else 0.0)


# ------------------------------------------------------------------------------------------ BVH / cluster mirrors
def box_hit(nodes, i, o, inv, t0, t1):
    lo, hi = nodes[i, 0:3], nodes[i, 4:7]
    if lo[0] > hi[0]:
        return False, 0.0
    a, b = (lo - o) * inv, (hi - o) * inv
    tn = max(np.minimum(a, b).max(), t0)
    tf = min(np.maximum(a, b).min(), t1)
    return tn <= tf * 1.000002, tn


def bvh_trace(sv, nodes, L, T, o, d, zn, zf, cull=False):
    """Mirror of k_raycast traversal (float64 here). sv [T,9] sorted tris. -> (t, sorted index) or (0, -1)."""
    d = np.where(np.abs(d) > 1e-20, d, np.copysign(1e-20, d))
    inv = 1.0 / d
    best, bid = zf, -1
    stk = []
    ok, _ = box_hit(nodes, 0, o, inv, zn, best)
    node = 0 if ok else -1
    while node >= 0:
        if node < L - 1:
            c0, c1 = 2 * node + 1, 2 * node + 2
            h0, t0 = box_hit(nodes, c0, o, inv, zn, best)
            h1, t1 = box_hit(nodes, c1, o, inv, zn, best)
            if h0 and h1:
                if t1 < t0:
                    c0, c1 = c1, c0
                stk.append(c1); node = c0; continue
            if h0:
                node = c0; continue
            if h1:
                node = c1; continue
        else:
            l = node - (L - 1)
            for i in range(l * 4, min(l * 4 + 4, T)):
                p = sv[i].astype(np.float64)
                v0, e1, e2 = p[0:3], p[3:6] - p[0:3], p[6:9] - p[0:3]
                q = np.cross(d, e2); det = e1 @ q
                if (cull and not det > 0) or (not cull and det == 0):
                    continue
                s = o - v0; u = (s @ q) / det
                if u < 0 or u > 1:
                    continue
                r = np.cross(s, e1); w = (d @ r) / det
                if w < 0 or u + w > 1:
                    continue
                tt = (e2 @ r) / det
                if tt >= zn and (tt < best or (tt == best and i < bid)):
                    best, bid = tt, i
        node = -1
        while stk:
            c = stk.pop()
            ok, _ = box_hit(nodes, c, o, inv, zn, best)
            if ok:
                node = c; break
    return (best, bid) if bid >= 0 else (0.0, -1)


def cluster_keep(cam, cb, zn, zf, W, H):
    R, t, fx, fy, cx, cy = [np.float64(x) if np.ndim(x) == 0 else np.asarray(x, np.float64) for x in cam_parts(cam)]
    g = 2.0
    planes = [((0, 0, 1), -zn), ((0, 0, -1), zf), ((fx, 0, cx + g), 0), ((-fx, 0, W + g - cx), 0),
              ((0, fy, cy + g), 0), ((0, -fy, H + g - cy), 0)]
    c, h = np.asarray(cb[0:3], np.float64), np.asarray(cb[4:7], np.float64)
    for n, off in planes:
        n = np.asarray(n, np.float64)
        w = R.T @ n
        ow = n @ t + off
        m = w @ c + ow + np.abs(w) @ h
        slack = 1e-5 * (np.abs(w).sum() * (np.abs(c).sum() + h.sum() + 10) + abs(ow))
        if m < -slack:
            return False
    return True


def tile_path_check(rng, n=4000, TILE=16):
    """The int32 wrapping per-pixel evaluation used by the fine kernels == exact int64 evaluation (incl. huge tris)."""
    M = 2**32
    bad = 0
    for it in range(n):
        scale = [40, 4000, 400000, 2**26][it % 4]
        xs = list(rng.integers(-scale, scale + 256 * 16, 3)); ys = list(rng.integers(-scale, scale + 256 * 16, 3))
        area = (xs[1] - xs[0]) * (ys[2] - ys[0]) - (xs[2] - xs[0]) * (ys[1] - ys[0])
        if area == 0:
            continue
        if area < 0:
            xs[1], xs[2] = xs[2], xs[1]; ys[1], ys[2] = ys[2], ys[1]
        ox, oy = int(rng.integers(0, 40)) * TILE, int(rng.integers(0, 30)) * TILE
        ly, lx = np.mgrid[0:TILE, 0:TILE].astype(np.int64)
        exact = np.ones((TILE, TILE), bool); fast = np.ones((TILE, TILE), bool)
        flag, slow = 0, False
        span = (TILE - 1) * SUB
        for k in range(3):
            i, j = k, (k + 1) % 3
            A, B = ys[i] - ys[j], xs[j] - xs[i]
            bias = 0 if is_tl(A, B) else -1
            E0 = A * (ox * SUB + HALF - xs[i]) + B * (oy * SUB + HALF - ys[i]) + bias
            Ef = E0 + A * SUB * lx + B * SUB * ly
            exact &= Ef >= 0
            emax = E0 + max(A * span, 0) + max(B * span, 0); emin = E0 + min(A * span, 0) + min(B * span, 0)
            if emax < 0:
                flag = 1
            if emin >= 0:
                continue
            if emin < -2147483647 or emax > 2147483647:
                slow = True
            a, b, e = (A * SUB) % M, (B * SUB) % M, E0 % M
            v = (e + a * lx + b * ly) % M
            v = np.where(v >= 2**31, v - M, v)
            fast &= v >= 0
        if flag == 1:
            got = np.zeros_like(exact)
        elif slow:
            got = exact
        else:
            got = fast
        bad += int((got != exact).sum())
    return bad


# ------------------------------------------------------------------------------------------ selftest
def selftest():
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import scene84 as S
    rng = np.random.default_rng(84)
    out = []
    zn, zf = 0.05, 100.0
    # 1. kill scene 32x32: raster mirror vs float64 rays
    t, cam, cull = S.edge_scene("kill", 32, 32)
    dr, tr, _ = raster_ref(t, cam, 32, 32, zn, zf, cull)
    dy, ty = ray_ref(t, cam, 32, 32, zn, zf, cull)
    c = compare(dr, tr, dy, ty)
    out.append(("kill32 raster_ref vs ray_ref", c))
    assert c["dmax_same"] < 1e-9 and c["id_mismatch"] <= 0.03 * 1024 and c["hits_a"] > 100, c
    # 2. edge cases at 48x64
    H, W = 48, 64
    for name in ["tri1", "cube", "inside_cube", "behind", "near_cross1", "near_cross2", "near_slice", "degenerate",
                 "quad", "tiny", "overlap"]:
        t, cam, cull = S.edge_scene(name, H, W)
        dr, tr, _ = raster_ref(t, cam, H, W, zn, zf, cull)
        dy, ty = ray_ref(t, cam, H, W, zn, zf, cull)
        c = compare(dr, tr, dy, ty)
        out.append((f"edge {name}", c))
        assert c["dmax_same"] < 1e-8, (name, c)
        if name == "behind":
            assert c["hits_a"] == 0 and c["hits_b"] == 0, c
        if name == "degenerate":
            assert set(np.unique(tr)) <= {-1, 3} and set(np.unique(ty)) <= {-1, 3}, c
        lim = 0.08 if name == "tiny" else 0.03
        assert c["id_mismatch"] <= max(4, lim * H * W), (name, c)
    # 3. watertight sheet + fan (coverage counts)
    for name in ("grid", "fan"):
        t, cam, cull = S.edge_scene(name, 40, 56)
        _, _, cnt = raster_ref(t, cam, 40, 56, zn, zf, cull)
        if name == "grid":
            assert cnt.min() == 1 and cnt.max() == 1, (cnt.min(), cnt.max())
        else:
            assert cnt.max() == 1 and cnt[20, 28] == 1, (cnt.max(), cnt[20, 28])
        out.append((f"watertight {name}", dict(min=int(cnt.min()), max=int(cnt.max()))))
    # 4. int32 tile path == int64
    bad = tile_path_check(rng, 2000)
    out.append(("tile int32 path mismatches", bad))
    assert bad == 0
    # 5. procedural scene (83 semantics), torch on CPU: accel build, cluster culling, BVH traversal mirror
    import torch
    sc = S.make_batch(torch, 2, 1500, 1, "cpu", seed=3)
    assert sc["T"] == sc["meta"]["T"]
    H, W = 24, 32
    cams = S.cams_for(sc["cp"], H, W)
    for e in range(2):
        tw = S.env_world_tris(sc, e)
        sv = sc["verts"][e].numpy(); perm = sc["tri_id"][e].numpy()
        assert np.array_equal(sv.reshape(-1, 3, 3), tw[perm])
        assert np.abs(tw - S.env_world_tris64(sc, e)).max() < 1e-5, "torch posing != float64 posing"
        nodes = sc["nodes"][e].numpy(); L, T = sc["L"], sc["T"]
        for i in range(L - 1):   # parent box contains children
            for ch in (2 * i + 1, 2 * i + 2):
                if nodes[ch, 0] <= nodes[ch, 4]:
                    assert (nodes[i, 0:3] <= nodes[ch, 0:3]).all() and (nodes[i, 4:7] >= nodes[ch, 4:7]).all()
        dy, ty = ray_ref(tw, cams[e], H, W, zn, zf, True)
        dr, tr, _ = raster_ref(tw, cams[e], H, W, zn, zf, True)
        c = compare(dr, tr, dy, ty)
        out.append((f"proc env{e} T={T} raster_ref vs ray_ref", c))
        assert c["dmax_same"] < 1e-5 and c["id_mismatch"] <= 0.05 * H * W, c  # float32 R not exactly orthonormal
        # cluster culling must keep every cluster that holds a visible triangle
        inv = np.empty(T, np.int64); inv[perm] = np.arange(T)
        vis = set(int(inv[x]) // 64 for x in np.unique(ty[ty >= 0]))
        clus = sc["clus"][e].numpy()
        kept = {k for k in range(sc["NCL"]) if cluster_keep(cams[e], clus[k], zn, zf, W, H)}
        assert vis <= kept, (vis - kept)
        out.append((f"proc env{e} clusters kept/total/visible", (len(kept), sc["NCL"], len(vis))))
        # BVH traversal mirror vs brute force on 120 random pixels
        R, tt = cams[e][:9].reshape(3, 3).astype(np.float64), cams[e][9:12].astype(np.float64)
        o = -R.T @ tt
        dirs = ray_dirs(cams[e], H, W)
        idx = rng.choice(H * W, 120, replace=False)
        nb = 0
        for p in idx:
            tb, ib = bvh_trace(sv, nodes, L, T, o, dirs[p] @ R, zn, zf, True)
            ok = (ib < 0 and ty.flat[p] < 0) or (ib >= 0 and perm[ib] == ty.flat[p] and abs(tb - dy.flat[p]) < 1e-9)
            nb += not ok
        out.append((f"proc env{e} bvh_trace mismatches /120", nb))
        assert nb <= 2, nb
    # 6. lidar: brute force vs BVH mirror, 1 x 128 scan
    e = 0
    tw = S.env_world_tris(sc, e); sv = sc["verts"][e].numpy(); perm = sc["tri_id"][e].numpy()
    dl, tl = ray_ref(tw, cams[e], 1, 128, zn, zf, True, lidar=True)
    R, tt = cams[e][:9].reshape(3, 3).astype(np.float64), cams[e][9:12].astype(np.float64)
    o = -R.T @ tt
    dirs = ray_dirs(cams[e], 1, 128, lidar=True)
    nb = sum(1 for p in range(128) if (lambda r: (r[1] < 0) != (tl.flat[p] < 0) or (r[1] >= 0 and perm[r[1]] != tl.flat[p]))(
        bvh_trace(sv, sc["nodes"][e].numpy(), sc["L"], sc["T"], o, dirs[p] @ R, zn, zf, True)))
    out.append(("lidar 1x128 bvh vs brute mismatches", nb))
    assert nb <= 1 and (tl >= 0).sum() > 100
    for k, v in out:
        print(f"  {k}: {v}")
    print("SELFTEST REF84 OK")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        print(__doc__)
