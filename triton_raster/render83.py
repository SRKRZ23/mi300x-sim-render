#!/usr/bin/env python3
"""Idea 83: a batched RGB-D triangle rasterizer written purely in GPU compute (Triton, torch fallback), for AMD
Instinct MI300X (CDNA3, no graphics fixed-function hardware). Kill-test for "build our own AMD-native sim renderer". Outputs per frame: depth (f32 m), RGB (u8), segmentation
(i32 instance id, -1 = background), all torch tensors left on the GPU (no host copy).

usage:
  render83.py selftest [duck.glb]          Mac/CPU: numpy reference vs torch fallback at tiny sizes (no GPU, no Triton)
  render83.py kill <out.json>              GPU: Triton compiles on gfx942, 1-triangle + cube match the CPU reference
  render83.py run <out.json> [--quick] [--glb PATH] [--pyr-dir DIR] [--budget-s S]
  render83.py pyr <in.npz> <out.npz>       internal: optional Mesa/pyrender depth reference (separate process)
  render83.py glbinfo <file.glb>           parse a GLB and print triangle count / bounds
  render83.py fetchglb <out.glb>           download the Khronos glTF sample Duck (URL + sha256 verified 2026-12-19)

Conventions: world z-up; OpenCV camera (x right, y down, z forward); world-to-camera extrinsics Rt [3x4]; intrinsics
(fx, fy, cx, cy); pixel (i, j) has its center at (i + 0.5, j + 0.5). Depth = camera z in meters, 0 = no hit.
Pipeline per frame: transform -> near-plane clip (z >= NEAR, up to 2 triangles out per triangle) -> project ->
back-face cull + degenerate reject -> pack -> rasterize (64-bit atomic min of (depth bits << 32 | triangle id), or a
two-pass 32-bit variant) -> resolve (perspective-correct attribute interpolation, procedural checker texture).
Coverage uses 2D edge functions evaluated with a canonical vertex order per edge (shared edges are watertight).
Depth uses the camera-space plane equation 1/z = r . n / (n . v0), n = (v1-v0) x (v2-v0), r = ((x-cx)/fx,
(y-cy)/fy, 1); attributes use 3D barycentrics of the hit point P = z r relative to v0 (b1 = (P-v0).U,
b2 = (P-v0).V). Both are perspective-correct and, unlike screen-space edge-function interpolation, stay well
conditioned when a near-clipped vertex projects far off-screen or a triangle is small and distant.
"""
import json, math, os, struct, sys, time, traceback
import numpy as np
import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:  # Mac / CPU: torch fallback only
    HAVE_TRITON = False

NEAR = 0.05
PACK = 32          # raster pack: 0-14 screen edges (ax,ay,dx,dy,s)x3, 15-17 1/z plane Q, 18-19 cx,cy,
                   # 20-23 bbox ix0,ix1,iy0,iy1, 24 instance id, 25-31 pad
APACK = 32         # resolve pack: 0-14 attrs (3 vertices x 5), 15-17 v0, 18-20 U, 21-23 V, 24-25 1/fx,1/fy, pad
NATTR = 5          # r, g, b, u, v
INF64 = 0x7FFFFFFFFFFFFFFF
ZEMPTY = 0x7FFFFFFF
AREA_EPS = 1e-8
LIGHT = np.array([0.3, 0.5, 0.8]) / np.linalg.norm([0.3, 0.5, 0.8])
PRICE_H = 1.99                 # $/h for one MI300X (DigitalOcean droplet list price used across this bundle)
MAX_TRIS_CALL = 1 << 28        # sweep caps per render call (scene generation + outputs must fit in 192 GB)
MAX_PX_CALL = 1 << 31
GLB_URL = "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/Duck/glTF-Binary/Duck.glb"
GLB_SHA256 = "65bf938f54d6073e619e76e007820bbf980cdc3dc0daec0d94830ffc4ae54ab5"   # 120,484 bytes, 4,212 triangles
DEFAULT_CFG = dict(small="lanes", block=64, maxp=64, nw_small=1, maxt=1, th=8, tw=8,
                   bth=16, btw=16, nsplit=16, nw_big=4)


# ----------------------------------------------------------------------------------------------- geometry (numpy)
def orient(tris, center, outward=True):
    """Flip winding so the cross-product normal points away from (outward) or toward (inward) `center`."""
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    d = ((tris.mean(1) - np.asarray(center, float)) * n).sum(-1)
    flip = d < 0 if outward else d > 0
    out = tris.copy()
    out[flip, 1], out[flip, 2] = tris[flip, 2], tris[flip, 1]
    return out


def box_tris(hx, hy, hz, c=(0.0, 0.0, 0.0), outward=True):
    c = np.asarray(c, float)
    P = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) + c
    faces = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    tris = []
    for a, b, cc, d in faces:
        tris += [[P[a], P[b], P[cc]], [P[a], P[cc], P[d]]]
    return orient(np.array(tris), c, outward)


def capsule_tris(r, h, nseg, nring):
    """Capsule (cylinder + 2 hemispheres) standing on z=0.005; pole quads give exactly-degenerate triangles."""
    hh = max(h / 2 - r, 0.0)
    prof = []
    for k in range(nring + 1):
        th = -math.pi / 2 + (math.pi / 2) * k / nring
        prof.append((0.0 if k == 0 else r * math.cos(th), -hh + r * math.sin(th)))
    for k in range(nring + 1):
        th = (math.pi / 2) * k / nring
        prof.append((0.0 if k == nring else r * math.cos(th), hh + r * math.sin(th)))
    ang = 2 * math.pi * np.arange(nseg) / nseg
    V = np.array([[[pr * math.cos(a), pr * math.sin(a), pz] for a in ang] for pr, pz in prof])
    tris = []
    for i in range(len(prof) - 1):
        for j in range(nseg):
            j1 = (j + 1) % nseg
            q = (V[i, j], V[i, j1], V[i + 1, j1], V[i + 1, j])
            tris += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
    tris = orient(np.array(tris), (0, 0, 0), True)
    tris[..., 2] += h / 2 + 0.005
    return tris


def shade_attrs(tris, base, uv=None, jitter=0.08):
    """Per-vertex attrs [T,3,5]: base color x fake directional light x small per-vertex variation; uv default 0.25."""
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.where(ln > 0, n / np.maximum(ln, 1e-30), 0.0)
    lam = 0.55 + 0.45 * np.abs(n @ LIGHT)                                       # [T]
    var = 1.0 + jitter * np.sin(5 * tris[..., 0] + 3 * tris[..., 1] + 7 * tris[..., 2])  # [T,3]
    rgb = np.clip(np.asarray(base, float)[None, None, :] * lam[:, None, None] * var[..., None], 0, 1)
    A = np.zeros(tris.shape[:2] + (NATTR,))
    A[..., :3] = rgb
    A[..., 3:] = 0.25 if uv is None else uv
    return A


def room_tris():
    tris = box_tris(4.0, 4.0, 1.5, c=(0, 0, 1.5), outward=False)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ax = np.abs(n).argmax(-1)
    uv = np.zeros(tris.shape[:2] + (2,))
    for i in range(len(tris)):
        p = tris[i]
        if ax[i] == 2:
            uv[i] = p[:, [0, 1]] / 0.5
        elif ax[i] == 0:
            uv[i] = p[:, [1, 2]] / 0.5
        else:
            uv[i] = p[:, [0, 2]] / 0.5
    base = np.where((ax == 2)[:, None] & (tris[:, 0, 2] < 0.1)[:, None], [0.75, 0.7, 0.6],
                    np.where((ax == 2)[:, None], [0.95, 0.95, 0.95], [0.82, 0.84, 0.9]))
    A = np.concatenate([shade_attrs(tris[i:i + 1], base[i], uv[i:i + 1], jitter=0.0) for i in range(len(tris))])
    return tris, A


def robot_tris():
    parts = [((0.5, 0.2, 0.125), (0, 0, 0.55), (0.95, 0.75, 0.1)), ((0.1, 0.125, 0.075), (0.55, 0, 0.62), (0.2, 0.2, 0.2))]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(((0.04, 0.04, 0.225), (0.4 * sx, 0.15 * sy, 0.23), (0.15, 0.15, 0.15)))
    T, A = [], []
    for h, c, col in parts:
        t = box_tris(*h, c=c)
        T.append(t); A.append(shade_attrs(t, col))
    return np.concatenate(T), np.concatenate(A)


def parse_glb(path):
    """Minimal GLB reader: mesh primitives (mode 4), POSITION + indices, node TRS/matrix transforms. Returns [T,3,3]."""
    data = open(path, "rb").read()
    magic, _ver, length = struct.unpack_from("<4sII", data, 0)
    assert magic == b"glTF", "not a GLB"
    off, js, binc = 12, None, b""
    while off < length:
        clen, ctype = struct.unpack_from("<II", data, off)
        chunk = data[off + 8: off + 8 + clen]
        if ctype == 0x4E4F534A:
            js = json.loads(chunk.decode("utf-8"))
        elif ctype == 0x004E4942:
            binc = chunk
        off += 8 + clen
    CT = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
    NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def acc(i):
        a = js["accessors"][i]
        bv = js["bufferViews"][a["bufferView"]]
        dt = np.dtype(CT[a["componentType"]]); nc = NC[a["type"]]; cnt = a["count"]
        o = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        st = bv.get("byteStride") or dt.itemsize * nc
        raw = np.frombuffer(binc, np.uint8, count=st * (cnt - 1) + dt.itemsize * nc, offset=o)
        arr = np.lib.stride_tricks.as_strided(raw, shape=(cnt, nc * dt.itemsize), strides=(st, 1)).copy()
        return arr.view(dt).reshape(cnt, nc)

    def local(nd):
        if "matrix" in nd:
            return np.array(nd["matrix"], float).reshape(4, 4).T
        M = np.eye(4)
        if "scale" in nd:
            M = np.diag(list(nd["scale"]) + [1.0]) @ M
        if "rotation" in nd:
            x, y, z, w = nd["rotation"]
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            R4 = np.eye(4); R4[:3, :3] = R; M = R4 @ M
        if "translation" in nd:
            T4 = np.eye(4); T4[:3, 3] = nd["translation"]; M = T4 @ M
        return M

    out = []

    def walk(ni, parent):
        nd = js["nodes"][ni]
        M = parent @ local(nd)
        if "mesh" in nd:
            for pr in js["meshes"][nd["mesh"]]["primitives"]:
                if pr.get("mode", 4) != 4:
                    continue
                pos = acc(pr["attributes"]["POSITION"]).astype(np.float64)
                idx = acc(pr["indices"]).reshape(-1).astype(np.int64) if "indices" in pr else np.arange(len(pos))
                p = pos @ M[:3, :3].T + M[:3, 3]
                t = p[idx.reshape(-1, 3)]
                if np.linalg.det(M[:3, :3]) < 0:
                    t = t[:, [0, 2, 1]]
                out.append(t)
        for c in nd.get("children", []):
            walk(c, M)

    scene = js.get("scenes", [{"nodes": list(range(len(js.get("nodes", []))))}])[js.get("scene", 0)]
    for ni in scene["nodes"]:
        walk(ni, np.eye(4))
    tris = np.concatenate(out)
    # glTF is y-up (front faces CCW) -> z-up: (x, y, z) -> (x, -z, y), a proper rotation (winding kept)
    tris = np.stack([tris[..., 0], -tris[..., 2], tris[..., 1]], -1)
    return tris


def normalize_obj(tris, height=0.45):
    lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
    s = height / max(hi[2] - lo[2], 1e-9)
    t = (tris - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])) * s
    t[..., 2] += 0.005
    return t


# ------------------------------------------------------------------------------------------ scenes + cameras
def look_rt(eye, fwd):
    """World-to-camera [..,3,4] for OpenCV camera at eye looking along fwd (world z-up)."""
    fwd = fwd / fwd.norm(dim=-1, keepdim=True)
    up = torch.zeros_like(fwd); up[..., 2] = 1.0
    right = torch.cross(fwd, up, dim=-1); right = right / right.norm(dim=-1, keepdim=True)
    down = torch.cross(fwd, right, dim=-1)
    R = torch.stack([right, down, fwd], -2)
    t = -(R @ eye[..., None])[..., 0]
    return torch.cat([R, t[..., None]], -1)


def make_scene(B, T_target, C, H, W, seed=0, device="cpu", extra=None, look_at_obj=None):
    """Procedural rooms (room + Spot-like robot + 3 person capsules + 8 obstacle boxes [+ extra mesh]).
    Same template in every env, per-env random rigid poses and per-env cameras. verts [B,T,3,3] f32, attrs [T,3,5]."""
    rng = np.random.default_rng(seed)
    objs = []                                       # (tris, attrs)
    objs.append(room_tris())
    objs.append(robot_tris())
    fixed = sum(len(o[0]) for o in objs) + 8 * 12 + (len(extra[0]) if extra is not None else 0)
    per = max((T_target - fixed) / 3, 24)
    nring = max(2, int(round(math.sqrt(per / 8))))
    nseg = max(4, int(round(per / (2 * (2 * nring + 1)))))
    for k in range(3):
        t = capsule_tris(0.22, 1.75, nseg, nring)
        objs.append((t, shade_attrs(t, [(0.8, 0.3, 0.3), (0.3, 0.6, 0.85), (0.4, 0.75, 0.4)][k])))
    for k in range(8):
        h = rng.uniform([0.15, 0.15, 0.2], [0.6, 0.6, 0.6])
        t = box_tris(*h, c=(0, 0, h[2] + 0.005))
        objs.append((t, shade_attrs(t, rng.uniform(0.2, 0.95, 3))))
    if extra is not None:
        objs.append(extra)
    tris = np.concatenate([o[0] for o in objs]).astype(np.float32)
    attrs = np.concatenate([o[1] for o in objs]).astype(np.float32)
    oid = np.concatenate([np.full(len(o[0]), i) for i, o in enumerate(objs)])
    K_obj = len(objs)
    g = torch.Generator().manual_seed(seed)
    yaw = torch.rand(B, K_obj, generator=g) * 2 * math.pi
    tr = torch.zeros(B, K_obj, 3)
    tr[:, :, :2] = torch.rand(B, K_obj, 2, generator=g) * 6 - 3
    yaw[:, 0] = 0; tr[:, 0] = 0                     # room is static
    c, s = torch.cos(yaw), torch.sin(yaw)
    Rz = torch.zeros(B, K_obj, 3, 3)
    Rz[..., 0, 0] = c; Rz[..., 0, 1] = -s; Rz[..., 1, 0] = s; Rz[..., 1, 1] = c; Rz[..., 2, 2] = 1
    tmpl = torch.from_numpy(tris).to(device)
    oidt = torch.from_numpy(oid).to(device)
    Rz, tr = Rz.to(device), tr.to(device)
    verts = torch.einsum("btij,tvj->btvi", Rz[:, oidt], tmpl) + tr[:, oidt][:, :, None, :]
    # cameras
    if look_at_obj is None:
        eye = torch.cat([torch.rand(B, C, 2, generator=g) * 6.4 - 3.2, torch.rand(B, C, 1, generator=g) * 1.4 + 0.4], -1)
        yw = torch.rand(B, C, generator=g) * 2 * math.pi
        pt = (torch.rand(B, C, generator=g) * 45 - 35) * math.pi / 180
        fwd = torch.stack([torch.cos(pt) * torch.cos(yw), torch.cos(pt) * torch.sin(yw), torch.sin(pt)], -1)
    else:
        ctr = tr[:, look_at_obj].cpu()[:, None, :].expand(B, C, 3).clone(); ctr[..., 2] = 0.2
        a = torch.rand(B, C, generator=g) * 2 * math.pi
        dist = torch.rand(B, C, generator=g) * 0.8 + 0.7
        eye = ctr + torch.stack([dist * torch.cos(a), dist * torch.sin(a), torch.rand(B, C, generator=g) * 0.5 + 0.3], -1)
        fwd = ctr - eye
    Rt = look_rt(eye.double(), fwd.double()).float()
    hfov = (torch.rand(B, C, generator=g) * 30 + 60) * math.pi / 180
    fx = (W / 2) / torch.tan(hfov / 2)
    K = torch.stack([fx, fx, W / 2 + torch.rand(B, C, generator=g) * 4 - 2, H / 2 + torch.rand(B, C, generator=g) * 4 - 2], -1)
    return dict(verts=verts.float().contiguous(), attrs=torch.from_numpy(attrs).to(device), K=K.to(device),
                Rt=Rt.to(device), oid=torch.from_numpy(oid.astype(np.int32)).to(device), T=len(tris), nring=nring,
                nseg=nseg)


def edge_scene(name, H, W, device="cpu"):
    """Unit scenes in camera space (identity extrinsics). Returns the same dict layout as make_scene (B=1, C=1)."""
    rng = np.random.default_rng(83)
    cull = True
    origin = (0, 0, 0)
    if name == "tri1":
        t = orient(np.array([[[-0.37, -0.29, 2.1], [0.41, -0.23, 2.4], [0.05, 0.33, 1.9]]]), origin, False)
    elif name in ("cube", "cube_nocull"):
        a, b = math.radians(25), math.radians(30)
        Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
        Rz = np.array([[math.cos(b), -math.sin(b), 0], [math.sin(b), math.cos(b), 0], [0, 0, 1]])
        t = box_tris(0.6, 0.6, 0.6) @ (Rz @ Rx).T + np.array([0.1, -0.05, 3.2])
        cull = name == "cube"
    elif name in ("inside_cube", "inside_cube_nocull"):
        t = box_tris(2.0, 2.0, 2.0)
        cull = name == "inside_cube"
    elif name == "behind":
        t = np.array([[[-0.5, -0.5, -1.0], [0.5, -0.5, -1.2], [0.0, 0.5, -0.8]],
                      [[-0.2, 0.1, -0.01], [0.3, 0.2, -0.02], [0.1, -0.3, -0.03]]])
        cull = False
    elif name == "near_cross1":
        t = np.array([[[0.2, 0.1, 1.5], [-1.5, -0.8, -0.7], [1.3, -1.1, -0.4]]]); cull = False
    elif name == "near_cross2":
        t = np.array([[[-0.8, 0.4, 1.2], [0.9, 0.5, 2.0], [0.1, -0.9, -0.6]]]); cull = False
    elif name == "near_slice":
        t = np.array([[[-0.1, -0.1, 0.03], [0.2, -0.05, 0.5], [-0.05, 0.15, 0.4]]]); cull = False
    elif name == "degenerate":
        t = np.array([[[-0.5, 0.0, 2.0], [0.0, 0.0, 2.0], [0.5, 0.0, 2.0]],
                      [[0.1, 0.1, 2.0], [0.1, 0.1, 2.0], [0.3, 0.2, 2.0]],
                      [[0.2, 0.2, 2.0], [0.2, 0.2, 2.0], [0.2, 0.2, 2.0]],
                      [[-0.3, -0.3, 2.2], [0.25, -0.2, 2.0], [-0.1, 0.3, 2.1]]])
        cull = False
    elif name == "quad":
        p = [[-0.5, -0.4, 2.5], [0.6, -0.4, 2.5], [0.6, 0.5, 2.5], [-0.5, 0.5, 2.5]]
        t = orient(np.array([[p[0], p[1], p[2]], [p[0], p[2], p[3]]]), origin, False)
    elif name == "tiny":
        c = np.stack([rng.uniform(-0.5, 0.5, 300), rng.uniform(-0.4, 0.4, 300), rng.uniform(1, 5, 300)], -1)
        t = c[:, None, :] + rng.uniform(-1, 1, (300, 3, 3)) * rng.uniform(0.002, 0.02, (300, 1, 1))
        cull = False
    elif name == "overlap":
        c = np.stack([rng.uniform(-0.6, 0.6, 40), rng.uniform(-0.5, 0.5, 40), rng.uniform(1, 6, 40)], -1)
        t = c[:, None, :] + rng.uniform(-0.8, 0.8, (40, 3, 3)); t[..., 2] = np.maximum(t[..., 2], 0.3)
        cull = False
    else:
        raise ValueError(name)
    A = np.zeros(t.shape[:2] + (NATTR,))
    A[..., :3] = rng.uniform(0.1, 0.95, t.shape[:2] + (3,))
    A[..., 3:] = rng.uniform(0, 3, t.shape[:2] + (2,))
    K = torch.tensor([[[0.8 * W, 0.8 * W, W / 2 + 0.37, H / 2 - 0.21]]])
    Rt = torch.cat([torch.eye(3), torch.zeros(3, 1)], -1)[None, None]
    return dict(verts=torch.from_numpy(t).float()[None].to(device), attrs=torch.from_numpy(A).float().to(device),
                K=K.to(device), Rt=Rt.to(device), oid=torch.arange(len(t), dtype=torch.int32, device=device),
                T=len(t), cull=cull, name=name)


EDGE_CASES = ["tri1", "cube", "cube_nocull", "inside_cube", "inside_cube_nocull", "behind", "near_cross1",
              "near_cross2", "near_slice", "degenerate", "quad", "tiny", "overlap"]


# ------------------------------------------------------------------------------------------ torch setup (shared)
def setup(verts, attrs, K, Rt, H, W, near=NEAR, cull=True, oid=None):
    """verts [B,T,3,3] world, attrs [T,3,A], K [B,C,4], Rt [B,C,3,4], oid [T] int (instance id per triangle)
    -> tri [N,2T,PACK] (slot 22 = instance id as float, exact below 2^24), att [N,2T,APACK] (N=B*C)."""
    B, T = verts.shape[:2]; C = K.shape[1]; N = B * C; A = attrs.shape[-1]
    dev, dt = verts.device, verts.dtype
    R = Rt[..., :3]; tr = Rt[..., 3]
    v = (torch.einsum("bcjk,btvk->bctvj", R, verts) + tr[:, :, None, None, :]).reshape(N, T, 3, 3)
    z = v[..., 2]
    inside = z >= near
    nin = inside.sum(-1)
    s_in = torch.argmax(inside.to(torch.int32), -1)
    s_out = torch.argmax((~inside).to(torch.int32), -1)
    s = torch.where(nin == 1, s_in, torch.where(nin == 2, s_out, torch.zeros_like(s_in)))
    eye3 = torch.eye(3, device=dev, dtype=dt)
    eA, eB, eC = eye3[s], eye3[(s + 1) % 3], eye3[(s + 2) % 3]            # rotation keeps the winding
    zA, zB, zC = (eA * z).sum(-1), (eB * z).sum(-1), (eC * z).sum(-1)

    def _t(za, zb):
        d = zb - za
        d = torch.where(d.abs() < 1e-30, torch.ones_like(d), d)
        return ((near - za) / d).clamp(0, 1)[..., None]
    tab, tac = _t(zA, zB), _t(zA, zC)
    wAB = (1 - tab) * eA + tab * eB
    wAC = (1 - tac) * eA + tac * eC
    one, two = (nin == 1)[..., None], (nin == 2)[..., None]
    t1 = torch.stack([torch.where(two, wAB, eA), torch.where(one, wAB, eB), torch.where(one, wAC, eC)], -2)
    t2 = torch.stack([wAB, eC, wAC], -2)
    Wt = torch.stack([t1, t2], 2)                                          # [N,T,2,3out,3orig]
    valid = torch.stack([nin >= 1, nin == 2], -1)                          # [N,T,2]
    P = (Wt[..., 0, None] * v[:, :, None, None, 0, :] + Wt[..., 1, None] * v[:, :, None, None, 1, :]
         + Wt[..., 2, None] * v[:, :, None, None, 2, :])
    At = (Wt[..., 0, None] * attrs[None, :, None, None, 0, :] + Wt[..., 1, None] * attrs[None, :, None, None, 1, :]
          + Wt[..., 2, None] * attrs[None, :, None, None, 2, :])
    P = torch.where(valid[..., None, None], P, P.new_tensor([0.0, 0.0, 1.0]))
    iz = 1.0 / P[..., 2]
    fx, fy, cx, cy = [K[..., i].reshape(N, 1, 1, 1) for i in range(4)]
    u = fx * P[..., 0] * iz + cx
    vv = fy * P[..., 1] * iz + cy                                          # [N,T,2,3]
    u0, u1, u2 = u.unbind(-1); v0, v1, v2 = vv.unbind(-1)
    area = (u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0)
    ok = valid & (area.abs() > AREA_EPS)
    if cull:
        ok = ok & (area < 0)                                               # front face <=> area < 0 (y-down image)
    sg = torch.where(area < 0, -1.0, 1.0).to(dt)
    cols = []
    for i, j in ((1, 2), (2, 0), (0, 1)):
        ax, ay, bx, by = u[..., i], vv[..., i], u[..., j], vv[..., j]
        sw = (ax > bx) | ((ax == bx) & (ay > by))
        Ax, Ay = torch.where(sw, bx, ax), torch.where(sw, by, ay)
        Bx, By = torch.where(sw, ax, bx), torch.where(sw, ay, by)
        cols += [Ax, Ay, Bx - Ax, By - Ay, torch.where(sw, -sg, sg)]
    p0 = P[..., 0, :]
    e1, e2 = P[..., 1, :] - p0, P[..., 2, :] - p0
    n = torch.cross(e1, e2, dim=-1)
    det = (n * p0).sum(-1)
    nn = (n * n).sum(-1)
    ok = ok & (det.abs() > 1e-30) & (nn > 1e-30)
    dsafe = torch.where(ok, det, torch.ones_like(det)); nsafe = torch.where(ok, nn, torch.ones_like(nn))
    ifx, ify = 1.0 / fx[..., 0], 1.0 / fy[..., 0]                         # [N,1,1]
    cols += [n[..., 0] * ifx / dsafe, n[..., 1] * ify / dsafe, n[..., 2] / dsafe]
    zero_ = torch.zeros_like(area)
    cols += [cx[..., 0] + zero_, cy[..., 0] + zero_]
    ix0 = torch.ceil(u.amin(-1) - 0.5).clamp(0, W); ix1 = torch.floor(u.amax(-1) - 0.5).clamp(-1, W - 1)
    iy0 = torch.ceil(vv.amin(-1) - 0.5).clamp(0, H); iy1 = torch.floor(vv.amax(-1) - 0.5).clamp(-1, H - 1)
    one_ = torch.ones_like(ix0)
    oidf = zero_ if oid is None else oid.to(dt)[None, :, None].expand_as(ix0)
    cols += [torch.where(ok, ix0, one_), torch.where(ok, ix1, zero_), torch.where(ok, iy0, one_),
             torch.where(ok, iy1, zero_), oidf]
    cols += [zero_] * (PACK - len(cols))
    tri = torch.stack(cols, -1).reshape(N, 2 * T, PACK)
    U = torch.cross(e2, n, dim=-1) / nsafe[..., None]
    V = torch.cross(n, e1, dim=-1) / nsafe[..., None]
    att = torch.cat([At.reshape(N, T, 2, 3 * A), p0, U, V, (ifx + zero_)[..., None], (ify + zero_)[..., None]], -1)
    att = torch.cat([att, att.new_zeros(N, T, 2, APACK - att.shape[-1])], -1).reshape(N, 2 * T, APACK)
    return tri.contiguous(), att.contiguous()


def _bbox(flat):
    nx = (flat[:, 21] - flat[:, 20] + 1).clamp(min=0)
    ny = (flat[:, 23] - flat[:, 22] + 1).clamp(min=0)
    return nx, ny


# ------------------------------------------------------------------------------------------ torch raster/resolve
def raster_torch(tri, N, M, H, W, max_pairs=1 << 22):
    """Expand (triangle, bbox pixel) pairs and scatter_reduce(amin) the 64-bit key. Same float math as the kernel."""
    dev = tri.device
    flat = tri.reshape(-1, PACK)
    key = torch.full((N * H * W,), INF64, dtype=torch.int64, device=dev)
    nx, ny = _bbox(flat)
    cnt = (nx * ny).long()
    sel = cnt.nonzero().squeeze(1)
    if sel.numel() == 0:
        return key
    cs = cnt[sel]
    csum = cs.cumsum(0).cpu()
    i0, base = 0, 0
    while i0 < sel.numel():
        i1 = int(torch.searchsorted(csum, torch.tensor(base + max_pairs), right=True))
        i1 = max(i1, i0 + 1)
        c = cs[i0:i1]
        tot = int(csum[i1 - 1]) - base
        rep = torch.repeat_interleave(torch.arange(i1 - i0, device=dev), c)
        off = torch.arange(tot, device=dev) - (c.cumsum(0) - c)[rep]
        g = sel[i0:i1][rep]
        Tg = flat[g]
        nxg = nx[g].long()
        px = Tg[:, 20].long() + off % nxg
        py = Tg[:, 22].long() + off // nxg
        fx = px.to(tri.dtype) + 0.5; fy = py.to(tri.dtype) + 0.5
        w = [Tg[:, 5 * e + 4] * (Tg[:, 5 * e + 2] * (fy - Tg[:, 5 * e + 1]) - Tg[:, 5 * e + 3] * (fx - Tg[:, 5 * e + 0]))
             for e in range(3)]
        cov = (w[0] >= 0) & (w[1] >= 0) & (w[2] >= 0)
        izp = Tg[:, 15] * (fx - Tg[:, 18]) + Tg[:, 16] * (fy - Tg[:, 19]) + Tg[:, 17]
        zz = 1.0 / torch.where(cov, izp, torch.ones_like(izp))
        k = (zz.float().view(torch.int32).long() << 32) | (g % M)
        pix = (g // M) * (H * W) + py * W + px
        key.scatter_reduce_(0, pix[cov], k[cov], reduce="amin")
        base = int(csum[i1 - 1]); i0 = i1
    return key


def _floor_t(x):
    return torch.floor(x)


def resolve_torch(key, tri, att, N, M, H, W, depth_out, rgb_out, seg_out, texture=True):
    zb = (key >> 32).to(torch.int32)
    hit = zb != ZEMPTY
    depth_out.view(-1).copy_(torch.where(hit, zb.view(torch.float32), torch.zeros((), device=key.device)))
    rgb = rgb_out.view(-1, 3)
    rgb.zero_()
    seg = seg_out.view(-1)
    seg.fill_(-1)
    idx = hit.nonzero().squeeze(1)
    if idx.numel() == 0:
        return
    tid = key[idx] & 0xFFFFFFFF
    frame = idx // (H * W); p = idx % (H * W); py = p // W; px = p % W
    g = frame * M + tid
    Tg = tri.reshape(-1, PACK)[g]; Ag = att.reshape(-1, APACK)[g]
    seg[idx] = Tg[:, 24].to(torch.int32)
    z = zb[idx].view(torch.float32).to(tri.dtype)
    X = px.to(tri.dtype) + 0.5 - Tg[:, 18]; Y = py.to(tri.dtype) + 0.5 - Tg[:, 19]
    dX = X * Ag[:, 24] * z - Ag[:, 15]; dY = Y * Ag[:, 25] * z - Ag[:, 16]; dZ = z - Ag[:, 17]
    b1 = dX * Ag[:, 18] + dY * Ag[:, 19] + dZ * Ag[:, 20]
    b2 = dX * Ag[:, 21] + dY * Ag[:, 22] + dZ * Ag[:, 23]
    b0 = 1.0 - b1 - b2
    vals = [b0 * Ag[:, c] + b1 * Ag[:, 5 + c] + b2 * Ag[:, 10 + c] for c in range(5)]
    r, gg, b = vals[0], vals[1], vals[2]
    if texture:
        cs = _floor_t(vals[3]) + _floor_t(vals[4])
        par = cs - 2.0 * _floor_t(cs * 0.5)
        sh = 1.0 - 0.25 * par
        r, gg, b = r * sh, gg * sh, b * sh
    q = torch.stack([r, gg, b], -1)
    rgb[idx] = torch.clamp(q * 255.0 + 0.5, 0.0, 255.0).to(torch.int32).to(torch.uint8)


# ------------------------------------------------------------------------------------------ Triton kernels
if HAVE_TRITON:
    @triton.jit
    def _cover(px, py, on, ax0, ay0, dx0, dy0, s0, ax1, ay1, dx1, dy1, s1, ax2, ay2, dx2, dy2, s2,
               qx, qy, qz, cx, cy, frame, local, H, W, key_ptr, zb_ptr, id_ptr, MODE: tl.constexpr):
        fx = px.to(tl.float32) + 0.5
        fy = py.to(tl.float32) + 0.5
        w0 = s0 * (dx0 * (fy - ay0) - dy0 * (fx - ax0))
        w1 = s1 * (dx1 * (fy - ay1) - dy1 * (fx - ax1))
        w2 = s2 * (dx2 * (fy - ay2) - dy2 * (fx - ax2))
        cov = on & (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        izp = qx * (fx - cx) + qy * (fy - cy) + qz
        zz = 1.0 / tl.where(cov, izp, 1.0)
        zi = zz.to(tl.int32, bitcast=True)
        offs = frame * H * W + py.to(tl.int64) * W + px.to(tl.int64)
        if MODE == 0:
            k = (zi.to(tl.int64) << 32) | local
            tl.atomic_min(key_ptr + offs, k, mask=cov, sem="relaxed")
        elif MODE == 1:
            tl.atomic_min(zb_ptr + offs, zi, mask=cov, sem="relaxed")
        else:
            cur = tl.load(zb_ptr + offs, mask=cov, other=0)
            tl.atomic_min(id_ptr + offs, local.to(tl.int32), mask=cov & (cur == zi), sem="relaxed")

    @triton.jit
    def _raster_lanes(tri_ptr, key_ptr, zb_ptr, id_ptr, n_tri, M, H, W,
                      MAXP: tl.constexpr, BLOCK: tl.constexpr, MODE: tl.constexpr):
        """One lane per triangle, each lane walks its (small) bbox; triangles with > MAXP bbox pixels are skipped."""
        g = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mt = g < n_tri
        b = tri_ptr + g * 32
        ix0 = tl.load(b + 20, mask=mt, other=1.0).to(tl.int32)
        ix1 = tl.load(b + 21, mask=mt, other=0.0).to(tl.int32)
        iy0 = tl.load(b + 22, mask=mt, other=1.0).to(tl.int32)
        iy1 = tl.load(b + 23, mask=mt, other=0.0).to(tl.int32)
        nx = tl.maximum(ix1 - ix0 + 1, 0)
        ny = tl.maximum(iy1 - iy0 + 1, 0)
        npix = nx * ny
        act = mt & (npix > 0) & (npix <= MAXP)
        npix = tl.where(act, npix, 0)
        nxs = tl.maximum(nx, 1)
        ax0 = tl.load(b + 0, mask=act, other=0.0); ay0 = tl.load(b + 1, mask=act, other=0.0)
        dx0 = tl.load(b + 2, mask=act, other=0.0); dy0 = tl.load(b + 3, mask=act, other=0.0)
        s0 = tl.load(b + 4, mask=act, other=0.0)
        ax1 = tl.load(b + 5, mask=act, other=0.0); ay1 = tl.load(b + 6, mask=act, other=0.0)
        dx1 = tl.load(b + 7, mask=act, other=0.0); dy1 = tl.load(b + 8, mask=act, other=0.0)
        s1 = tl.load(b + 9, mask=act, other=0.0)
        ax2 = tl.load(b + 10, mask=act, other=0.0); ay2 = tl.load(b + 11, mask=act, other=0.0)
        dx2 = tl.load(b + 12, mask=act, other=0.0); dy2 = tl.load(b + 13, mask=act, other=0.0)
        s2 = tl.load(b + 14, mask=act, other=0.0)
        qx = tl.load(b + 15, mask=act, other=0.0); qy = tl.load(b + 16, mask=act, other=0.0)
        qz = tl.load(b + 17, mask=act, other=1.0)
        cx = tl.load(b + 18, mask=act, other=0.0); cy = tl.load(b + 19, mask=act, other=0.0)
        frame = g // M
        local = g - frame * M
        nmax = tl.max(npix, axis=0)
        for i in range(0, nmax):
            on = act & (i < npix)
            oy = i // nxs
            ox = i - oy * nxs
            _cover(ix0 + ox, iy0 + oy, on, ax0, ay0, dx0, dy0, s0, ax1, ay1, dx1, dy1, s1, ax2, ay2, dx2, dy2, s2,
                   qx, qy, qz, cx, cy, frame, local, H, W, key_ptr, zb_ptr, id_ptr, MODE)

    @triton.jit
    def _raster_tile(tri_ptr, key_ptr, zb_ptr, id_ptr, list_ptr, M, H, W, MAXT,
                     NSPLIT: tl.constexpr, TH: tl.constexpr, TW: tl.constexpr, USE_LIST: tl.constexpr,
                     MODE: tl.constexpr):
        """One program per triangle (or per (big triangle, split)), TH x TW pixel tiles over its bbox."""
        pid = tl.program_id(0)
        sid = tl.program_id(1)
        if USE_LIST:
            g = tl.load(list_ptr + pid).to(tl.int64)
        else:
            g = pid.to(tl.int64)
        b = tri_ptr + g * 32
        ix0 = tl.load(b + 20).to(tl.int32)
        ix1 = tl.load(b + 21).to(tl.int32)
        iy0 = tl.load(b + 22).to(tl.int32)
        iy1 = tl.load(b + 23).to(tl.int32)
        nx = ix1 - ix0 + 1
        ny = iy1 - iy0 + 1
        ntx = tl.maximum((nx + TW - 1) // TW, 1)
        nty = tl.maximum((ny + TH - 1) // TH, 0)
        nt = tl.where((nx > 0) & (ny > 0), ntx * nty, 0)
        if USE_LIST == 0:
            nt = tl.where(nt <= MAXT, nt, 0)
        ax0 = tl.load(b + 0); ay0 = tl.load(b + 1); dx0 = tl.load(b + 2); dy0 = tl.load(b + 3); s0 = tl.load(b + 4)
        ax1 = tl.load(b + 5); ay1 = tl.load(b + 6); dx1 = tl.load(b + 7); dy1 = tl.load(b + 8); s1 = tl.load(b + 9)
        ax2 = tl.load(b + 10); ay2 = tl.load(b + 11); dx2 = tl.load(b + 12); dy2 = tl.load(b + 13)
        s2 = tl.load(b + 14)
        qx = tl.load(b + 15); qy = tl.load(b + 16); qz = tl.load(b + 17)
        cx = tl.load(b + 18); cy = tl.load(b + 19)
        frame = g // M
        local = g - frame * M
        rows = tl.arange(0, TH)[:, None]
        cols = tl.arange(0, TW)[None, :]
        for t in range(sid, nt, NSPLIT):
            ty = t // ntx
            tx = t - ty * ntx
            py = iy0 + ty * TH + rows
            px = ix0 + tx * TW + cols
            on = (py <= iy1) & (px <= ix1)
            _cover(px, py, on, ax0, ay0, dx0, dy0, s0, ax1, ay1, dx1, dy1, s1, ax2, ay2, dx2, dy2, s2,
                   qx, qy, qz, cx, cy, frame, local, H, W, key_ptr, zb_ptr, id_ptr, MODE)

    @triton.jit
    def _floor_k(x):
        f = x.to(tl.int32).to(tl.float32)
        return tl.where(f > x, f - 1.0, f)

    @triton.jit
    def _resolve(key_ptr, tri_ptr, att_ptr, depth_ptr, rgb_ptr, seg_ptr, total, M, HW, W,
                 TEXTURE: tl.constexpr, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = offs < total
        k = tl.load(key_ptr + offs, mask=m, other=0)
        hi = k >> 32
        zb = hi.to(tl.int32)
        hit = m & (zb != 0x7FFFFFFF) & (zb != 0)
        tid = k - (hi << 32)
        frame = offs // HW
        p = offs - frame * HW
        py = p // W
        px = p - py * W
        g = tl.where(hit, frame * M + tid, 0)
        b = tri_ptr + g * 32
        a = att_ptr + g * 32
        z = zb.to(tl.float32, bitcast=True)
        X = px.to(tl.float32) + 0.5 - tl.load(b + 18, mask=hit, other=0.0)
        Y = py.to(tl.float32) + 0.5 - tl.load(b + 19, mask=hit, other=0.0)
        dX = X * tl.load(a + 24, mask=hit, other=0.0) * z - tl.load(a + 15, mask=hit, other=0.0)
        dY = Y * tl.load(a + 25, mask=hit, other=0.0) * z - tl.load(a + 16, mask=hit, other=0.0)
        dZ = z - tl.load(a + 17, mask=hit, other=0.0)
        w1 = dX * tl.load(a + 18, mask=hit, other=0.0) + dY * tl.load(a + 19, mask=hit, other=0.0) + \
            dZ * tl.load(a + 20, mask=hit, other=0.0)
        w2 = dX * tl.load(a + 21, mask=hit, other=0.0) + dY * tl.load(a + 22, mask=hit, other=0.0) + \
            dZ * tl.load(a + 23, mask=hit, other=0.0)
        w0 = 1.0 - w1 - w2
        r = w0 * tl.load(a + 0, mask=hit, other=0.0) + w1 * tl.load(a + 5, mask=hit, other=0.0) + \
            w2 * tl.load(a + 10, mask=hit, other=0.0)
        gg = w0 * tl.load(a + 1, mask=hit, other=0.0) + w1 * tl.load(a + 6, mask=hit, other=0.0) + \
            w2 * tl.load(a + 11, mask=hit, other=0.0)
        bb = w0 * tl.load(a + 2, mask=hit, other=0.0) + w1 * tl.load(a + 7, mask=hit, other=0.0) + \
            w2 * tl.load(a + 12, mask=hit, other=0.0)
        if TEXTURE:
            uu = w0 * tl.load(a + 3, mask=hit, other=0.0) + w1 * tl.load(a + 8, mask=hit, other=0.0) + \
                w2 * tl.load(a + 13, mask=hit, other=0.0)
            vv = w0 * tl.load(a + 4, mask=hit, other=0.0) + w1 * tl.load(a + 9, mask=hit, other=0.0) + \
                w2 * tl.load(a + 14, mask=hit, other=0.0)
            cs = _floor_k(uu) + _floor_k(vv)
            par = cs - 2.0 * _floor_k(cs * 0.5)
            sh = 1.0 - 0.25 * par
            r = r * sh
            gg = gg * sh
            bb = bb * sh
        depth = tl.where(hit, z, 0.0)
        tl.store(depth_ptr + offs, depth, mask=m)
        sid = tl.load(b + 24, mask=hit, other=0.0).to(tl.int32)
        tl.store(seg_ptr + offs, tl.where(hit, sid, -1), mask=m)
        r8 = tl.where(hit, tl.minimum(tl.maximum(r * 255.0 + 0.5, 0.0), 255.0), 0.0).to(tl.int32).to(tl.uint8)
        g8 = tl.where(hit, tl.minimum(tl.maximum(gg * 255.0 + 0.5, 0.0), 255.0), 0.0).to(tl.int32).to(tl.uint8)
        b8 = tl.where(hit, tl.minimum(tl.maximum(bb * 255.0 + 0.5, 0.0), 255.0), 0.0).to(tl.int32).to(tl.uint8)
        tl.store(rgb_ptr + offs * 3 + 0, r8, mask=m)
        tl.store(rgb_ptr + offs * 3 + 1, g8, mask=m)
        tl.store(rgb_ptr + offs * 3 + 2, b8, mask=m)


def raster_triton(tri, N, M, H, W, cfg, atomic=64, stats=None):
    dev = tri.device
    flat = tri.reshape(-1, PACK)
    ntri = flat.shape[0]
    if atomic == 64:
        key = torch.full((N * H * W,), INF64, dtype=torch.int64, device=dev)
        zb = idb = key
        modes = (0,)
    else:
        key = None
        zb = torch.full((N * H * W,), ZEMPTY, dtype=torch.int32, device=dev)
        idb = torch.full((N * H * W,), ZEMPTY, dtype=torch.int32, device=dev)
        modes = (1, 2)
    nx, ny = _bbox(flat)
    if cfg["small"] == "lanes":
        bigm = nx * ny > cfg["maxp"]
    else:
        bigm = torch.ceil(nx / cfg["tw"]) * torch.ceil(ny / cfg["th"]) > cfg["maxt"]
    big = bigm.nonzero().squeeze(1).to(torch.int32).contiguous()
    nbig = big.numel()
    if stats is not None:
        npx = nx * ny
        stats.update(valid_tris=int((npx > 0).sum()), bbox_pixels=float(npx.sum()), big_tris=nbig,
                     big_bbox_pixels=float(npx[bigm].sum()))
    kd = key if key is not None else zb
    for mode in modes:
        if cfg["small"] == "lanes":
            _raster_lanes[(triton.cdiv(ntri, cfg["block"]),)](
                flat, kd, zb, idb, ntri, M, H, W, MAXP=cfg["maxp"], BLOCK=cfg["block"], MODE=mode,
                num_warps=cfg["nw_small"])
        else:
            _raster_tile[(ntri, 1)](flat, kd, zb, idb, big, M, H, W, cfg["maxt"], NSPLIT=1, TH=cfg["th"],
                                    TW=cfg["tw"], USE_LIST=0, MODE=mode, num_warps=cfg["nw_small"])
        if nbig:
            _raster_tile[(nbig, cfg["nsplit"])](flat, kd, zb, idb, big, M, H, W, 0, NSPLIT=cfg["nsplit"],
                                                TH=cfg["bth"], TW=cfg["btw"], USE_LIST=1, MODE=mode,
                                                num_warps=cfg["nw_big"])
    if key is None:
        key = (zb.to(torch.int64) << 32) | idb.to(torch.int64)
    return key


def resolve_triton(key, tri, att, N, M, H, W, depth_out, rgb_out, seg_out, texture=True):
    total = N * H * W
    _resolve[(triton.cdiv(total, 256),)](key, tri, att, depth_out, rgb_out, seg_out, total, M, H * W, W,
                                         TEXTURE=bool(texture), BLOCK=256, num_warps=4)


# ------------------------------------------------------------------------------------------ renderer
def _sync(dev):
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize()


class Renderer:
    def __init__(self, H, W, backend="triton", atomic=64, near=NEAR, cull=True, cfg=None, texture=True,
                 max_tris=1 << 25, max_px=1 << 30, setup_fn=None):
        self.H, self.W, self.backend, self.atomic, self.near, self.cull = H, W, backend, atomic, near, cull
        self.cfg = dict(DEFAULT_CFG, **(cfg or {}))
        self.texture, self.max_tris, self.max_px = texture, max_tris, max_px
        self.setup_fn = setup_fn or setup

    def render(self, verts, attrs, K, Rt, oid=None, prof=None):
        """-> depth [N,H,W] f32, rgb [N,H,W,3] u8, seg [N,H,W] i32 (-1 = background); all on verts.device."""
        H, W = self.H, self.W
        B, T = verts.shape[:2]; C = K.shape[1]; N = B * C; M = 2 * T
        dev = verts.device
        depth = torch.empty((N, H, W), dtype=torch.float32, device=dev)
        rgb = torch.empty((N, H, W, 3), dtype=torch.uint8, device=dev)
        seg = torch.empty((N, H, W), dtype=torch.int32, device=dev)
        eb = max(1, min(self.max_tris // (T * C), self.max_px // (H * W * C)))
        for b0 in range(0, B, eb):
            b1 = min(B, b0 + eb); n0, n1 = b0 * C, b1 * C; Nc = n1 - n0
            t0 = time.perf_counter()
            tri, att = self.setup_fn(verts[b0:b1], attrs, K[b0:b1], Rt[b0:b1], H, W, self.near, self.cull, oid)
            if prof is not None:
                _sync(dev); t1 = time.perf_counter(); prof["setup"] = prof.get("setup", 0) + t1 - t0; t0 = t1
            st = {} if prof is not None else None
            if self.backend == "triton":
                key = raster_triton(tri, Nc, M, H, W, self.cfg, self.atomic, st)
            else:
                key = raster_torch(tri, Nc, M, H, W)
            if prof is not None:
                _sync(dev); t1 = time.perf_counter(); prof["raster"] = prof.get("raster", 0) + t1 - t0; t0 = t1
                for kk, vv in (st or {}).items():
                    prof[kk] = prof.get(kk, 0) + vv
            if self.backend == "triton":
                resolve_triton(key, tri, att, Nc, M, H, W, depth[n0:n1], rgb[n0:n1], seg[n0:n1], self.texture)
            else:
                resolve_torch(key, tri, att, Nc, M, H, W, depth[n0:n1], rgb[n0:n1], seg[n0:n1], self.texture)
            if prof is not None:
                _sync(dev); t1 = time.perf_counter(); prof["resolve"] = prof.get("resolve", 0) + t1 - t0
            del tri, att, key
        return depth, rgb, seg


# ------------------------------------------------------------------------------------------ numpy reference
def _sh_clip(P, A, near):
    out = []
    for i in range(3):
        cP, cA, nP, nA = P[i], A[i], P[(i + 1) % 3], A[(i + 1) % 3]
        cin, nin = cP[2] >= near, nP[2] >= near
        if cin:
            out.append((cP, cA))
        if cin != nin:
            t = (near - cP[2]) / (nP[2] - cP[2])
            out.append((cP + t * (nP - cP), cA + t * (nA - cA)))
    return out


def _shade_np(a):
    rgb = a[..., :3]
    cs = np.floor(a[..., 3]) + np.floor(a[..., 4])
    par = cs - 2.0 * np.floor(cs * 0.5)
    return rgb * (1.0 - 0.25 * par)[..., None]


def ref_render(tris_w, attrs, K, Rt, H, W, near=NEAR, cull=True, texture=True, amb_px=2e-3, ztol=2e-5, oid=None):
    """Independent float64 reference for ONE frame: Sutherland-Hodgman near clip + fan, plain edge functions, strict
    z-test. Also marks 'ambiguous' pixels (center within amb_px of a relevant edge, or a z-tie between differently
    colored surfaces within ztol): float32 vs float64 may legitimately differ there."""
    tris_w = np.asarray(tris_w, np.float64); attrs = np.asarray(attrs, np.float64)
    Rt = np.asarray(Rt, np.float64); fx, fy, cx, cy = [float(x) for x in K]
    v = tris_w @ Rt[:, :3].T + Rt[:, 3]
    prims, pid = [], []
    oid = np.zeros(len(v), np.int64) if oid is None else np.asarray(oid)
    for i in range(len(v)):
        poly = _sh_clip(v[i], attrs[i], near)
        for j in range(1, len(poly) - 1):
            prims.append((poly[0], poly[j], poly[j + 1])); pid.append(int(oid[i]))
    pid = np.array(pid + [-1], np.int64)
    zbuf = np.full((H, W), np.inf); win = np.full((H, W), -1); att = np.zeros((H, W, attrs.shape[-1]))
    geo = []
    for q in prims:
        Pz = np.array([q[0][0], q[1][0], q[2][0]]); Aq = np.array([q[0][1], q[1][1], q[2][1]])
        iz = 1.0 / Pz[:, 2]
        u = fx * Pz[:, 0] * iz + cx; vv = fy * Pz[:, 1] * iz + cy
        area = (u[1] - u[0]) * (vv[2] - vv[0]) - (vv[1] - vv[0]) * (u[2] - u[0])
        if abs(area) <= AREA_EPS or (cull and area >= 0):
            geo.append(None); continue
        x0 = max(int(math.ceil(u.min() - 0.5)) - 1, 0); x1 = min(int(math.floor(u.max() - 0.5)) + 1, W - 1)
        y0 = max(int(math.ceil(vv.min() - 0.5)) - 1, 0); y1 = min(int(math.floor(vv.max() - 0.5)) + 1, H - 1)
        if x0 > x1 or y0 > y1:
            geo.append(None); continue
        geo.append((u, vv, iz, Aq, area, x0, x1, y0, y1))

    def edges(gm):
        u, vv, iz, Aq, area, x0, x1, y0, y1 = gm
        X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        ws, ls = [], []
        for i, j in ((1, 2), (2, 0), (0, 1)):
            ws.append((u[j] - u[i]) * (Y - vv[i]) - (vv[j] - vv[i]) * (X - u[i]))
            ls.append(max(math.hypot(u[j] - u[i], vv[j] - vv[i]), 1e-12))
        ins = ((ws[0] >= 0) & (ws[1] >= 0) & (ws[2] >= 0)) if area > 0 else ((ws[0] <= 0) & (ws[1] <= 0) & (ws[2] <= 0))
        b = [w / area for w in ws]
        izp = b[0] * iz[0] + b[1] * iz[1] + b[2] * iz[2]
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(izp > 0, 1.0 / izp, np.inf)
            a = (b[0][..., None] * iz[0] * Aq[0] + b[1][..., None] * iz[1] * Aq[1] + b[2][..., None] * iz[2] * Aq[2]) / izp[..., None]
        dmin = np.minimum(np.minimum(np.abs(ws[0]) / ls[0], np.abs(ws[1]) / ls[1]), np.abs(ws[2]) / ls[2])
        return ins, z, a, dmin, (slice(y0, y1 + 1), slice(x0, x1 + 1))

    for k, gm in enumerate(geo):
        if gm is None:
            continue
        ins, z, a, _, sl = edges(gm)
        upd = ins & (z < zbuf[sl])
        zbuf[sl] = np.where(upd, z, zbuf[sl]); win[sl] = np.where(upd, k, win[sl])
        att[sl] = np.where(upd[..., None], a, att[sl])
    hit = np.isfinite(zbuf)
    fin = _shade_np(att) if texture else att[..., :3]
    amb = np.zeros((H, W), bool)
    for k, gm in enumerate(geo):
        if gm is None:
            continue
        ins, z, a, dmin, sl = edges(gm)
        zb = zbuf[sl]
        rel = (z <= zb * (1 + ztol)) | ~np.isfinite(zb)
        amb[sl] |= (dmin < amb_px) & rel
        col = _shade_np(a) if texture else a[..., :3]
        tie = ins & np.isfinite(zb) & (np.abs(z - zb) <= ztol * zb) & (win[sl] != k) & \
            ((np.abs(col - fin[sl]).max(-1) > 1.5 / 255) | (pid[win[sl]] != pid[k]))
        amb[sl] |= tie
    depth = np.where(hit, zbuf, 0.0)
    rgb8 = np.where(hit[..., None], np.floor(np.clip(fin * 255.0 + 0.5, 0, 255)), 0).astype(np.uint8)
    seg = np.where(hit, pid[win], -1)
    return dict(depth=depth, rgb=rgb8, seg=seg, hit=hit, amb=amb)


def ref_scene(sc, H, W, frames=None, cull=None):
    """Reference for every (env, cam) frame of a scene dict -> list of per-frame dicts."""
    cull = sc.get("cull", True) if cull is None else cull
    V = sc["verts"].double().cpu().numpy(); A = sc["attrs"].double().cpu().numpy(); O = sc["oid"].cpu().numpy()
    K = sc["K"].double().cpu().numpy(); Rt = sc["Rt"].double().cpu().numpy()
    B, C = K.shape[:2]
    out = []
    for f in (frames if frames is not None else range(B * C)):
        b, c = divmod(f, C)
        out.append(ref_render(V[b], A, K[b, c], Rt[b, c], H, W, cull=cull, oid=O))
    return out


def compare(depth, rgb, seg, refs, frames=None, tol_abs=1e-4, tol_rel=1e-5):
    """depth [N,H,W] / rgb [N,H,W,3] / seg [N,H,W] (any device) vs list of ref dicts (host copy: test only)."""
    d = depth.detach().float().cpu().numpy(); r = rgb.detach().cpu().numpy().astype(np.int32)
    sg = seg.detach().cpu().numpy()
    frames = list(frames) if frames is not None else list(range(len(refs)))
    tot = dict(n_pix=0, amb=0, bad=0, bad_na=0, cov_na=0, dbad_na=0, rbad_na=0, sbad_na=0, dmax_na=0.0, dmax_all=0.0)
    for i, f in enumerate(frames):
        R = refs[i]
        hg = d[f] > 0; hr = R["hit"]; both = hg & hr; na = ~R["amb"]
        dz = np.where(both, np.abs(d[f] - R["depth"]), 0.0)
        dbad = both & (dz > tol_abs + tol_rel * R["depth"])
        rbad = both & (np.abs(r[f] - R["rgb"].astype(np.int32)).max(-1) > 2)
        sbad = sg[f] != R["seg"]
        cov = hg != hr
        bad = cov | dbad | rbad | sbad
        tot["n_pix"] += hg.size; tot["amb"] += int(R["amb"].sum()); tot["bad"] += int(bad.sum())
        tot["bad_na"] += int((bad & na).sum()); tot["cov_na"] += int((cov & na).sum())
        tot["dbad_na"] += int((dbad & na).sum()); tot["rbad_na"] += int((rbad & na).sum())
        tot["sbad_na"] += int((sbad & na).sum())
        tot["dmax_na"] = max(tot["dmax_na"], float(dz[na].max()) if na.any() else 0.0)
        tot["dmax_all"] = max(tot["dmax_all"], float(dz.max()))
        tot["hit_pct"] = tot.get("hit_pct", 0) + float(hr.mean()) / len(frames) * 100
    n = max(tot["n_pix"], 1)
    tot["mismatch_pct"] = 100.0 * tot["bad_na"] / n
    tot["mismatch_all_pct"] = 100.0 * tot["bad"] / n
    tot["amb_pct"] = 100.0 * tot["amb"] / n
    return tot


def agree(d1, r1, s1, d2, r2, s2):
    a = d1.float().cpu(); b = d2.float().cpu()
    return dict(depth_bitexact_pct=100.0 * float((a == b).float().mean()),
                seg_diff=int((s1.cpu() != s2.cpu()).sum()),
                depth_maxdiff=float((a - b).abs().max()),
                rgb_maxdiff=int((r1.int().cpu() - r2.int().cpu()).abs().max()),
                cov_diff=int(((a > 0) != (b > 0)).sum()))


def render_sc(sc, H, W, backend, atomic=64, cfg=None, cull=None):
    cull = sc.get("cull", True) if cull is None else cull
    rd = Renderer(H, W, backend=backend, atomic=atomic, cull=cull, cfg=cfg)
    return rd.render(sc["verts"], sc["attrs"], sc["K"], sc["Rt"], sc.get("oid"))


def to_dev(sc, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in sc.items()}


# ------------------------------------------------------------------------------------------ selftest (CPU)
def selftest(glb=None):
    torch.manual_seed(0)
    fails = []
    for (H, W) in ((32, 32), (48, 64)):
        for name in EDGE_CASES:
            sc = edge_scene(name, H, W)
            ref = ref_scene(sc, H, W)
            d, r, sg = render_sc(sc, H, W, "torch")
            c = compare(d, r, sg, ref)
            ok = c["bad_na"] == 0 and c["dmax_na"] <= 1e-4 and np.isfinite(d.numpy()).all()
            print(f"SELFTEST {name:20s} {H}x{W} hit {c['hit_pct']:5.1f}% amb {c['amb']:3d} bad_na {c['bad_na']} "
                  f"bad_all {c['bad']} dmax {c['dmax_na']:.2e} {'ok' if ok else 'FAIL'}")
            if not ok:
                fails.append(f"{name}@{H}x{W}")
            if name == "behind" and c["hit_pct"] != 0:
                fails.append("behind not empty")
            if name == "inside_cube" and float((d > 0).float().mean()) != 0:
                fails.append("inside_cube culled not empty")
            if name == "inside_cube_nocull" and float((d > 0).float().mean()) != 1:
                fails.append("inside_cube_nocull not full")
            if name in ("near_cross1", "near_cross2", "near_slice", "quad", "tri1", "cube") and c["hit_pct"] == 0:
                fails.append(f"{name} empty")
        # back-face culling invariant: closed convex cube seen from outside renders identically with/without culling
        sc = edge_scene("cube", H, W)
        d1, r1, s1 = render_sc(sc, H, W, "torch", cull=True); d2, r2, s2 = render_sc(sc, H, W, "torch", cull=False)
        if not torch.equal(d1, d2) or not torch.equal(r1, r2) or not torch.equal(s1, s2):
            fails.append(f"cull invariance {H}x{W}")
    # procedural rooms, several envs x cameras, near-plane clipping of walls/floor happens here
    for (T, B, C, H, W) in ((300, 2, 2, 32, 32), (600, 2, 2, 48, 64)):
        sc = make_scene(B, T, C, H, W, seed=T)
        ref = ref_scene(sc, H, W)
        d, r, sg = render_sc(sc, H, W, "torch")
        c = compare(d, r, sg, ref)
        print(f"SELFTEST room T={sc['T']} B={B} C={C} {H}x{W} hit {c['hit_pct']:5.1f}% amb {c['amb_pct']:.2f}% "
              f"mismatch {c['mismatch_pct']:.4f}% (all {c['mismatch_all_pct']:.4f}%) seg_bad {c['sbad_na']} dmax {c['dmax_na']:.2e} "
              f"objects seen {len(set(sg.unique().tolist()) - {-1})}")
        if c["mismatch_pct"] >= 0.1:
            fails.append(f"room T={T}")
        # chunking path: tiny max_tris forces per-env chunks, must be identical
        rd = Renderer(H, W, backend="torch", max_tris=sc["T"] * C)
        d3, r3, s3 = rd.render(sc["verts"], sc["attrs"], sc["K"], sc["Rt"], sc["oid"])
        if not (torch.equal(d, d3) and torch.equal(r, r3) and torch.equal(sg, s3)):
            fails.append("chunking changes output")
    # raster_torch small max_pairs must equal the default path
    sc = make_scene(2, 300, 1, 32, 32, seed=5)
    tri, att = setup(sc["verts"], sc["attrs"], sc["K"], sc["Rt"], 32, 32, oid=sc["oid"])
    k1 = raster_torch(tri, 2, 2 * sc["T"], 32, 32); k2 = raster_torch(tri, 2, 2 * sc["T"], 32, 32, max_pairs=97)
    if not torch.equal(k1, k2):
        fails.append("raster_torch pair chunking")
    big = make_scene(2, 10000, 1, 32, 32, seed=1)
    print(f"SELFTEST make_scene T_target=10000 -> T={big['T']} nring={big['nring']} nseg={big['nseg']}")
    if not 8000 <= big["T"] <= 12000:
        fails.append("make_scene T")
    if glb:
        t = parse_glb(glb)
        print(f"SELFTEST glb {os.path.basename(glb)} tris={len(t)} bounds={t.reshape(-1, 3).min(0).round(3)}..{t.reshape(-1, 3).max(0).round(3)}")
        duck = normalize_obj(t)
        ex = (duck, shade_attrs(duck, (1.0, 0.85, 0.1)))
        sc = make_scene(1, 6000, 2, 48, 64, seed=3, extra=ex, look_at_obj=13)
        ref = ref_scene(sc, 48, 64); d, r, sg = render_sc(sc, 48, 64, "torch"); c = compare(d, r, sg, ref)
        print(f"SELFTEST duck scene T={sc['T']} hit {c['hit_pct']:.1f}% mismatch {c['mismatch_pct']:.4f}%")
        if c["mismatch_pct"] >= 0.1:
            fails.append("duck scene")
    print("SELFTEST RENDER83", "OK" if not fails else "FAIL " + "; ".join(fails))
    return 0 if not fails else 1


# ------------------------------------------------------------------------------------------ GPU: kill + run
def env_info():
    e = dict(torch=torch.__version__, triton=getattr(triton, "__version__", None) if HAVE_TRITON else None,
             cuda=torch.cuda.is_available(), hip=getattr(torch.version, "hip", None))
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        e.update(device=p.name, arch=getattr(p, "gcnArchName", None), cus=p.multi_processor_count,
                 mem_gb=round(p.total_memory / 2**30, 1))
    return e


def check_edge(name, H, W, atomic, cfg=None, dev="cuda"):
    sc = to_dev(edge_scene(name, H, W), dev)
    ref = ref_scene(sc, H, W)
    t0 = time.time()
    d, r, sg = render_sc(sc, H, W, "triton", atomic, cfg); _sync(dev)
    dt = time.time() - t0
    dtc, rtc, stc = render_sc(sc, H, W, "torch")
    c = compare(d, r, sg, ref)
    c.update(name=name, res=f"{H}x{W}", T=sc["T"], frames=1, backend="triton", atomic=atomic, secs=round(dt, 2),
             vs_torch=agree(d, r, sg, dtc, rtc, stc), ok=bool(c["bad_na"] == 0 and c["dmax_na"] <= 1e-4))
    return c


def main_kill(out):
    res = dict(env=env_info(), kill=[], errors=[])
    print("KILL83 env", res["env"])
    if not (HAVE_TRITON and torch.cuda.is_available()):
        res["verdict"] = "STOP: no triton or no GPU"
        json.dump(res, open(out, "w"), indent=1); print("VZ83_KILL FAIL no triton/GPU"); return 1
    good = None
    for atomic in (64, 32):
        rows, ok = [], True
        try:
            for name in ("tri1", "cube", "cube_nocull"):
                for (H, W) in ((32, 32), (192, 256)):
                    c = check_edge(name, H, W, atomic)
                    rows.append(c); ok &= c["ok"]
                    print(f"KILL83 atomic{atomic} {name:12s} {c['res']:8s} bad_na {c['bad_na']} amb {c['amb']} "
                          f"dmax {c['dmax_na']:.2e} vs_torch {c['vs_torch']} {c['secs']}s {'ok' if c['ok'] else 'FAIL'}")
        except Exception as e:
            ok = False
            res["errors"].append(f"atomic{atomic}: " + "".join(traceback.format_exception_only(type(e), e))[-600:])
            print(f"KILL83 atomic{atomic} ERROR {res['errors'][-1]}")
        res["kill"] += rows
        if ok:
            good = atomic; break
    res["atomic"] = good
    json.dump(res, open(out, "w"), indent=1)
    print(f"VZ83_KILL {'OK' if good else 'FAIL'} atomic={good}")
    return 0 if good else 1


def pick_atomic():
    if not (HAVE_TRITON and torch.cuda.is_available()):
        return None
    for atomic in (64, 32):
        try:
            if check_edge("cube", 192, 256, atomic)["ok"]:
                return atomic
        except Exception as e:
            print(f"RUN83 atomic{atomic} failed: {str(e)[:200]}")
    return None


TUNE = [
    dict(small="lanes", block=64, maxp=64, nw_small=1, bth=16, btw=16, nsplit=16, nw_big=4),
    dict(small="lanes", block=64, maxp=16, nw_small=1, bth=16, btw=16, nsplit=16, nw_big=4),
    dict(small="lanes", block=128, maxp=256, nw_small=2, bth=16, btw=16, nsplit=16, nw_big=4),
    dict(small="lanes", block=64, maxp=64, nw_small=1, bth=32, btw=32, nsplit=16, nw_big=8),
    dict(small="lanes", block=64, maxp=64, nw_small=1, bth=16, btw=16, nsplit=64, nw_big=4),
    dict(small="tile", th=8, tw=8, maxt=1, nw_small=1, bth=16, btw=16, nsplit=16, nw_big=4),
    dict(small="tile", th=8, tw=8, maxt=4, nw_small=1, bth=16, btw=16, nsplit=16, nw_big=4),
    dict(small="tile", th=16, tw=16, maxt=1, nw_small=4, bth=16, btw=16, nsplit=16, nw_big=4),
]


def bench_one(rd, sc, min_time=1.5, min_iters=3):
    args = (sc["verts"], sc["attrs"], sc["K"], sc["Rt"], sc["oid"])
    dev = sc["verts"].device
    if str(dev).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    for _ in range(2):
        rd.render(*args)
    _sync(dev)
    t0 = time.time(); n = 0
    while True:
        rd.render(*args); _sync(dev); n += 1
        if n >= min_iters and time.time() - t0 >= min_time:
            break
    t1 = time.time()
    prof = {}
    rd.render(*args, prof=prof)
    B, T = sc["verts"].shape[:2]; C = sc["K"].shape[1]; N = B * C
    fps = N * n / (t1 - t0)
    row = dict(B=B, C=C, T=T, frames=N, iters=n, secs=round(t1 - t0, 3), fps=round(fps, 1),
               mtri_s=round(fps * T / 1e6, 2), t0=t0, t1=t1,
               ms_setup=round(1e3 * prof.get("setup", 0), 2), ms_raster=round(1e3 * prof.get("raster", 0), 2),
               ms_resolve=round(1e3 * prof.get("resolve", 0), 2))
    if "bbox_pixels" in prof:
        row.update(bbox_px_per_frame=round(prof["bbox_pixels"] / N), valid_tris_per_frame=round(prof["valid_tris"] / N),
                   big_tris_per_frame=round(prof["big_tris"] / N, 1))
    if str(dev).startswith("cuda"):
        row["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    d, r, sg = rd.render(*args)
    row["out_device"] = ",".join(sorted({str(x.device) for x in (d, r, sg)}))
    row["frames_per_dollar"] = round(fps * 3600 / PRICE_H)
    return row


def main_run(out, quick=False, glb=None, pyr_dir=None, budget_s=1500):
    T_START = time.time(); deadline = T_START + budget_s
    res = dict(env=env_info(), correct=[], tune=[], bench=[], cpu=[], notes=[], quick=quick, price_per_h=PRICE_H)
    dev = os.environ.get("VZ83_DEV", "cuda")          # "cpu" only for the Mac dry run of this orchestration

    def save():
        res["elapsed_s"] = round(time.time() - T_START, 1)
        json.dump(res, open(out, "w"), indent=1)

    def left():
        return deadline - time.time()
    print("RUN83 env", res["env"])
    atomic = pick_atomic()
    res["atomic"] = atomic
    if atomic is None:
        res["notes"].append("Triton path failed for both 64-bit and 32-bit atomics; torch fallback only")
    backend = "triton" if atomic else "torch"
    save()
    # 1. edge cases at the matched resolution
    for name in EDGE_CASES:
        try:
            if atomic:
                c = check_edge(name, 192, 256, atomic)
            else:
                sc = to_dev(edge_scene(name, 192, 256), dev); ref = ref_scene(sc, 192, 256)
                d, r, sg = render_sc(sc, 192, 256, "torch"); c = compare(d, r, sg, ref)
                c.update(name=name, res="192x256", T=sc["T"], frames=1, backend="torch")
            c["kind"] = "edge"; res["correct"].append(c)
            print(f"RUN83 edge {name:20s} bad_na {c['bad_na']} amb {c['amb']} dmax {c['dmax_na']:.2e} hit {c['hit_pct']:.1f}%")
        except Exception as e:
            res["correct"].append(dict(name=name, kind="edge", error=str(e)[:300])); print("RUN83 edge ERROR", name, e)
    save()
    duck = None
    if glb and os.path.exists(glb):
        try:
            t = normalize_obj(parse_glb(glb)); duck = (t, shade_attrs(t, (1.0, 0.85, 0.1)))
            res["glb"] = dict(path=os.path.basename(glb), tris=len(t))
        except Exception as e:
            res["glb"] = dict(error=str(e)[:300])
    else:
        res["glb"] = dict(skipped="no GLB (download failed or not given)")

    def correct_case(label, T, B, C, H, W, seed, extra=None, look=None):
        if left() < 120:
            res["notes"].append(f"{label} skipped: budget"); return
        try:
            sc = make_scene(B, T, C, H, W, seed=seed, device=dev, extra=extra, look_at_obj=look)
            t0 = time.time(); ref = ref_scene(sc, H, W); tref = time.time() - t0
            d, r, sg = render_sc(sc, H, W, backend, atomic or 64, res.get("cfg"))
            dtc, rtc, stc = render_sc(sc, H, W, "torch")
            c = compare(d, r, sg, ref)
            c.update(name=label, kind="scene", res=f"{H}x{W}", T=sc["T"], frames=B * C, backend=backend,
                     ref_s_per_frame=round(tref / (B * C), 2), vs_torch=agree(d, r, sg, dtc, rtc, stc),
                     objects_seen=len(set(sg.unique().tolist()) - {-1}))
            res["correct"].append(c)
            print(f"RUN83 scene {label:18s} T={sc['T']} frames={B * C} mismatch {c['mismatch_pct']:.4f}% "
                  f"(all {c['mismatch_all_pct']:.4f}%, amb {c['amb_pct']:.2f}%) seg_bad {c['sbad_na']} "
                  f"dmax {c['dmax_na']:.2e} vs_torch {c['vs_torch']} ref {c['ref_s_per_frame']}s/frame")
            if label.startswith("room10k@192"):
                res["cpu"].append(dict(impl="numpy reference (1 thread, python loop)", T=sc["T"], res=f"{H}x{W}",
                                       fps=round(1.0 / max(c["ref_s_per_frame"], 1e-6), 3)))
        except Exception as e:
            res["notes"].append(f"{label} correctness error: {str(e)[:300]}"); print("RUN83 ERROR", label, e)
        save()

    correct_case("room1k@192x256", 1000, 8, 2, 192, 256, 11)
    # 2. tune small/big kernel configs on the headline shape (T~10k, 192x256)
    if atomic:
        sc = make_scene(64 if quick else 1024, 10000, 1, 192, 256, seed=7, device=dev)
        scs = make_scene(4, 10000, 1, 192, 256, seed=8, device=dev)
        dref, rref, sref = render_sc(scs, 192, 256, "torch")
        best = None
        for i, cfg in enumerate(TUNE[:3] if quick else TUNE):
            try:
                rd = Renderer(192, 256, "triton", atomic, cfg=cfg)
                row = bench_one(rd, sc, min_time=1.0)
                d, r, sg = rd.render(scs["verts"], scs["attrs"], scs["K"], scs["Rt"], scs["oid"])
                row.update(cfg=cfg, vs_torch=agree(d, r, sg, dref, rref, sref))
                res["tune"].append(row)
                print(f"RUN83 tune {i} {cfg} fps {row['fps']} vs_torch {row['vs_torch']}")
                if row["vs_torch"]["cov_diff"] <= 2 and (best is None or row["fps"] > best[0]):
                    best = (row["fps"], cfg)
            except Exception as e:
                res["tune"].append(dict(cfg=cfg, error=str(e)[:300])); print("RUN83 tune ERROR", cfg, e)
            save()
        res["cfg"] = best[1] if best else DEFAULT_CFG
        del sc, scs
    torch.cuda.empty_cache()
    rds = {}

    def rdr_for(H, W):
        if (H, W) not in rds:
            rds[(H, W)] = Renderer(H, W, backend, atomic or 64, cfg=res.get("cfg"))
        return rds[(H, W)]

    def bench_cfg(label, B, T, C, H, W, rdr=None, setup_name="torch", extra=None):
        if B * T * C > MAX_TRIS_CALL or B * C * H * W > MAX_PX_CALL:
            return
        if left() < 60:
            res["bench"].append(dict(label=label, B=B, T=T, C=C, res=f"{H}x{W}", skipped="budget")); return
        try:
            sc = make_scene(B, T, C, H, W, seed=B + T, device=dev, extra=extra)
            r = rdr or rdr_for(H, W)
            row = bench_one(r, sc)
            row.update(label=label, res=f"{H}x{W}", backend=r.backend, setup=setup_name)
            res["bench"].append(row)
            print(f"RUN83 bench {label:9s} {H}x{W} B={B} C={C} T={row['T']} fps {row['fps']} Mtri/s {row['mtri_s']} "
                  f"ms setup/raster/resolve {row['ms_setup']}/{row['ms_raster']}/{row['ms_resolve']} "
                  f"peak {row.get('peak_gb')} GB out {row.get('out_device')}")
            del sc
        except Exception as e:
            res["bench"].append(dict(label=label, B=B, T=T, C=C, res=f"{H}x{W}", error=str(e)[:300]))
            print("RUN83 bench ERROR", label, B, T, e)
        torch.cuda.empty_cache(); save()

    # 3. throughput: headline first, then correctness at the other sizes, then the sweep (B up to 16384)
    BIG = [256, 1024] if quick else [256, 1024, 4096, 16384]
    for B in BIG:
        bench_cfg("headline", B, 10000, 1, 192, 256)
    correct_case("room10k@192x256", 10000, 4, 1, 192, 256, 12)
    correct_case("room10k@64x64", 10000, 8, 1, 64, 64, 15)
    correct_case("room10k@128x128", 10000, 8, 1, 128, 128, 16)
    correct_case("room10k@480x640", 10000, 2, 1, 480, 640, 13)
    if duck is not None:
        correct_case("duck@192x256", 10000, 2, 2, 192, 256, 14, extra=duck, look=13)
    Bs = [1, 64, 1024] if quick else [1, 64, 1024, 4096, 16384]
    for (H, W) in ((64, 64), (128, 128)):
        for T in (1000, 10000):
            for B in Bs:
                bench_cfg("sweep", B, T, 1, H, W)
    for B in Bs:
        bench_cfg("sweep", B, 1000, 1, 192, 256)
    for B in (1, 64):
        bench_cfg("sweep", B, 10000, 1, 192, 256)
    for T, Bl in ((100000, (1, 64, 256)), (1000000, (1, 16))):
        for B in Bl:
            bench_cfg("sweep", B, T, 1, 192, 256)
    for B in ([1, 64] if quick else [1, 64, 1024, 4096]):
        bench_cfg("hires", B, 10000, 1, 480, 640)
    bench_cfg("multicam", 2048, 10000, 2, 128, 128)
    bench_cfg("multicam", 1024, 10000, 4, 192, 256)
    if duck is not None:
        bench_cfg("duck_scene", 1024, 10000, 1, 192, 256, extra=duck)
    # torch fallback on GPU, and torch.compile'd setup on the headline shape
    for B in (16, 256):
        bench_cfg("torch_gpu", B, 10000, 1, 192, 256, rdr=Renderer(192, 256, "torch"))
    if atomic and left() > 240:
        try:
            cs = torch.compile(setup, dynamic=False)
            rc = Renderer(192, 256, "triton", atomic, cfg=res.get("cfg"), setup_fn=cs)
            bench_cfg("compiled", 1024, 10000, 1, 192, 256, rdr=rc, setup_name="torch.compile")
        except Exception as e:
            res["notes"].append(f"torch.compile setup failed: {str(e)[:200]}")
    # 4. CPU baseline (context only): torch fallback on the host CPU
    if left() > 90:
        try:
            sc = make_scene(4, 10000, 1, 192, 256, seed=31, device="cpu")
            row = bench_one(Renderer(192, 256, "torch"), sc, min_time=3.0, min_iters=1)
            res["cpu"].append(dict(impl=f"torch CPU fallback ({torch.get_num_threads()} threads)", T=row["T"],
                                   res="192x256", fps=row["fps"]))
            print("RUN83 cpu torch fps", row["fps"])
        except Exception as e:
            res["notes"].append(f"cpu bench error: {str(e)[:200]}")
    save()
    # 5. optional Mesa/pyrender depth reference
    if pyr_dir and os.path.isdir(pyr_dir) and left() > 90:
        try:
            res["pyrender"] = pyrender_check(pyr_dir, atomic, backend, res.get("cfg"))
        except Exception as e:
            res["pyrender"] = dict(skipped=f"error: {str(e)[:300]}")
    else:
        res["pyrender"] = dict(skipped="not installed or no time")
    print("RUN83 pyrender", res["pyrender"])
    save()
    print("RUN83 DONE", round(time.time() - T_START), "s")
    return 0


def pyrender_check(pyr_dir, atomic, backend, cfg):
    import subprocess, tempfile
    H, W = 192, 256
    sc = make_scene(1, 3000, 2, H, W, seed=41, device="cuda")
    d, _, _ = render_sc(sc, H, W, backend, atomic or 64, cfg)
    tmp = tempfile.mkdtemp(prefix="r83_")
    fin, fout = os.path.join(tmp, "in.npz"), os.path.join(tmp, "out.npz")
    np.savez(fin, verts=sc["verts"][0].cpu().numpy(), K=sc["K"][0].cpu().numpy(), Rt=sc["Rt"][0].cpu().numpy(),
             H=H, W=W, near=NEAR)
    env = dict(os.environ, PYTHONPATH=pyr_dir, PYOPENGL_PLATFORM="osmesa")
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "pyr", fin, fout], env=env, capture_output=True,
                       text=True, timeout=150)
    if p.returncode != 0 or not os.path.exists(fout):
        return dict(skipped="pyrender failed: " + (p.stderr or p.stdout)[-400:])
    pd = np.load(fout)["depth"]
    ours = d.cpu().numpy()
    out = []
    for f in range(len(pd)):
        best = None
        for flip in (False, True):
            q = pd[f][::-1] if flip else pd[f]
            hp, ho = q > 0, ours[f] > 0
            both = hp & ho
            dz = np.abs(q - ours[f])[both]
            row = dict(flip=flip, cov_agree_pct=round(100 * float((hp == ho).mean()), 3),
                       depth_med=float(np.median(dz)) if dz.size else None,
                       depth_p99=float(np.percentile(dz, 99)) if dz.size else None,
                       depth_max=float(dz.max()) if dz.size else None)
            if best is None or row["cov_agree_pct"] > best["cov_agree_pct"]:
                best = row
        out.append(best)
    return dict(frames=out, note="Mesa OSMesa via pyrender, back-face culling, same intrinsics/extrinsics")


def main_pyr(fin, fout):
    import pyrender
    z = np.load(fin)
    V, K, Rt, H, W, near = z["verts"], z["K"], z["Rt"], int(z["H"]), int(z["W"]), float(z["near"])
    pos = V.reshape(-1, 3).astype(np.float32)
    prim = pyrender.Primitive(positions=pos, indices=np.arange(len(pos)).reshape(-1, 3), mode=4,
                              material=pyrender.MetallicRoughnessMaterial(doubleSided=False))
    scene = pyrender.Scene(bg_color=[0, 0, 0, 0])
    scene.add(pyrender.Mesh([prim]))
    r = pyrender.OffscreenRenderer(W, H)
    outs = []
    for c in range(K.shape[0]):
        fx, fy, cx, cy = [float(x) for x in K[c]]
        cam = pyrender.IntrinsicsCamera(fx, fy, cx, cy, znear=near, zfar=100.0)
        M = np.eye(4); M[:3, :4] = Rt[c]
        pose = np.linalg.inv(M) @ np.diag([1.0, -1.0, -1.0, 1.0])
        nd = scene.add(cam, pose=pose)
        outs.append(r.render(scene, flags=pyrender.RenderFlags.DEPTH_ONLY))
        scene.remove_node(nd)
    np.savez(fout, depth=np.stack(outs))
    return 0


if __name__ == "__main__":
    op = sys.argv[1] if len(sys.argv) > 1 else ""
    if op == "selftest":
        sys.exit(selftest(sys.argv[2] if len(sys.argv) > 2 else None))
    if op == "kill":
        sys.exit(main_kill(sys.argv[2]))
    if op == "run":
        a = sys.argv[3:]
        def opt(k, d=None):
            return a[a.index(k) + 1] if k in a else d
        sys.exit(main_run(sys.argv[2], quick="--quick" in a, glb=opt("--glb"), pyr_dir=opt("--pyr-dir"),
                          budget_s=float(opt("--budget-s", 1500))))
    if op == "pyr":
        sys.exit(main_pyr(sys.argv[2], sys.argv[3]))
    if op == "fetchglb":
        import hashlib, urllib.request
        try:
            data = urllib.request.urlopen(GLB_URL, timeout=60).read()
            ok = hashlib.sha256(data).hexdigest() == GLB_SHA256
            if ok:
                open(sys.argv[2], "wb").write(data)
            print("FETCHGLB", "OK" if ok else "SHA MISMATCH", len(data)); sys.exit(0 if ok else 1)
        except Exception as e:
            print("FETCHGLB FAIL", str(e)[:200]); sys.exit(1)
    if op == "glbinfo":
        t = parse_glb(sys.argv[2]); print("GLB tris", len(t), t.reshape(-1, 3).min(0), t.reshape(-1, 3).max(0)); sys.exit(0)
    print(__doc__); sys.exit(2)
