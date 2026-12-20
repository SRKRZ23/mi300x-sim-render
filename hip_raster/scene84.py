"""Idea 84 scenes + acceleration structures.

Scene semantics mirror 83_compute_render/render83.py make_scene(B, T_target, C, H, W): one template per batch = room box
(8 x 8 x 3 m, inward) + Spot-like robot (6 boxes) + 3 person capsules (r 0.22, h 1.75, tessellation sized to hit
T_target) + 8 obstacle boxes; per env every object except the room gets a random yaw + xy translation in [-3, 3] m;
per (env, camera) a random eye (xy in [-3.2, 3.2], z in [0.4, 1.8]), yaw, pitch in [-35, 10] deg, hfov in [60, 90] deg,
fx = fy, principal point jitter +-2 px. Random streams differ from 83 (numpy here), the distributions are the same.

Layout handed to the HIP library (all env-major, uniform T per env, device tensors):
  verts  [E, T, 9] f32   world xyz of the 3 vertices, triangles Morton-sorted per env
  tri_id [E, T] i32      template triangle index of each sorted slot (output "tri" buffer)
  obj    [E, T] i32      object / instance id (output "seg" buffer): 0 room, 1 robot, 2-4 people, 5-12 boxes
  color  [E, T] i32      flat RGBA8 (0xAABBGGRR) per triangle
  nodes  [E, 2L-1, 8] f32  implicit complete binary BVH (heap order, children 2i+1 / 2i+2), leaf = 4 sorted triangles,
                           [minx, miny, minz, 0, maxx, maxy, maxz, 0]; empty padding nodes have min > max
  clus   [E, NCL, 8] f32   AABB of every 64-triangle cluster (one wave64 in raster setup): center xyz, 0, half xyz, 0
  cams   [V, 16] f32       R (row-major world->cam, OpenCV), t, fx, fy, cx, cy;  view_env [V] i32
BVH build = Morton codes + per-env torch.sort + segmented min/max: runs on the GPU (same code on CPU for Mac tests).
"""
import math
import numpy as np

NOBJ = 13


# ------------------------------------------------------------------------------------------ template geometry
def orient(tris, center, outward=True):
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    d = ((tris.mean(1) - np.asarray(center, float)) * n).sum(-1)
    flip = d < 0 if outward else d > 0
    out = tris.copy()
    out[flip, 1], out[flip, 2] = tris[flip, 2], tris[flip, 1]
    return out


def box_tris(hx, hy, hz, c=(0.0, 0.0, 0.0), outward=True):
    c = np.asarray(c, float)
    P = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) + c
    tris = []
    for a, b, cc, d in [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]:
        tris += [[P[a], P[b], P[cc]], [P[a], P[cc], P[d]]]
    return orient(np.array(tris), c, outward)


def capsule_tris(r, h, nseg, nring):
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
    i = np.arange(len(prof) - 1)[:, None]
    j = np.arange(nseg)[None, :]
    j1 = (j + 1) % nseg
    q0, q1, q2, q3 = V[i, j], V[i, j1], V[i + 1, j1], V[i + 1, j]
    tris = np.concatenate([np.stack([q0, q1, q2], -2).reshape(-1, 3, 3), np.stack([q0, q2, q3], -2).reshape(-1, 3, 3)])
    tris = orient(tris, (0, 0, 0), True)
    tris[..., 2] += h / 2 + 0.005
    return tris


def rgba(c):
    c = np.clip(np.round(np.asarray(c, float) * 255), 0, 255).astype(np.uint32)
    return int(c[0] | (c[1] << 8) | (c[2] << 16) | (255 << 24))


def template(T_target, seed=0):
    """Template triangles [T,3,3] f32 (object-local; room in world), obj [T] i32, color [T] u32, meta."""
    rng = np.random.default_rng(seed)
    objs = []
    room = box_tris(4.0, 4.0, 1.5, c=(0, 0, 1.5), outward=False)
    n = np.cross(room[:, 1] - room[:, 0], room[:, 2] - room[:, 0])
    ax = np.abs(n).argmax(-1)
    rc = [rgba((0.75, 0.7, 0.6)) if (a == 2 and t[0, 2] < 0.1) else rgba((0.95, 0.95, 0.95)) if a == 2
          else rgba((0.82, 0.84, 0.9)) for a, t in zip(ax, room)]
    objs.append((room, np.array(rc, np.uint32)))
    parts = [((0.5, 0.2, 0.125), (0, 0, 0.55), (0.95, 0.75, 0.1)), ((0.1, 0.125, 0.075), (0.55, 0, 0.62), (0.2, 0.2, 0.2))]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(((0.04, 0.04, 0.225), (0.4 * sx, 0.15 * sy, 0.23), (0.15, 0.15, 0.15)))
    rob = [(box_tris(*h, c=c), col) for h, c, col in parts]
    objs.append((np.concatenate([r for r, _ in rob]), np.concatenate([np.full(12, rgba(col), np.uint32) for _, col in rob])))
    fixed = 12 + 72 + 8 * 12
    per = max((T_target - fixed) / 3, 24)
    nring = max(2, int(round(math.sqrt(per / 8))))
    nseg = max(4, int(round(per / (2 * (2 * nring + 1)))))
    for k in range(3):
        t = capsule_tris(0.22, 1.75, nseg, nring)
        objs.append((t, np.full(len(t), rgba([(0.8, 0.3, 0.3), (0.3, 0.6, 0.85), (0.4, 0.75, 0.4)][k]), np.uint32)))
    for k in range(8):
        h = rng.uniform([0.15, 0.15, 0.2], [0.6, 0.6, 0.6])
        t = box_tris(*h, c=(0, 0, h[2] + 0.005))
        objs.append((t, np.full(12, rgba(rng.uniform(0.2, 0.95, 3)), np.uint32)))
    tris = np.concatenate([o[0] for o in objs]).astype(np.float32)
    col = np.concatenate([o[1] for o in objs]).astype(np.uint32)
    obj = np.concatenate([np.full(len(o[0]), i, np.int32) for i, o in enumerate(objs)])
    return tris, obj, col, dict(T=len(tris), nseg=nseg, nring=nring)


def poses(B, seed=0):
    """Per-env object yaw [B,NOBJ] and translation [B,NOBJ,3]; room (object 0) static."""
    rng = np.random.default_rng(seed + 1000)
    yaw = rng.uniform(0, 2 * math.pi, (B, NOBJ))
    tr = np.zeros((B, NOBJ, 3))
    tr[:, :, :2] = rng.uniform(-3, 3, (B, NOBJ, 2))
    yaw[:, 0] = 0
    tr[:, 0] = 0
    return yaw.astype(np.float32), tr.astype(np.float32)


def look_R(eye, fwd):
    fwd = fwd / np.linalg.norm(fwd, axis=-1, keepdims=True)
    up = np.zeros_like(fwd); up[..., 2] = 1
    right = np.cross(fwd, up); right /= np.linalg.norm(right, axis=-1, keepdims=True)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], -2)
    t = -(R @ eye[..., None])[..., 0]
    return R, t


def camera_params(B, C, seed=0):
    """Resolution-independent camera draws: R [B*C,3,3], t [B*C,3], hfov, jitter (2) -> intrinsics per resolution."""
    rng = np.random.default_rng(seed + 2000)
    V = B * C
    eye = np.concatenate([rng.uniform(-3.2, 3.2, (V, 2)), rng.uniform(0.4, 1.8, (V, 1))], -1)
    yw = rng.uniform(0, 2 * math.pi, V)
    pt = np.radians(rng.uniform(-35, 10, V))
    fwd = np.stack([np.cos(pt) * np.cos(yw), np.cos(pt) * np.sin(yw), np.sin(pt)], -1)
    R, t = look_R(eye, fwd)
    return dict(R=R, t=t, hfov=np.radians(rng.uniform(60, 90, V)), jit=rng.uniform(-2, 2, (V, 2)))


def cams_for(cp, H, W):
    V = len(cp["R"])
    fx = (W / 2) / np.tan(cp["hfov"] / 2)
    cams = np.zeros((V, 16), np.float32)
    cams[:, :9] = cp["R"].reshape(V, 9)
    cams[:, 9:12] = cp["t"]
    cams[:, 12] = fx; cams[:, 13] = fx
    cams[:, 14] = W / 2 + cp["jit"][:, 0]; cams[:, 15] = H / 2 + cp["jit"][:, 1]
    return cams


def pose_verts(torch, tmpl, obj, yaw, tr, device, env_chunk=512):
    """World vertices [E,T,3,3] f32 on device: Rz(yaw[e,obj]) @ v + tr[e,obj] (same as 83's einsum), chunked over envs."""
    tm = torch.from_numpy(tmpl).to(device)
    ob = torch.from_numpy(obj.astype(np.int64)).to(device)
    yw = torch.from_numpy(yaw).to(device); trt = torch.from_numpy(tr).to(device)
    E, T = len(yaw), len(tmpl)
    out = torch.empty((E, T, 3, 3), dtype=torch.float32, device=device)
    for e0 in range(0, E, env_chunk):
        e1 = min(E, e0 + env_chunk)
        c, s = torch.cos(yw[e0:e1][:, ob]), torch.sin(yw[e0:e1][:, ob])          # [e,T]
        x, y, z = tm[..., 0], tm[..., 1], tm[..., 2]                               # [T,3]
        t = trt[e0:e1][:, ob]                                                      # [e,T,3]
        out[e0:e1, ..., 0] = c[..., None] * x - s[..., None] * y + t[..., None, 0]
        out[e0:e1, ..., 1] = s[..., None] * x + c[..., None] * y + t[..., None, 1]
        out[e0:e1, ..., 2] = z + t[..., None, 2]
    return out


# ------------------------------------------------------------------------------------------ acceleration structure
def _expand10(torch, x):
    x = (x | (x << 16)) & 0x030000FF
    x = (x | (x << 8)) & 0x0300F00F
    x = (x | (x << 4)) & 0x030C30C3
    x = (x | (x << 2)) & 0x09249249
    return x


def build_accel(torch, verts, obj, color):
    """verts [E,T,3,3] f32 tensor; obj [T] or [E,T] int; color [T] or [E,T] (u32 values). Returns the scene dict."""
    E, T = verts.shape[:2]
    dev = verts.device
    BIG = 3.0e38
    c = verts.mean(2)
    lo, hi = c.amin(1, keepdim=True), c.amax(1, keepdim=True)
    q = ((c - lo) / (hi - lo).clamp_min(1e-9) * 1023.0).long().clamp(0, 1023)
    code = (_expand10(torch, q[..., 0]) << 2) | (_expand10(torch, q[..., 1]) << 1) | _expand10(torch, q[..., 2])
    perm = torch.sort(code, dim=1, stable=True).indices                                      # [E,T]
    sv = torch.gather(verts.reshape(E, T, 9), 1, perm[..., None].expand(E, T, 9)).contiguous()
    ob = torch.as_tensor(np.asarray(obj) if not hasattr(obj, "device") else obj, device=dev).long()
    co = torch.as_tensor(np.asarray(color).astype(np.int64) if not hasattr(color, "device") else color, device=dev).long()
    ob = torch.gather(ob.expand(E, T), 1, perm) if ob.dim() == 1 else torch.gather(ob, 1, perm)
    co = torch.gather(co.expand(E, T), 1, perm) if co.dim() == 1 else torch.gather(co, 1, perm)
    co = torch.where(co >= 2**31, co - 2**32, co)
    v3 = sv.view(E, T, 3, 3)
    bmin, bmax = v3.amin(2), v3.amax(2)                                                     # [E,T,3]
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
    nodes = torch.cat([allmn, z, allmx, z], -1).contiguous()                               # [E,2L-1,8]
    NCL = (T + 63) // 64
    cpad = NCL * 64 - T
    cmn, cmx = v3.amin(2), v3.amax(2)
    if cpad:
        cmn = torch.cat([cmn, torch.full((E, cpad, 3), BIG, device=dev)], 1)
        cmx = torch.cat([cmx, torch.full((E, cpad, 3), -BIG, device=dev)], 1)
    cmn, cmx = cmn.view(E, NCL, 64, 3).amin(2), cmx.view(E, NCL, 64, 3).amax(2)
    zc = torch.zeros((E, NCL, 1), device=dev)
    clus = torch.cat([(cmn + cmx) * 0.5, zc, (cmx - cmn) * 0.5, zc], -1).contiguous()
    return dict(verts=sv, tri_id=perm.int().contiguous(), obj=ob.int().contiguous(), color=co.int().contiguous(),
                nodes=nodes, clus=clus, E=E, T=T, L=L, NCL=NCL)


def make_batch(torch, B, T_target, C, device, seed=0, unique=None):
    """Envs: E = B unique posed envs (default) or E = unique (< B) shared layouts, view v -> env (v // C) % E."""
    tm, obj, col, meta = template(T_target, seed)
    E = B if unique is None else min(unique, B)
    yaw, tr = poses(E, seed)
    vw = pose_verts(torch, tm, obj, yaw, tr, device)
    sc = build_accel(torch, vw, obj, col)
    del vw
    view_env = (np.arange(B * C) // C) % E
    sc.update(view_env=torch.from_numpy(view_env.astype(np.int32)).to(device), cp=camera_params(B, C, seed),
              B=B, C=C, V=B * C, meta=meta, tmpl=tm, tmpl_obj=obj, tmpl_col=col, yaw=yaw, tr=tr)
    return sc


def env_world_tris(sc, e):
    """World triangles of env e in TEMPLATE order, exactly the float32 values the GPU renders, [T,3,3]."""
    sv = sc["verts"][e].cpu().numpy().reshape(-1, 3, 3)
    perm = sc["tri_id"][e].cpu().numpy()
    out = np.empty_like(sv)
    out[perm] = sv
    return out


def env_world_tris64(sc, e):
    """Same env posed independently in float64 (cross-check of the torch posing), float32 [T,3,3]."""
    tm, obj = sc["tmpl"], sc["tmpl_obj"]
    yw, tr = sc["yaw"][e][obj].astype(np.float64), sc["tr"][e][obj].astype(np.float64)
    c, s = np.cos(yw), np.sin(yw)
    x, y, z = tm[..., 0].astype(np.float64), tm[..., 1].astype(np.float64), tm[..., 2].astype(np.float64)
    out = np.stack([c[:, None] * x - s[:, None] * y + tr[:, None, 0], s[:, None] * x + c[:, None] * y + tr[:, None, 1],
                    z + tr[:, None, 2]], -1)
    return out.astype(np.float32)


# ------------------------------------------------------------------------------------------ unit scenes (camera space)
def edge_scene(name, H, W):
    """Camera-space unit scenes (identity extrinsics), same cases as 83 plus 'kill' and 'grid'. Returns tris [T,3,3]
    f32, cam [16] f32, cull flag."""
    rng = np.random.default_rng(83)
    cull = False
    if name == "tri1":
        t = orient(np.array([[[-0.37, -0.29, 2.1], [0.41, -0.23, 2.4], [0.05, 0.33, 1.9]]]), (0, 0, 0), False)
    elif name in ("cube", "kill"):
        a, b = math.radians(25), math.radians(30)
        Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
        Rz = np.array([[math.cos(b), -math.sin(b), 0], [math.sin(b), math.cos(b), 0], [0, 0, 1]])
        t = box_tris(0.6, 0.6, 0.6) @ (Rz @ Rx).T + np.array([0.1, -0.05, 3.2])
        if name == "kill":   # 1 triangle + 1 cube, the triangle partly in front of the cube
            t = np.concatenate([np.array([[[-0.9, -0.6, 2.4], [0.2, -0.5, 2.9], [-0.5, 0.5, 2.0]]]), t])
    elif name == "inside_cube":
        t = box_tris(2.0, 2.0, 2.0)
    elif name == "behind":
        t = np.array([[[-0.5, -0.5, -1.0], [0.5, -0.5, -1.2], [0.0, 0.5, -0.8]],
                      [[-0.2, 0.1, -0.01], [0.3, 0.2, -0.02], [0.1, -0.3, -0.03]]])
    elif name == "near_cross1":
        t = np.array([[[0.2, 0.1, 1.5], [-1.5, -0.8, -0.7], [1.3, -1.1, -0.4]]])
    elif name == "near_cross2":
        t = np.array([[[-0.8, 0.4, 1.2], [0.9, 0.5, 2.0], [0.1, -0.9, -0.6]]])
    elif name == "near_slice":
        t = np.array([[[-0.1, -0.1, 0.03], [0.2, -0.05, 0.5], [-0.05, 0.15, 0.4]]])
    elif name == "degenerate":
        t = np.array([[[-0.5, 0.0, 2.0], [0.0, 0.0, 2.0], [0.5, 0.0, 2.0]],
                      [[0.1, 0.1, 2.0], [0.1, 0.1, 2.0], [0.3, 0.2, 2.0]],
                      [[0.2, 0.2, 2.0], [0.2, 0.2, 2.0], [0.2, 0.2, 2.0]],
                      [[-0.3, -0.3, 2.2], [0.25, -0.2, 2.0], [-0.1, 0.3, 2.1]]])
    elif name == "quad":
        p = [[-0.5, -0.4, 2.5], [0.6, -0.4, 2.5], [0.6, 0.5, 2.5], [-0.5, 0.5, 2.5]]
        t = np.array([[p[0], p[1], p[2]], [p[0], p[2], p[3]]])
    elif name == "tiny":
        c = np.stack([rng.uniform(-0.5, 0.5, 300), rng.uniform(-0.4, 0.4, 300), rng.uniform(1, 5, 300)], -1)
        t = c[:, None, :] + rng.uniform(-1, 1, (300, 3, 3)) * rng.uniform(0.002, 0.02, (300, 1, 1))
    elif name == "overlap":
        c = np.stack([rng.uniform(-0.6, 0.6, 40), rng.uniform(-0.5, 0.5, 40), rng.uniform(1, 6, 40)], -1)
        t = c[:, None, :] + rng.uniform(-0.8, 0.8, (40, 3, 3)); t[..., 2] = np.maximum(t[..., 2], 0.3)
    elif name in ("grid", "fan"):
        t = None
    else:
        raise ValueError(name)
    cam = np.zeros(16, np.float32)
    cam[[0, 4, 8]] = 1
    cam[12:] = [0.8 * W, 0.8 * W, W / 2 + 0.37, H / 2 - 0.21]
    if name in ("grid", "fan"):
        sheet, fan = grid_tris(cam, H, W, rng)
        t = sheet if name == "grid" else fan
    return np.asarray(t, np.float32), cam, cull


def grid_tris(cam, H, W, rng, nx=9, ny=7):
    """Watertight sheet covering the whole image (and beyond): jittered vertices, some exactly on pixel centers, and a
    wavy depth, so a coverage count must be exactly 1 everywhere (no cracks, no double hits). Also returns a 12-triangle
    fan whose center vertex sits exactly on a pixel center (count must be <= 1 everywhere, 1 at the center)."""
    fx, fy, cx, cy = [float(v) for v in cam[12:]]
    us = np.linspace(-0.3 * W, 1.3 * W, nx + 1)
    vs = np.linspace(-0.3 * H, 1.3 * H, ny + 1)
    U, Vv = np.meshgrid(us, vs)
    du, dv = us[1] - us[0], vs[1] - vs[0]
    inner = np.zeros_like(U, bool); inner[1:-1, 1:-1] = True
    U = U + inner * rng.uniform(-0.35, 0.35, U.shape) * du
    Vv = Vv + inner * rng.uniform(-0.35, 0.35, U.shape) * dv
    snap = inner & (rng.uniform(size=U.shape) < 0.5)          # half of the inner vertices exactly on pixel centers
    U = np.where(snap, np.floor(U) + 0.5, U); Vv = np.where(snap, np.floor(Vv) + 0.5, Vv)
    Z = 2.0 + 0.4 * np.sin(U / W * 3.1) * np.cos(Vv / H * 2.3)
    P = np.stack([(U - cx) / fx * Z, (Vv - cy) / fy * Z, Z], -1)
    tris = []
    for j in range(ny):
        for i in range(nx):
            a, b, c, d = P[j, i], P[j, i + 1], P[j + 1, i + 1], P[j + 1, i]
            if (i + j) % 2:
                tris += [[a, b, c], [a, c, d]]
            else:
                tris += [[a, b, d], [b, c, d]]
    # a 12-triangle fan around one vertex placed exactly on a pixel center, in front of the sheet
    ctr_u, ctr_v = math.floor(W / 2) + 0.5, math.floor(H / 2) + 0.5
    zc = 1.5
    C0 = np.array([(ctr_u - cx) / fx * zc, (ctr_v - cy) / fy * zc, zc])
    ring = [np.array([(ctr_u + 0.25 * W * math.cos(a) - cx) / fx * zc, (ctr_v + 0.25 * H * math.sin(a) - cy) / fy * zc, zc])
            for a in np.linspace(0, 2 * math.pi, 13)[:-1]]
    fan = [[C0, ring[k], ring[(k + 1) % 12]] for k in range(12)]
    return np.array(tris), np.array(fan)
