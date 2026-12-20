#!/usr/bin/env python3
"""Idea 85 scene + geometry helpers (numpy + mujoco only, no torch: imported by the OSMesa pool workers and by the
mujoco_warp process too).

Scene: MuJoCo Menagerie Franka Emika Panda (pinned commit, every file sha256-checked against menagerie_panda.sha256)
included from a wrapper MJCF that adds a floor box, a table, 5 free objects (box, sphere, cylinder, capsule, ellipsoid)
and 2 cameras: cam0 'vz85_front' (fixed, fovy 55) and cam1 'vz85_track' (mode=targetbody on the hand, fovy 65, so its
pose differs per env). Fallback if the download fails: an inline capsule arm with the same extras (no meshes).

Rendering set = what MuJoCo's renderer and mujoco_warp draw by default: geoms in groups 0-2 with alpha > 0 (the
Panda's group-3 collision geoms are hidden). Geom -> triangles in the geom frame: mesh geoms from mesh_vert/mesh_face,
primitives tessellated (box exact; sphere/ellipsoid/capsule/cylinder 32 slices). World = geom_xmat @ local + geom_xpos.

Camera: MuJoCo camera frame (cam_xmat columns) is x right, y up, looking along -z; render83 wants OpenCV world->camera
(x right, y down, z forward): R = (cam_xmat @ diag(1,-1,-1)).T, t = -R @ cam_xpos. Intrinsics from cam_fovy (vertical,
degrees): fy = (H/2)/tan(fovy/2), fx = fy (square pixels), cx = W/2, cy = H/2 (pixel centers at i + 0.5, as in GL).
"""
import hashlib, json, math, os, sys, time, urllib.request
import numpy as np

MENAGERIE_REPO = "google-deepmind/mujoco_menagerie"
MENAGERIE_SHA = "c78175e250ba36b0c131b8886bdce64eb77bb22a"      # main @ 2026-12-14 (verified via GitHub API 2026-12-19)
ROBOT_DIR = "franka_emika_panda"
RAW_URL = "https://raw.githubusercontent.com/{repo}/{sha}/{dir}/{rel}"
HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "menagerie_panda.sha256")
MUJOCO_PIN = "3.9.0"                    # = the mujoco pin in AMD-Ecosystem/mujoco_warp docker/rocm/Dockerfile
GEOM_GROUPS = (0, 1, 2)
NEAR_M, FAR_M = 0.05, 30.0              # = render83.NEAR; far only matters for the GL depth buffer
NSEG, NRING = 32, 16
PRICE_H = 1.99
CAMS = [dict(name="vz85_front", pos=(1.55, -1.05, 1.15), target=(0.42, 0.0, 0.32), fovy=55.0),
        dict(name="vz85_track", pos=(1.15, 0.95, 1.05), target_body="hand", fovy=65.0)]
TABLE_TOP = 0.40

_MJ = None


def mj():
    global _MJ
    if _MJ is None:
        if sys.platform == "darwin":                   # Mac dev runs only import mujoco (no GL context is created)
            os.environ.setdefault("MUJOCO_GL", "cgl")
        else:
            os.environ.setdefault("MUJOCO_GL", "osmesa")
            os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
        import mujoco
        _MJ = mujoco
    return _MJ


# ------------------------------------------------------------------------------------------------ files / json
def jmerge(path, key, value):
    """Read-modify-write one top-level key of the shared result JSON (phases run sequentially)."""
    R = {}
    if os.path.exists(path):
        try:
            R = json.load(open(path))
        except Exception:
            R = {}
    R[key] = value
    tmp = path + ".tmp"
    json.dump(R, open(tmp, "w"), indent=1, default=float)
    os.replace(tmp, path)
    return R


def read_manifest(path=MANIFEST):
    out = []
    for ln in open(path):
        ln = ln.strip()
        if ln:
            h, rel = ln.split(None, 1)
            out.append((h, rel.strip()))
    return out


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_dir(robot_dir, manifest=MANIFEST):
    bad = []
    for h, rel in read_manifest(manifest):
        p = os.path.join(robot_dir, rel)
        if not os.path.exists(p) or sha256_file(p) != h:
            bad.append(rel)
    return bad


def fetch_menagerie(dest_root, timeout=60, retries=2):
    """Download panda.xml + its assets at MENAGERIE_SHA into dest_root/franka_emika_panda, sha256-verified."""
    rd = os.path.join(dest_root, ROBOT_DIR)
    os.makedirs(os.path.join(rd, "assets"), exist_ok=True)
    t0 = time.time()

    def one(item):
        h, rel = item
        p = os.path.join(rd, rel)
        if os.path.exists(p) and sha256_file(p) == h:
            return 0
        url = RAW_URL.format(repo=MENAGERIE_REPO, sha=MENAGERIE_SHA, dir=ROBOT_DIR, rel=rel)
        err = None
        for _ in range(retries + 1):
            try:
                data = urllib.request.urlopen(url, timeout=timeout).read()
                if hashlib.sha256(data).hexdigest() != h:
                    err = f"sha256 mismatch {rel}"; continue
                open(p + ".part", "wb").write(data); os.replace(p + ".part", p)
                return len(data)
            except Exception as e:
                err = f"{rel}: {str(e)[:120]}"
        raise RuntimeError("menagerie fetch failed: " + str(err))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        sizes = list(ex.map(one, read_manifest()))
    nbytes = sum(sizes); fetched = sum(1 for x in sizes if x)
    return dict(dir=rd, fetched=fetched, bytes=nbytes, secs=round(time.time() - t0, 1))


# ------------------------------------------------------------------------------------------------ MJCF
def _xyaxes(pos, target):
    f = np.asarray(target, float) - np.asarray(pos, float); f /= np.linalg.norm(f)
    x = np.cross(f, [0.0, 0.0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(x, f)                                # camera up; camera -z = f
    return " ".join(f"{v:.6f}" for v in np.concatenate([x, y]))


def _extras_xml():
    c0, c1 = CAMS
    return f"""
  <visual><global offwidth="1024" offheight="1024"/><quality shadowsize="0"/></visual>
  <worldbody>
    <light name="vz85_sun" pos="0.5 -0.5 3" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="box" size="1.6 1.6 0.02" pos="0 0 -0.02" rgba="0.72 0.72 0.70 1"/>
    <body name="table" pos="0.62 0 {TABLE_TOP / 2}">
      <geom name="table_top" type="box" size="0.28 0.42 {TABLE_TOP / 2}" rgba="0.55 0.40 0.28 1"/>
    </body>
    <body name="obj_box" pos="0.5 -0.2 0.47"><freejoint/><geom name="obj_box" type="box" size="0.03 0.03 0.03" rgba="0.85 0.2 0.2 1"/></body>
    <body name="obj_sphere" pos="0.6 0.1 0.47"><freejoint/><geom name="obj_sphere" type="sphere" size="0.035" rgba="0.2 0.35 0.9 1"/></body>
    <body name="obj_cyl" pos="0.7 -0.1 0.47"><freejoint/><geom name="obj_cyl" type="cylinder" size="0.03 0.04" rgba="0.2 0.8 0.3 1"/></body>
    <body name="obj_capsule" pos="0.55 0.25 0.47"><freejoint/><geom name="obj_capsule" type="capsule" size="0.025 0.04" rgba="0.95 0.8 0.1 1"/></body>
    <body name="obj_ellipsoid" pos="0.75 0.2 0.47"><freejoint/><geom name="obj_ellipsoid" type="ellipsoid" size="0.05 0.03 0.025" rgba="0.8 0.3 0.8 1"/></body>
    <camera name="{c0['name']}" pos="{' '.join(map(str, c0['pos']))}" xyaxes="{_xyaxes(c0['pos'], c0['target'])}" fovy="{c0['fovy']}"/>
    <camera name="{c1['name']}" mode="targetbody" target="{c1['target_body']}" pos="{' '.join(map(str, c1['pos']))}" fovy="{c1['fovy']}"/>
  </worldbody>
"""


def wrapper_xml():
    return f'<mujoco model="vz85_panda_scene">\n  <include file="panda.xml"/>\n{_extras_xml()}</mujoco>\n'


def builtin_xml():
    """Fallback: 7-DoF capsule arm + 2-finger gripper (body 'hand'), same extras. No external files."""
    links = [(0.10, "0 0 1", 0.055, (-2.9, 2.9)), (0.30, "0 1 0", 0.05, (-1.7, 1.7)), (0.10, "0 0 1", 0.045, (-2.9, 2.9)),
             (0.28, "0 1 0", 0.045, (-3.0, -0.1)), (0.10, "0 0 1", 0.04, (-2.9, 2.9)), (0.12, "0 1 0", 0.04, (-0.1, 3.7)),
             (0.06, "0 0 1", 0.035, (-2.9, 2.9))]
    body = ""; close = ""
    for i, (L, ax, r, rg) in enumerate(links):
        body += (f'<body name="link{i + 1}" pos="0 0 {0.12 if i == 0 else links[i - 1][0]}">'
                 f'<joint name="joint{i + 1}" axis="{ax}" range="{rg[0]} {rg[1]}" damping="1"/>'
                 f'<geom type="capsule" fromto="0 0 0 0 0 {L}" size="{r}" rgba="0.92 0.92 0.92 1"/>')
        close += "</body>"
    hand = ('<body name="hand" pos="0 0 0.06"><geom type="box" size="0.03 0.09 0.025" rgba="0.25 0.25 0.25 1"/>'
            '<body name="lf" pos="0 0.04 0.06"><joint name="f1" type="slide" axis="0 1 0" range="0 0.04"/>'
            '<geom type="box" size="0.01 0.008 0.03" rgba="0.3 0.3 0.3 1"/></body>'
            '<body name="rf" pos="0 -0.04 0.06"><joint name="f2" type="slide" axis="0 -1 0" range="0 0.04"/>'
            '<geom type="box" size="0.01 0.008 0.03" rgba="0.3 0.3 0.3 1"/></body></body>')
    acts = "".join(f'<position joint="joint{i + 1}" kp="400" ctrlrange="{lk[3][0]} {lk[3][1]}"/>' for i, lk in enumerate(links))
    return (f'<mujoco model="vz85_builtin_arm"><compiler autolimits="true"/>\n<worldbody>'
            f'<body name="link0"><geom type="cylinder" size="0.08 0.06" pos="0 0 0.06" rgba="0.9 0.9 0.9 1"/>'
            f'{body}{hand}{close}</body></worldbody>\n<actuator>{acts}</actuator>\n'
            + _extras_xml() + "</mujoco>\n")


def load_scene(scratch, allow_fetch=True, force_builtin=False, robot_dir=None):
    """-> (MjModel, info). Compiles the Panda wrapper (fetching if needed) or the builtin fallback; sets the GL
    near/far to NEAR_M/FAR_M meters and saves the compiled model to scratch/scene85.mjb for the other processes."""
    m_ = mj()
    os.makedirs(scratch, exist_ok=True)
    info = dict(mujoco=m_.__version__, menagerie_repo=MENAGERIE_REPO, menagerie_sha=MENAGERIE_SHA, robot=ROBOT_DIR,
                manifest_sha256=sha256_file(MANIFEST))
    model = None
    if not force_builtin:
        rd = robot_dir or os.path.join(scratch, "menagerie", ROBOT_DIR)
        try:
            bad = verify_dir(rd)
            if bad:
                if not allow_fetch:
                    raise RuntimeError(f"{len(bad)} files missing/mismatched and fetch disabled")
                info["fetch"] = fetch_menagerie(os.path.dirname(rd))
                bad = verify_dir(rd)
                if bad:
                    raise RuntimeError(f"still {len(bad)} bad files after fetch")
            wx = os.path.join(rd, "vz85_scene.xml")
            open(wx, "w").write(wrapper_xml())
            t0 = time.time()
            model = m_.MjModel.from_xml_path(wx)
            info.update(source="menagerie_panda", xml=wx, compile_s=round(time.time() - t0, 2))
        except Exception as e:
            info["fallback_reason"] = str(e)[:400]
            model = None
    if model is None:
        bx = os.path.join(scratch, "vz85_builtin.xml")
        open(bx, "w").write(builtin_xml())
        model = m_.MjModel.from_xml_path(bx)
        info.update(source="builtin_capsule_arm (fallback)", xml=bx)
    ext = float(model.stat.extent)
    model.vis.map.znear = NEAR_M / ext
    model.vis.map.zfar = FAR_M / ext
    info.update(extent=ext, znear_m=NEAR_M, zfar_m=FAR_M, nq=int(model.nq), nbody=int(model.nbody),
                ngeom=int(model.ngeom), nmesh=int(model.nmesh), ncam=int(model.ncam), nu=int(model.nu),
                mesh_faces_total=int(model.nmeshface) if hasattr(model, "nmeshface") else None)
    mjb = os.path.join(scratch, "scene85.mjb")
    m_.mj_saveModel(model, mjb, None)
    info["mjb"] = mjb
    return model, info


# ------------------------------------------------------------------------------------------------ geometry
def _orient_out(tris, center=(0.0, 0.0, 0.0)):
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    d = ((tris.mean(1) - np.asarray(center)) * n).sum(-1)
    out = tris.copy()
    f = d < 0
    out[f, 1], out[f, 2] = tris[f, 2], tris[f, 1]
    return out


def box_local(hx, hy, hz):
    P = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    faces = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    T = []
    for a, b, c, d in faces:
        T += [[P[a], P[b], P[c]], [P[a], P[c], P[d]]]
    return _orient_out(np.array(T))


def _revolve(profile, nseg):
    """profile [(r, z)] bottom->top; r = 0 at the poles. Surface of revolution about z, outward winding."""
    ang = 2 * np.pi * np.arange(nseg) / nseg
    V = np.array([[[r * math.cos(a), r * math.sin(a), z] for a in ang] for r, z in profile])
    T = []
    for i in range(len(profile) - 1):
        for j in range(nseg):
            j1 = (j + 1) % nseg
            q = (V[i, j], V[i, j1], V[i + 1, j1], V[i + 1, j])
            if profile[i][0] > 0 or profile[i + 1][0] > 0:
                if profile[i][0] == 0:
                    T.append([q[0], q[2], q[3]])
                elif profile[i + 1][0] == 0:
                    T.append([q[0], q[1], q[2]])
                else:
                    T += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
    return _orient_out(np.array(T))   # convex, centered at the origin -> outward = normal . centroid > 0


def sphere_local(r, nseg=NSEG, nring=NRING):
    prof = [(r * math.sin(math.pi * k / nring), -r * math.cos(math.pi * k / nring)) for k in range(nring + 1)]
    prof[0] = (0.0, -r); prof[-1] = (0.0, r)
    return _revolve(prof, nseg)


def capsule_local(r, hl, nseg=NSEG, nring=NRING // 2):
    prof = [(r * math.sin(0.5 * math.pi * k / nring), -hl - r * math.cos(0.5 * math.pi * k / nring)) for k in range(nring + 1)]
    prof += [(r * math.cos(0.5 * math.pi * k / nring), hl + r * math.sin(0.5 * math.pi * k / nring)) for k in range(nring + 1)]
    prof[0] = (0.0, -hl - r); prof[-1] = (0.0, hl + r)
    return _revolve(prof, nseg)


def cylinder_local(r, hl, nseg=NSEG):
    return _revolve([(0.0, -hl), (r, -hl), (r, hl), (0.0, hl)], nseg)


def geom_local_tris(m, g):
    """-> [n,3,3] float64 triangles in the geom frame, or (None, reason)."""
    M = mj()
    GT = M.mjtGeom
    t = int(m.geom_type[g]); s = np.asarray(m.geom_size[g], float)
    if t == GT.mjGEOM_BOX:
        return box_local(*s), None
    if t == GT.mjGEOM_SPHERE:
        return sphere_local(s[0]), None
    if t == GT.mjGEOM_ELLIPSOID:
        return sphere_local(1.0) * s[None, None, :], None
    if t == GT.mjGEOM_CAPSULE:
        return capsule_local(s[0], s[1]), None
    if t == GT.mjGEOM_CYLINDER:
        return cylinder_local(s[0], s[1]), None
    if t == GT.mjGEOM_PLANE:
        hx = s[0] if s[0] > 0 else FAR_M; hy = s[1] if s[1] > 0 else FAR_M
        P = np.array([[-hx, -hy, 0], [hx, -hy, 0], [hx, hy, 0], [-hx, hy, 0]], float)
        return np.array([[P[0], P[1], P[2]], [P[0], P[2], P[3]]]), None
    if t == GT.mjGEOM_MESH:
        mid = int(m.geom_dataid[g])
        va, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        fa, fn = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
        V = np.asarray(m.mesh_vert[va:va + vn], float)
        F = np.asarray(m.mesh_face[fa:fa + fn], np.int64)
        return V[F], None
    return None, f"geom type {t} not supported (hfield/sdf/...)"


def geom_color(m, g):
    rgba = np.asarray(m.geom_rgba[g], float)
    mid = int(m.geom_matid[g])
    if mid >= 0 and np.allclose(rgba, [0.5, 0.5, 0.5, 1.0]):
        rgba = np.asarray(m.mat_rgba[mid], float)
    return rgba


def visible_geoms(m, groups=GEOM_GROUPS):
    return [g for g in range(m.ngeom) if int(m.geom_group[g]) in groups and geom_color(m, g)[3] > 0]


def build_template(m, groups=GEOM_GROUPS):
    """-> dict(local [T,3,3] f32 geom-frame triangles, tg [T] index into sel, sel [Gs] geom ids, oid [T] geom id,
    color [T,3], per-type counts, skipped)."""
    M = mj()
    sel, loc, tg, col, skipped, by_type = [], [], [], [], [], {}
    for g in visible_geoms(m, groups):
        tri, why = geom_local_tris(m, g)
        if tri is None:
            skipped.append(dict(geom=g, reason=why)); continue
        k = len(sel); sel.append(g)
        loc.append(tri); tg.append(np.full(len(tri), k, np.int64))
        col.append(np.repeat(geom_color(m, g)[None, :3], len(tri), 0))
        tn = M.mjtGeom(int(m.geom_type[g])).name.replace("mjGEOM_", "").lower()
        by_type[tn] = by_type.get(tn, 0) + len(tri)
    local = np.concatenate(loc).astype(np.float32)
    tg = np.concatenate(tg)
    sel = np.array(sel, np.int64)
    return dict(local=local, tg=tg, sel=sel, oid=sel[tg].astype(np.int32), color=np.concatenate(col).astype(np.float32),
                T=int(len(local)), ngeom_sel=int(len(sel)), tris_by_type=by_type, skipped=skipped)


# ------------------------------------------------------------------------------------------------ poses
def make_qpos(m, B, seed=0, nsteps=5):
    """B random configurations: joints uniform inside their ranges (10% margin), objects dropped on the table with
    random xy/yaw, actuators commanded to hold the sampled pose, then mj_step x nsteps. -> qpos [B, nq] float64."""
    M = mj()
    rng = np.random.default_rng(seed)
    d = M.MjData(m)
    out = np.zeros((B, m.nq))
    JT = M.mjtJoint
    limited = getattr(m, "jnt_limited", None)
    for b in range(B):
        M.mj_resetData(m, d)
        for j in range(m.njnt):
            a = int(m.jnt_qposadr[j]); t = int(m.jnt_type[j])
            if t in (JT.mjJNT_HINGE, JT.mjJNT_SLIDE):
                lo, hi = (float(m.jnt_range[j][0]), float(m.jnt_range[j][1]))
                if (limited is not None and not limited[j]) or hi <= lo:
                    lo, hi = (-math.pi, math.pi) if t == JT.mjJNT_HINGE else (-0.05, 0.05)
                mg = 0.1 * (hi - lo)
                d.qpos[a] = rng.uniform(lo + mg, hi - mg)
            elif t == JT.mjJNT_FREE:
                yaw = rng.uniform(0, 2 * math.pi)
                d.qpos[a:a + 3] = [rng.uniform(0.42, 0.82), rng.uniform(-0.32, 0.32), TABLE_TOP + 0.07]
                d.qpos[a + 3:a + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        for u in range(m.nu):
            lo, hi = float(m.actuator_ctrlrange[u][0]), float(m.actuator_ctrlrange[u][1])
            if int(m.actuator_trntype[u]) == int(M.mjtTrn.mjTRN_JOINT):
                v = d.qpos[int(m.jnt_qposadr[int(m.actuator_trnid[u][0])])]
            else:
                v = 0.5 * (lo + hi)
            d.ctrl[u] = np.clip(v, lo, hi) if m.actuator_ctrllimited[u] else v
        for _ in range(nsteps):
            M.mj_step(m, d)
        out[b] = d.qpos
    return out


def extract_poses(m, qpos, sel):
    """mj_kinematics + mj_camlight per env -> geom poses [B,Gs,12] (xpos, xmat row-major) and cams [B,ncam,12],
    float64, plus the measured CPU cost per env (the 'pose extraction' a CPU-sim pipeline pays)."""
    M = mj()
    d = M.MjData(m)
    B = len(qpos)
    G = np.zeros((B, len(sel), 12)); C = np.zeros((B, m.ncam, 12))
    t0 = time.perf_counter()
    for b in range(B):
        d.qpos[:] = qpos[b]
        M.mj_kinematics(m, d); M.mj_camlight(m, d)
        G[b, :, :3] = d.geom_xpos[sel]; G[b, :, 3:] = d.geom_xmat[sel]
        C[b, :, :3] = d.cam_xpos; C[b, :, 3:] = d.cam_xmat
    us = 1e6 * (time.perf_counter() - t0) / max(B, 1)
    return G, C, us


def cam_intrinsics(m, cam, H, W):
    if m.cam_sensorsize[cam][1] != 0 or int(m.cam_projection[cam]) != 0:
        raise NotImplementedError("only perspective fovy cameras without sensor intrinsics are converted")
    fy = (H / 2.0) / math.tan(math.radians(float(m.cam_fovy[cam])) / 2.0)
    return np.array([fy, fy, W / 2.0, H / 2.0])


def cam_extrinsics(Cpose):
    """Cpose [...,12] (MuJoCo cam_xpos, cam_xmat) -> OpenCV world->camera Rt [...,3,4]."""
    p = Cpose[..., :3]; X = Cpose[..., 3:].reshape(Cpose.shape[:-1] + (3, 3))
    R = np.swapaxes(X * np.array([1.0, -1.0, -1.0]), -1, -2)       # (X @ diag(1,-1,-1)).T
    t = -np.einsum("...ij,...j->...i", R, p)
    return np.concatenate([R, t[..., None]], -1)


def world_tris_np(tm, G):
    """numpy world triangles for one env: G [Gs,12] -> [T,3,3]."""
    R = G[:, 3:].reshape(-1, 3, 3)[tm["tg"]]; p = G[:, :3][tm["tg"]]
    return np.einsum("tij,tvj->tvi", R, tm["local"].astype(np.float64)) + p[:, None, :]


# ------------------------------------------------------------------------------------------------ CPU references
def mjray_frame(m, qpos, cam, H, W):
    """Independent CPU reference from MuJoCo's own exact geometry: mj_ray per pixel center through the same pinhole
    (OpenCV convention converted from the MuJoCo camera). -> planar depth [H,W] (0 = miss), geom id [H,W] (-1 = miss)."""
    M = mj()
    d = M.MjData(m); d.qpos[:] = qpos
    M.mj_kinematics(m, d); M.mj_camlight(m, d)
    K = cam_intrinsics(m, cam, H, W)
    Rt = cam_extrinsics(np.concatenate([d.cam_xpos[cam], d.cam_xmat[cam]]))
    R = Rt[:, :3]; o = np.array(d.cam_xpos[cam], float)
    grp = np.zeros(6, np.uint8); grp[list(GEOM_GROUPS)] = 1
    gid = np.zeros(1, np.int32)
    depth = np.zeros((H, W)); seg = np.full((H, W), -1, np.int64)
    for i in range(H):
        for j in range(W):
            dc = np.array([(j + 0.5 - K[2]) / K[0], (i + 0.5 - K[3]) / K[1], 1.0])
            n = np.linalg.norm(dc)
            vw = R.T @ (dc / n)
            dist = M.mj_ray(m, d, o, vw, grp, 1, -1, gid)
            if dist >= 0 and gid[0] >= 0:
                depth[i, j] = dist / n
                seg[i, j] = gid[0]
    return depth, seg


# ------------------------------------------------------------------------------------------------ metrics
def edge_mask(seg):
    """True where a pixel's 3x3 neighborhood (within 1 px) holds a different label."""
    H, W = seg.shape
    p = np.pad(seg, 1, mode="edge")
    e = np.zeros((H, W), bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                e |= p[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] != seg
    return e


def compare_frames(od, os_, rd, rs, max_depth_samples=4_000_000):
    """ours depth/seg [N,H,W] vs reference depth/seg [N,H,W] (depth 0 / seg -1 = background).
    Edge = within 1 px of a REFERENCE seg boundary (incl. object/background). Off-edge stats:
    seg_match_pct over pixels where either side hits; cov_mismatch_pct over all off-edge pixels;
    depth abs error over off-edge pixels both hit. Plus a flip diagnostic (orientation bugs)."""
    od = np.asarray(od, np.float64); rd = np.asarray(rd, np.float64)
    os_ = np.asarray(os_, np.int64); rs = np.asarray(rs, np.int64)
    N = od.shape[0]
    n_either = n_match = n_off = n_cov = n_pix = n_edge = n_match_all = 0
    dz_all, per_frame = [], []
    flips = dict(none=[0, 0], ud=[0, 0], lr=[0, 0])
    for f in range(N):
        e = edge_mask(rs[f]); off = ~e
        oh, rh = os_[f] >= 0, rs[f] >= 0
        either = off & (oh | rh)
        m_ = (os_[f] == rs[f])
        a, b = int(either.sum()), int((m_ & either).sum())
        n_either += a; n_match += b
        n_off += int(off.sum()); n_cov += int((off & (oh != rh)).sum())
        n_pix += off.size; n_edge += int(e.sum()); n_match_all += int(m_.sum())
        both = off & oh & rh & (od[f] > 0) & (rd[f] > 0)
        dz_all.append(np.abs(od[f] - rd[f])[both])
        per_frame.append(100.0 * b / max(a, 1))
        for k, R in (("none", rs[f]), ("ud", rs[f][::-1]), ("lr", rs[f][:, ::-1])):
            ee = off & ((os_[f] >= 0) | (R >= 0))
            flips[k][0] += int(((os_[f] == R) & ee).sum()); flips[k][1] += int(ee.sum())
    dz = np.concatenate(dz_all) if dz_all else np.zeros(0)
    if dz.size > max_depth_samples:
        dz = np.random.default_rng(0).choice(dz, max_depth_samples, replace=False)
    fl = {k: round(100.0 * v[0] / max(v[1], 1), 3) for k, v in flips.items()}
    return dict(frames=N, seg_match_offedge_pct=round(100.0 * n_match / max(n_either, 1), 4),
                seg_match_all_px_pct=round(100.0 * n_match_all / max(n_pix, 1), 4),
                cov_mismatch_offedge_pct=round(100.0 * n_cov / max(n_off, 1), 4),
                edge_px_pct=round(100.0 * n_edge / max(n_pix, 1), 3), either_hit_offedge_px=n_either,
                depth_px=int(dz.size),
                depth_med_m=float(np.median(dz)) if dz.size else None,
                depth_p99_m=float(np.percentile(dz, 99)) if dz.size else None,
                depth_max_m=float(dz.max()) if dz.size else None,
                worst_frame_seg_pct=round(min(per_frame), 3) if per_frame else None,
                flip_diag_seg_pct=fl, best_flip=max(fl, key=fl.get))


if __name__ == "__main__":
    # scene85.py exit <85_render.json> <phase> <rc> <log>: record a phase's exit code + log tail in the result JSON
    if len(sys.argv) >= 5 and sys.argv[1] == "exit":
        tail = ""
        if len(sys.argv) > 5 and os.path.exists(sys.argv[5]):
            tail = open(sys.argv[5], errors="replace").read()[-1500:]
        jmerge(sys.argv[2], "exit_" + sys.argv[3], dict(rc=int(sys.argv[4]), log_tail=tail))
        sys.exit(0)
    print("usage: scene85.py exit <json> <phase> <rc> [log]"); sys.exit(2)
