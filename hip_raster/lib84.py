"""ctypes wrapper of librender84.so. Outputs are torch GPU tensors written in place by the HIP kernels (zero host copy):
the library is loaded AFTER torch, so it binds to the HIP runtime torch already loaded (same soname), and every call
runs on torch's current stream. Outputs: depth [V,H,W] f32 (0 = no hit), rgba [V,H,W,4] u8, seg [V,H,W] i32 (object /
instance id, -1 = none), tri [V,H,W] i32 (template triangle id, optional)."""
import ctypes
import json
import torch

P = ctypes.c_void_p
I, F, D, LL = ctypes.c_int, ctypes.c_float, ctypes.c_double, ctypes.c_longlong
SCENE = [P, P, P, P, P, P, I, I, I]          # verts, tri_id, obj, color, nodes, clus, T, L, NCL


def _p(t):
    return P(t.data_ptr()) if t is not None else P(0)


class Lib:
    def __init__(self, path):
        self.L = L = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        L.r84_error.restype = ctypes.c_char_p
        L.r84_info.argtypes = [ctypes.c_char_p, I]
        L.r84_ptr_test.argtypes = [P, I, P]
        L.r84_ctx_create.restype = P
        L.r84_ctx_free.argtypes = [P]
        L.r84_raster_prepare.argtypes = [P] + SCENE + [I, P, P, I, I, F, F, I, I, I, F, P]
        L.r84_raster_run.argtypes = [P] + SCENE + [I, P, P, I, I, F, F, I, I, I, I, P, P, P, P, P, I,
                                                   ctypes.POINTER(D)]
        L.r84_raster_check.argtypes = [P, ctypes.POINTER(LL), P]
        L.r84_raycast_run.argtypes = SCENE + [I, P, P, I, I, I, F, F, F, I, I, P, P, P, P]

    def err(self):
        return self.L.r84_error().decode()

    def ok(self, rc, what):
        if rc != 0:
            raise RuntimeError(f"{what}: rc={rc} {self.err()}")

    def info(self):
        b = ctypes.create_string_buffer(2048)
        self.ok(self.L.r84_info(b, 2048), "info")
        return json.loads(b.value.decode())

    def ptr_test(self, n=4096):
        """Kernel writes into a torch-allocated tensor: proves the shared HIP runtime / zero-copy path."""
        t = torch.zeros(n, device="cuda")
        self.ok(self.L.r84_ptr_test(_p(t), n, P(torch.cuda.current_stream().cuda_stream)), "ptr_test")
        exp = 0.5 * torch.arange(n, device="cuda", dtype=torch.float32)
        return bool(torch.equal(t, exp))


def stream():
    return P(torch.cuda.current_stream().cuda_stream)


def scene_args(sc):
    return [_p(sc["verts"]), _p(sc["tri_id"]), _p(sc["obj"]), _p(sc["color"]), _p(sc["nodes"]), _p(sc["clus"]),
            sc["T"], sc["L"], sc["NCL"]]


def alloc_out(V, H, W, tri=False, seg=True):
    o = dict(depth=torch.empty((V, H, W), dtype=torch.float32, device="cuda"),
             rgba=torch.empty((V, H, W), dtype=torch.int32, device="cuda"),
             seg=torch.empty((V, H, W), dtype=torch.int32, device="cuda"))
    o["tri"] = torch.empty((V, H, W), dtype=torch.int32, device="cuda") if tri else None
    return o


def rgba_u8(o):
    return o["rgba"].view(torch.uint8).view(*o["rgba"].shape, 4)


class Raster:
    """Batched rasterizer. prepare() sizes the scratch buffers (host sync); run() is async on torch's stream."""

    def __init__(self, lib):
        self.lib = lib
        self.ctx = P(lib.L.r84_ctx_create())
        self.key = None

    def __del__(self):
        try:
            self.lib.L.r84_ctx_free(self.ctx)
        except Exception:
            pass

    def prepare(self, sc, cams, view_env, H, W, zn=0.05, zf=100.0, tile=16, cull=1, chunk=1024, margin=1.25):
        V = cams.shape[0]
        self.lib.ok(self.lib.L.r84_raster_prepare(self.ctx, *scene_args(sc), V, _p(view_env), _p(cams), H, W, zn, zf,
                                                  tile, cull, chunk, margin, stream()), "raster_prepare")
        self.key = (V, H, W, tile)

    def run(self, sc, cams, view_env, H, W, out, zn=0.05, zf=100.0, tile=16, cull=1, fine=0, count_mode=0, profile=False):
        V = cams.shape[0]
        st = (D * 5)()
        self.lib.ok(self.lib.L.r84_raster_run(self.ctx, *scene_args(sc), V, _p(view_env), _p(cams), H, W, zn, zf, tile,
                                              cull, fine, count_mode, _p(out["depth"]), _p(out["rgba"]), _p(out["seg"]),
                                              _p(out["tri"]), stream(), 1 if profile else 0, st), "raster_run")
        return dict(zip(["setup", "scan", "bin", "fine", "total"], [round(x, 4) for x in st])) if profile else None

    def check(self):
        st = (LL * 4)()
        of = self.lib.L.r84_raster_check(self.ctx, st, stream())
        return of, dict(recs=st[0], entries=st[1], rec_cap=st[2], ent_cap=st[3])


def raycast(lib, sc, cams, view_env, H, W, out, lidar=0, elev=0.0, zn=0.05, zf=100.0, cull=1, chunk=65535):
    V = cams.shape[0]
    lib.ok(lib.L.r84_raycast_run(*scene_args(sc), V, _p(view_env), _p(cams), H, W, lidar, elev, zn, zf, cull, chunk,
                                 _p(out["depth"]), _p(out["seg"]), _p(out["tri"]), stream()), "raycast_run")
