// Idea 84: AMD-native software renderer for batched robot-sim RGB-D(+seg) on MI300X (gfx942, CDNA3, wave64, no raster/RT
// hardware). Two paths over the SAME per-env scene buffers:
//   (A) tile-binned triangle rasterizer in the style of Laine & Karras 2011:
//       setup (transform, cluster frustum cull, near clip, snap, cull, plane) -> per-tile counts -> scan -> bin ->
//       fine raster per tile (variant "reg": one lane per pixel, triangles staged in LDS, depth in registers;
//       variant "lds": one lane per triangle, packed 64-bit atomicMin(depth|tri) into an LDS z-buffer) -> resolve.
//   (B) BVH ray caster (implicit binary tree over Morton-sorted triangles, leaf = 4 tris), pinhole depth or lidar scan.
// Conventions: world z-up, OpenCV camera (x right, y down, z forward), cam = [R(9 row-major, world->cam), t(3), fx, fy,
// cx, cy]; pixel (px,py) samples at (px+0.5, py+0.5); depth = camera z (pinhole) or range (lidar), 0 = no hit.
// Fixed point: 4 subpixel bits; edge functions exact in int64 (int32 per pixel when the tile range fits), top-left
// style tie rule -> shared edges are watertight (no cracks, no double hits).
// All entry points take DEVICE pointers and a hipStream_t, so torch tensors are written in place (zero host copy).
// Build: hipcc -O3 --offload-arch=gfx942 -ffp-contract=off -fPIC -shared -o librender84.so render84.hip
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <vector>

#define SUB 16
#define HALF 8
#define CLW 64          // triangles per cluster = one wave64
#define LEAF 4          // triangles per BVH leaf
#define NOHIT 0x7fffffff
#define SNAPLIM 16777216.f   // |screen coord| clamp in pixels (2^24) keeps int64 edge math exact

static char g_err[1024] = "";
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
  snprintf(g_err, sizeof g_err, "%s:%d %s -> %s", __FILE__, __LINE__, #x, hipGetErrorString(e_)); return -1; } } while (0)
#define CKL() CK(hipGetLastError())

struct Cam { float R[9]; float t[3]; float fx, fy, cx, cy; };
struct Rec {                 // one screen triangle after setup (48 bytes)
  int x[3], y[3];            // snapped subpixel coords, positive orientation
  float P, Q, Rz;            // inverse depth plane: 1/z = P*px + Q*py + Rz (pixel index coords)
  int tri;                   // sorted triangle index within the env
  short bx0, by0, bx1, by1;  // covered pixel bbox, inclusive, clipped to the image
};
struct TT {                  // one triangle prepared for one tile (64 bytes, lives in LDS)
  int a[3], b[3], e[3];      // per-pixel steps and value at the tile origin (incl. tie bias), int32 exact
  float P, Q, Rz;            // tile-relative inverse depth plane
  int tri, flag, ridx, pad;  // flag 0 = int32 path, 1 = rejected for this tile, 2 = int64 slow path
};

__device__ __forceinline__ void load_cam(const float* __restrict__ cams, int v, Cam& c) {
  const float* p = cams + (size_t)v * 16;
  float* q = (float*)&c;
#pragma unroll
  for (int i = 0; i < 16; ++i) q[i] = p[i];
}

// ------------------------------------------------------------------------------------------------ setup helpers
__device__ __forceinline__ int snapc(float v) {
  v = fminf(fmaxf(v, -SNAPLIM), SNAPLIM);
  return (int)rintf(v * 16.f);
}
__device__ __forceinline__ bool is_tl(long long A, long long B) { return A > 0 || (A == 0 && B < 0); }

__device__ __forceinline__ int make_rec(int x0, int y0, int x1, int y1, int x2, int y2, float P, float Q, float Rz,
                                        int tri, int W, int H, Rec* r) {
  long long area = (long long)(x1 - x0) * (y2 - y0) - (long long)(x2 - x0) * (y1 - y0);
  if (area == 0) return 0;
  if (area < 0) { int t = x1; x1 = x2; x2 = t; t = y1; y1 = y2; y2 = t; }
  int mnx = min(x0, min(x1, x2)), mxx = max(x0, max(x1, x2));
  int mny = min(y0, min(y1, y2)), mxy = max(y0, max(y1, y2));
  int bx0 = -((HALF - mnx) >> 4), bx1 = (mxx - HALF) >> 4;   // ceil / floor of (v - HALF) / SUB
  int by0 = -((HALF - mny) >> 4), by1 = (mxy - HALF) >> 4;
  bx0 = max(bx0, 0); by0 = max(by0, 0); bx1 = min(bx1, W - 1); by1 = min(by1, H - 1);
  if (bx0 > bx1 || by0 > by1) return 0;
  r->x[0] = x0; r->x[1] = x1; r->x[2] = x2; r->y[0] = y0; r->y[1] = y1; r->y[2] = y2;
  r->P = P; r->Q = Q; r->Rz = Rz; r->tri = tri;
  r->bx0 = (short)bx0; r->by0 = (short)by0; r->bx1 = (short)bx1; r->by1 = (short)by1;
  return 1;
}

// transform, near clip (canonical out->in interpolation so shared edges clip identically), project, snap, fan.
__device__ int setup_tri(const float* __restrict__ w, const Cam& c, float zn, float zf, int W, int H, int cull, int tri,
                         Rec* out) {
  float X[3][3];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    float a = w[3 * i], b = w[3 * i + 1], d = w[3 * i + 2];
    X[i][0] = ((c.R[0] * a + c.R[1] * b) + c.R[2] * d) + c.t[0];
    X[i][1] = ((c.R[3] * a + c.R[4] * b) + c.R[5] * d) + c.t[1];
    X[i][2] = ((c.R[6] * a + c.R[7] * b) + c.R[8] * d) + c.t[2];
  }
  bool in[3] = {X[0][2] >= zn, X[1][2] >= zn, X[2][2] >= zn};
  if (!in[0] && !in[1] && !in[2]) return 0;
  if (X[0][2] > zf && X[1][2] > zf && X[2][2] > zf) return 0;
  // plane of the ORIGINAL triangle, double precision: n.X = d, 1/z = (n.r)/d with r = ((px+.5-cx)/fx, (py+.5-cy)/fy, 1)
  double e1x = (double)X[1][0] - X[0][0], e1y = (double)X[1][1] - X[0][1], e1z = (double)X[1][2] - X[0][2];
  double e2x = (double)X[2][0] - X[0][0], e2y = (double)X[2][1] - X[0][1], e2z = (double)X[2][2] - X[0][2];
  double nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
  double d = nx * X[0][0] + ny * X[0][1] + nz * X[0][2];
  if (!(fabs(d) > 0.0)) return 0;            // edge-on through the eye, degenerate or NaN
  if (cull && d > 0.0) return 0;             // back face: normal points away from the camera
  double fx = c.fx, fy = c.fy;
  float P = (float)(nx / (fx * d)), Q = (float)(ny / (fy * d));
  float Rz = (float)((nx * (0.5 - (double)c.cx) / fx + ny * (0.5 - (double)c.cy) / fy + nz) / d);
  float poly[4][3];
  int np = 0;
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    int j = (i + 1) % 3;
    if (in[i]) { poly[np][0] = X[i][0]; poly[np][1] = X[i][1]; poly[np][2] = X[i][2]; ++np; }
    if (in[i] != in[j]) {
      int o = in[i] ? j : i, n = in[i] ? i : j;
      float s = (zn - X[o][2]) / (X[n][2] - X[o][2]);
      poly[np][0] = X[o][0] + s * (X[n][0] - X[o][0]);
      poly[np][1] = X[o][1] + s * (X[n][1] - X[o][1]);
      poly[np][2] = zn;
      ++np;
    }
  }
  int sx[4], sy[4];
  for (int k = 0; k < np; ++k) {
    sx[k] = snapc(c.fx * (poly[k][0] / poly[k][2]) + c.cx);
    sy[k] = snapc(c.fy * (poly[k][1] / poly[k][2]) + c.cy);
  }
  int n = make_rec(sx[0], sy[0], sx[1], sy[1], sx[2], sy[2], P, Q, Rz, tri, W, H, out);
  if (np == 4) n += make_rec(sx[0], sy[0], sx[2], sy[2], sx[3], sy[3], P, Q, Rz, tri, W, H, out + n);
  return n;
}

// max of the edge function over the sample rectangle of pixels [px0,px1]x[py0,py1] >= 0 for all 3 edges
__device__ __forceinline__ bool overlaps(const Rec& r, int px0, int py0, int px1, int py1) {
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    int i = k, j = (k + 1) % 3;
    long long A = (long long)r.y[i] - r.y[j], B = (long long)r.x[j] - r.x[i];
    long long sx = (long long)(A > 0 ? px1 : px0) * SUB + HALF, sy = (long long)(B > 0 ? py1 : py0) * SUB + HALF;
    long long E = A * (sx - r.x[i]) + B * (sy - r.y[i]) + (is_tl(A, B) ? 0 : -1);
    if (E < 0) return false;
  }
  return true;
}

__device__ __forceinline__ bool slow_inside(const Rec& r, int px, int py) {
  long long sx = (long long)px * SUB + HALF, sy = (long long)py * SUB + HALF;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    int i = k, j = (k + 1) % 3;
    long long A = (long long)r.y[i] - r.y[j], B = (long long)r.x[j] - r.x[i];
    if (A * (sx - r.x[i]) + B * (sy - r.y[i]) + (is_tl(A, B) ? 0 : -1) < 0) return false;
  }
  return true;
}

// Edge values over a TILE x TILE block. If an edge's range over the tile fits int32, the per-pixel value
// e + a*lx + b*ly evaluated in wrapping uint32 arithmetic equals the exact int64 value (the result fits).
__device__ __forceinline__ void tile_setup(const Rec& r, int ox, int oy, int TILE, TT& q, int ridx) {
  q.flag = 0; q.ridx = ridx; q.tri = r.tri; q.pad = 0;
  q.P = r.P; q.Q = r.Q; q.Rz = r.Rz + r.P * (float)ox + r.Q * (float)oy;
  long long sx0 = (long long)ox * SUB + HALF, sy0 = (long long)oy * SUB + HALF, span = (long long)(TILE - 1) * SUB;
  int slow = 0;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    int i = k, j = (k + 1) % 3;
    long long A = (long long)r.y[i] - r.y[j], B = (long long)r.x[j] - r.x[i];
    long long E0 = A * (sx0 - r.x[i]) + B * (sy0 - r.y[i]) + (is_tl(A, B) ? 0 : -1);
    long long dA = A * span, dB = B * span;
    long long Emax = E0 + (dA > 0 ? dA : 0) + (dB > 0 ? dB : 0);
    long long Emin = E0 + (dA < 0 ? dA : 0) + (dB < 0 ? dB : 0);
    if (Emax < 0) { q.flag = 1; }
    if (Emin >= 0) { q.a[k] = 0; q.b[k] = 0; q.e[k] = 0; }
    else {
      if (Emin < -2147483647LL || Emax > 2147483647LL) slow = 1;
      q.a[k] = (int)(unsigned)(unsigned long long)(A * SUB);
      q.b[k] = (int)(unsigned)(unsigned long long)(B * SUB);
      q.e[k] = (int)(unsigned)(unsigned long long)E0;
    }
  }
  if (q.flag == 0 && slow) q.flag = 2;
}

__device__ __forceinline__ bool tt_inside(const TT& q, unsigned ulx, unsigned uly) {
  int e0 = (int)((unsigned)q.e[0] + (unsigned)q.a[0] * ulx + (unsigned)q.b[0] * uly);
  int e1 = (int)((unsigned)q.e[1] + (unsigned)q.a[1] * ulx + (unsigned)q.b[1] * uly);
  int e2 = (int)((unsigned)q.e[2] + (unsigned)q.a[2] * ulx + (unsigned)q.b[2] * uly);
  return (e0 | e1 | e2) >= 0;
}

// conservative test of a cluster AABB (center cb[0..2], half extent cb[4..6], world) against the view frustum
__device__ __forceinline__ bool plane_keep(const Cam& c, float nx, float ny, float nz, float off,
                                           const float* __restrict__ cb) {
  float wx = c.R[0] * nx + c.R[3] * ny + c.R[6] * nz;
  float wy = c.R[1] * nx + c.R[4] * ny + c.R[7] * nz;
  float wz = c.R[2] * nx + c.R[5] * ny + c.R[8] * nz;
  float ow = nx * c.t[0] + ny * c.t[1] + nz * c.t[2] + off;
  float aw = fabsf(wx) + fabsf(wy) + fabsf(wz);
  float m = wx * cb[0] + wy * cb[1] + wz * cb[2] + ow + fabsf(wx) * cb[4] + fabsf(wy) * cb[5] + fabsf(wz) * cb[6];
  float slack = 1e-5f * (aw * (fabsf(cb[0]) + fabsf(cb[1]) + fabsf(cb[2]) + cb[4] + cb[5] + cb[6] + 10.f) + fabsf(ow));
  return m >= -slack;
}
__device__ __forceinline__ bool cluster_visible(const Cam& c, const float* __restrict__ cb, float zn, float zf,
                                                int W, int H) {
  const float g = 2.f;
  return plane_keep(c, 0.f, 0.f, 1.f, -zn, cb) && plane_keep(c, 0.f, 0.f, -1.f, zf, cb) &&
         plane_keep(c, c.fx, 0.f, c.cx + g, 0.f, cb) && plane_keep(c, -c.fx, 0.f, (float)W + g - c.cx, 0.f, cb) &&
         plane_keep(c, 0.f, c.fy, c.cy + g, 0.f, cb) && plane_keep(c, 0.f, -c.fy, (float)H + g - c.cy, 0.f, cb);
}

// ------------------------------------------------------------------------------------------------ raster kernels
// one wave64 per 64-triangle cluster; 4 clusters per 256-thread block; grid (ceil(NCL/4), views in chunk)
template <bool WRITE>
__global__ __launch_bounds__(256) void k_setup(const float* __restrict__ verts, const float* __restrict__ clus, int T,
    int NCL, const int* __restrict__ view_env, const float* __restrict__ cams, int v0, int W, int H, float zn, float zf,
    int cull, int TILE, int ntx, int nty, int* __restrict__ reccnt, const long long* __restrict__ recbase,
    const int* __restrict__ reccap, Rec* __restrict__ recs, int* __restrict__ tilecnt, int* __restrict__ overflow) {
  int vc = blockIdx.y, v = v0 + vc;
  int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
  int cl = blockIdx.x * 4 + wave;
  if (cl >= NCL) return;                                   // wave-uniform
  int e = view_env[v];
  Cam c;
  load_cam(cams, v, c);
  if (!cluster_visible(c, clus + ((size_t)e * NCL + cl) * 8, zn, zf, W, H)) return;   // wave-uniform
  int t = cl * CLW + lane;
  Rec out[2];
  int nout = 0;
  if (t < T) nout = setup_tri(verts + ((size_t)e * T + t) * 9, c, zn, zf, W, H, cull, t, out);
  int nt = ntx * nty;
#pragma unroll
  for (int k = 0; k < 2; ++k) {                            // wave-aggregated append: one atomic per wave
    bool has = nout > k;
    unsigned long long m = __ballot(has);
    if (m == 0ull) break;
    int leader = __builtin_ctzll(m);
    int base = 0;
    if (lane == leader) base = atomicAdd(&reccnt[vc], __popcll(m));
    base = __shfl(base, leader);
    if (has && WRITE) {
      int idx = base + __popcll(m & ((1ull << lane) - 1ull));
      if (idx < reccap[v]) {
        const Rec& r = out[k];
        recs[recbase[v] + idx] = r;
        int* tc = tilecnt + (size_t)vc * nt;
        for (int ty = r.by0 / TILE; ty <= r.by1 / TILE; ++ty)
          for (int tx = r.bx0 / TILE; tx <= r.bx1 / TILE; ++tx) {
            int px0 = max(tx * TILE, (int)r.bx0), px1 = min(tx * TILE + TILE - 1, (int)r.bx1);
            int py0 = max(ty * TILE, (int)r.by0), py1 = min(ty * TILE + TILE - 1, (int)r.by1);
            if (overlaps(r, px0, py0, px1, py1)) atomicAdd(&tc[ty * ntx + tx], 1);
          }
      } else {
        atomicOr(overflow, 1);
      }
    }
  }
}

// per-view exclusive scan of tile counts (one 1024-thread block per view)
__global__ __launch_bounds__(1024) void k_scan_tiles(const int* __restrict__ tilecnt, int* __restrict__ tileoff,
                                                     long long* __restrict__ viewtot, int nt) {
  __shared__ int sh[1024];
  int vc = blockIdx.x;
  const int* cnt = tilecnt + (size_t)vc * nt;
  int* off = tileoff + (size_t)vc * nt;
  int per = (nt + 1023) / 1024, b = threadIdx.x * per, en = min(b + per, nt);
  int s = 0;
  for (int i = b; i < en; ++i) s += cnt[i];
  sh[threadIdx.x] = s;
  __syncthreads();
  for (int o = 1; o < 1024; o <<= 1) {
    int x = threadIdx.x >= (unsigned)o ? sh[threadIdx.x - o] : 0;
    __syncthreads();
    sh[threadIdx.x] += x;
    __syncthreads();
  }
  int run = sh[threadIdx.x] - s;
  for (int i = b; i < en; ++i) { off[i] = run; run += cnt[i]; }
  if (threadIdx.x == 1023) viewtot[vc] = sh[1023];
}

// exclusive scan of per-view totals (single block, carried over chunks of 1024); viewbase[nv] = total
__global__ __launch_bounds__(1024) void k_scan_views(const long long* __restrict__ viewtot,
                                                     long long* __restrict__ viewbase, int nv) {
  __shared__ long long sh[1024];
  long long carry = 0;
  for (int c0 = 0; c0 < nv; c0 += 1024) {
    int i = c0 + threadIdx.x;
    long long x = i < nv ? viewtot[i] : 0;
    sh[threadIdx.x] = x;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {
      long long y = threadIdx.x >= (unsigned)o ? sh[threadIdx.x - o] : 0;
      __syncthreads();
      sh[threadIdx.x] += y;
      __syncthreads();
    }
    if (i < nv) viewbase[i] = carry + sh[threadIdx.x] - x;
    long long tot = sh[1023];
    __syncthreads();
    carry += tot;
  }
  if (threadIdx.x == 0) viewbase[nv] = carry;
}

// write each record index into the lists of the tiles it overlaps (same test as the count pass)
__global__ __launch_bounds__(256) void k_bin(const Rec* __restrict__ recs, const long long* __restrict__ recbase,
    const int* __restrict__ reccnt, const int* __restrict__ reccap, int v0, int TILE, int ntx, int nty,
    const long long* __restrict__ viewbase, const int* __restrict__ tileoff, int* __restrict__ cursor,
    int* __restrict__ entries, long long ecap, int* __restrict__ overflow) {
  int vc = blockIdx.y, v = v0 + vc;
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= min(reccnt[vc], reccap[v])) return;
  Rec r = recs[recbase[v] + i];
  int nt = ntx * nty;
  for (int ty = r.by0 / TILE; ty <= r.by1 / TILE; ++ty)
    for (int tx = r.bx0 / TILE; tx <= r.bx1 / TILE; ++tx) {
      int px0 = max(tx * TILE, (int)r.bx0), px1 = min(tx * TILE + TILE - 1, (int)r.bx1);
      int py0 = max(ty * TILE, (int)r.by0), py1 = min(ty * TILE + TILE - 1, (int)r.by1);
      if (!overlaps(r, px0, py0, px1, py1)) continue;
      size_t ti = (size_t)vc * nt + ty * ntx + tx;
      int p = atomicAdd(&cursor[ti], 1);
      long long g = viewbase[vc] + tileoff[ti] + p;
      if (g < ecap) entries[g] = i; else atomicOr(overflow, 2);
    }
}

struct SceneArgs {   // device pointers, env-major, uniform T per env
  const float* verts; const int* tri_id; const int* obj; const unsigned* color; const float* nodes; const float* clus;
  int T, L, NCL;
};

// exact depth (double) + flat color with a headlight term + seg/tri ids
__device__ void resolve_px(const SceneArgs& S, int e, const Cam& c, int sid, int px, int py, size_t o,
                           float* __restrict__ depth, unsigned* __restrict__ rgba, int* __restrict__ seg,
                           int* __restrict__ tri) {
  size_t g = (size_t)e * S.T + sid;
  const float* w = S.verts + g * 9;
  double X[3][3];
  for (int i = 0; i < 3; ++i)
    for (int k = 0; k < 3; ++k)
      X[i][k] = (double)c.R[3 * k] * w[3 * i] + (double)c.R[3 * k + 1] * w[3 * i + 1] +
                (double)c.R[3 * k + 2] * w[3 * i + 2] + (double)c.t[k];
  double e1x = X[1][0] - X[0][0], e1y = X[1][1] - X[0][1], e1z = X[1][2] - X[0][2];
  double e2x = X[2][0] - X[0][0], e2y = X[2][1] - X[0][1], e2z = X[2][2] - X[0][2];
  double nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
  double d = nx * X[0][0] + ny * X[0][1] + nz * X[0][2];
  double rx = ((double)px + 0.5 - (double)c.cx) / (double)c.fx, ry = ((double)py + 0.5 - (double)c.cy) / (double)c.fy;
  double nr = nx * rx + ny * ry + nz;
  depth[o] = (float)(d / nr);
  float cs = (float)(fabs(nr) / (sqrt(nx * nx + ny * ny + nz * nz) * sqrt(rx * rx + ry * ry + 1.0) + 1e-300));
  float sh = 0.25f + 0.75f * fminf(cs, 1.f);
  unsigned col = S.color[g];
  unsigned r_ = min(255u, (unsigned)((float)(col & 255u) * sh + 0.5f));
  unsigned g_ = min(255u, (unsigned)((float)((col >> 8) & 255u) * sh + 0.5f));
  unsigned b_ = min(255u, (unsigned)((float)((col >> 16) & 255u) * sh + 0.5f));
  rgba[o] = r_ | (g_ << 8) | (b_ << 16) | (255u << 24);
  seg[o] = S.obj[g];
  if (tri) tri[o] = S.tri_id[g];
}

__device__ __forceinline__ void write_bg(size_t o, float* depth, unsigned* rgba, int* seg, int* tri) {
  depth[o] = 0.f; rgba[o] = 0u; seg[o] = -1;
  if (tri) tri[o] = -1;
}

// fine raster, variant "reg": block = one tile, lane = one pixel, triangles staged through LDS in chunks of TILE^2
template <int TILE>
__global__ __launch_bounds__(TILE * TILE) void k_fine_reg(SceneArgs S, const Rec* __restrict__ recs,
    const long long* __restrict__ recbase, const int* __restrict__ entries, const long long* __restrict__ viewbase,
    const int* __restrict__ tileoff, const int* __restrict__ tilecnt, int ntx, int nty, int v0, int W, int H,
    float invfar, int count_mode, const int* __restrict__ view_env, const float* __restrict__ cams,
    float* __restrict__ depth, unsigned* __restrict__ rgba, int* __restrict__ seg, int* __restrict__ tri) {
  constexpr int NT = TILE * TILE;
  __shared__ TT s[NT];
  int vc = blockIdx.y, v = v0 + vc, tile = blockIdx.x;
  int tx = tile % ntx, ty = tile / ntx;
  int lx = threadIdx.x % TILE, ly = threadIdx.x / TILE;
  int ox = tx * TILE, oy = ty * TILE, px = ox + lx, py = oy + ly;
  size_t ti = (size_t)vc * ntx * nty + tile;
  int cnt = tilecnt[ti];
  long long base = viewbase[vc] + tileoff[ti], rb = recbase[v];
  float best = invfar;
  int bid = NOHIT, count = 0;
  unsigned ulx = lx, uly = ly;
  float flx = (float)lx, fly = (float)ly;
  for (int c0 = 0; c0 < cnt; c0 += NT) {
    __syncthreads();
    int i = c0 + threadIdx.x;
    if (i < cnt) {
      int ri = entries[base + i];
      Rec r = recs[rb + ri];
      TT q;
      tile_setup(r, ox, oy, TILE, q, ri);
      s[threadIdx.x] = q;
    }
    __syncthreads();
    int n = min(NT, cnt - c0);
    for (int j = 0; j < n; ++j) {
      const TT& q = s[j];
      bool inside;
      if (q.flag == 0) inside = tt_inside(q, ulx, uly);
      else if (q.flag == 1) inside = false;
      else inside = slow_inside(recs[rb + q.ridx], px, py);
      if (count_mode) { count += inside ? 1 : 0; continue; }
      if (inside) {
        float iz = q.Rz + q.P * flx + q.Q * fly;
        if (iz > best || (iz == best && q.tri < bid)) { best = iz; bid = q.tri; }
      }
    }
  }
  if (px >= W || py >= H) return;
  size_t o = ((size_t)v * H + py) * W + px;
  if (count_mode) { depth[o] = 0.f; rgba[o] = 0u; seg[o] = -1; if (tri) tri[o] = count; return; }
  if (bid == NOHIT) { write_bg(o, depth, rgba, seg, tri); return; }
  Cam c;
  load_cam(cams, v, c);
  resolve_px(S, view_env[v], c, bid, px, py, o, depth, rgba, seg, tri);
}

// fine raster, variant "lds": block = one tile, lane = one triangle, packed (~invz bits << 32 | tri) atomicMin in LDS
template <int TILE>
__global__ __launch_bounds__(TILE * TILE) void k_fine_lds(SceneArgs S, const Rec* __restrict__ recs,
    const long long* __restrict__ recbase, const int* __restrict__ entries, const long long* __restrict__ viewbase,
    const int* __restrict__ tileoff, const int* __restrict__ tilecnt, int ntx, int nty, int v0, int W, int H,
    float invfar, int count_mode, const int* __restrict__ view_env, const float* __restrict__ cams,
    float* __restrict__ depth, unsigned* __restrict__ rgba, int* __restrict__ seg, int* __restrict__ tri) {
  constexpr int NT = TILE * TILE;
  __shared__ unsigned long long zb[NT];
  int vc = blockIdx.y, v = v0 + vc, tile = blockIdx.x;
  int tx = tile % ntx, ty = tile / ntx;
  int ox = tx * TILE, oy = ty * TILE;
  size_t ti = (size_t)vc * ntx * nty + tile;
  int cnt = tilecnt[ti];
  long long base = viewbase[vc] + tileoff[ti], rb = recbase[v];
  zb[threadIdx.x] = ~0ull;
  __syncthreads();
  for (int i = threadIdx.x; i < cnt; i += NT) {
    int ri = entries[base + i];
    Rec r = recs[rb + ri];
    TT q;
    tile_setup(r, ox, oy, TILE, q, ri);
    if (q.flag == 1) continue;
    int x0 = max((int)r.bx0, ox) - ox, x1 = min((int)r.bx1, ox + TILE - 1) - ox;
    int y0 = max((int)r.by0, oy) - oy, y1 = min((int)r.by1, oy + TILE - 1) - oy;
    for (int yy = y0; yy <= y1; ++yy)
      for (int xx = x0; xx <= x1; ++xx) {
        bool inside = q.flag == 0 ? tt_inside(q, (unsigned)xx, (unsigned)yy) : slow_inside(r, ox + xx, oy + yy);
        if (!inside) continue;
        float iz = q.Rz + q.P * (float)xx + q.Q * (float)yy;
        if (iz >= invfar) {
          unsigned long long key = ((unsigned long long)(0xffffffffu - __float_as_uint(iz)) << 32) | (unsigned)q.tri;
          atomicMin(&zb[yy * TILE + xx], key);
        }
      }
  }
  __syncthreads();
  int lx = threadIdx.x % TILE, ly = threadIdx.x / TILE, px = ox + lx, py = oy + ly;
  if (px >= W || py >= H) return;
  size_t o = ((size_t)v * H + py) * W + px;
  unsigned long long key = zb[threadIdx.x];
  if (key == ~0ull) { write_bg(o, depth, rgba, seg, tri); return; }
  Cam c;
  load_cam(cams, v, c);
  resolve_px(S, view_env[v], c, (int)(key & 0xffffffffull), px, py, o, depth, rgba, seg, tri);
}

// ------------------------------------------------------------------------------------------------ ray caster
__device__ __forceinline__ bool box_hit(const float4* __restrict__ nd, int i, float ox, float oy, float oz, float ix,
                                        float iy, float iz, float t0, float t1, float& tent) {
  float4 lo = nd[2 * i], hi = nd[2 * i + 1];
  if (lo.x > hi.x) return false;   // empty (padding) node
  float ax = (lo.x - ox) * ix, bx = (hi.x - ox) * ix;
  float ay = (lo.y - oy) * iy, by = (hi.y - oy) * iy;
  float az = (lo.z - oz) * iz, bz = (hi.z - oz) * iz;
  float tn = fmaxf(fmaxf(fminf(ax, bx), fminf(ay, by)), fmaxf(fminf(az, bz), t0));
  float tf = fminf(fminf(fmaxf(ax, bx), fmaxf(ay, by)), fminf(fmaxf(az, bz), t1));
  tent = tn;
  return tn <= tf * 1.000002f;
}

__global__ __launch_bounds__(256) void k_raycast(SceneArgs S, const int* __restrict__ view_env,
    const float* __restrict__ cams, int v0, int W, int H, int lidar, float elev, float zn, float zf, int cull,
    float* __restrict__ depth, int* __restrict__ seg, int* __restrict__ tri) {
  int v = v0 + blockIdx.y, px, py;
  if (!lidar) {   // 16x16 pixel tiles per block: coherent rays per wave
    int ntx = (W + 15) >> 4, tile = blockIdx.x;
    px = (tile % ntx) * 16 + (threadIdx.x & 15);
    py = (tile / ntx) * 16 + (threadIdx.x >> 4);
  } else {
    int i = blockIdx.x * 256 + threadIdx.x;
    px = i % W; py = i / W;
  }
  if (px >= W || py >= H) return;
  Cam c;
  load_cam(cams, v, c);
  int e = view_env[v];
  double rxd, ryd, rzd;
  if (!lidar) {
    rxd = ((double)px + 0.5 - c.cx) / c.fx; ryd = ((double)py + 0.5 - c.cy) / c.fy; rzd = 1.0;
  } else {
    double th = 6.283185307179586 * ((double)px + 0.5) / W;
    double ph = H > 1 ? (double)elev * (((double)py + 0.5) / H - 0.5) : 0.0;
    rxd = cos(ph) * sin(th); ryd = -sin(ph); rzd = cos(ph) * cos(th);
  }
  float rx = (float)rxd, ry = (float)ryd, rz = (float)rzd;
  float dx = c.R[0] * rx + c.R[3] * ry + c.R[6] * rz;
  float dy = c.R[1] * rx + c.R[4] * ry + c.R[7] * rz;
  float dz = c.R[2] * rx + c.R[5] * ry + c.R[8] * rz;
  float ox = -(c.R[0] * c.t[0] + c.R[3] * c.t[1] + c.R[6] * c.t[2]);
  float oy = -(c.R[1] * c.t[0] + c.R[4] * c.t[1] + c.R[7] * c.t[2]);
  float oz = -(c.R[2] * c.t[0] + c.R[5] * c.t[1] + c.R[8] * c.t[2]);
  float ix = 1.f / (fabsf(dx) > 1e-20f ? dx : copysignf(1e-20f, dx));
  float iy = 1.f / (fabsf(dy) > 1e-20f ? dy : copysignf(1e-20f, dy));
  float iz = 1.f / (fabsf(dz) > 1e-20f ? dz : copysignf(1e-20f, dz));
  const int L = S.L, T = S.T;
  const float4* nd = (const float4*)(S.nodes + (size_t)e * (2 * L - 1) * 8);
  const float* tv = S.verts + (size_t)e * T * 9;
  float best = zf;
  int bid = -1;
  int stk[24];      // tree depth <= 22 for 16M triangles per env
  int sp = 0, node = 0;
  float tent;
  if (!box_hit(nd, 0, ox, oy, oz, ix, iy, iz, zn, best, tent)) node = -1;
  while (node >= 0) {
    if (node < L - 1) {
      int c0 = 2 * node + 1, c1 = c0 + 1;
      float t0, t1;
      bool h0 = box_hit(nd, c0, ox, oy, oz, ix, iy, iz, zn, best, t0);
      bool h1 = box_hit(nd, c1, ox, oy, oz, ix, iy, iz, zn, best, t1);
      if (h0 && h1) {
        if (t1 < t0) { int a = c0; c0 = c1; c1 = a; float b = t0; t0 = t1; t1 = b; }
        if (sp < 24) { stk[sp] = c1; ++sp; }
        node = c0;
        continue;
      }
      if (h0) { node = c0; continue; }
      if (h1) { node = c1; continue; }
    } else {
      int l = node - (L - 1), i0 = l * LEAF, i1 = min(i0 + LEAF, T);
      for (int i = i0; i < i1; ++i) {
        const float* p = tv + (size_t)i * 9;
        float v0x = p[0], v0y = p[1], v0z = p[2];
        float e1x = p[3] - v0x, e1y = p[4] - v0y, e1z = p[5] - v0z;
        float e2x = p[6] - v0x, e2y = p[7] - v0y, e2z = p[8] - v0z;
        float qx = dy * e2z - dz * e2y, qy = dz * e2x - dx * e2z, qz = dx * e2y - dy * e2x;
        float det = e1x * qx + e1y * qy + e1z * qz;
        if (cull ? !(det > 0.f) : det == 0.f) continue;
        float inv = 1.f / det;
        float sx = ox - v0x, sy = oy - v0y, sz = oz - v0z;
        float u = (sx * qx + sy * qy + sz * qz) * inv;
        if (u < 0.f || u > 1.f) continue;
        float rx2 = sy * e1z - sz * e1y, ry2 = sz * e1x - sx * e1z, rz2 = sx * e1y - sy * e1x;
        float w = (dx * rx2 + dy * ry2 + dz * rz2) * inv;
        if (w < 0.f || u + w > 1.f) continue;
        float t = (e2x * rx2 + e2y * ry2 + e2z * rz2) * inv;
        if (t >= zn && (t < best || (t == best && i < bid))) { best = t; bid = i; }
      }
    }
    node = -1;
    while (sp > 0) {   // re-test the far child against the shrunken interval
      --sp;
      float tp;
      if (box_hit(nd, stk[sp], ox, oy, oz, ix, iy, iz, zn, best, tp)) { node = stk[sp]; break; }
    }
  }
  size_t o = ((size_t)v * H + py) * W + px;
  if (bid < 0) { depth[o] = 0.f; seg[o] = -1; if (tri) tri[o] = -1; return; }
  // refine t of the winner in double: t = n.(X0 - o) / n.d
  const float* p = tv + (size_t)bid * 9;
  double Rd[9], td[3];
  for (int k = 0; k < 9; ++k) Rd[k] = c.R[k];
  for (int k = 0; k < 3; ++k) td[k] = c.t[k];
  double Dx = Rd[0] * rxd + Rd[3] * ryd + Rd[6] * rzd, Dy = Rd[1] * rxd + Rd[4] * ryd + Rd[7] * rzd,
         Dz = Rd[2] * rxd + Rd[5] * ryd + Rd[8] * rzd;
  double Ox = -(Rd[0] * td[0] + Rd[3] * td[1] + Rd[6] * td[2]), Oy = -(Rd[1] * td[0] + Rd[4] * td[1] + Rd[7] * td[2]),
         Oz = -(Rd[2] * td[0] + Rd[5] * td[1] + Rd[8] * td[2]);
  double a1x = (double)p[3] - p[0], a1y = (double)p[4] - p[1], a1z = (double)p[5] - p[2];
  double a2x = (double)p[6] - p[0], a2y = (double)p[7] - p[1], a2z = (double)p[8] - p[2];
  double nx = a1y * a2z - a1z * a2y, ny = a1z * a2x - a1x * a2z, nz = a1x * a2y - a1y * a2x;
  double den = nx * Dx + ny * Dy + nz * Dz;
  double tt = den != 0.0 ? (nx * (p[0] - Ox) + ny * (p[1] - Oy) + nz * (p[2] - Oz)) / den : (double)best;
  depth[o] = (float)tt;
  size_t g = (size_t)e * T + bid;
  seg[o] = S.obj[g];
  if (tri) tri[o] = S.tri_id[g];
}

__global__ void k_ptr_test(float* p, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = 0.5f * (float)i;
}

// ------------------------------------------------------------------------------------------------ host side
struct Ctx {
  int ready = 0, V = 0, H = 0, W = 0, tile = 0, ntx = 0, nty = 0, nt = 0, chunk = 0, nch = 0;
  std::vector<int> ch_v0, ch_vc, ch_maxrec;
  long long rec_cap = 0, ent_cap = 0, stat_recs = 0, stat_entries = 0;
  size_t cap_reccnt = 0, cap_viewtot = 0, cap_viewbase = 0, cap_tilecnt = 0, cap_tileoff = 0, cap_cursor = 0,
         cap_recbase = 0, cap_reccap = 0, cap_overflow = 0, rec_alloc = 0, ent_alloc = 0;
  int *reccnt = nullptr, *tilecnt = nullptr, *tileoff = nullptr, *cursor = nullptr, *reccap = nullptr,
      *overflow = nullptr, *entries = nullptr;
  long long *recbase = nullptr, *viewtot = nullptr, *viewbase = nullptr;
  Rec* recs = nullptr;
};

template <class X> static int grow(X*& p, size_t& cap, size_t n) {
  if (n <= cap && p) return 0;
  if (p) CK(hipFree(p));
  p = nullptr;
  CK(hipMalloc((void**)&p, (n ? n : 1) * sizeof(X)));
  cap = n;
  return 0;
}

static SceneArgs mk_scene(const float* verts, const int* tri_id, const int* obj, const unsigned* color,
                          const float* nodes, const float* clus, int T, int L, int NCL) {
  SceneArgs S;
  S.verts = verts; S.tri_id = tri_id; S.obj = obj; S.color = color; S.nodes = nodes; S.clus = clus;
  S.T = T; S.L = L; S.NCL = NCL;
  return S;
}

extern "C" {

const char* r84_error() { return g_err; }

int r84_info(char* buf, int n) {
  int dev = 0;
  hipDeviceProp_t p;
  CK(hipGetDevice(&dev));
  CK(hipGetDeviceProperties(&p, dev));
  snprintf(buf, n, "{\"name\": \"%s\", \"arch\": \"%s\", \"cus\": %d, \"lds_per_block\": %zu, \"warp\": %d, "
           "\"mem_gb\": %.1f, \"clock_khz\": %d}", p.name, p.gcnArchName, p.multiProcessorCount,
           (size_t)p.sharedMemPerBlock, p.warpSize, p.totalGlobalMem / 1073741824.0, p.clockRate);
  return 0;
}

int r84_ptr_test(float* p, int n, void* stream) {
  hipStream_t s = (hipStream_t)stream;
  k_ptr_test<<<(n + 255) / 256, 256, 0, s>>>(p, n);
  CKL();
  CK(hipStreamSynchronize(s));
  return 0;
}

void* r84_ctx_create() { return new Ctx(); }

void r84_ctx_free(void* h) {
  Ctx* c = (Ctx*)h;
  if (!c) return;
  hipFree(c->reccnt); hipFree(c->tilecnt); hipFree(c->tileoff); hipFree(c->cursor); hipFree(c->reccap);
  hipFree(c->overflow); hipFree(c->entries); hipFree(c->recbase); hipFree(c->viewtot); hipFree(c->viewbase);
  hipFree(c->recs);
  delete c;
}

static int launch_setup(Ctx* C, bool write, const SceneArgs& S, const int* view_env, const float* cams, int ch,
                        float zn, float zf, int cull, hipStream_t s) {
  int v0 = C->ch_v0[ch], vc = C->ch_vc[ch];
  dim3 g((S.NCL + 3) / 4, vc);
  if (write)
    k_setup<true><<<g, 256, 0, s>>>(S.verts, S.clus, S.T, S.NCL, view_env, cams, v0, C->W, C->H, zn, zf, cull, C->tile,
                                    C->ntx, C->nty, C->reccnt, C->recbase, C->reccap, C->recs, C->tilecnt, C->overflow);
  else
    k_setup<false><<<g, 256, 0, s>>>(S.verts, S.clus, S.T, S.NCL, view_env, cams, v0, C->W, C->H, zn, zf, cull,
                                     C->tile, C->ntx, C->nty, C->reccnt, C->recbase, C->reccap, C->recs, C->tilecnt,
                                     C->overflow);
  CKL();
  return 0;
}

// Sizes the record / tile-list buffers for this scene + camera set (host syncs). Call again when the scene changes a
// lot; r84_raster_check reports overflow (flag 1 records, 2 entries) if capacities were too small.
int r84_raster_prepare(void* h, const float* verts, const int* tri_id, const int* obj, const unsigned* color,
                       const float* nodes, const float* clus, int T, int L, int NCL, int V, const int* view_env,
                       const float* cams, int H, int W, float zn, float zf, int tile, int cull, int chunk, float margin,
                       void* stream) {
  Ctx* C = (Ctx*)h;
  hipStream_t s = (hipStream_t)stream;
  SceneArgs S = mk_scene(verts, tri_id, obj, color, nodes, clus, T, L, NCL);
  if (tile != 8 && tile != 16) { snprintf(g_err, sizeof g_err, "tile must be 8 or 16"); return -1; }
  if (chunk < 1) chunk = V;
  if (chunk > 65535) chunk = 65535;
  C->V = V; C->H = H; C->W = W; C->tile = tile; C->chunk = chunk;
  C->ntx = (W + tile - 1) / tile; C->nty = (H + tile - 1) / tile; C->nt = C->ntx * C->nty;
  C->nch = (V + chunk - 1) / chunk;
  C->ch_v0.assign(C->nch, 0); C->ch_vc.assign(C->nch, 0); C->ch_maxrec.assign(C->nch, 0);
  for (int k = 0; k < C->nch; ++k) { C->ch_v0[k] = k * chunk; C->ch_vc[k] = (k + 1) * chunk <= V ? chunk : V - k * chunk; }
  C->ready = 0;
  if (grow(C->reccnt, C->cap_reccnt, chunk)) return -1;
  if (grow(C->viewtot, C->cap_viewtot, chunk)) return -1;
  if (grow(C->viewbase, C->cap_viewbase, (size_t)chunk + 1)) return -1;
  if (grow(C->tilecnt, C->cap_tilecnt, (size_t)chunk * C->nt)) return -1;
  if (grow(C->tileoff, C->cap_tileoff, (size_t)chunk * C->nt)) return -1;
  if (grow(C->cursor, C->cap_cursor, (size_t)chunk * C->nt)) return -1;
  if (grow(C->recbase, C->cap_recbase, V)) return -1;
  if (grow(C->reccap, C->cap_reccap, V)) return -1;
  if (grow(C->overflow, C->cap_overflow, 1)) return -1;
  // pass A: exact record counts per view
  std::vector<int> hc(V);
  for (int k = 0; k < C->nch; ++k) {
    CK(hipMemsetAsync(C->reccnt, 0, sizeof(int) * C->ch_vc[k], s));
    if (launch_setup(C, false, S, view_env, cams, k, zn, zf, cull, s)) return -1;
    CK(hipMemcpyAsync(hc.data() + C->ch_v0[k], C->reccnt, sizeof(int) * C->ch_vc[k], hipMemcpyDeviceToHost, s));
  }
  CK(hipStreamSynchronize(s));
  std::vector<long long> hb(V);
  std::vector<int> hcap(V);
  C->rec_cap = 0; C->stat_recs = 0;
  for (int k = 0; k < C->nch; ++k) {
    long long b = 0;
    int mx = 0;
    for (int v = C->ch_v0[k]; v < C->ch_v0[k] + C->ch_vc[k]; ++v) {
      int cap = (int)ceil(hc[v] * (double)margin) + 16;
      hb[v] = b; hcap[v] = cap; b += cap; mx = cap > mx ? cap : mx; C->stat_recs += hc[v];
    }
    C->ch_maxrec[k] = mx;
    if (b > C->rec_cap) C->rec_cap = b;
  }
  CK(hipMemcpy(C->recbase, hb.data(), sizeof(long long) * V, hipMemcpyHostToDevice));
  CK(hipMemcpy(C->reccap, hcap.data(), sizeof(int) * V, hipMemcpyHostToDevice));
  if (grow(C->recs, C->rec_alloc, (size_t)C->rec_cap)) return -1;
  CK(hipMemsetAsync(C->overflow, 0, sizeof(int), s));
  // pass B: tile-list sizes per chunk
  long long maxent = 0;
  C->stat_entries = 0;
  for (int k = 0; k < C->nch; ++k) {
    int vc = C->ch_vc[k];
    CK(hipMemsetAsync(C->reccnt, 0, sizeof(int) * vc, s));
    CK(hipMemsetAsync(C->tilecnt, 0, sizeof(int) * (size_t)vc * C->nt, s));
    if (launch_setup(C, true, S, view_env, cams, k, zn, zf, cull, s)) return -1;
    k_scan_tiles<<<vc, 1024, 0, s>>>(C->tilecnt, C->tileoff, C->viewtot, C->nt);
    CKL();
    k_scan_views<<<1, 1024, 0, s>>>(C->viewtot, C->viewbase, vc);
    CKL();
    long long tot = 0;
    CK(hipMemcpyAsync(&tot, C->viewbase + vc, sizeof(long long), hipMemcpyDeviceToHost, s));
    CK(hipStreamSynchronize(s));
    C->stat_entries += tot;
    if (tot > maxent) maxent = tot;
  }
  C->ent_cap = (long long)ceil(maxent * (double)margin) + 4096;
  if (grow(C->entries, C->ent_alloc, (size_t)C->ent_cap)) return -1;
  CK(hipMemsetAsync(C->overflow, 0, sizeof(int), s));
  CK(hipStreamSynchronize(s));
  C->ready = 1;
  return 0;
}

// Renders all V views into caller-owned device buffers (depth f32, rgba u32, seg i32, tri i32 or NULL), async on
// `stream`. fine: 0 = reg, 1 = lds. count_mode (reg only) writes the per-pixel coverage count into tri.
// profile != 0: synchronizes per stage and adds ms into stage_ms[5] = setup, scan, bin, fine, total.
int r84_raster_run(void* h, const float* verts, const int* tri_id, const int* obj, const unsigned* color,
                   const float* nodes, const float* clus, int T, int L, int NCL, int V, const int* view_env,
                   const float* cams, int H, int W, float zn, float zf, int tile, int cull, int fine, int count_mode,
                   float* depth, unsigned* rgba, int* seg, int* tri, void* stream, int profile, double* stage_ms) {
  Ctx* C = (Ctx*)h;
  hipStream_t s = (hipStream_t)stream;
  if (!C->ready || C->V != V || C->H != H || C->W != W || C->tile != tile) {
    snprintf(g_err, sizeof g_err, "r84_raster_run: call r84_raster_prepare with the same V/H/W/tile first");
    return -1;
  }
  if (count_mode && (fine != 0 || !tri)) { snprintf(g_err, sizeof g_err, "count_mode needs fine=0 and tri"); return -1; }
  SceneArgs S = mk_scene(verts, tri_id, obj, color, nodes, clus, T, L, NCL);
  float invfar = 1.f / zf;
  hipEvent_t ev[5];
  if (profile)
    for (int i = 0; i < 5; ++i) CK(hipEventCreate(&ev[i]));
  for (int k = 0; k < C->nch; ++k) {
    int v0 = C->ch_v0[k], vc = C->ch_vc[k];
    if (profile) CK(hipEventRecord(ev[0], s));
    CK(hipMemsetAsync(C->reccnt, 0, sizeof(int) * vc, s));
    CK(hipMemsetAsync(C->tilecnt, 0, sizeof(int) * (size_t)vc * C->nt, s));
    CK(hipMemsetAsync(C->cursor, 0, sizeof(int) * (size_t)vc * C->nt, s));
    if (launch_setup(C, true, S, view_env, cams, k, zn, zf, cull, s)) return -1;
    if (profile) CK(hipEventRecord(ev[1], s));
    k_scan_tiles<<<vc, 1024, 0, s>>>(C->tilecnt, C->tileoff, C->viewtot, C->nt);
    CKL();
    k_scan_views<<<1, 1024, 0, s>>>(C->viewtot, C->viewbase, vc);
    CKL();
    if (profile) CK(hipEventRecord(ev[2], s));
    dim3 gb((C->ch_maxrec[k] + 255) / 256, vc);
    k_bin<<<gb, 256, 0, s>>>(C->recs, C->recbase, C->reccnt, C->reccap, v0, tile, C->ntx, C->nty, C->viewbase,
                             C->tileoff, C->cursor, C->entries, C->ent_cap, C->overflow);
    CKL();
    if (profile) CK(hipEventRecord(ev[3], s));
    dim3 gf(C->nt, vc);
#define FINE_ARGS S, C->recs, C->recbase, C->entries, C->viewbase, C->tileoff, C->tilecnt, C->ntx, C->nty, v0, W, H, \
                  invfar, count_mode, view_env, cams, depth, rgba, seg, tri
    if (tile == 8) {
      if (fine == 0) k_fine_reg<8><<<gf, 64, 0, s>>>(FINE_ARGS);
      else k_fine_lds<8><<<gf, 64, 0, s>>>(FINE_ARGS);
    } else {
      if (fine == 0) k_fine_reg<16><<<gf, 256, 0, s>>>(FINE_ARGS);
      else k_fine_lds<16><<<gf, 256, 0, s>>>(FINE_ARGS);
    }
#undef FINE_ARGS
    CKL();
    if (profile) {
      CK(hipEventRecord(ev[4], s));
      CK(hipEventSynchronize(ev[4]));
      float ms;
      for (int i = 0; i < 4; ++i) { CK(hipEventElapsedTime(&ms, ev[i], ev[i + 1])); stage_ms[i] += ms; }
      CK(hipEventElapsedTime(&ms, ev[0], ev[4]));
      stage_ms[4] += ms;
    }
  }
  if (profile)
    for (int i = 0; i < 5; ++i) CK(hipEventDestroy(ev[i]));
  return 0;
}

// sync + read overflow flags; stats[0] = records (prepare), [1] = tile entries (prepare), [2] = rec cap, [3] = entry cap
int r84_raster_check(void* h, long long* stats, void* stream) {
  Ctx* C = (Ctx*)h;
  CK(hipStreamSynchronize((hipStream_t)stream));
  int of = 0;
  CK(hipMemcpy(&of, C->overflow, sizeof(int), hipMemcpyDeviceToHost));
  if (stats) { stats[0] = C->stat_recs; stats[1] = C->stat_entries; stats[2] = C->rec_cap; stats[3] = C->ent_cap; }
  return of;
}

// Ray caster over the per-env BVH. lidar=0: pinhole, depth = camera z. lidar=1: H rows x W azimuth rays (360 deg),
// elevation spread `elev` radians over the rows (0 for a 2D scan), depth = range.
int r84_raycast_run(const float* verts, const int* tri_id, const int* obj, const unsigned* color, const float* nodes,
                    const float* clus, int T, int L, int NCL, int V, const int* view_env, const float* cams, int H,
                    int W, int lidar, float elev, float zn, float zf, int cull, int chunk, float* depth, int* seg,
                    int* tri, void* stream) {
  hipStream_t s = (hipStream_t)stream;
  SceneArgs S = mk_scene(verts, tri_id, obj, color, nodes, clus, T, L, NCL);
  if (chunk < 1 || chunk > 65535) chunk = 65535;
  for (int v0 = 0; v0 < V; v0 += chunk) {
    int vc = V - v0 < chunk ? V - v0 : chunk;
    int gx = lidar ? (H * W + 255) / 256 : ((W + 15) / 16) * ((H + 15) / 16);
    k_raycast<<<dim3(gx, vc), 256, 0, s>>>(S, view_env, cams, v0, W, H, lidar, elev, zn, zf, cull, depth, seg, tri);
    CKL();
  }
  return 0;
}

}  // extern "C"
