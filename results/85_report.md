# Idea 85: real MuJoCo scene through the compute-only Triton rasterizer (83) vs MuJoCo OSMesa on MI300X

Device AMD Instinct MI300X VF (gfx942:sramecc+:xnack-, 304 CUs), torch 2.14.0+rocm10.1.0, triton 3.8.0, HIP 7.16.26385; host nproc 20. Ours: backend triton, atomic 64, raster cfg from 83_render.json (tuned by idea 83 run): `{"small": "lanes", "block": 64, "maxp": 64, "nw_small": 1, "maxt": 1, "th": 8, "tw": 8, "bth": 16, "btw": 16, "nsplit": 16, "nw_big": 4}`. GPU phase 112.7 s.

Scene: menagerie_panda (menagerie google-deepmind/mujoco_menagerie @ c78175e250ba, files sha256-checked, manifest a791ec8d03c6), mujoco 3.9.0. 137,996 triangles from 65 visible geoms (groups [0, 1, 2]): {'box': 36, 'mesh': 134888, 'sphere': 960, 'cylinder': 128, 'capsule': 1024, 'ellipsoid': 960}; skipped []. Cameras: vz85_front (fovy 55.0, mode 0), vz85_track (fovy 65.0, mode 3). Poses: 4096 envs, random joint/object qpos + 5 mj_step; CPU pose extraction 8.91 us/env.

## Correctness (same qpos, same MuJoCo cameras)

Gate per primary case (ours cull=off vs OSMesa): seg >= 99.0% off-edge, depth median < 1 mm, p99 < 5 mm, coverage mismatch < 1.0%. Edge = within 1 px of an OSMesa seg boundary. mj_ray = MuJoCo's exact CPU ray caster through the same pinhole (GL-free third reference). RGB not scored.

| res | ours | ref | frames | seg match % | worst frame % | depth med mm | p99 mm | max mm | cov mismatch % | edge px % | best flip | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 64x64 | cull_off | osmesa | 16 | 100.0 | 100.0 | 0.000 | 0.001 | 0.145 | 0.0 | 15.61 | none | PASS (gated) |
| 128x128 | cull_off | osmesa | 32 | 100.0 | 100.0 | 0.000 | 0.001 | 0.247 | 0.0 | 8.846 | none | PASS (gated) |
| 128x128 | cull_on | osmesa | 32 | 100.0 | 100.0 | 0.000 | 0.001 | 0.247 | 0.0 | 8.846 | none | PASS |
| 256x256 | cull_off | osmesa | 8 | 100.0 | 100.0 | 0.000 | 0.002 | 0.299 | 0.0 | 4.94 | none | PASS (gated) |
| 96x128 | cull_off | osmesa | 8 | 100.0 | 100.0 | 0.000 | 0.001 | 0.207 | 0.0 | 9.353 | none | PASS (gated) |
| 64x64 | cull_off | mj_ray | 4 | 100.0 | 100.0 | 0.000 | 0.000 | 0.200 | 0.0 | 14.557 | none | PASS |
| 64x64 | OSMESA (ref vs ref) | mj_ray | 4 | 100.0 | 100.0 | 0.000 | 0.001 | 0.266 | 0.0 | 14.557 | none | PASS |
| 128x128 | mujoco_warp | osmesa | 16 | 100.0 | 100.0 | 0.000 | 0.000 | 0.434 | 0.0 | 9.463 | none | info |

Correctness: PASS

## Throughput: ours (one camera per env, RGB u8 + depth f32 + seg i32, GPU-resident)

e2e = H2D(poses, extrinsics) + triangle build + setup/raster/resolve; +cpu pose = e2e plus serial CPU mj_kinematics/mj_camlight per env (a CPU-sim pipeline); render-only = setup+raster+resolve.

| res | B | cull | fps e2e | fps render-only | fps +cpu pose | Mtri/s | ms h2d / build / setup / raster / resolve (per batch) | peak GB | frames/$ | build bg |
|---|---|---|---|---|---|---|---|---|---|---|
| 128x128 | 1,024 | off | 1,021.0 | 1,047.8 | 1,011.8 | 140.9 | 0.125 / 33.15 / 936.055 / 40.654 / 0.59 | 56.34 | 1,847,092 | yes |
| 128x128 | 1,024 | on | 1,025.7 | 1,054.7 | 1,016.4 | 141.5 | 0.122 / 33.18 / 929.99 / 40.298 / 0.597 | 56.34 | 1,855,587 | yes |
| 128x128 | 1 | off | 340.7 | 321.2 | 339.7 | 47.0 | 0.051 / 0.731 / 2.43 / 0.615 / 0.069 | 0.34 | 616,428 | yes |
| 128x128 | 16 | off | 1,265.4 | 1,332.7 | 1,251.3 | 174.6 | 0.099 / 1.145 / 10.784 / 1.143 / 0.079 | 3.81 | 2,289,221 | yes |
| 128x128 | 256 | off | 1,029.3 | 1,049.2 | 1,020.0 | 142.0 | 0.068 / 8.712 / 233.183 / 10.626 / 0.191 | 56.22 | 1,862,058 | yes |
| 128x128 | 4,096 | off | 1,013.5 | 1,036.7 | 1,004.4 | 139.9 | 0.301 / 128.158 / 3787.783 / 161.188 / 2.141 | 56.84 | 1,833,445 | no |
| 64x64 | 1,024 | off | 1,010.0 | 1,038.4 | 1,001.0 | 139.4 | 0.115 / 33.046 / 945.502 / 40.143 / 0.458 | 56.22 | 1,827,139 | no |
| 64x64 | 1 | off | 344.9 | 323.5 | 343.8 | 47.6 | 0.052 / 0.773 / 2.353 / 0.652 / 0.086 | 0.34 | 623,876 | no |
| 64x64 | 16 | off | 1,272.8 | 1,352.9 | 1,258.5 | 175.6 | 0.058 / 1.174 / 10.666 / 1.091 / 0.07 | 3.81 | 2,302,479 | no |
| 64x64 | 256 | off | 1,026.3 | 1,057.3 | 1,017.0 | 141.6 | 0.09 / 8.598 / 231.521 / 10.428 / 0.18 | 56.18 | 1,856,635 | no |
| 64x64 | 4,096 | off | 1,008.2 | 1,033.9 | 999.2 | 139.1 | 0.301 / 127.808 / 3802.766 / 157.381 / 1.685 | 56.35 | 1,823,822 | no |
| 256x256 | 1,024 | off | 1,016.1 | 1,046.4 | 1,006.9 | 140.2 | 0.112 / 33.552 / 935.235 / 42.302 / 1.095 | 56.83 | 1,838,087 | no |
| 256x256 | 1 | off | 343.6 | 323.6 | 342.5 | 47.4 | 0.048 / 0.729 / 2.34 / 0.67 / 0.081 | 0.34 | 621,569 | no |
| 256x256 | 16 | off | 1,277.4 | 1,363.4 | 1,263.0 | 176.3 | 0.061 / 1.206 / 10.503 / 1.156 / 0.076 | 3.82 | 2,310,880 | no |
| 256x256 | 256 | off | 1,041.8 | 1,056.0 | 1,032.3 | 143.8 | 0.065 / 8.708 / 231.187 / 10.916 / 0.331 | 56.34 | 1,884,738 | no |
| 256x256 | 4,096 | off | 979.0 | 1,004.0 | 970.5 | 135.1 | 0.291 / 128.613 / 3909.589 / 165.878 / 4.244 | 58.79 | 1,771,072 | no |

## Baseline: MuJoCo renderer on CPU via OSMesa (Mesa | llvmpipe (LLVM 15.0.7, 256 bits) | 4.5 (Compatibility Profile) Mesa 23.2.1-1ubuntu3.1~22.04.4)

nproc 20 (affinity 20), LP_NUM_THREADS env None, mujoco 3.9.0, load at start [3.27, 3.27, 2.43]. One frame = kinematics + update_scene + RGB + depth + segmentation passes.

| mode | res | B | workers | fps | ms/frame | ms kin / scene / rgb / depth / seg | frames/$ (same droplet) |
|---|---|---|---|---|---|---|---|
| single (default llvmpipe threads) | 128x128 | 1 | 1 | 18.20 | 54.95 | 0.012 / 0.024 / 31.322 / 11.581 / 12.006 | 32,921 |
| single (default llvmpipe threads) | 128x128 | 16 | 1 | 21.95 | 45.56 | 0.012 / 0.023 / 25.333 / 10.008 / 10.179 | 39,707 |
| single (default llvmpipe threads) | 128x128 | 64 | 1 | 22.31 | 44.826 | 0.012 / 0.023 / 26.228 / 9.138 / 9.422 | 40,357 |
| single (default llvmpipe threads) | 64x64 | 1 | 1 | 21.03 | 47.553 | 0.011 / 0.023 / 30.936 / 8.284 / 8.295 | 38,042 |
| single (default llvmpipe threads) | 64x64 | 16 | 1 | 20.51 | 48.766 | 0.011 / 0.022 / 32.062 / 8.295 / 8.372 | 37,096 |
| single (default llvmpipe threads) | 64x64 | 64 | 1 | 20.17 | 49.577 | 0.011 / 0.022 / 32.387 / 8.543 / 8.61 | 36,490 |
| single (default llvmpipe threads) | 256x256 | 1 | 1 | 25.16 | 39.752 | 0.013 / 0.024 / 20.617 / 9.103 / 9.988 | 45,509 |
| single (default llvmpipe threads) | 256x256 | 16 | 1 | 24.28 | 41.186 | 0.013 / 0.023 / 21.678 / 9.25 / 10.217 | 43,924 |
| single (default llvmpipe threads) | 256x256 | 64 | 1 | 24.05 | 41.587 | 0.012 / 0.023 / 22.696 / 8.989 / 9.861 | 43,500 |
| 1 process, LP_NUM_THREADS=1 | 128x128 | 16 | 1 | 19.14 | 52.247 | init 0.7 s | 34,624 |
| spawn pool, LP_NUM_THREADS=1 | 128x128 | 160 | 20 | 254.49 | 3.929 | init 1.0 s | 460,392 |
| spawn pool, LP_NUM_THREADS=1 | 64x64 | 160 | 20 | 260.20 | 3.843 | init 0.9 s | 470,718 |
| spawn pool, LP_NUM_THREADS=1 | 256x256 | 160 | 20 | 221.16 | 4.522 | init 0.9 s | 400,084 |

## MuJoCo Warp, ROCm port (optional arm)

Repo AMD-Ecosystem/mujoco_warp @ 6b6f5c9adc, Warp AMD-Ecosystem/warp @ c5bac6df09; status **ok**; device cuda:0 hip=True warp 1.13.0+amd0

| res | B | fps render-only (refit+render) | fps e2e (+kinematics) | first call s (compile) | ctx s | hit % | frames/$ | error |
|---|---|---|---|---|---|---|---|---|
| 128x128 | 16 | 963.9 | 1,041.3 | 4.04 | 6.09 | 65.24 | 1,883,716 |  |
| 128x128 | 1024 | 14,025.6 | 14,045.0 | 0.07 | 0.07 | 65.62 | 25,407,963 |  |
| 64x64 | 1024 | 22,021.3 | 19,833.7 | 0.05 | 0.07 | 65.57 | 35,879,985 |  |
| 256x256 | 1024 | 4,248.2 | 4,270.9 | 0.24 | 0.07 | 65.61 | 7,726,275 |  |
| 128x128 | 1 | 71.9 | 60.5 | 0.01 | 0.06 | 66.75 | 109,469 |  |
| 128x128 | 256 | 8,856.5 | 8,878.0 | 0.03 | 0.07 | 65.58 | 16,060,729 |  |
| 128x128 | 4096 | 16,470.5 | 16,479.4 | 0.25 | 0.14 | 65.57 | 29,811,933 |  |

## Ratios at the GO shape

- ours 128x128 B=1024 e2e: 1,021.0 fps (1,847,035 frames/$ at $1.99/h)
- OSMesa single process 128x128 (B=64): 22.31 fps -> ratio 45.8x (gate >= 100x)
- OSMesa pool (20 workers, 1 llvmpipe thread each) 128x128: 254.49 fps -> ratio 4.0x
- OSMesa per core (pool / workers): 12.72 fps/core
- mujoco_warp 128x128 B=1024: 14,045.0 fps e2e -> ours / mujoco_warp = 0.07x

VERDICT STOP: speed: ours 1,021 fps = 45.8x OSMesa single-process (22.3 fps) < 100x
