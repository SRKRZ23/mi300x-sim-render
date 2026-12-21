# 86: HIP tile rasterizer on the MuJoCo Franka Panda scene (MI300X)

scene: menagerie_panda T=137996 triangles, geoms 65; build R84_LIB; elapsed 42.4 s

## Correctness (gate = 85's: seg >= 99% off-edge, depth median < 1 mm, p99 < 5 mm, coverage < 1%)

| res | mode | cull | ref | seg % | depth med m | depth p99 m | cov % | gate |
|---|---|---|---|---|---|---|---|---|
| 64x64 | fixed | 0 | osmesa | 100.0 | 2.384185791015625e-07 | 9.5367431640625e-07 | 0.0 | PASS (primary) |
| 128x128 | fixed | 0 | osmesa | 99.9993 | 2.384185791015625e-07 | 1.1920928955078125e-06 | 0.0 | PASS (primary) |
| 128x128 | full | 0 | osmesa | 99.9993 | 2.384185791015625e-07 | 1.1920928955078125e-06 | 0.0 | PASS |
| 128x128 | fixed | 1 | osmesa | 100.0 | 2.384185791015625e-07 | 1.1920928955078125e-06 | 0.0 | PASS |
| 256x256 | fixed | 0 | osmesa | 100.0 | 2.384185791015625e-07 | 4.172325134277344e-06 | 0.0 | PASS (primary) |
| 96x128 | fixed | 0 | osmesa | 100.0 | 2.384185791015625e-07 | 9.5367431640625e-07 | 0.0 | PASS (primary) |
| 64x64 | fixed | 0 | mj_ray | 100.0 | 5.212440190582868e-08 | 2.657915479509221e-07 | 0.0 | PASS |

## A/B at 128x128, B=1024 (one camera per env, end to end incl. H2D + transform + accel)

| mode | tile | fine | cull | e2e fps | raster-only fps | ms build/accel/raster | x Triton 85 | x mujoco_warp 85 |
|---|---|---|---|---|---|---|---|---|
| full | 16 | 0 | 0 | 5710.4 | 87385.6 | 31.582/136.13/11.718 | 5.59 | 0.407 |
| fixed | 16 | 0 | 0 | 9983.4 | 86589.6 | 31.705/58.323/11.826 | 9.78 | 0.711 |
| fixed | 8 | 0 | 0 | 10328.0 | 108698.8 | 30.432/58.433/9.421 | 10.12 | 0.735 |
| fixed | 16 | 1 | 0 | 10326.0 | 112884.6 | 31.458/58.472/9.071 | 10.11 | 0.735 |
| fixed | 16 | 0 | 1 | 10362.3 | 120018.0 | 31.873/58.701/8.532 | 10.15 | 0.738 |

## Sweep with picked config {'mode': 'fixed', 'tile': 8, 'fine': 0, 'cull': 0}

| res | B | e2e fps | raster-only fps | ms accel | peak GB |
|---|---|---|---|---|---|
| 128x128 | 1 | 819.3 | 3203.2 | 0.709 | 0.13 |
| 128x128 | 16 | 5965.5 | 22794.2 | 0.986 | 0.58 |
| 128x128 | 256 | 9811.1 | 79446.7 | 14.67 | 7.78 |
| 128x128 | 4096 | 10509.0 | 103753.2 | 226.822 | 122.97 |
| 64x64 | 1 | 879.9 | 4445.9 | 0.685 | 0.13 |
| 64x64 | 16 | 6567.4 | 35434.4 | 1.001 | 0.58 |
| 64x64 | 256 | 10047.7 | 125257.4 | 14.75 | 7.78 |
| 64x64 | 1024 | 10589.1 | 165501.1 | 58.471 | 30.82 |
| 64x64 | 4096 | 10806.9 | 161537.3 | 228.285 | 122.97 |
| 256x256 | 1 | 671.0 | 1629.9 | 0.697 | 0.13 |
| 256x256 | 16 | 5206.4 | 14410.8 | 1.015 | 0.58 |
| 256x256 | 256 | 9197.4 | 53545.8 | 14.738 | 7.78 |
| 256x256 | 1024 | 9756.4 | 69303.9 | 58.58 | 30.82 |
| 256x256 | 4096 | 10022.7 | 71971.3 | 228.063 | 122.97 |

reference (85, same scene and pose recipe): Triton 1021.0 fps, mujoco_warp 14045.0 fps, OSMesa 20-proc pool 254.49 fps

VERDICT GO: best e2e 10328.0 fps at 128x128 B=1024 (fixed tile8 fine0), x10.12 vs Triton 85, x0.735 vs mujoco_warp
