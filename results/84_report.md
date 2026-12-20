# Idea 84: HIP software renderer (tile rasterizer + BVH ray caster) for robot-sim sensors, 1x MI300X

Device: AMD Instinct MI300X VF gfx942:sramecc+:xnack-, 304 CUs, warp 64; build: hipcc; torch 2.14.0+rocm10.1.0; zero-copy torch tensors: True; price $1.99/GPU-h; idle board power 155.2 W; elapsed 65.2 s of budget 1800.0 s.

Pipeline: per-view cluster frustum cull (64-tri clusters = 1 wave64) -> near clip -> 4-bit subpixel snap -> tile binning (count, scan, bin) -> fine raster per tile ('reg': lane per pixel, triangles staged in LDS; 'lds': lane per triangle, packed 64-bit atomicMin(~invz|tri) in an LDS z-buffer) -> resolve (double-precision depth, flat color x headlight, seg = object id). Ray caster: implicit BVH over Morton-sorted triangles (built on the GPU with torch sort + segmented min/max), ordered stack traversal, double refine of the winner. Outputs written in place into torch tensors. Scenes follow 83's make_scene semantics (room + robot + 3 people + 8 boxes, per-env poses and cameras); every env has its own copy of the geometry in memory unless noted (shared16).

## Kill-test: PASS

- 32x32: ref_raster_vs_ray: dmax 1.8e-15, depth/hit mismatch 2/1024; raster_t16_reg_vs_mirror: dmax 1.2e-07, depth/hit mismatch 0/1024; raster_t16_reg_vs_ray: dmax 1.2e-07, depth/hit mismatch 2/1024; raster_t8_reg_vs_mirror: dmax 1.2e-07, depth/hit mismatch 0/1024; raster_t8_reg_vs_ray: dmax 1.2e-07, depth/hit mismatch 2/1024; raster_t16_lds_vs_mirror: dmax 1.2e-07, depth/hit mismatch 0/1024; raster_t16_lds_vs_ray: dmax 1.2e-07, depth/hit mismatch 2/1024; raster_t8_lds_vs_mirror: dmax 1.2e-07, depth/hit mismatch 0/1024; raster_t8_lds_vs_ray: dmax 1.2e-07, depth/hit mismatch 2/1024; raycast_vs_ray: dmax 1.2e-07, depth/hit mismatch 0/1024
- 192x256: ref_raster_vs_ray: dmax 1.8e-15, depth/hit mismatch 9/49152; raster_t16_reg_vs_mirror: dmax 1.2e-07, depth/hit mismatch 0/49152; raster_t16_reg_vs_ray: dmax 1.2e-07, depth/hit mismatch 9/49152; raster_t8_reg_vs_mirror: dmax 1.2e-07, depth/hit mismatch 0/49152; raster_t8_reg_vs_ray: dmax 1.2e-07, depth/hit mismatch 9/49152; raster_t16_lds_vs_mirror: dmax 1.2e-07, depth/hit mismatch 0/49152; raster_t16_lds_vs_ray: dmax 1.2e-07, depth/hit mismatch 9/49152; raster_t8_lds_vs_mirror: dmax 1.2e-07, depth/hit mismatch 0/49152; raster_t8_lds_vs_ray: dmax 1.2e-07, depth/hit mismatch 9/49152; raycast_vs_ray: dmax 1.2e-07, depth/hit mismatch 0/49152

## Correctness: 40/40 checks pass

Cells: pixels with hit/miss or >1 mm depth difference / pixels with a different triangle id, max depth error where both pick the same triangle.

| case | res | ok | raster vs exact mirror | raster vs float64 rays | raycast vs float64 rays |
|---|---|---|---|---|---|
| kill | 64x64 | True | 0/0 | 2/3, 1.2e-07 | 0/0, 1.2e-07 |
| kill | 192x256 | True | 0/0 | 9/13, 1.2e-07 | 0/0, 1.2e-07 |
| tri1 | 64x64 | True | 0/0 | 0/0, 1.2e-07 | 0/0, 1.2e-07 |
| tri1 | 192x256 | True | 0/0 | 2/2, 1.2e-07 | 0/0, 1.2e-07 |
| cube | 64x64 | True | 0/0 | 2/3, 1.2e-07 | 0/0, 1.2e-07 |
| cube | 192x256 | True | 0/0 | 6/10, 1.2e-07 | 0/0, 1.2e-07 |
| inside_cube | 64x64 | True | 0/0 | 0/0, 0.0e+00 | 0/0, 0.0e+00 |
| inside_cube | 192x256 | True | 0/0 | 0/0, 0.0e+00 | 0/0, 0.0e+00 |
| behind | 64x64 | True | 0/0 | 0/0, 0.0e+00 | 0/0, 0.0e+00 |
| behind | 192x256 | True | 0/0 | 0/0, 0.0e+00 | 0/0, 0.0e+00 |
| near_cross1 | 64x64 | True | 0/0 | 1/1, 5.9e-08 | 0/0, 5.9e-08 |
| near_cross1 | 192x256 | True | 0/0 | 3/3, 6.0e-08 | 0/0, 6.0e-08 |
| near_cross2 | 64x64 | True | 0/0 | 0/0, 5.9e-08 | 0/0, 5.9e-08 |
| near_cross2 | 192x256 | True | 0/0 | 5/5, 6.0e-08 | 0/0, 6.0e-08 |
| near_slice | 64x64 | True | 0/0 | 3/3, 1.5e-08 | 0/0, 1.5e-08 |
| near_slice | 192x256 | True | 0/0 | 7/7, 1.5e-08 | 0/0, 1.5e-08 |
| degenerate | 64x64 | True | 0/0 | 2/2, 1.2e-07 | 0/0, 1.2e-07 |
| degenerate | 192x256 | True | 0/0 | 2/2, 1.2e-07 | 0/0, 1.2e-07 |
| quad | 64x64 | True | 0/0 | 0/0, 0.0e+00 | 0/0, 0.0e+00 |
| quad | 192x256 | True | 0/0 | 74/74, 0.0e+00 | 0/0, 0.0e+00 |
| tiny | 64x64 | True | 0/0 | 3/3, 4.6e-08 | 0/0, 5.0e-08 |
| tiny | 192x256 | True | 0/0 | 9/9, 2.3e-07 | 0/0, 2.3e-07 |
| overlap | 64x64 | True | 0/0 | 11/11, 2.4e-07 | 0/0, 2.4e-07 |
| overlap | 192x256 | True | 0/0 | 37/37, 2.4e-07 | 0/0, 2.4e-07 |
| watertight_grid | 64x64 | True | coverage t8 {'min': 1, 'max': 1, 'eq_mirror': True} t16 {'min': 1, 'max': 1, 'eq_mirror': True} | | |
| watertight_grid | 192x256 | True | coverage t8 {'min': 1, 'max': 1, 'eq_mirror': True} t16 {'min': 1, 'max': 1, 'eq_mirror': True} | | |
| watertight_grid | 480x640 | True | coverage t8 {'min': 1, 'max': 1, 'eq_mirror': True} t16 {'min': 1, 'max': 1, 'eq_mirror': True} | | |
| watertight_fan | 64x64 | True | coverage t8 {'min': 0, 'max': 1, 'eq_mirror': True} t16 {'min': 0, 'max': 1, 'eq_mirror': True} | | |
| watertight_fan | 192x256 | True | coverage t8 {'min': 0, 'max': 1, 'eq_mirror': True} t16 {'min': 0, 'max': 1, 'eq_mirror': True} | | |
| watertight_fan | 480x640 | True | coverage t8 {'min': 0, 'max': 1, 'eq_mirror': True} t16 {'min': 0, 'max': 1, 'eq_mirror': True} | | |
| proc10k_env0 | 64x64 | True | 0/0 | 2/4, 3.5e-07 | 0/0, 2.4e-07 |
| proc10k_env1 | 64x64 | True | 0/0 | 9/24, 1.2e-06 | 0/0, 4.6e-07 |
| proc10k_env0 | 128x128 | True | 0/0 | 2/6, 5.9e-07 | 0/0, 2.4e-07 |
| lidar1x1024_env0 | 1x1024 | True | -/- | -/-, 0.0e+00 | 0/0, 2.4e-07 |
| lidar1x1024_env1 | 1x1024 | True | -/- | -/-, 0.0e+00 | 0/0, 4.7e-07 |

Full-size raster vs ray-cast (two independent GPU paths, same scenes):

| T | B | res | id mismatch % | depth mismatch % (>1 mm or hit/miss) | dmax same tri | seg mismatch % | variants identical |
|---|---|---|---|---|---|---|---|
| 10020 | 64 | 64x64 | 0.31433 | 0.08469 | 8.8e-06 | 0.04616 | True |
| 10020 | 64 | 128x128 | 0.15783 | 0.03033 | 4.1e-05 | 0.01945 | True |
| 10020 | 64 | 192x256 | 0.08551 | 0.01577 | 1.1e-05 | 0.01176 | True |
| 10020 | 64 | 480x640 | 0.03466 | 0.00554 | 2.0e-05 | 0.00496 | True |
| 100026 | 16 | 192x256 | 0.15119 | 0.01602 | 1.9e-05 | 0.00877 | True |

## Raster variant pick (192x256, ~10k tris)

| tile | fine | chunk | B | frames/s | ms/batch | recs/view | tile entries/view |
|---|---|---|---|---|---|---|---|
| 8 | reg | 256 | 1024 | 251,159.9 | 4.077 | 349 | 1569 |
| 8 | reg | 1024 | 1024 | 507,777.7 | 2.017 | 349 | 1569 |
| 8 | lds | 256 | 1024 | 209,038.0 | 4.899 | 349 | 1569 |
| 8 | lds | 1024 | 1024 | 339,364.2 | 3.017 | 349 | 1569 |
| 16 | reg | 256 | 1024 | 501,121.5 | 2.043 | 349 | 671 |
| 16 | reg | 1024 | 1024 | 749,192.8 | 1.367 | 349 | 671 |
| 16 | lds | 256 | 1024 | 207,989.6 | 4.923 | 349 | 671 |
| 16 | lds | 1024 | 1024 | 238,364.2 | 4.296 | 349 | 671 |

Picked: {'tile': 16, 'fine': 0, 'chunk': 1024}

## Throughput vs batch and resolution (~10k triangles per env)

| res | T | B | E | raster RGB-D+seg frames/s | Mtri/s | frames per $ | W | frames/J | ray-cast depth frames/s | Mrays/s |
|---|---|---|---|---|---|---|---|---|---|---|
| 64x64 | 10020 | 1 | 1 | 23,310.4 | 233.6 | 42,169,568 | - | - | 6,221.1 | 25.5 |
| 64x64 | 10020 | 16 | 16 | 277,128.3 | 2,776.8 | 501,337,628 | - | - | 48,342.6 | 198.0 |
| 64x64 | 10020 | 256 | 256 | 1,777,075.1 | 17,806.3 | 3,214,809,226 | - | - | 289,768.1 | 1,186.9 |
| 64x64 | 10020 | 1024 | 1024 | 3,471,939.1 | 34,788.8 | 6,280,894,854 | - | - | 459,929.7 | 1,883.9 |
| 64x64 | 10020 | 4096 | 4096 | 3,205,446.2 | 32,118.6 | 5,798,797,146 | - | - | 466,848.6 | 1,912.2 |
| 64x64 | 10020 | 16384 | 16384 | 3,197,302.4 | 32,037.0 | 5,784,064,643 | - | - | 466,509.0 | 1,910.8 |
| 128x128 | 10020 | 1 | 1 | 12,308.1 | 123.3 | 22,265,910 | - | - | 5,274.8 | 86.4 |
| 128x128 | 10020 | 16 | 16 | 137,426.4 | 1,377.0 | 248,610,573 | - | - | 41,513.9 | 680.2 |
| 128x128 | 10020 | 256 | 256 | 939,848.2 | 9,417.3 | 1,700,227,899 | - | - | 132,330.3 | 2,168.1 |
| 128x128 | 10020 | 1024 | 1024 | 1,681,757.1 | 16,851.2 | 3,042,374,653 | 739 | 2,275.7 | 157,232.6 | 2,576.1 |
| 128x128 | 10020 | 4096 | 4096 | 1,631,443.9 | 16,347.1 | 2,951,355,799 | - | - | 153,018.5 | 2,507.1 |
| 128x128 | 10020 | 16384 | 16384 | 1,577,910.9 | 15,810.7 | 2,854,512,181 | 744 | 2,120.8 | 152,257.8 | 2,494.6 |
| 192x256 | 10020 | 1 | 1 | 6,270.6 | 62.8 | 11,343,799 | - | - | 4,928.5 | 242.2 |
| 192x256 | 10020 | 16 | 16 | 64,915.7 | 650.5 | 117,435,437 | - | - | 30,550.5 | 1,501.6 |
| 192x256 | 10020 | 256 | 256 | 470,648.0 | 4,715.9 | 851,423,518 | 724 | 650.1 | 52,378.3 | 2,574.5 |
| 192x256 | 10020 | 1024 | 1024 | 743,685.7 | 7,451.7 | 1,345,361,065 | 746 | 996.9 | 56,687.4 | 2,786.3 |
| 192x256 | 10020 | 4096 | 4096 | 733,828.0 | 7,353.0 | 1,327,528,040 | 745 | 985.0 | 55,336.1 | 2,719.9 |
| 192x256 | 10020 | 16384 | 16384 | 724,628.1 | 7,260.8 | 1,310,885,005 | 748 | 968.8 | 55,487.2 | 2,727.3 |
| 480x640 | 10020 | 1 | 1 | 1,559.1 | 15.6 | 2,820,482 | - | - | 4,358.3 | 1,338.9 |
| 480x640 | 10020 | 16 | 16 | 15,008.3 | 150.4 | 27,150,693 | - | - | 10,365.6 | 3,184.3 |
| 480x640 | 10020 | 256 | 256 | 99,582.9 | 997.8 | 180,149,970 | 703 | 141.7 | 10,043.6 | 3,085.4 |
| 480x640 | 10020 | 1024 | 1024 | 139,202.8 | 1,394.8 | 251,824,161 | 721 | 193.1 | 10,544.6 | 3,239.3 |
| 480x640 | 10020 | 4096 | 4096 | 139,757.3 | 1,400.4 | 252,827,276 | 722 | 193.6 | 10,222.9 | 3,140.5 |
| 480x640 | 10020 | 16384 | 16384 | 138,964.8 | 1,392.4 | 251,393,608 | 723 | 192.2 | 10,223.5 | 3,140.6 |

## Scene size sweep (1k..1M triangles per env)

| res | T | B | E | raster RGB-D+seg frames/s | Mtri/s | frames per $ | W | frames/J | ray-cast depth frames/s | Mrays/s |
|---|---|---|---|---|---|---|---|---|---|---|
| 128x128 | 1038 | 16 | 16 | 180,503.7 | 187.4 | 326,539,357 | - | - | 67,662.9 | 1,108.6 |
| 128x128 | 1038 | 256 | 256 | 1,398,946.2 | 1,452.1 | 2,530,756,945 | - | - | 180,736.5 | 2,961.2 |
| 128x128 | 1038 | 1024 | 1024 | 2,274,666.6 | 2,361.1 | 4,114,974,754 | - | - | 208,539.6 | 3,416.7 |
| 128x128 | 1038 | 4096 | 4096 | 2,247,730.2 | 2,333.1 | 4,066,245,588 | 399 | 5,633.4 | 207,697.1 | 3,402.9 |
| 128x128 | 100026 | 16 | 16 | 98,774.2 | 9,880.0 | 178,686,995 | - | - | 18,217.0 | 298.5 |
| 128x128 | 100026 | 256 | 256 | 578,012.2 | 57,816.2 | 1,045,650,211 | - | - | 92,337.2 | 1,512.9 |
| 128x128 | 100026 | 1024 | 1024 | 741,528.2 | 74,172.1 | 1,341,458,050 | 697 | 1,063.9 | 110,087.2 | 1,803.7 |
| 128x128 | 998958 | 16 | 16 | 62,060.0 | 61,995.3 | 112,269,347 | - | - | 17,193.5 | 281.7 |
| 128x128 | 998958 | 256 | 256 | 119,924.7 | 119,799.8 | 216,949,206 | 724 | 165.6 | 61,549.5 | 1,008.4 |
| 192x256 | 1038 | 16 | 16 | 74,881.1 | 77.7 | 135,463,296 | - | - | 49,800.5 | 2,447.8 |
| 192x256 | 1038 | 256 | 256 | 586,010.1 | 608.3 | 1,060,118,774 | - | - | 69,661.9 | 3,424.0 |
| 192x256 | 1038 | 1024 | 1024 | 888,768.4 | 922.5 | 1,607,822,231 | 746 | 1,191.4 | 74,705.7 | 3,671.9 |
| 192x256 | 1038 | 4096 | 4096 | 887,478.9 | 921.2 | 1,605,489,467 | - | - | 74,166.0 | 3,645.4 |
| 192x256 | 100026 | 16 | 16 | 50,778.1 | 5,079.1 | 91,859,879 | - | - | 15,448.8 | 759.3 |
| 192x256 | 100026 | 256 | 256 | 329,408.7 | 32,949.4 | 595,915,236 | - | - | 39,005.8 | 1,917.2 |
| 192x256 | 100026 | 1024 | 1024 | 449,124.5 | 44,924.1 | 812,486,533 | - | - | 41,663.4 | 2,047.8 |
| 192x256 | 998958 | 16 | 16 | 41,978.6 | 41,934.8 | 75,941,186 | 426 | 98.5 | 13,321.0 | 654.8 |
| 192x256 | 998958 | 256 | 256 | 102,682.5 | 102,575.5 | 185,757,286 | - | - | 27,961.3 | 1,374.4 |

## Shared geometry (16 unique envs reused by 4096 views; cache-friendly upper bound)

| res | T | B | E | raster RGB-D+seg frames/s | Mtri/s | frames per $ | W | frames/J | ray-cast depth frames/s | Mrays/s |
|---|---|---|---|---|---|---|---|---|---|---|
| 192x256 | 10020 | 4096 | 16 | 731,262.1 | 7,327.2 | 1,322,886,211 | 720 | 1,015.6 | 57,390.0 | 2,820.8 |

## Back-face culling off (two-sided)

| res | T | B | E | raster RGB-D+seg frames/s | Mtri/s | frames per $ | W | frames/J | ray-cast depth frames/s | Mrays/s |
|---|---|---|---|---|---|---|---|---|---|---|
| 192x256 | 10020 | 4096 | 4096 | 568,833.5 | 5,699.7 | 1,029,045,528 | - | - | 53,867.9 | 2,647.7 |

## Two cameras per env

| res | T | B | E | raster RGB-D+seg frames/s | Mtri/s | frames per $ | W | frames/J | ray-cast depth frames/s | Mrays/s |
|---|---|---|---|---|---|---|---|---|---|---|
| 192x256 | 10020 | 2048 | 2048 | 733,326.5 | 7,347.9 | 1,326,620,804 | 714 | 1,027.1 | 55,524.5 | 2,729.1 |

## Lidar 1x1024 (360 deg, 2D scan)

| T | B | scans/s | Mrays/s |
|---|---|---|---|
| 10020 | 1 | 7,030.6 | 7.2 |
| 10020 | 16 | 57,153.9 | 58.5 |
| 10020 | 256 | 598,201.0 | 612.6 |
| 10020 | 1024 | 1,187,986.3 | 1,216.5 |
| 10020 | 4096 | 1,524,708.0 | 1,561.3 |
| 10020 | 16384 | 1,520,385.8 | 1,556.9 |

## Raster stage breakdown (ms per batch, profiled pass with per-stage syncs)

| res | T | B | setup+cull+count | scan | bin | fine+resolve | total |
|---|---|---|---|---|---|---|---|
| 64x64 | 10020 | 1024 | 0.1418 | 0.0172 | 0.0301 | 0.1387 | 0.3279 |
| 128x128 | 10020 | 1024 | 0.1887 | 0.0165 | 0.0673 | 0.366 | 0.6385 |
| 192x256 | 10020 | 1024 | 0.279 | 0.0163 | 0.1543 | 0.962 | 1.4116 |
| 480x640 | 10020 | 1024 | 0.9552 | 0.0206 | 0.879 | 5.5864 | 7.4411 |
| 64x64 | 10020 | 4096 | 0.6388 | 0.0609 | 0.1188 | 0.5895 | 1.4079 |
| 128x128 | 10020 | 4096 | 0.7265 | 0.0645 | 0.3041 | 1.494 | 2.5891 |
| 192x256 | 10020 | 4096 | 1.0463 | 0.0666 | 0.6617 | 3.8506 | 5.6251 |
| 480x640 | 10020 | 4096 | 3.7799 | 0.0814 | 3.325 | 22.1376 | 29.3239 |
| 128x128 | 1038 | 1024 | 0.0933 | 0.0171 | 0.056 | 0.325 | 0.4913 |
| 192x256 | 1038 | 1024 | 0.1939 | 0.018 | 0.1457 | 0.8699 | 1.2275 |
| 128x128 | 100026 | 1024 | 0.7479 | 0.0178 | 0.1409 | 0.4938 | 1.4003 |
| 192x256 | 100026 | 1024 | 0.8359 | 0.0176 | 0.2225 | 1.1191 | 2.195 |

GPU scene build (posing + Morton sort + BVH + clusters, torch): largest 256 envs x 998958 tris in 0.734 s (348.6 Mtri/s).

## Triton (83) vs HIP (84) raster, matched resolution and B (T within 1.5x)

| res | B | C | T 83 | 83 Triton frames/s | T 84 | 84 HIP frames/s | HIP / Triton |
|---|---|---|---|---|---|---|---|
| 128x128 | 1 | 1 | 10020 | 360.6 | 10020 | 12,308.1 | 34.13x |
| 128x128 | 1024 | 1 | 1038 | 173,373.0 | 1038 | 2,274,666.6 | 13.12x |
| 128x128 | 1024 | 1 | 10020 | 14,891.9 | 10020 | 1,681,757.1 | 112.93x |
| 128x128 | 2048 | 2 | 10020 | 14,151.6 | 10020 | 1,631,443.9 | 115.28x |
| 128x128 | 4096 | 1 | 1038 | 131,823.5 | 1038 | 2,247,730.2 | 17.05x |
| 128x128 | 4096 | 1 | 10020 | 14,113.0 | 10020 | 1,631,443.9 | 115.60x |
| 128x128 | 16384 | 1 | 10020 | 14,091.2 | 10020 | 1,577,910.9 | 111.98x |
| 192x256 | 1 | 1 | 10020 | 351.4 | 10020 | 6,270.6 | 17.84x |
| 192x256 | 16 | 1 | 998958 | 151.0 | 998958 | 41,978.6 | 278.00x |
| 192x256 | 16 | 1 | 10020 | 1,124.1 | 10020 | 64,915.7 | 57.75x |
| 192x256 | 256 | 1 | 100026 | 1,433.5 | 100026 | 329,408.7 | 229.79x |
| 192x256 | 256 | 1 | 10020 | 2,197.2 | 10020 | 470,648.0 | 214.20x |
| 192x256 | 1024 | 1 | 10020 | 14,617.0 | 10020 | 743,685.7 | 50.88x |
| 192x256 | 1024 | 1 | 1038 | 159,221.0 | 1038 | 888,768.4 | 5.58x |
| 192x256 | 1024 | 4 | 10020 | 14,143.5 | 10020 | 733,828.0 | 51.88x |
| 192x256 | 1024 | 1 | 9972 | 14,450.2 | 10020 | 743,685.7 | 51.47x |
| 192x256 | 1024 | 1 | 10020 | 36,927.5 | 10020 | 743,685.7 | 20.14x |
| 192x256 | 4096 | 1 | 10020 | 13,979.2 | 10020 | 733,828.0 | 52.49x |
| 192x256 | 4096 | 1 | 1038 | 121,060.2 | 1038 | 887,478.9 | 7.33x |
| 192x256 | 16384 | 1 | 10020 | 13,897.9 | 10020 | 724,628.1 | 52.14x |
| 480x640 | 1 | 1 | 10020 | 360.3 | 10020 | 1,559.1 | 4.33x |
| 480x640 | 1024 | 1 | 10020 | 13,492.0 | 10020 | 139,202.8 | 10.32x |
| 480x640 | 4096 | 1 | 10020 | 12,981.0 | 10020 | 139,757.3 | 10.77x |
| 64x64 | 1 | 1 | 10020 | 364.2 | 10020 | 23,310.4 | 64.00x |
| 64x64 | 1024 | 1 | 10020 | 15,000.5 | 10020 | 3,471,939.1 | 231.45x |
| 64x64 | 4096 | 1 | 10020 | 14,195.8 | 10020 | 3,205,446.2 | 225.80x |
| 64x64 | 16384 | 1 | 10020 | 14,160.6 | 10020 | 3,197,302.4 | 225.79x |

Prior art on AMD: AMD-Ecosystem/IsaacLab PR #1 HiprtRenderer (HIPRT ray tracing, RGB only, depth on CPU, <=64 envs, 128x128) and ROCm/mujoco_warp's ray-trace renderer. The 128x128 rows above (ray-cast depth and raster RGB-D+seg, up to 16384 envs) are the like-for-like comparison points.

Notes: cap: skipped T=100000 B=4096 (B*T > 2^28) | cap: skipped T=1000000 B=4096 (B*T > 2^28) | cap: skipped T=1000000 B=1024 (B*T > 2^28)

VERDICT GO: raster 743,685.7 RGB-D+seg frames/s at 192x256 T=10020 B=1024 (gate 10,000; 1,345,361,065 frames/$), ray-cast 2,786.3 Mrays/s (56,687.4 depth frames/s), lidar 1,561.3 Mrays/s; correctness 40/40
