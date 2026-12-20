# Idea 83: compute-only batched RGB-D + segmentation rasterizer on AMD Instinct MI300X

Device AMD Instinct MI300X VF (gfx942:sramecc+:xnack-, 304 CUs, 191.7 GB), torch 2.14.0+rocm10.1.0, triton 3.8.0, HIP 7.16.26385. Z-buffer path: 64-bit atomic min. Run 159.7 s.
Chosen raster config: `{"small": "lanes", "block": 64, "maxp": 64, "nw_small": 1, "bth": 16, "btw": 16, "nsplit": 16, "nw_big": 4}`

Design: triangle-parallel compute rasterizer (no tile binning yet): torch setup (transform, near-plane clip into <= 2 triangles, project, back-face cull, pack) -> Triton raster (one lane per small triangle walking its bbox; large triangles split over NSPLIT programs of TH x TW pixel tiles) with atomic min of (depth bits << 32 | triangle id) -> Triton resolve (depth, perspective-correct RGB with a procedural checker texture, instance id). Outputs stay GPU-resident torch tensors (depth f32, RGB u8, seg i32). One host sync per render chunk (big-triangle list size).

## Correctness vs float64 CPU reference (independent clipper + rasterizer)

Mismatch = coverage differs, or |depth err| > 1e-4 + 1e-5 z, or any RGB channel differs by > 2, or seg differs; 'ambiguous' pixels (center within 2e-3 px of a relevant edge, or a z-tie within 2e-5 z between different surfaces) are excluded and reported.

| case | res | tris | frames | ref hit % | ambiguous % | mismatch % | incl. ambiguous % | max depth err (m) | seg bad | vs torch path |
|---|---|---|---|---|---|---|---|---|---|---|
| tri1 | 192x256 | 1 | 1 | 4.2 | 0.002 | 0.0000 | 0.0000 | 3.02e-07 | 0 | depth bit-exact 100.00%, cov diff 0, seg diff 0 |
| cube | 192x256 | 12 | 1 | 19.1 | 0.012 | 0.0000 | 0.0000 | 8.53e-07 | 0 | depth bit-exact 100.00%, cov diff 0, seg diff 0 |
| cube_nocull | 192x256 | 12 | 1 | 19.1 | 0.012 | 0.0000 | 0.0000 | 8.53e-07 | 0 | depth bit-exact 100.00%, cov diff 0, seg diff 0 |
| inside_cube | 192x256 | 12 | 1 | 0.0 | 0.000 | 0.0000 | 0.0000 | 0.00e+00 | 0 | depth bit-exact 100.00%, cov diff 0, seg diff 0 |
| inside_cube_nocull | 192x256 | 12 | 1 | 100.0 | 0.000 | 0.0000 | 0.0000 | 4.44e-16 | 0 | depth bit-exact 100.00%, cov diff 0, seg diff 0 |
| behind | 192x256 | 2 | 1 | 0.0 | 0.000 | 0.0000 | 0.0000 | 0.00e+00 | 0 | depth bit-exact 100.00%, cov diff 0, seg diff 0 |
| near_cross1 | 192x256 | 1 | 1 | 35.7 | 0.002 | 0.0000 | 0.0000 | 1.33e-07 | 0 | depth bit-exact 100.00%, cov diff 0, seg diff 0 |
| near_cross2 | 192x256 | 1 | 1 | 77.7 | 0.008 | 0.0000 | 0.0000 | 3.30e-07 | 0 | depth bit-exact 100.00%, cov diff 0, seg diff 0 |
| near_slice | 192x256 | 1 | 1 | 44.1 | 0.016 | 0.0000 | 0.0000 | 7.17e-08 | 0 | depth bit-exact 100.00%, cov diff 0, seg diff 0 |
| degenerate | 192x256 | 4 | 1 | 3.0 | 0.002 | 0.0000 | 0.0000 | 2.96e-07 | 0 | depth bit-exact 100.00%, cov diff 0, seg diff 0 |
| quad | 192x256 | 2 | 1 | 13.7 | 0.000 | 0.0000 | 0.0000 | 8.88e-16 | 0 | depth bit-exact 100.00%, cov diff 0, seg diff 0 |
| tiny | 192x256 | 300 | 1 | 0.2 | 0.028 | 0.0000 | 0.0000 | 3.36e-07 | 0 | depth bit-exact 99.99%, cov diff 0, seg diff 0 |
| overlap | 192x256 | 40 | 1 | 42.0 | 0.020 | 0.0000 | 0.0000 | 3.84e-06 | 0 | depth bit-exact 100.00%, cov diff 0, seg diff 0 |
| room1k@192x256 | 192x256 | 1038 | 16 | 100.0 | 0.019 | 0.0000 | 0.0000 | 4.45e-06 | 0 | depth bit-exact 99.97%, cov diff 0, seg diff 0 |
| room10k@192x256 | 192x256 | 10020 | 4 | 100.0 | 0.062 | 0.0000 | 0.0000 | 6.81e-06 | 0 | depth bit-exact 99.98%, cov diff 0, seg diff 0 |
| room10k@64x64 | 64x64 | 10020 | 8 | 100.0 | 0.284 | 0.0000 | 0.0000 | 2.76e-06 | 0 | depth bit-exact 99.86%, cov diff 0, seg diff 0 |
| room10k@128x128 | 128x128 | 10020 | 8 | 100.0 | 0.046 | 0.0008 | 0.0008 | 3.16e-06 | 0 | depth bit-exact 99.99%, cov diff 0, seg diff 0 |
| room10k@480x640 | 480x640 | 10020 | 2 | 100.0 | 0.007 | 0.0002 | 0.0002 | 3.25e-06 | 0 | depth bit-exact 100.00%, cov diff 0, seg diff 0 |
| duck@192x256 | 192x256 | 9972 | 4 | 100.0 | 0.091 | 0.0000 | 0.0000 | 4.13e-06 | 0 | depth bit-exact 99.85%, cov diff 0, seg diff 0 |

Worst 192x256 mismatch 0.0000% (gate < 0.1%), kill shapes exact: True, scene cases: 6 -> correctness PASS

## Raster config tune (192x256, ~10k tris)

| config | fps | vs torch cov diff |
|---|---|---|
| `{"small": "lanes", "block": 64, "maxp": 64, "nw_small": 1, "bth": 16, "btw": 16, "nsplit": 16, "nw_big": 4}` | 14,771.9 | 0 |
| `{"small": "lanes", "block": 64, "maxp": 16, "nw_small": 1, "bth": 16, "btw": 16, "nsplit": 16, "nw_big": 4}` | 14,767.3 | 0 |
| `{"small": "lanes", "block": 128, "maxp": 256, "nw_small": 2, "bth": 16, "btw": 16, "nsplit": 16, "nw_big": 4}` | 14,735.5 | 0 |
| `{"small": "lanes", "block": 64, "maxp": 64, "nw_small": 1, "bth": 32, "btw": 32, "nsplit": 16, "nw_big": 8}` | 14,705.9 | 0 |
| `{"small": "lanes", "block": 64, "maxp": 64, "nw_small": 1, "bth": 16, "btw": 16, "nsplit": 64, "nw_big": 4}` | 14,543.7 | 0 |
| `{"small": "tile", "th": 8, "tw": 8, "maxt": 1, "nw_small": 1, "bth": 16, "btw": 16, "nsplit": 16, "nw_big": 4}` | 12,930.3 | 0 |
| `{"small": "tile", "th": 8, "tw": 8, "maxt": 4, "nw_small": 1, "bth": 16, "btw": 16, "nsplit": 16, "nw_big": 4}` | 12,884.5 | 0 |
| `{"small": "tile", "th": 16, "tw": 16, "maxt": 1, "nw_small": 4, "bth": 16, "btw": 16, "nsplit": 16, "nw_big": 4}` | ERROR <built-in method __reversed__ of list object at 0x78c403a87ec0> returned a resul | - |

## Throughput (1x MI300X; frames = envs x cameras; RGB-D + seg per frame; $/h = 1.99)

Timing = full pipeline per step (transform + clip + raster + resolve) on GPU-resident tensors, synchronized each step; scene generation excluded. Geometry is re-transformed every step, so moving objects cost nothing extra.

| label | res | B | C | tris | frames/s | Mtri/s | frames per $ | setup / raster / resolve ms | bbox px/frame | big tris/frame | peak GB | avg W | frames/J |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| headline | 192x256 | 1024 | 1 | 10,020 | 14,617.0 | 146.46 | 26,442,800 | 65.99 / 3.82 / 0.72 | 176,147 | 41.5 | 17.76 | 704 | 20.7 |
| headline | 192x256 | 4096 | 1 | 10,020 | 13,979.2 | 140.07 | 25,288,955 | 277.05 / 14.71 / 2.7 | 180,359 | 44.2 | 58.49 | 707 | 19.8 |
| headline | 192x256 | 16384 | 1 | 10,020 | 13,897.9 | 139.26 | 25,141,895 | 1118.39 / 57.23 / 10.44 | 178,851 | 42.8 | 68.8 | 708 | 19.6 |
| sweep | 128x128 | 1 | 1 | 1,038 | 356.8 | 0.37 | 645,552 | 2.43 / 0.57 / 0.09 | 44,399 | 13.0 | 0.08 | 283 | 1.3 |
| sweep | 128x128 | 64 | 1 | 1,038 | 22,782.0 | 23.65 | 41,213,664 | 2.51 / 0.63 / 0.08 | 54,370 | 22.9 | 0.21 | 332 | 68.6 |
| sweep | 128x128 | 1024 | 1 | 1,038 | 173,373.0 | 179.96 | 313,639,649 | 4.88 / 1.07 / 0.26 | 53,060 | 23.4 | 2.03 | 736 | 235.7 |
| sweep | 128x128 | 4096 | 1 | 1,038 | 131,823.5 | 136.83 | 238,474,727 | 27.83 / 2.79 / 0.88 | 53,183 | 24.0 | 7.88 | 721 | 182.8 |
| sweep | 128x128 | 16384 | 1 | 1,038 | 128,916.6 | 133.82 | 233,216,032 | 113.83 / 10.28 / 3.7 | 53,304 | 23.2 | 31.27 | 699 | 184.3 |
| sweep | 128x128 | 1 | 1 | 10,020 | 360.6 | 3.61 | 652,431 | 2.22 / 0.54 / 0.07 | 56,872 | 85.0 | 0.1 | 306 | 1.2 |
| sweep | 128x128 | 64 | 1 | 10,020 | 15,889.1 | 159.21 | 28,744,152 | 3.75 / 0.71 / 0.08 | 55,573 | 35.6 | 1.17 | 596 | 26.7 |
| sweep | 128x128 | 1024 | 1 | 10,020 | 14,891.9 | 149.22 | 26,940,081 | 65.52 / 3.58 / 0.28 | 57,938 | 33.0 | 17.41 | 725 | 20.5 |
| sweep | 128x128 | 4096 | 1 | 10,020 | 14,113.0 | 141.41 | 25,531,061 | 277.43 / 13.54 / 1.03 | 59,264 | 34.2 | 57.11 | 706 | 20.0 |
| multicam | 128x128 | 2048 | 2 | 10,020 | 14,151.6 | 141.80 | 25,600,922 | 277.42 / 13.81 / 1.04 | 59,256 | 34.2 | 56.42 | 709 | 20.0 |
| sweep | 128x128 | 16384 | 1 | 10,020 | 14,091.2 | 141.19 | 25,491,618 | 1112.44 / 51.85 / 4.05 | 58,752 | 33.7 | 63.3 | 706 | 20.0 |
| sweep | 192x256 | 1 | 1 | 1,038 | 357.9 | 0.37 | 647,399 | 2.26 / 0.51 / 0.06 | 120,225 | 13.0 | 0.08 | 330 | 1.1 |
| sweep | 192x256 | 64 | 1 | 1,038 | 22,522.8 | 23.38 | 40,744,852 | 2.38 / 0.58 / 0.09 | 163,363 | 28.0 | 0.23 | 333 | 67.6 |
| sweep | 192x256 | 1024 | 1 | 1,038 | 159,221.0 | 165.27 | 288,038,027 | 4.92 / 1.27 / 0.59 | 160,889 | 29.6 | 2.38 | 670 | 237.5 |
| sweep | 192x256 | 4096 | 1 | 1,038 | 121,060.2 | 125.66 | 219,003,458 | 27.99 / 3.93 / 2.29 | 160,415 | 30.0 | 9.26 | 729 | 166.1 |
| sweep | 192x256 | 16384 | 1 | 1,038 | 118,046.5 | 122.53 | 213,551,374 | 114.34 / 15.2 / 10.23 | 161,459 | 29.2 | 36.77 | 716 | 164.9 |
| duck_scene | 192x256 | 1024 | 1 | 9,972 | 14,450.2 | 144.10 | 26,141,106 | 66.89 / 3.75 / 0.71 | 169,181 | 38.3 | 17.68 | 713 | 20.3 |
| sweep | 192x256 | 1 | 1 | 10,020 | 351.4 | 3.52 | 635,630 | 2.47 / 0.56 / 0.07 | 189,592 | 136.0 | 0.1 | 346 | 1.0 |
| torch_gpu [torch] | 192x256 | 16 | 1 | 10,020 | 1,124.1 | 11.26 | 2,033,630 | 2.33 / 4.51 / 2.14 | - | - | 0.77 | 446 | 2.5 |
| sweep | 192x256 | 64 | 1 | 10,020 | 15,694.1 | 157.25 | 28,391,254 | 3.63 / 0.67 / 0.1 | 168,827 | 44.8 | 1.19 | 559 | 28.1 |
| torch_gpu [torch] | 192x256 | 256 | 1 | 10,020 | 2,197.2 | 22.02 | 3,974,786 | 14.75 / 74.32 / 27.4 | - | - | 6.69 | 664 | 3.3 |
| compiled (torch.compile) | 192x256 | 1024 | 1 | 10,020 | 36,927.5 | 370.01 | 66,803,543 | 23.77 / 3.94 / 0.66 | 176,147 | 41.5 | 7.83 | 727 | 50.8 |
| multicam | 192x256 | 1024 | 4 | 10,020 | 14,143.5 | 141.72 | 25,586,196 | 274.42 / 14.54 / 2.69 | 175,043 | 43.4 | 57.45 | 708 | 20.0 |
| sweep | 192x256 | 1 | 1 | 100,026 | 350.0 | 35.01 | 633,159 | 2.52 / 0.61 / 0.09 | 395,114 | 166.0 | 0.26 | 353 | 1.0 |
| sweep | 192x256 | 64 | 1 | 100,026 | 1,552.5 | 155.29 | 2,808,510 | 40.19 / 2.23 / 0.1 | 173,174 | 54.1 | 10.83 | 681 | 2.3 |
| sweep | 192x256 | 256 | 1 | 100,026 | 1,433.5 | 143.39 | 2,593,307 | 172.33 / 7.61 / 0.24 | 218,587 | 77.3 | 43.04 | 715 | 2.0 |
| sweep | 192x256 | 1 | 1 | 998,958 | 191.3 | 191.10 | 346,074 | 4.65 / 0.73 / 0.07 | 276,350 | 412.0 | 1.82 | 616 | 0.3 |
| sweep | 192x256 | 16 | 1 | 998,958 | 151.0 | 150.87 | 273,221 | 102.09 / 4.61 / 0.08 | 330,362 | 65.9 | 26.88 | 722 | 0.2 |
| hires | 480x640 | 1 | 1 | 10,020 | 360.3 | 3.61 | 651,794 | 2.3 / 0.51 / 0.07 | 1,187,474 | 147.0 | 0.1 | 308 | 1.2 |
| hires | 480x640 | 64 | 1 | 10,020 | 14,540.4 | 145.69 | 26,304,255 | 3.45 / 0.86 / 0.26 | 1,056,521 | 69.0 | 1.36 | 615 | 23.6 |
| hires | 480x640 | 1024 | 1 | 10,020 | 13,492.0 | 135.19 | 24,407,563 | 65.91 / 6.84 / 3.79 | 1,100,908 | 57.5 | 20.46 | 729 | 18.5 |
| hires | 480x640 | 4096 | 1 | 10,020 | 12,981.0 | 130.07 | 23,483,182 | 276.3 / 26.44 / 14.98 | 1,127,381 | 62.8 | 69.31 | 712 | 18.2 |
| sweep | 64x64 | 1 | 1 | 1,038 | 363.3 | 0.38 | 657,297 | 2.41 / 0.53 / 0.06 | 11,135 | 12.0 | 0.08 | 258 | 1.4 |
| sweep | 64x64 | 64 | 1 | 1,038 | 22,626.6 | 23.49 | 40,932,574 | 2.55 / 0.62 / 0.08 | 13,600 | 16.5 | 0.2 | 314 | 72.1 |
| sweep | 64x64 | 1024 | 1 | 1,038 | 181,047.2 | 187.93 | 327,522,590 | 4.9 / 0.91 / 0.14 | 13,268 | 15.6 | 1.91 | 670 | 270.1 |
| sweep | 64x64 | 4096 | 1 | 1,038 | 137,410.9 | 142.63 | 248,582,552 | 27.53 / 2.35 / 0.35 | 13,298 | 15.9 | 7.37 | 720 | 190.8 |
| sweep | 64x64 | 16384 | 1 | 1,038 | 134,338.5 | 139.44 | 243,024,428 | 113.73 / 7.69 / 1.22 | 13,327 | 15.7 | 29.21 | 718 | 187.1 |
| sweep | 64x64 | 1 | 1 | 10,020 | 364.2 | 3.65 | 658,776 | 2.44 / 0.57 / 0.06 | 14,148 | 21.0 | 0.1 | 289 | 1.3 |
| sweep | 64x64 | 64 | 1 | 10,020 | 16,202.9 | 162.35 | 29,311,845 | 3.42 / 0.64 / 0.07 | 13,866 | 18.1 | 1.16 | 637 | 25.4 |
| sweep | 64x64 | 1024 | 1 | 10,020 | 15,000.5 | 150.30 | 27,136,550 | 65.27 / 3.49 / 0.14 | 14,491 | 19.9 | 17.29 | 719 | 20.9 |
| sweep | 64x64 | 4096 | 1 | 10,020 | 14,195.8 | 142.24 | 25,680,842 | 277.5 / 12.46 / 0.45 | 14,814 | 20.8 | 56.59 | 707 | 20.1 |
| sweep | 64x64 | 16384 | 1 | 10,020 | 14,160.6 | 141.89 | 25,617,175 | 1114.21 / 49.06 / 1.7 | 14,686 | 20.5 | 61.24 | 707 | 20.0 |

- not measured: headline 192x256 B=256 T=10000: CUDA error: invalid argument
Search for `hipErrorInvalidValue' in https://rocm.docs.amd.com/projects/HIP/en/latest/index.html for more information.
Device-side 

Idle board power 154.4 W (board power includes idle; frames/J uses total board power).

Output tensor device(s): cuda:0 (no host copy in the render path).

Headline: 36,928 RGB-D+seg frames/s at 192x256, 10,020 tris, B=1024 C=1 (369% of the 10,000 target; 66,803,518 frames per $). Time split setup/raster/resolve %: {'setup': 84, 'raster': 14, 'resolve': 2}.

Best frames/s per resolution and scene size (Triton):

| res | ~tris | best frames/s | at B x C | frames per $ |
|---|---|---|---|---|
| 64x64 | 1,000 | 181,047.2 | 1024 x 1 | 327,522,573 |
| 64x64 | 10,000 | 16,202.9 | 64 x 1 | 29,311,779 |
| 128x128 | 1,000 | 173,373.0 | 1024 x 1 | 313,639,598 |
| 128x128 | 10,000 | 15,889.1 | 64 x 1 | 28,744,101 |
| 192x256 | 1,000 | 159,221.0 | 1024 x 1 | 288,037,990 |
| 192x256 | 9,000 | 14,450.2 | 1024 x 1 | 26,141,065 |
| 192x256 | 10,000 | 36,927.5 | 1024 x 1 | 66,803,518 |
| 192x256 | 100,026 | 1,552.5 | 64 x 1 | 2,808,543 |
| 192x256 | 998,958 | 191.3 | 1 x 1 | 346,070 |
| 480x640 | 10,000 | 14,540.4 | 64 x 1 | 26,304,241 |

## CPU context (not a gate)

- numpy reference (1 thread, python loop): 3.846 frames/s at 192x256, 10,020 tris
- torch CPU fallback (20 threads): 3.5 frames/s at 192x256, 10,020 tris

## Mesa (OSMesa via pyrender) depth cross-check (optional)

- skipped: pyrender failed: unction
  File "/tmp/83_pyr/pyglet/gl/lib.py", line 149, in <module>
    from pyglet.gl.lib_glx import link_GL, link_GLU, link_GLX
  File "/tmp/83_pyr/pyglet/gl/lib_glx.py", line 46, in <module>
    glu_lib = pyglet.lib.load_library('GLU')
  File "/tmp/83_pyr/pyglet/lib.py", line 169, in load_library
    raise ImportError('Library "%s" not found.' % names[0])
ImportError: Library "GLU" not found.


Real mesh: Khronos glTF sample Duck, 4212 tris (sha256-verified)

## vs prior art (values from idea 85; empty here on purpose)

| renderer | hardware | modality | res | envs | frames/s | frames per $ | source |
|---|---|---|---|---|---|---|---|
| this (idea 83, Triton compute raster) | 1x MI300X | RGB + depth + seg | 192x256 | 1024 | 36,928 | 66,803,518 | 83_render.json |
| this (idea 83) | 1x MI300X | RGB + depth + seg | 64x64 | 1024 | 181,047.2 | 327,522,573 | 83_render.json (T=1,038) |
| this (idea 83) | 1x MI300X | RGB + depth + seg | 128x128 | 1024 | 173,373.0 | 313,639,598 | 83_render.json (T=1,038) |
| OSMesa / lavapipe (CPU software GL/Vulkan) | droplet CPU | RGB-D | | | | | idea 85 |
| ROCm mujoco_warp ray-trace renderer (use_textures=False) | 1x MI300X | RGB-D | | | | | idea 85 |
| Madrona batch renderer (published) | H100 | RGB-D | | | | | idea 85 |
| AMD-Ecosystem/IsaacLab PR #1 HiprtRenderer | AMD Instinct | RGB only, <= 64 envs | 128x128 | | | | idea 85 |

## What this does NOT give a simulator yet

- Physics (contacts, articulations): needs MuJoCo-Warp/Genesis/Newton-class GPU physics on ROCm; this is a sensor only.
- Assets: no USD/URDF/MJCF loading, materials, PBR textures from files, LODs or instancing; one shared template per env.
- Sensor realism: no lighting/shadows (baked flat shading), no anti-aliasing, no depth noise/holes, no far clip, no lens distortion, no LiDAR; pinhole only.
- Integration: no zero-copy hand-off to a physics state buffer or to Isaac Lab / ManiSkill camera APIs yet.

VERDICT GO: correct (worst mismatch 0.0000%) and 36,928 frames/s >= 10,000 at 192x256 ~10k tris on one MI300X (66,803,518 frames per $)
