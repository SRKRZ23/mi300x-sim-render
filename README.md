# mi300x-sim-render

Batched RGB-D + segmentation renderers for robot-simulation sensors on one AMD Instinct MI300X (gfx942), with no graphics API: everything runs as compute kernels, and the outputs stay on the GPU as torch tensors.

Three parts, all measured on one MI300X on AMD Developer Cloud (torch 2.14.0+rocm10.1.0, Triton 3.8.0, HIP 7.16):

| folder | what | correctness | speed (one GPU) |
|---|---|---|---|
| `triton_raster/` | Triton rasterizer, one lane per small triangle, 64-bit atomic-min z-buffer | 19 cases vs a float64 CPU reference: worst mismatch 0.0008% of pixels (128x128), 0.0000% at 192x256 | 14,617 frames/s at 192x256, 10,020 triangles, 1,024 envs (36,928 with the setup stage under `torch.compile`) |
| `hip_raster/` | HIP tile rasterizer (64-triangle clusters, per-view frustum cull, tile binning) + BVH ray caster | 40/40 checks; raster and ray cast are two independent GPU paths and give the same depth on 99.98% of pixels at 192x256 | 743,686 frames/s at 192x256, 10,020 triangles, 1,024 envs; ray cast 2,786 Mrays/s |
| `mujoco_scene/` | a real MuJoCo scene (Franka Panda from mujoco_menagerie, 137,996 triangles) rendered by `triton_raster` and compared with MuJoCo's own renderer | segmentation 100% equal to MuJoCo OSMesa, depth p99 at most 0.002 mm, at 64x64 to 256x256 | 1,021 frames/s at 128x128, 1,024 envs |

Full tables, every configuration and the raw JSON are in [`results/`](results/).

## Read these numbers with the limits

- The `hip_raster` headline uses a synthetic scene (room, robot, 3 people, 8 boxes; 10,020 triangles per env). Per-view culling leaves about 360 of the 10,020 triangles per view at that shape, which is a large part of why it is fast. It has not been run on the MuJoCo scene yet.
- On the real MuJoCo scene, `triton_raster` is 45.8x faster than MuJoCo's renderer through OSMesa in one CPU process (22.3 frames/s), but only 4.0x faster than a 20-process OSMesa pool on the same 20-core host (254.5 frames/s).
- AMD's ROCm port of MuJoCo Warp ([AMD-Ecosystem/mujoco_warp](https://github.com/AMD-Ecosystem/mujoco_warp) at 6b6f5c9adc) rendered the same scene at 14,045 frames/s at 128x128 with 1,024 envs, 14x faster than `triton_raster`. Its outputs and settings are not identical to ours, but it is the stronger baseline.
- In `triton_raster` the per-batch setup stage (transform, clip, project) takes 84% of the time at the headline shape; the raster kernel itself is 14%.
- One run per point. Board power was sampled on the host (up to about 750 W at large batches, 155 W idle).

## Layout

- `triton_raster/render83.py`: renderer, float64 CPU reference, edge cases, config tune and throughput sweep (`python3 render83.py run out.json`).
- `hip_raster/render84.hip` + `lib84.py`: HIP kernels and the torch wrapper; `bench84.py build <dir>` compiles for gfx942, `bench84.py run out.json` runs correctness and throughput; `ref84.py` is the numpy reference.
- `mujoco_scene/scene85.py`: loads the menagerie scene (files checked against `menagerie_panda.sha256`) and extracts per-env triangles; `render85.py run out.json` runs correctness and throughput; `osmesa85.py` and `mjwarp85.py` are the baselines.
- `summarize_*.py` turn the JSON into the reports in `results/`.
- `run.sh` / `kill.sh` are the original droplet drivers. They expect the batch harness that launched them (a running ROCm container plus `VZ_*` variables and the old folder names) and are kept as a record of the exact commands.

## License

MIT
