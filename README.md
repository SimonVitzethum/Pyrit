# Pyrit

A path tracer for voxel worlds and free meshes on NVIDIA RT cores. Host library
in Zig, GPU code in hand-written PTX, C interface in [`include/pyrit.h`](include/pyrit.h).
No graphics API: Pyrit talks to CUDA and OptiX in the driver and hands back an image.

![Demo, 1920x1080](docs/pyrit.png)

- **One scene for everything.** Voxels and triangle meshes sit in the same ray
  tracing structure. Rays do not know the difference.
- **No blocks.** The unit is a voxel (16 per world unit, 255 materials). Trees, houses
  and terrain of the demo are shaped from voxels; repeated cells are shared by Pyrit.
- **HashDAG storage.** Equal parts of the world are stored once. The demo world,
  8192 x 2048 x 8192 voxels, takes 50 MB.
- **Edits at run time**, from single voxels to large boxes, plus moving meshes.
- **Lighting:** sun with soft shadow edges, sky from an environment map, point lights
  with reservoir sampling (ReSTIR DI), indirect light of any depth through a world-space
  light cache, water with reflection, refraction and waves, polished metal, height fog.
- **Sharp, not smeared:** direct sunlight and textures never pass the denoiser, there is no
  motion blur or depth of field, and glow is off unless asked for.

## Build

Needs Zig 0.17.1 and an NVIDIA driver with OptiX ABI 118. No SDK.

```sh
zig build                    # libraries, header, demo in zig-out/
zig build test               # tests without GPU
zig build gpu-test           # images against CPU rays, edits, out-of-memory, reference
zig build demo               # window (Wayland)
zig build demo -- --bench    # headless measurement
zig build demo -- --out a.ppm --at 0.4   # picture without a window
zig build -Dworld=1024       # demo world with four times the area
```

Demo controls: W/A/S/D fly, space up, shift down, ctrl faster, drag with the left
button to look, right click removes a block, middle click places one, X blasts a
sphere of voxels, F11 fullscreen, Esc quits.

## Measured

RTX 5070 Laptop, driver 620.85, 1920 x 1080. GPU time per frame over 480 frames of
flight through the demo world (26 million stored triangles, 790,625 instances, which
stand for 555 million triangles when written out): **5.1 ms mean, 6.0 p99, 6.1 max**.

| Edit, until renderable | median | p99 | max |
|---|---|---|---|
| One block | 11.6 ms | 35 ms | 37 ms |
| Ball of 268,000 voxels | 26 ms | 71 ms | 76 ms |

Edits rebuild the top level structure, so they get slower with the number of
instances (27 ms per block in the 1024 world).

### Against three.js, growing world

Same voxels, same camera turning on the spot, 1920 x 1080, three.js r188 in headless
Chromium on the same GPU. Mean ms per frame / peak GPU memory in use:

| World, units | Triangles in three.js | WebGL, shadow map, MSAA | WebGPU, + GTAO, TRAA | Pyrit, path traced |
|---|---|---|---|---|
| 64² | 5.9 M | **1.4** / 1.5 GB | 4.0 / 0.8 GB | 1.9 / 0.9 GB |
| 128² | 20 M | 4.1 / 2.0 GB | 6.7 / 1.2 GB | **3.1** / 1.1 GB |
| 256² | 144 M | 15.4 / 5.8 GB | 21.8 / 5.1 GB | **5.2** / 1.3 GB |
| 512² | 555 M | does not fit in 8 GB (est. 17 GB) | same | **5.7** / 2.1 GB |
| 1024² | not tried | not tried | not tried | **5.7** / 3.9 GB |

What to keep in mind: three.js gets merged geometry in 32 x 32 fields with frustum
culling and a shadow map drawn only once, but no level of detail; with hand-made LOD
it would do better on large worlds. It draws no free meshes, and light bounces are only
approximated. For small scenes plain rasterising is faster. Reproduce with
[`bench/three`](bench/three): `pyrit-demo --region 128 --export dir`, then
`node run.mjs dir 128 webgl` (on hybrid laptops check the reported GPU name).

## How it works

1. **DAG** (`src/dag.zig`): 64-ary tree over 4³-voxel bricks. Edits append new nodes
   along the path to the root, so only the new tail is uploaded. When the pool has
   doubled, unreachable nodes are dropped.
2. **Sections** (`src/world.zig`): the world is split into 16³ cells. Full cells merge
   into large rectangles; partly filled cells that occur at least 4 times share one
   mesh and are instanced. An edit rebuilds only the sections it touches, then the
   top level structure.
3. **Shading** (`src/pyrit.ptx.S`): a hit on a voxel surface reads its material from
   the DAG, a hit on a free mesh from the triangle.
4. **Frame** (`src/renderer.zig`): one path vertex per pixel, the rest of the light comes
   from the cache; reprojection, a-trous filter on indirect light only, temporal
   antialiasing that drops history where something was uncovered, tone curve.

## Memory limits

Running out of memory must not take the desktop down with it:

- 256 MB of GPU memory always stay free. A commit that does not fit returns
  `PYR_MEMORY` with the numbers in `pyr_error()`. The content is kept: remove
  something and commit again.
- The DAG has no fixed cap. It grows while the system keeps 1/16 of its RAM (at least
  512 MB) available, up to 16 GB, the reach of its 32 bit addresses. Tested with 3.1 GB.

## Limits

- World up to 1024³ units (16384³ voxels). All of it is resident, there is no streaming
  or level of detail.
- Moving meshes have no motion vectors, so their light lags for a few frames.
- The real-time image is an approximation: about 1 % darker than the path traced reference
  on average, indirect light differs by 10 % RMSE per pixel in the test scene.
- Moving images keep about 94 % of the edge contrast of a still one.
- At most 31 point lights per 16³-unit region; light reaches 14 units.
- Transparency is limited to water. NVIDIA only. The window demo is Wayland only.

The previous renderer (streaming, LOD, DLSS, animation) is in the Git history at
`bc1ed73`.

## License

Not decided yet.
