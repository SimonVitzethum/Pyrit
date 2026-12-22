# Pyrit

A path tracer for voxel worlds and free meshes on NVIDIA RT cores. Host library
in Zig, GPU code in hand-written PTX, C interface in [`include/pyrit.h`](include/pyrit.h).
No graphics API: Pyrit talks to CUDA and OptiX in the driver and hands back an image.

![Demo, 1920x1080](docs/pyrit.png)

- **One scene for everything.** Voxels and triangle meshes sit in the same ray
  tracing structure. Rays do not know the difference.
- **No blocks.** The unit is a voxel (16 per world unit, 255 materials). The demo's
  blocks are just cells with repeated content.
- **HashDAG storage.** Equal parts of the world are stored once. The demo world,
  8192 x 2048 x 8192 voxels, takes 15 MB.
- **Edits at run time**, from single voxels to large boxes, plus moving meshes.
- **Lighting:** sun, point lights with reservoir sampling (ReSTIR DI), indirect
  bounces, water reflections, emissive materials, temporal and spatial denoising.

## Build

Needs Zig 0.17.1 and an NVIDIA driver with OptiX ABI 118. No SDK.

```sh
zig build                    # libraries, header, demo in zig-out/
zig build test               # tests without GPU
zig build gpu-test           # images against CPU rays, edits, out-of-memory, reference
zig build demo               # window (Wayland)
zig build demo -- --bench    # headless measurement
```

Demo controls: W/A/S/D fly, space up, shift down, ctrl faster, drag with the left
button to look, right click removes a block, middle click places one, X blasts a
sphere of voxels, F11 fullscreen, Esc quits.

## Measured

RTX 5070 Laptop, 1920 x 1080, 2 bounces, demo world (1024 chunks of 16 x 16 x 128
units, 7.2 million triangles, 126,801 instances, 501 lights), 480 frames of flight:

| | mean | p99 | max |
|---|---|---|---|
| Frame, GPU time | 3.0 ms | 3.4 ms | 3.4 ms |
| Change one block, until renderable | 1.3 ms (median) | 4.5 ms | 42 ms |
| Remove a ball of 268,000 voxels | 12.7 ms (median) | 54 ms | 90 ms |

First upload of the world: 1.1 s. Memory: about 0.8 GB on the GPU, 0.2 GB of RAM.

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
4. **Frame** (`src/renderer.zig`): path tracing, reprojection, a-trous filter.

## Memory limits

Running out of memory must not take the desktop down with it:

- 256 MB of GPU memory always stay free. A commit that does not fit returns
  `PYR_MEMORY` with the numbers in `pyr_error()`. The content is kept: remove
  something and commit again.
- The DAG is capped at 2 GB.

## Limits

- World up to 1024³ units (16384³ voxels). All of it is resident, there is no streaming
  or level of detail.
- Moving meshes have no motion vectors, so their light lags for a few frames.
- Direct sunlight is not denoised or antialiased.
- At most 31 point lights per 16³-unit region; light reaches 14 units.
- No transparency or refraction. NVIDIA only. The window demo is Wayland only.

The previous renderer (streaming, LOD, DLSS, animation) is in the Git history at
`bc1ed73`.

## License

Not decided yet.
