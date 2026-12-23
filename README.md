# Pyrit

A path tracer for voxel worlds and free meshes on NVIDIA RT cores. Host library
in Zig, GPU code in hand-written PTX, C interface in [`include/pyrit.h`](include/pyrit.h).
No graphics API: Pyrit talks to CUDA and OptiX in the driver and hands back an image.

![Demo, 1920x1080](docs/pyrit.png)

- **One scene for everything.** Voxels and triangle meshes sit in the same ray
  tracing structure. Rays do not know the difference.
- **No blocks.** The unit is a voxel (16 per world unit, 255 materials). Trees, houses
  and terrain of the demo are shaped from voxels; repeated cells are shared by Pyrit.
- **Any shape as a cell.** `pyr_create_shape` turns a triangle mesh into a cell of the voxel
  grid. It is stored once however often it is placed, and is edited like a voxel.
- **Round shapes without triangles.** Spheres, and segments with a round cross-section whose
  radius may taper: hair, wires, branches, spikes (`pyr_create_round_mesh`,
  `pyr_create_round_shape`). RTX 50 cards intersect both in hardware.
- **Textures with PBR maps** on voxels: colour, normal, roughness and reflectance or metal, one
  tile per unit, separate for sides, top and bottom (`pyr_set_texture`), kept as BC7 with mipmaps.
- **HashDAG storage.** Equal parts of the world are stored once. The demo world,
  8192 x 2048 x 8192 voxels, takes 54 MB.
- **Edits at run time**, from single voxels to large boxes, plus moving meshes.
- **Lighting:** sun with soft shadow edges, sky from an environment map, point lights
  with reservoir sampling (ReSTIR DI), indirect light of any depth through a world-space
  light cache, water with reflection, refraction and waves, polished metal, height fog.
- **Sharp, not smeared:** textures never pass the denoiser, sun shadows are filtered only as
  wide as their own soft edge, there is no motion blur or depth of field, and glow is off
  unless asked for.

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
flight through the demo world (22 million stored triangles, 855,168 instances, which
stand for over 555 million triangles when written out): **4.5 ms mean, 5.3 p99, 5.3 max**.
Turning on the spot: 4.9 mean, 5.6 p99, 6.1 max.

| Edit, until renderable | median | p99 | max |
|---|---|---|---|
| One block | 2.9 ms | 3.7 ms | 3.9 ms |
| Ball of 268,000 voxels | 19 ms | 27 ms | 32 ms |

Most of a block edit is refitting the scene structure, which grows with the number of
instances: 9.4 ms per block and 53 ms per ball in the 1024 world. After these 400 edits
the flight takes 4.6 ms (5.5 max). With a still camera, the picture outside an edit changes by
0.3 of 255 on average in the frame after it, against 0.12 between any two frames.

Building the world on the GPU takes 11 s (25 s for 1024), nearly all of it in 68,000 small
ray tracing structures; meshing on the CPU takes 0.3 s of that.

### How busy the GPU is

Nsight Systems at 20 kHz, last 1.6 s of continuous rendering, mean throughput of the units:

| Scene | RT cores, tracing pass | Shaders, tracing pass | Shaders, image passes | RT cores / shaders, whole frame |
|---|---|---|---|---|
| Flight through the demo world | 57 % | 29 % | 60 % | 43 % / 37 % |
| Hairball filling the picture, triangles | 77 % | 28 % | 70 % | 59 % / 38 % |
| The same as round segments | 81 % | 27 % | 68 % | 61 % / 37 % |

The image passes, a quarter of the frame, trace no rays. While tracing, the shader registers are
83 to 86 % taken, so few more rays fit in flight, and 15 of 32 lanes per warp are active.

### Minecraft worlds

`bench/minecraft/world.py` turns part of a saved world (any overworld with 384 blocks of
height) and a LabPBR resource pack into a scene: block models as voxels, leaves and plants with
their holes, torches and lava as lights. Then `pyrit-demo --minecraft file --texture 1024`.
Measured with a generated jungle world and all 255 materials filled from a 64 pixel pack,
722 to 876 images enlarged to the size given, with grain added so that no mipmap level is
empty. 1920 x 1080, 480 frames of flight over the whole area:

| Chunks | Textures | mean | p99 | max | GPU memory in use |
|---|---|---|---|---|---|
| 512 | none | 4.2 ms | 5.7 | 5.8 | 1.2 GB |
| 512 | 512² | 4.8 ms | 6.4 | 7.5 | 1.5 GB |
| 512 | 1024² | 4.8 ms | 6.3 | 7.4 | 2.9 GB |
| 512 | 2048² | 4.8 ms | 6.3 | 7.2 | 6.4 GB |
| 1024 | none | 4.3 ms | 5.7 | 5.8 | |
| 1024 | 1024² | 4.9 ms | 6.2 | 6.4 | 3.0 GB |
| 4096 | none | 4.0 ms | 5.9 | 6.1 | 2.6 GB |
| 4096 | 1024² | 4.6 ms | 6.8 | 7.1 | 3.9 GB |

The size of the textures does not show in the time, having them does: 0.6 ms, half of it for
the mirror rays of smooth surfaces and metals. Edits do depend on the size of the world: a block takes
1.3, 2.6 and 5.8 ms (median) with 512, 1024 and 4096 chunks, a ball of 268,000 voxels 11, 9 and
35 ms, at worst 46. Compressing 876 images takes 33 s at 1024² and 130 s at 2048²,
on one core and at every start; nothing is cached.

### Against other renderers, look

![Same scene in four renderers](docs/look.png)

Same voxels, colours, sky, sun, camera and tone curve; 96² units, 31 M triangles when
written out, all surfaces matt, no haze. Error against Cycles with 2048 samples, in steps
of 0..255 after the tone curve:

| Picture | Time per frame | Mean error | SSIM | Brightness |
|---|---|---|---|---|
| **Pyrit**, still | 3.3 ms | 3.0 | 0.960 | -0.1 % |
| **Pyrit**, moving sideways | 3.3 ms | 5.6 | 0.912 | -0.2 % |
| Pyrit, very first frame | 4.3 ms | 8.1 | 0.834 | -2.1 % |
| three.js WebGL, shadow map, MSAA | 8.7 ms | 30.8 | 0.640 | +26 % |
| three.js WebGPU, + GTAO, TRAA | 13.7 ms | 19.9 | 0.748 | +16 % |
| Cycles, 1 sample + OptiX denoiser | see below | 6.8 | 0.873 | -0.1 % |
| Cycles, 4 samples + OptiX denoiser | see below | 4.5 | 0.936 | -0.1 % |
| Cycles, 16 samples | about 0.4 s | 4.4 | 0.908 | -0.4 % |
| Cycles, 64 samples | about 1.3 s | 2.1 | 0.971 | -0.1 % |

three.js has no light bounces and does not block skylight under trees, hence the pale
shadows; baked light would help it in a world that never changes. Cycles needs about 25 ms
per sample here, plus 1.4 s to set up each picture. It is the more exact renderer: Pyrit's
light cache cannot resolve the narrowest gaps in foliage, and its sharpening differs from a
plain pixel average. One view of one scene; water and metal are not part of it.

Grain on smooth surfaces, RMS in steps of 0..255, over four views (Cycles: one of them):

| Pyrit, still | Pyrit, moving | Cycles 64 | Cycles 256 | Cycles 2048 | Cycles 16 + denoiser |
|---|---|---|---|---|---|
| 0.40 to 0.43 | 0.43 to 0.61 | 2.86 | 1.24 | 0.35 | 0.24 |

### Difficult shapes

![Gyroid, Menger sponge, Mandelbulb, hairball and others](docs/shapes.png)

Gyroid wall, Menger sponges, truss, corals and urchins are cells of the voxel grid; Mandelbulb,
Suzanne, the metal knot and the hairball are free meshes. 46.8 million visible triangles, 6.3
million stored, 137 MB of ray tracing structures.

| Picture | Time per frame | Mean error | SSIM | Brightness |
|---|---|---|---|---|
| **Pyrit**, still | 3.3 ms | 3.0 | 0.965 | +0.2 % |
| **Pyrit**, moving sideways | 3.2 ms | 4.5 | 0.926 | +0.6 % |
| Cycles, 64 samples | about 1.6 s | 2.4 | 0.950 | |

Where Pyrit is off: indirect light in the hairball is 17 % too bright, in the truss 6 % too
dark, and single thin-walled pockets differ more. 19,051 such cells side by side, 1.8 billion
visible triangles, take 5.4 ms moving and 6.0 ms still.

Truss, corals, urchins and hairball as round segments (`shapes.py out.bin round`) instead of
triangles: 66,295 segments replace 810,680 triangles, 122 MB instead of 137 MB for the scene,
3.0 instead of 3.2 ms in this view. Filling the picture with the hairball: 5.0 instead of
5.3 ms, with single runs of both between 4.6 and 5.6 ms.

Reproduce all of it with [`bench/look`](bench/look).

### Against three.js, growing world

Same voxels, same camera turning on the spot, 1920 x 1080, three.js r188 in headless
Chromium on the same GPU. Mean ms per frame / peak GPU memory in use:

| World, units | Triangles in three.js | WebGL, shadow map, MSAA | WebGPU, + GTAO, TRAA | Pyrit, path traced |
|---|---|---|---|---|
| 64² | 5.9 M | **1.4** / 1.5 GB | 4.0 / 0.8 GB | 1.8 / 0.9 GB |
| 128² | 20 M | 4.1 / 2.0 GB | 6.7 / 1.2 GB | **2.8** / 1.1 GB |
| 256² | 144 M | 15.4 / 5.8 GB | 21.8 / 5.1 GB | **4.4** / 1.3 GB |
| 512² | 555 M | does not fit in 8 GB (est. 17 GB) | same | **4.9** / 2.1 GB |
| 1024² | not tried | not tried | not tried | **5.0** / 3.9 GB |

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
   into large rectangles; every other cell content has one mesh and is instanced, and so is
   a shape cell, whose mesh comes from the caller. Faces of full cells against an opaque
   neighbour and cells closed in on all six sides are left out. An edit
   meshes only new contents and refits the scene structure. It is rebuilt when a section
   outgrows its spare slots, since refitting over long distances ruins it.
3. **Shading** (`src/pyrit.ptx.S`): a hit on a voxel surface reads its material from
   the DAG, starting at the node of the cell it hit; a hit on a free mesh from the triangle.
4. **Frame** (`src/renderer.zig`): one path vertex per pixel, the rest of the light comes
   from the cache; reprojection, a-trous filter on indirect light, a narrow one on sun
   shadows, temporal antialiasing that drops history where something was uncovered, tone
   curve. Only the rays run in OptiX. The image passes are plain CUDA kernels, which walk
   the image in 8 x 8 blocks and take 0.5 ms less that way.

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
- The real-time image is an approximation: about 1.5 % darker than the path traced reference
  on average, indirect light differs by 12 % RMSE per pixel in the test scene.
- The light cache has cells of 1/8 unit and more. Detail finer than that gets its indirect
  light from the cell average.
- Moving images keep about 94 % of the edge contrast of a still one.
- At most 31 point lights per 16³-unit region; light reaches 14 units.
- Textures: seen directly only, light bouncing off or mirrored shows a material's mean colour.
  Height maps are ignored (no parallax), rough reflections are sharp but fade out, normal maps
  do not bend the indirect light. Voxels have 255 materials; 4096 chunks of the test world
  would need about 120 more, which got the nearest colour.
- Transparency is limited to water. NVIDIA only. The window demo is Wayland only.

The previous renderer (streaming, LOD, DLSS, animation) is in the Git history at
`bc1ed73`.

## License

Not decided yet.
