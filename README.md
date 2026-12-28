# Pyrit

A path tracer for voxel worlds and free meshes on NVIDIA RT cores. Host library
in Zig, GPU code in hand-written PTX, C interface in [`include/pyrit.h`](include/pyrit.h).
No graphics API: Pyrit talks to CUDA and OptiX in the driver and hands back an image.

![Demo, 1920x1080](docs/pyrit.png)

- **One scene for everything.** Voxels and triangle meshes sit in the same ray
  tracing structure. Rays do not know the difference.
- **No blocks.** The unit is a voxel (16 per world unit, 4095 materials). Trees, houses
  and terrain of the demo are shaped from voxels; repeated cells are shared by Pyrit.
- **Any shape as a cell.** `pyr_create_shape` turns a triangle mesh into a cell of the voxel
  grid. It is stored once however often it is placed, and is edited like a voxel.
- **Round shapes without triangles.** Spheres, and segments with a round cross-section whose
  radius may taper: hair, wires, branches, spikes (`pyr_create_round_mesh`,
  `pyr_create_round_shape`). RTX 50 cards intersect both in hardware.
- **Textures with PBR maps** on voxels: colour, height, normal, roughness and reflectance or metal,
  one tile per unit, separate for sides, top and bottom (`pyr_set_texture`), kept as BC7 with
  mipmaps. Height shows as relief that shades itself, rough surfaces blur what they mirror.
- **Endless worlds.** The voxel world is a window that moves with the camera
  (`pyr_set_window`); beyond it, coarse blocks in up to 11 levels of detail
  (`pyr_make_distant`, `pyr_make_distant_smooth`, `pyr_set_distant`). `pyr_detail_distance`,
  `pyr_reduce_cubes` and `pyr_reduce_cell` tell from the picture size what may be coarser and make it so. `pyr_commit_within` takes over changes in slices of a
  few milliseconds between frames.
- **Fields.** Worlds of any size can lie on the GPU as a whole (`pyr_open_field`): RT cores find boxes of
  8³ cells, a handwritten intersection program walks bit masks down to the voxel. `pyr_follow` adds
  triangles around the camera, which are faster and show the same.
- **Rings.** More grids with wider cells continue a field as far as one likes (`pyr_open_ring`). They follow
  the camera without moving what stays. A ring that begins where its cells are no larger than a pixel
  (`pyr_detail_distance`) looks like the full detail.
- **HashDAG storage.** Equal parts of the world are stored once. The demo world,
  8192 x 2048 x 8192 voxels, takes 54 MB.
- **Edits at run time**, from single voxels to large boxes, plus moving meshes.
- **Tens of thousands of moving bodies** (`pyr_set_movers`), animated by poses. History follows
  every triangle of them, so they stay as sharp as what stands still.
- **Glass, ice, gems** (`PYR_GLASS`): any closed mesh or voxel body bends, mirrors and absorbs light by
  its refractive index and colour, and lets tinted sunlight through. Touching bodies act as one. Curved
  glass gathers the sun into bright patterns, without noise, and so do the waves above a lake bed.
- **Particles** (`pyr_set_particles`): up to 262,144 balls, streaks, soft puffs or textured pieces, for
  smoke, fire, sparks, rain, snow and debris. Each is lit with traced rays, edges are exact, and they are
  drawn over the finished picture, so they never smear. They cast shadows, also on each other, appear in
  mirrors, water and glass, and fire lights what is around it.
- **Weather and heavens.** Drifting clouds that shade the land and the sky's light (`pyr_set_clouds`), lightning with hard
  shadows (`pyr_set_flash`), rainbow and aurora (`pyr_set_heavens`), snow that settles on what is open to the sky
  (`pyr_set_snow`, on leaves and grass too), wet ground, wind and currents that carry plants (`pyr_set_sway`, `pyr_set_current`).
- **Traits of materials** (`pyr_set_trait`): light through leaves and through wax, honey or skin, films that change colour
  with the angle, bands of light, and flickering glow that never drags through the history.
- **Foam** where water meets land and where it falls, and wakes behind bodies (`pyr_set_foam`).
- **Under water** the surface seen from below: the world above gathered in a disc overhead, a mirror further out.
- **The CPU need not wait** (`pyr_begin_render`, `pyr_finish_render`): the next frame's edits, movers and
  particles are prepared while the GPU draws.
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
sphere of voxels, F11 fullscreen, Esc quits. `--rain 50000` and `--snow 50000` add weather; for
pictures there are also `--fire` and `--crater 3 --since 8`, an explosion 8 frames ago, and
`--tnt 100 --since 60`, a cube of 100 x 100 x 100 blocks of TNT 60 frames after it was lit.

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
Neither memory nor the RT cores are at their limit then: rays wait. With fewer warps in flight the
time of a pass of primary rays rises almost in proportion.

With `PYR_OVERLAP` the passes behind the first filter run beside the rays of the next picture. In the
flight through the Minecraft world below that takes 5.9 instead of 6.3 ms per frame, and with RT cores 26 %
and shaders 29 % busy over the whole frame instead of 23 % and 26 %; the GPU idles 1 % of the time instead
of 8 %. The picture is the same up to the noise between two equal runs, which a test checks with the late
passes held up on purpose. Building meshes beside the rays was slower: 7.7 instead of 6.4 ms.

### Minecraft worlds

The demo flies through a saved world (overworld, 384 blocks high) with a view distance of 512
chunks, 8192 blocks in every direction, as block models in voxels, with holes in leaves, torches and
lava as lights. All of it lies on the GPU as a field: 2.5 million sections, 2.0 GB. There is no
loading while flying and there are no levels of detail. Blocks nobody can see are left out; caves near the
camera are filled in before anyone digs. 768 blocks around the camera also exist as triangles.

What is smaller than a pixel is hit as often as it covers something, decided by its place in the
world, so nothing flickers. Against walking to the last voxel, brightness differs by 0.2 of 255 and
1 to 2 % of the pixels by more than 16, all of them far away.

```sh
pyrit-demo --scan data world/region x z           # 32 x 32 regions from region (x, z)
python bench/minecraft/world.py data client.jar pack.zip     # models and LabPBR textures
python bench/minecraft/entities.py data client.jar           # animals and monsters, for --beings
python bench/minecraft/particles.py data client.jar          # pictures of smoke and explosions
pyrit-demo --bake data                            # the field, 2.5 minutes and 3.2 GB
pyrit-demo --minecraft data --texture 512         # --near 768 --speed 40
```

Measured in a played world, 1920 x 1080, textures of 512², GPU limited to 80 W (the other tables: 115 W),
at a pace of 160 frames per second. Loading takes 4 s, the triangles around the camera 2 to 4 s more.

| flight | picture, mean | p99 | max | with CPU work, mean | p99 |
|---|---|---|---|---|---|
| 40 blocks/s | 5.71 ms (175 FPS) | 6.95 ms | 10.5 ms | 6.03 ms | 7.94 ms |
| the same with 80 edits | 6.42 ms (156 FPS) | 9.93 ms | 11.8 ms | 7.09 ms | 12.20 ms |
| 40 blocks/s in the rain, 100 000 drops | 6.29 ms (159 FPS) | 7.37 ms | 11.2 ms | 6.98 ms | 9.45 ms |
| 40 blocks/s with 20 000 walking animals and monsters | 7.70 ms (130 FPS) | 8.40 ms | 11.4 ms | 8.20 ms | 10.53 ms |
| 1000 blocks/s, `--near 512` | 8.54 ms (117 FPS) | 13.89 ms | 15.9 ms | 8.90 ms | 14.71 ms |

The CPU works while the GPU draws, so parts of the scene are built during a picture and count in its time.

At 1000 blocks per second the triangles cannot keep up and most rays walk the field. A block edit takes
2.8 ms (3.6 max) standing still and 1.1 ms of CPU time in flight, a ball of 5 blocks 3.2 ms (10 max).

Large edits cost little more than small ones: the field shows them at once, the triangles follow
in slices. `--storm` measures them from one place, with a camera that keeps turning:

| edit | particles, up to | change the world | commit | frame with everything, mean | p99 |
|---|---|---|---|---|---|
| explosion of 4 blocks radius, every 20 frames | 7 758 | 4.9 ms | 1.1 ms | 8.3 ms | 12.7 ms |
| 10 blocks | 48 259 | 4.5 ms | 1.2 ms | 9.9 ms | 14.4 ms |
| 20 blocks | 119 939 | 2.8 ms | 0.9 ms | 13.0 ms | 16.7 ms |
| 50 blocks (half a million blocks) | 119 709 | 8.3 ms | 1.4 ms | 16.0 ms | 21.7 ms |
| 6 blocks, every frame | 119 873 | 1.5 ms | 1.0 ms | 16.6 ms | 25.9 ms |
| raising the ground with a brush of 7, every frame | 117 070 | 1.1 ms | 1.9 ms | 15.6 ms | 32.2 ms |
| new land, 200 sections every frame | 63 305 | 0.1 ms | 0.4 ms | 10.6 ms | 13.2 ms |

Every explosion throws debris, sparks and smoke. The runs follow each other, so the last two still draw
what the explosions left in the air.
"Change the world" includes the application's own work on its blocks.

`--beings 20000` adds the animals and monsters (`bench/minecraft/entities.py data client.jar` makes them, seven
kinds in 48 poses each). They cost about 2 ms per picture, 100 000 of them up to 0.35 ms more.

Particles, one view with rain, picture time: 7.1 ms without, 7.3 ms with 10 000, 7.2 ms with 100 000,
7.5 ms with 200 000 drops. Setting 100 000 takes 3 ms on the CPU, beside the picture. What costs is
area: large soft puffs in front of the eye, most of all if they are mirrored. The worst case tried, the
thousand puffs of an explosion of 12 blocks radius over a lake that fills half the picture, goes up to 19 ms.

A cube of 100 x 100 x 100 blocks of TNT going off (`--tnt 100`), with up to 8,000 of the lit blocks drawn at
once, craters cut into the terrain, crumbs and smoke: 9.3 to 10.2 ms per frame on average, 99 % under 14.5 to
18.7 ms, 1920 x 1080 at 80 W with another program on the GPU. `budget_ms` is set to 8 there.

Every pixel traces one bounce; further ones come from the light cache.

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

### Glass

![Glass in Pyrit](docs/glass.png)

Panes, prism, balls, ring and blocks of glass, 160 frames, against Blender Cycles with 512 samples: 5.0 ms
per frame at 80 W, mean error 3.6 of 255, SSIM 0.935, brightness +0.8 %. Cycles itself is still noisy in the
shadows of glass there and all but misses the focused light, which its paths rarely find. So that part is
checked against 6 million photons traced on the CPU: behind a glass ball the light on the ground differs by
4.3 % on average, its sum by 1.3 % (`zig build gpu-test`).

### Particles

![Explosion over the lake](docs/particles.png)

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
4. **Field** (`src/field.zig`, `src/field.ptx.S`): an edit shows in the field at once; meshes that
   are out of date are hidden until their successors are ready. Scattered light that starts well
   inside the triangles does not ask the field; what it misses counts as sky or common ground.
5. **Frame** (`src/renderer.zig`): one path vertex per pixel, the rest of the light comes
   from the cache; reprojection, a-trous filter on indirect light, a narrow one on sun
   shadows, temporal antialiasing that drops history where something was uncovered, tone
   curve. Only the rays run in OptiX. The image passes are plain CUDA kernels, which walk
   the image in 8 x 8 blocks and take 0.5 ms less that way.
6. **Particles** (`src/dust.zig`): sorted by distance on the CPU, projected into tiles of 32 x 32 pixels,
   dropped where the scene hides them, and only the rest is lit, by one ray to the sky, one to the sun
   and one to a lamp each, averaged over the life of the particle. Then every pixel blends its tile's list.
   Before the rays start, all are drawn into a map across the sun, which tells everybody how much of it is
   left. Bent and mirrored rays find them as spheres in a scene of their own: one
   ray meets all of them in any order and adds them up in four depths, which are laid over one another after.
7. **Light behind glass** (`src/caustic.zig`): each body of curved glass near the camera has a map across the
   sun, 512² and six radii wide. A lattice of 384² rays goes from the sun through the body, and each mesh of it
   spreads its light over the ground its corners have come to. One map per picture is refined, until each
   has seen 64 points of the sun's disc; they do not depend on the view.

## Memory limits

Running out of memory must not take the desktop down with it:

- 256 MB of GPU memory always stay free. A commit that does not fit returns
  `PYR_MEMORY` with the numbers in `pyr_error()`. The content is kept: remove
  something and commit again.
- The DAG has no fixed cap. It grows while the system keeps 1/16 of its RAM (at least
  512 MB) available, up to 16 GB, the reach of its 32 bit addresses. Tested with 3.1 GB.

## Limits

- The window with single voxels is at most 1024³ units (16384³ voxels). Coarse blocks beyond it
  cannot be edited; the application makes them.
- Moving meshes have no motion vectors, so their light lags for a few frames.
- The real-time image is an approximation: about 1.5 % darker than the path traced reference
  on average, indirect light differs by 12 % RMSE per pixel in the test scene.
- The light cache has cells of 1/8 unit and more. Detail finer than that gets its indirect
  light from the cell average.
- Moving images keep about 94 % of the edge contrast of a still one.
- At most 31 point lights per 16³-unit region; light reaches 14 units.
- Textures: seen directly only, light bouncing off or mirrored shows a material's mean colour.
  Relief ends at the outline of a block, it does not cut into it. Rough reflections lag a little
  while the camera moves and end at a roughness of 0.6. Normal maps do not bend the indirect light.
- Glass: focused light comes from the sun only, not from lamps, behind the 16 bodies that look largest, if they
  are meshes with an instance of their own; it reaches three radii to each side. Light mirrored off the
  outside is left out. Boxes with parallel faces and glass voxels pass the sun straight on. Beyond the triangles
  near the camera glass only tints and mirrors the sky. Where two colours touch, light takes the colour of the
  first. Light bouncing around does not enter it.
- Particles: shadows are those of the sun, on maps with texels of 1/8 unit and more. Mirrors and glass show the
  32,768 nearest that are at least 0.05 in size, as balls in the mean colour of their picture. The four
  strongest groups of glowing ones light the scene.
- NVIDIA only. The window demo is Wayland only.

The previous renderer (streaming, LOD, DLSS, animation) is in the Git history at
`bc1ed73`.

## License

Not decided yet.
