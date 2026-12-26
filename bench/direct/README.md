# Bounce light on the RT cores without OptiX

An experiment, not part of the library. It turns `__raygen__bounce` into a plain CUDA kernel that
drives the RT cores itself. 1024 warps stay alive and fetch the next path from a queue as soon as a lane
is empty.

    bench/direct/bauen.sh .zig-cache/o/*/rays5.ptx /tmp/direct
    PYRIT_COMPARE=/tmp/direct pyrit-demo --bench        # alternates with the built-in kernel

Same picture (57 dB against OptiX, as much as between two runs of the same kernel). The pass takes 1.15 ms instead of
1.6 ms, the whole ray phase 8 to 10 % less (RTX 5070 Laptop, 1080p, flight).

What made it fast is state, not scheduling:

- Time falls with the number of warps an SM can hold, up to about 20. At 128 registers only 16 fit.
- `stellen.py` finds out for each ray what is still needed after it, and lets that wait in local memory (17 to 33
  words). Constants are loaded again. With the walk through the field in one grid instead of four, 80 registers do.
- Leaving it to `ptxas -maxrregcount 80` alone, or parking values around the shapes only, was slower.
- Making every fixed stall 2 or 4 cycles longer (+73 and +146 % in sum) costs 0 to 1 % of the ray phase: there is nothing to
  gain from scheduling by hand.
- The first pass as a whole (`bauen.py RAYS ZIEL render`) is 30 % slower or worse at any register limit: about 75 words wait for each ray.

Why it stays an experiment:

- The RT instructions and the layout of the acceleration structure are undocumented. They were found by
  observation with one driver on one architecture (`sm_120`). Another driver may hang the GPU.
- It knows triangles and `field`, not spheres, curves or particles.

Rule for changes: all 32 lanes must meet at the same `vote.sync`. If a fresh path waits at `RUNDE`
while an old one waits at `VOLL`, the warp never goes on.
