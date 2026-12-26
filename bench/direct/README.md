# Bounce light on the RT cores without OptiX

An experiment, not part of the library. It turns `__raygen__bounce` into a plain CUDA kernel that
drives the RT cores itself. 1024 warps stay alive and fetch the next path from a queue as soon as a lane
is empty.

    bench/direct/bauen.sh .zig-cache/o/*/rays5.ptx /tmp/direct
    PYRIT_COMPARE=/tmp/direct pyrit-demo --bench        # alternates with the built-in kernel

Same picture (57 dB against OptiX, same mean), ray pass 6 to 7 % shorter (RTX 5070 Laptop, 1080p, flight).

Why it stays an experiment:

- The RT instructions and the layout of the acceleration structure are undocumented. They were found by
  observation with one driver on one architecture (`sm_120`). Another driver may hang the GPU.
- It knows triangles and `field`, not spheres, curves or particles.

Rule for changes: all 32 lanes must meet at the same `vote.sync`. If a fresh path waits at `RUNDE`
while an old one waits at `VOLL`, the warp never goes on.
