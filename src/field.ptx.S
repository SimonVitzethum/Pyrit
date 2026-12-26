// Intersection program of the field (field.zig), hand-written PTX. The RT cores find the boxes
// around 8^3 cells; in here a ray walks the bit masks: 2^3 bricks of a box, 4^3 cells of a brick,
// and for cells that are not full 4^3 parts and their 4^3 voxels. Every level is the same walk with
// a quarter of the step.
//
// Cells with slanted or round faces bring their triangles, listed for each of the 4^3 parts.
//
// Reports t, the axis of the face (or bit 31 and its normal, octahedral, 2 x 15 bits) and the material (12 bits, 0: ask the DAG) with the number of the cell.
.version 8.0
.target sm_80
.address_size 64
.const .align 16 .b8 params[912];

#define P_EYE 160                                                          // w: size of a pixel at distance 1
#define P_RECORDS 512
#define P_PAL 24
#define P_MASKS 520
#define P_REFS 528
#define P_LISTS 536
#define P_KINDS 544
#define P_SHAPES 552

// position in the 4^3 grid of cells of size S around the ray at time t, and the times of the next borders
#define AXIS(L, a, S, RS, LAST) { .reg .f32 f_;  .reg .u32 u_;  fma.rn.f32 f_, d##a, t, o##a##L;  mul.f32 f_, f_, RS;  cvt.rmi.s32.f32 i##a##L, f_; \
    max.s32 i##a##L, i##a##L, 0;  min.s32 i##a##L, i##a##L, LAST;  add.s32 u_, i##a##L, up##a;  cvt.rn.f32.s32 f_, u_; \
    mul.f32 f_, f_, S;  sub.f32 f_, f_, o##a##L;  mul.f32 t##a##L, f_, r##a; }
#define ENTER(L, S, RS, LAST) AXIS(L, x, S, RS, LAST) AXIS(L, y, S, RS, LAST) AXIS(L, z, S, RS, LAST)
#define LEVEL(L) .reg .f32 ox##L, oy##L, oz##L, tx##L, ty##L, tz##L;  .reg .s32 ix##L, iy##L, iz##L;
#define INSIDE(L, M, a, S) { .reg .f32 f_;  cvt.rn.f32.s32 f_, i##a##L;  mul.f32 f_, f_, S;  sub.f32 o##a##M, o##a##L, f_; }
#define DESCEND(L, M, S) INSIDE(L, M, x, S) INSIDE(L, M, y, S) INSIDE(L, M, z, S)
#define INDEX2(L, i) { .reg .u32 u_;  shl.b32 u_, iy##L, 1;  add.u32 i, ix##L, u_;  shl.b32 u_, iz##L, 2;  add.u32 i, i, u_; }
#define INDEX(L, i) { .reg .u32 u_;  shl.b32 u_, iy##L, 2;  add.u32 i, ix##L, u_;  shl.b32 u_, iz##L, 4;  add.u32 i, i, u_; }
// next cell; leaves the grid to OUT
#define STEP(L, S, LAST, OUT) { .reg .f32 m_;  .reg .u32 u_;  .reg .pred px_, py_, pz_, q_; \
    min.f32 m_, tx##L, ty##L;  min.f32 m_, m_, tz##L;  mov.f32 t, m_;  setp.ge.f32 q_, t, tmax;  @q_ ret; \
    setp.eq.f32 px_, tx##L, m_;  not.pred pz_, px_;  setp.eq.and.f32 py_, ty##L, m_, pz_;  or.pred q_, px_, py_;  not.pred pz_, q_; \
    @px_ fma.rn.f32 tx##L, wx, S, tx##L;  @px_ add.s32 ix##L, ix##L, sx;  @px_ mov.u32 axis, 0; \
    @py_ fma.rn.f32 ty##L, wy, S, ty##L;  @py_ add.s32 iy##L, iy##L, sy;  @py_ mov.u32 axis, 1; \
    @pz_ fma.rn.f32 tz##L, wz, S, tz##L;  @pz_ add.s32 iz##L, iz##L, sz;  @pz_ mov.u32 axis, 2; \
    or.b32 u_, ix##L, iy##L;  or.b32 u_, u_, iz##L;  setp.gt.u32 q_, u_, LAST;  @q_ bra OUT; }
// is cell i of mask m there? k: how many come before it
#define TEST(m, i, k, MISSING) { .reg .u64 b_, c_;  .reg .pred q_;  mov.u64 b_, 1;  shl.b64 b_, b_, i;  and.b64 c_, m, b_; \
    setp.eq.u64 q_, c_, 0;  @q_ bra MISSING;  sub.u64 b_, b_, 1;  and.b64 b_, b_, m;  popc.b64 k, b_; }
#define THERE(m, i, MISSING) { .reg .u64 b_;  .reg .pred q_;  shr.u64 b_, m, i;  and.b64 b_, b_, 1;  setp.eq.u64 q_, b_, 0;  @q_ bra MISSING; }
#define RAY(a, A) call (o##a##A), _optix_get_object_ray_origin_##a, ();  call (d##a), _optix_get_object_ray_direction_##a, (); \
    { .reg .f32 f_, n_;  .reg .pred q_;  abs.f32 f_, d##a;  setp.lt.f32 q_, f_, 1e-7;  mov.f32 n_, 1e-7;  copysign.f32 n_, d##a, n_;  selp.f32 d##a, n_, d##a, q_; \
      rcp.approx.f32 r##a, d##a;  abs.f32 w##a, r##a;  setp.gt.f32 q_, d##a, 0.0;  selp.b32 up##a, 1, 0, q_;  selp.b32 s##a, 1, -1, q_; }
// a number in 0..1 that belongs to a place, not to a picture: nothing flickers
#define SCATTER(f, h) { .reg .u32 u_, v_;  shr.u32 u_, h, 15;  xor.b32 u_, u_, h;  mul.lo.u32 u_, u_, 0x2c1b3c6d;  shr.u32 v_, u_, 12;  xor.b32 u_, u_, v_; \
    mul.lo.u32 u_, u_, 0x297a2d39;  shr.u32 v_, u_, 15;  xor.b32 u_, u_, v_;  shr.u32 u_, u_, 8;  cvt.rn.f32.u32 f, u_;  mul.f32 f, f, 5.9604645e-8; }
#define FROM_EYE(a, off, sum) { .reg .f32 f_, g_;  call (f_), _optix_get_world_ray_origin_##a, ();  ld.const.f32 g_, [params+P_EYE+off]; \
    sub.f32 f_, f_, g_;  fma.rn.f32 f_, d##a, t, f_;  fma.rn.f32 sum, f_, f_, sum; }
// share of a part (4^3 voxels) that is covered, seen along an axis
#define COVERED(f, m) { .reg .u64 a_, b_;  .reg .u32 s_, n_;  .reg .pred q_;  mov.u32 s_, 1;  mov.u64 b_, 0x1111111111111111; \
    setp.eq.u32 q_, axis, 1;  @q_ mov.u32 s_, 4;  @q_ mov.u64 b_, 0x000f000f000f000f;  setp.eq.u32 q_, axis, 2;  @q_ mov.u32 s_, 16;  @q_ mov.u64 b_, 0xffff; \
    shr.u64 a_, m, s_;  or.b64 a_, a_, m;  shl.b32 s_, s_, 1;  shr.u64 m, a_, s_;  or.b64 a_, a_, m;  and.b64 a_, a_, b_;  popc.b64 n_, a_; \
    cvt.rn.f32.u32 f, n_;  mul.f32 f, f, 0.0625; }
// when the ray passes the section's borders along one axis
#define SLAB(a, n, f) { .reg .f32 u_, v_;  neg.f32 u_, o##a##A;  mul.f32 u_, u_, r##a;  sub.f32 v_, 8.0, o##a##A;  mul.f32 v_, v_, r##a; \
    min.f32 n, u_, v_;  max.f32 f, u_, v_; }

.visible .entry __intersection__field()
{
    .reg .u32 prim, inst, side, pos, first, list, i, k, n, ref, kind, axis, shape;
    .reg .u64 a, b, ma, mb, mc, md, masks;
    .reg .f32 dx, dy, dz, rx, ry, rz, wx, wy, wz, t, tmax, u, v, n0, n1, n2, f0, f1, f2;
    .reg .s32 upx, upy, upz, sx, sy, sz;
    .reg .pred p, sub;
    .reg .u32 place, u0, seen;                                            // seen: 0 = the ray passes through water
    .reg .f32 pixel, limit, start;
    .reg .u64 exact;  .reg .u32 kinds;
    LEVEL(A) LEVEL(B) LEVEL(C) LEVEL(D)
    call (prim), _optix_read_primitive_idx, ();
    call (inst), _optix_read_instance_id, ();
    call (seen), _optix_get_ray_visibility_mask, ();  and.b32 seen, seen, 2;
    shr.u32 side, inst, 27;  shl.b32 side, side, 3;                       // 8: what light passes through
    setp.eq.u32 p, side, 0;  selp.b32 seen, 2, seen, p;
    and.b32 inst, inst, 0x7ffffff;  add.u32 prim, prim, inst;
    ld.const.u64 a, [params+P_RECORDS];  mad.wide.u32 a, prim, 12, a;
    ld.global.u32 pos, [a];  ld.global.u32 first, [a+4];  ld.global.u32 list, [a+8];  // together, not one after the other
    ld.const.u64 masks, [params+P_MASKS];
    RAY(x, A) RAY(y, A) RAY(z, A)
    and.b32 i, pos, 127;  cvt.rn.f32.u32 u, i;  fma.rn.f32 oxA, u, -8.0, oxA;
    bfe.u32 i, pos, 7, 7;  cvt.rn.f32.u32 u, i;  fma.rn.f32 oyA, u, -8.0, oyA;
    bfe.u32 i, pos, 14, 7;  cvt.rn.f32.u32 u, i;  fma.rn.f32 ozA, u, -8.0, ozA;
    SLAB(x, n0, f0) SLAB(y, n1, f1) SLAB(z, n2, f2)
    mov.u32 axis, 2;  max.f32 u, n0, n1;  max.f32 v, u, n2;
    setp.eq.f32 p, v, n1;  selp.b32 axis, 1, axis, p;  setp.eq.f32 p, v, n0;  selp.b32 axis, 0, axis, p;
    call (t), _optix_get_ray_tmin, ();  max.f32 t, t, v;
    call (tmax), _optix_get_ray_tmax, ();
    min.f32 u, f0, f1;  min.f32 u, u, f2;  min.f32 tmax, u, tmax;  setp.ge.f32 p, t, tmax;  @p ret;  mov.f32 start, t;
    mov.f32 u, 0.0;  FROM_EYE(x, 0, u) FROM_EYE(y, 4, u) FROM_EYE(z, 8, u)
    sqrt.approx.f32 u, u;  ld.const.f32 pixel, [params+P_EYE+12];  mul.f32 pixel, pixel, u;
    shr.u32 i, pos, 21;  cvt.u64.u32 ma, i;
    ENTER(A, 4.0, 0.25, 1)
BRICK:
    INDEX2(A, i)
    TEST(ma, i, k, BRICK_NEXT)
    add.u32 n, first, k;  mad.wide.u32 b, n, 8, masks;  ld.global.u64 mb, [b];
    // what the brick is made of is asked for along with where it is: most bricks a ray gets into stop it
    ld.const.u64 a, [params+P_REFS];  mad.wide.u32 b, n, 2, a;  ld.global.u16 kinds, [b];
    DESCEND(A, B, 4.0)
    ENTER(B, 1.0, 1.0, 3)
CELL:
    INDEX(B, i)
    TEST(mb, i, k, CELL_NEXT)
    // which cell: one for the whole brick, or a list
    mov.u32 ref, kinds;
    setp.lt.u32 p, ref, 0x8000;  @p bra KNOWN;
    and.b32 ref, ref, 0x7fff;  add.u32 ref, ref, k;  add.u32 ref, ref, list;
    ld.const.u64 a, [params+P_LISTS];  mad.wide.u32 b, ref, 2, a;  ld.global.u16 ref, [b];
KNOWN:
    ld.const.u64 a, [params+P_KINDS];  mad.wide.u32 b, ref, 16, a;  cvt.u64.u32 a, side;  add.u64 b, b, a;
    ld.global.v2.u32 {kind, shape}, [b];
    // water and glass share this geometry; who looks for glass only does not stop at every cell of a lake
    setp.ne.u32 p, seen, 0;  @p bra VISIBLE;
    and.b32 u0, kind, 4095;  ld.const.u64 a, [params+P_PAL];  mad.wide.u32 a, u0, 16, a;  ld.global.f32 u, [a+12];
    setp.eq.f32 p, u, -1.0;  setp.ne.and.u32 p, u0, 0, p;  @p bra CELL_NEXT;
VISIBLE:
    setp.eq.u32 p, shape, 0xffffffff;  @p bra HIT;
    ld.const.u64 a, [params+P_SHAPES];  mad.wide.u32 a, shape, 536, a;
    ld.global.u64 exact, [a+528];  setp.ne.u64 p, exact, 0;  setp.lt.and.f32 p, pixel, 1.0, p;  @p bra TRIANGLES;
    // What is smaller than a pixel need not be walked: it is there or not, as often as it covers something.
    // Only where one material is all there can be.
    setp.gt.f32 sub, pixel, 0.175;  and.b32 u0, kind, 4095;  setp.ne.and.u32 sub, u0, 0, sub;  @!sub bra EXACT;
    mad.lo.u32 place, n, 64, i;  mul.lo.u32 place, place, 0x9e3779b1;  SCATTER(limit, place)  fma.rn.f32 limit, limit, 0.6, 0.7;
    setp.gt.f32 p, pixel, limit;  @!p bra PARTS;
    ld.global.u32 u0, [a+520];  shl.b32 k, axis, 3;  shr.u32 u0, u0, k;  and.b32 u0, u0, 255;  cvt.rn.f32.u32 u, u0;  mul.f32 u, u, 0.00392157;
    xor.b32 place, place, 0x5bd1e995;  SCATTER(v, place)  setp.lt.f32 p, v, u;  @p bra HIT;
    bra CELL_NEXT;
PARTS:
    mul.f32 limit, limit, 0.25;  setp.gt.f32 sub, pixel, limit;
EXACT:
    ld.global.u64 mc, [a];
    DESCEND(B, C, 1.0)
    ENTER(C, 0.25, 4.0, 3)
PART:
    INDEX(C, i)
    THERE(mc, i, PART_NEXT)
    mad.wide.u32 b, i, 8, a;  ld.global.u64 md, [b+8];
    @!sub bra WALK;
    mad.lo.u32 u0, i, 0x85ebca6b, place;  SCATTER(v, u0)  COVERED(u, md)  setp.lt.f32 p, v, u;  @p bra HIT;
    bra PART_NEXT;
WALK:
    DESCEND(C, D, 0.25)
    ENTER(D, 0.0625, 16.0, 3)
VOXEL:
    INDEX(D, i)
    THERE(md, i, VOXEL_NEXT)
HIT:
    { .reg .u32 one, r_;  mov.u32 one, 1;  call (r_), _optix_report_intersection_2, (t, one, axis, kind); }
    ret;
TRIANGLES:
    ld.global.u64 mc, [exact];
    DESCEND(B, C, 1.0)
    ENTER(C, 0.25, 4.0, 3)
FACETS:
    INDEX(C, i)
    THERE(mc, i, FACETS_NEXT)
    {
        .reg .f32 px, py, pz, ax, ay, az, ux, uy, uz, vx, vy, vz, qx, qy, qz, hx, hy, hz, det, bu, bv, tt, low, best, nx, ny, nz;
        .reg .u32 word, count, mat, no, found, code;  .reg .u64 of, tri, hit;  .reg .pred q;
        mad.wide.u32 of, i, 4, exact;  ld.global.u32 word, [of+8];  and.b32 count, word, 4095;  shr.u32 word, word, 12;  mad.wide.u32 of, word, 2, exact;
        // from where the ray enters the part: far away the numbers would be too coarse
        fma.rn.f32 px, dx, t, oxC;  fma.rn.f32 py, dy, t, oyC;  fma.rn.f32 pz, dz, t, ozC;
        min.f32 best, txC, tyC;  min.f32 best, best, tzC;  sub.f32 best, best, t;  add.f32 best, best, 1e-3;
        setp.gt.f32 q, t, start;  selp.f32 low, -1e-3, 0.0, q;  mov.u32 found, 0;  mov.u64 hit, 0;  mov.f32 ux, 0.0;  mov.f32 uy, 0.0;
        mov.u32 mat, 0;
      FACET:
        ld.global.u16 no, [of];  add.u64 of, of, 2;  sub.u32 count, count, 1;  mad.wide.u32 tri, no, 96, exact;
        { .reg .f32 e1x, e1y, e1z, e2x, e2y, e2z, w_;  .reg .f32 m_;
          ld.global.v4.f32 {ax, ay, az, w_}, [tri+272];  ld.global.v4.f32 {e1x, e1y, e1z, m_}, [tri+288];  ld.global.v4.f32 {e2x, e2y, e2z, m_}, [tri+304];
          mul.f32 hx, dy, e2z;  neg.f32 m_, dz;  fma.rn.f32 hx, m_, e2y, hx;  mul.f32 hy, dz, e2x;  neg.f32 m_, dx;  fma.rn.f32 hy, m_, e2z, hy;
          mul.f32 hz, dx, e2y;  neg.f32 m_, dy;  fma.rn.f32 hz, m_, e2x, hz;
          mul.f32 det, e1x, hx;  fma.rn.f32 det, e1y, hy, det;  fma.rn.f32 det, e1z, hz, det;
          abs.f32 m_, det;  setp.lt.f32 q, m_, 1e-10;  @q bra FACET_NEXT;  rcp.approx.f32 det, det;
          sub.f32 vx, px, ax;  sub.f32 vy, py, ay;  sub.f32 vz, pz, az;
          mul.f32 bu, vx, hx;  fma.rn.f32 bu, vy, hy, bu;  fma.rn.f32 bu, vz, hz, bu;  mul.f32 bu, bu, det;
          setp.lt.f32 q, bu, -1e-3;  @q bra FACET_NEXT;
          mul.f32 qx, vy, e1z;  neg.f32 m_, vz;  fma.rn.f32 qx, m_, e1y, qx;  mul.f32 qy, vz, e1x;  neg.f32 m_, vx;  fma.rn.f32 qy, m_, e1z, qy;
          mul.f32 qz, vx, e1y;  neg.f32 m_, vy;  fma.rn.f32 qz, m_, e1x, qz;
          mul.f32 bv, dx, qx;  fma.rn.f32 bv, dy, qy, bv;  fma.rn.f32 bv, dz, qz, bv;  mul.f32 bv, bv, det;
          setp.lt.f32 q, bv, -1e-3;  @q bra FACET_NEXT;  add.f32 m_, bu, bv;  setp.gt.f32 q, m_, 1.001;  @q bra FACET_NEXT;
          mul.f32 tt, e2x, qx;  fma.rn.f32 tt, e2y, qy, tt;  fma.rn.f32 tt, e2z, qz, tt;  mul.f32 tt, tt, det;
          setp.lt.f32 q, tt, low;  @q bra FACET_NEXT;  setp.gt.f32 q, tt, best;  @q bra FACET_NEXT;
          mov.f32 best, tt;  mov.f32 ux, bu;  mov.f32 uy, bv;  mov.u64 hit, tri;  mov.b32 mat, w_;  mov.u32 found, 1; }
      FACET_NEXT:
        setp.ne.u32 q, count, 0;  @q bra FACET;
        setp.eq.u32 q, found, 0;  @q bra FACETS_NEXT;
        add.f32 t, t, best;  max.f32 t, t, start;
        { .reg .f32 m_, k_;  .reg .u32 a_, b_;
          ld.global.v4.f32 {nx, ny, nz, m_}, [hit+320];
          ld.global.v4.f32 {hx, hy, hz, m_}, [hit+336];  fma.rn.f32 nx, hx, ux, nx;  fma.rn.f32 ny, hy, ux, ny;  fma.rn.f32 nz, hz, ux, nz;
          ld.global.v4.f32 {hx, hy, hz, m_}, [hit+352];  fma.rn.f32 nx, hx, uy, nx;  fma.rn.f32 ny, hy, uy, ny;  fma.rn.f32 nz, hz, uy, nz;
          abs.f32 hx, nx;  abs.f32 hy, ny;  abs.f32 hz, nz;  add.f32 k_, hx, hy;  add.f32 k_, k_, hz;  rcp.approx.f32 k_, k_;
          mul.f32 nx, nx, k_;  mul.f32 ny, ny, k_;  mul.f32 hx, hx, k_;  mul.f32 hy, hy, k_;
          sub.f32 hy, 1.0, hy;  copysign.f32 hy, nx, hy;  sub.f32 hx, 1.0, hx;  copysign.f32 hx, ny, hx;
          setp.lt.f32 q, nz, 0.0;  selp.f32 nx, hy, nx, q;  selp.f32 ny, hx, ny, q;
          mul.f32 nx, nx, 16383.0;  mul.f32 ny, ny, 16383.0;  cvt.rni.s32.f32 a_, nx;  cvt.rni.s32.f32 b_, ny;
          and.b32 a_, a_, 0x7fff;  and.b32 b_, b_, 0x7fff;  shl.b32 b_, b_, 15;  or.b32 code, a_, b_;  or.b32 axis, code, 0x80000000; }
        and.b32 kind, kind, 0xfffff000;  or.b32 kind, kind, mat;
    }
    bra HIT;
FACETS_NEXT:
    STEP(C, 0.25, 3, CELL_NEXT)
    bra FACETS;
VOXEL_NEXT:
    STEP(D, 0.0625, 3, PART_NEXT)
    bra VOXEL;
PART_NEXT:
    STEP(C, 0.25, 3, CELL_NEXT)
    bra PART;
CELL_NEXT:
    STEP(B, 1.0, 3, BRICK_NEXT)
    bra CELL;
BRICK_NEXT:
    STEP(A, 4.0, 1, NOTHING)
    bra BRICK;
NOTHING:
    ret;
}
