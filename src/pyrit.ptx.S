// Pyrit GPU code: path tracer and denoiser, hand-written PTX (C preprocessor for macros).
//
// Geometry: triangles in one OptiX graph. They are either extracted from the voxel
// HashDAG by the host or come from free meshes; rays do not know the difference.
// Materials: per triangle, or looked up in the HashDAG at the hit point.
//
// Two rules that cost us bugs (driver 620):
//   - no decimal literals inside vector stores: they are written as f64 bits. Use registers.
//   - no mov.b32 {f16, f16}: halves got swapped. Use shifts (HALF2/UNHALF2).
.version 8.0
.target sm_80
.address_size 64
.const .align 16 .b8 params[368];

#define P_AS 0
#define P_ATTR 8
#define P_POOL 16
#define P_PAL 24
#define P_LIGHTS 32
#define P_GRID 40
#define P_G 48
#define P_GP 56
#define P_HIST 64
#define P_IRR 72
#define P_RES 80
#define P_RESP 88
#define P_X 96
#define P_Y 104
#define P_RGBA 112
#define P_W 120
#define P_H 124
#define P_FRAME 128
#define P_BOUNCES 132
#define P_K 136
#define P_FLAGS 140
#define P_ROOT 144
#define P_STEP 148
#define P_LAST 152
#define P_MAXH 156
#define P_EYE 160
#define P_U 176
#define P_V 192
#define P_WD 208
#define P_PEYE 224
#define P_PU 240
#define P_PV 256
#define P_PW 272
#define P_SUN 288
#define P_SUNC 304
#define P_ACC 328
#define P_INST 336
#define P_GX 344
#define P_GY 348
#define P_GZ 352
#define P_NL 356

#define CF(r, off) ld.const.f32 r, [params+off];
#define CU(r, off) ld.const.u32 r, [params+off];
#define CP(r, off) ld.const.u64 r, [params+off];
#define CV3(x, y, z, off) { .reg .f32 pad_;  ld.const.v4.f32 {x, y, z, pad_}, [params+off]; }
#define DOT(d, ax, ay, az, bx, by, bz) \
    mul.f32 d, ax, bx;  fma.rn.f32 d, ay, by, d;  fma.rn.f32 d, az, bz, d;
#define CROSS(x, y, z, ax, ay, az, bx, by, bz) { .reg .f32 m_; \
    mul.f32 m_, az, by;  neg.f32 m_, m_;  fma.rn.f32 x, ay, bz, m_; \
    mul.f32 m_, ax, bz;  neg.f32 m_, m_;  fma.rn.f32 y, az, bx, m_; \
    mul.f32 m_, ay, bx;  neg.f32 m_, m_;  fma.rn.f32 z, ax, by, m_; }
#define NORMALIZE(x, y, z) { .reg .f32 s; DOT(s, x, y, z, x, y, z) \
    rsqrt.approx.f32 s, s;  mul.f32 x, x, s;  mul.f32 y, y, s;  mul.f32 z, z, s; }
#define RNDU(dst) { .reg .u32 s; \
    shr.u32 s, rng, 28;  add.u32 s, s, 4;  shr.u32 s, rng, s;  xor.b32 s, s, rng; \
    mul.lo.u32 s, s, 277803737;  shr.u32 dst, s, 22;  xor.b32 dst, dst, s; \
    mad.lo.u32 rng, rng, 747796405, 2891336453; }
#define RND(dst) { .reg .u32 u_;  RNDU(u_)  shr.u32 u_, u_, 9;  or.b32 u_, u_, 0x3f800000; \
    mov.b32 dst, u_;  add.f32 dst, dst, -1.0; }
// explicit shifts: the driver mistranslated mov.b32 {f16, f16}
#define HALF2(dst, a, b) { .reg .f16 ha;  .reg .b16 hb;  .reg .f32 c;  .reg .u32 lo, hi; \
    min.f32 c, a, 60000.0;  cvt.rn.f16.f32 ha, c;  mov.b16 hb, ha;  cvt.u32.u16 lo, hb; \
    min.f32 c, b, 60000.0;  cvt.rn.f16.f32 ha, c;  mov.b16 hb, ha;  cvt.u32.u16 hi, hb; \
    shl.b32 hi, hi, 16;  or.b32 dst, hi, lo; }
#define UNHALF2(a, b, src) { .reg .f16 ha;  .reg .b16 hb;  .reg .u32 hi; \
    cvt.u16.u32 hb, src;  mov.b16 ha, hb;  cvt.f32.f16 a, ha; \
    shr.u32 hi, src, 16;  cvt.u16.u32 hb, hi;  mov.b16 ha, hb;  cvt.f32.f16 b, ha; }

#define TRAVERSE(X, Y, Z, DX, DY, DZ, TMAX, FLAGS) { .reg .b32 g<32>; .reg .u32 zz, one, msk, flg; \
    .reg .f32 tmin, tmx, tim;  mov.u32 zz, 0;  mov.u32 one, 1;  mov.u32 msk, 255; \
    mov.u32 flg, FLAGS;  mov.f32 tmin, 0.0;  mov.f32 tmx, TMAX;  mov.f32 tim, 0.0; \
    call (g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15, g16, \
      g17, g18, g19, g20, g21, g22, g23, g24, g25, g26, g27, g28, g29, g30, g31), _optix_hitobject_traverse, \
      (zz, as, X, Y, Z, DX, DY, DZ, tmin, tmx, tim, msk, flg, zz, zz, zz, zz, \
       zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, \
       zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz); }
#define SHADOW(X, Y, Z, DX, DY, DZ, TMAX) TRAVERSE(X, Y, Z, DX, DY, DZ, TMAX, 13) \
    { .reg .u32 h_;  call (h_), _optix_hitobject_is_hit, ();  setp.eq.u32 vis, h_, 0; }
// unit normal <-> 2 x 8 bit octahedral (exact for axis directions); compare without decoding
#define OCT8(dst, x, y, z) { .reg .f32 s_, u_, v_, au, av;  .reg .u32 iu, iv;  .reg .pred q_; \
    abs.f32 s_, x;  abs.f32 u_, y;  add.f32 s_, s_, u_;  abs.f32 u_, z;  add.f32 s_, s_, u_;  rcp.approx.f32 s_, s_; \
    mul.f32 u_, x, s_;  mul.f32 v_, y, s_;  abs.f32 au, u_;  abs.f32 av, v_; \
    sub.f32 au, 1.0, au;  sub.f32 av, 1.0, av;  copysign.f32 av, u_, av;  copysign.f32 au, v_, au; \
    setp.lt.f32 q_, z, -1e-4;  selp.f32 u_, av, u_, q_;  selp.f32 v_, au, v_, q_; \
    fma.rn.f32 u_, u_, 127.0, 127.5;  fma.rn.f32 v_, v_, 127.0, 127.5; \
    cvt.rmi.u32.f32 iu, u_;  cvt.rmi.u32.f32 iv, v_;  shl.b32 iv, iv, 8;  or.b32 dst, iu, iv; }
#define OCTFOLD(x, y, z) { .reg .f32 au, av;  .reg .pred q_;  abs.f32 au, x;  abs.f32 av, y; \
    sub.f32 z, 1.0, au;  sub.f32 z, z, av;  sub.f32 au, 1.0, au;  sub.f32 av, 1.0, av; \
    copysign.f32 av, x, av;  copysign.f32 au, y, au;  setp.lt.f32 q_, z, -1e-4; \
    selp.f32 x, av, x, q_;  selp.f32 y, au, y, q_;  NORMALIZE(x, y, z) }
#define UNOCT8(x, y, z, src) { .reg .u32 iu;  bfe.u32 iu, src, 0, 8;  cvt.rn.f32.u32 x, iu;  bfe.u32 iu, src, 8, 8; \
    cvt.rn.f32.u32 y, iu;  fma.rn.f32 x, x, 0.00787402, -1.0;  fma.rn.f32 y, y, 0.00787402, -1.0;  OCTFOLD(x, y, z) }
#define UNOCT16(x, y, z, src) { .reg .s32 iu;  shl.b32 iu, src, 16;  shr.s32 iu, iu, 16;  cvt.rn.f32.s32 x, iu; \
    mov.b32 iu, src;  shr.s32 iu, iu, 16;  cvt.rn.f32.s32 y, iu; \
    mul.f32 x, x, 3.05185095e-5;  mul.f32 y, y, 3.05185095e-5;  OCTFOLD(x, y, z) }
// distance of two packed normals; a: value in bits 0-15, b: value in bits 16-31
#define NDIFF(d, a, b) { .reg .s32 x_, y_;  .reg .u32 t_, e_;  bfe.u32 t_, b, 16, 8;  mov.b32 x_, t_;  bfe.u32 t_, a, 0, 8; \
    mov.b32 y_, t_;  sub.s32 x_, x_, y_;  abs.s32 x_, x_;  mov.b32 e_, x_;  bfe.u32 t_, b, 24, 8;  mov.b32 x_, t_; \
    bfe.u32 t_, a, 8, 8;  mov.b32 y_, t_;  sub.s32 x_, x_, y_;  abs.s32 x_, x_;  mov.b32 t_, x_;  add.u32 d, e_, t_; }

// One hit path for every geometry. Per triangle: {normal oct16, material or 0 = ask the DAG}
#define CLOSEST { .reg .u32 h_, pr, ii, on, sg_;  .reg .u64 a_;  .reg .f32 dc, sn;  .reg .pred q_; \
    TRAVERSE(ox, oy, oz, dx, dy, dz, 1e5, 1) \
    call (h_), _optix_hitobject_is_hit, ();  setp.ne.u32 hit, h_, 0;  @!hit bra CLEND; \
    call (th), _optix_hitobject_get_ray_tmax, (); \
    call (pr), _optix_hitobject_get_primitive_idx, (); \
    call (ii), _optix_hitobject_get_instance_id, (); \
    and.b32 sg_, ii, 0x8000000;  and.b32 ii, ii, 0x7ffffff; \
    add.u32 pr, pr, ii;  CP(a_, P_ATTR)  mad.wide.u32 a_, pr, 8, a_;  ld.global.v2.u32 {on, trimat}, [a_]; \
    UNOCT16(nx, ny, nz, on) \
    setp.eq.u32 q_, sg_, 0;  @q_ bra NOROT; \
    { .reg .f32 a0, a1, a2, a3, b0, b1, b2, c0, c1, c2, t0, t1, t2, u0, u1, u2; \
      call (ii), _optix_hitobject_get_instance_idx, (); \
      CP(a_, P_INST)  mad.wide.u32 a_, ii, 80, a_; \
      ld.global.v4.f32 {a0, a1, a2, a3}, [a_];  ld.global.v4.f32 {b0, b1, b2, a3}, [a_+16];  ld.global.v4.f32 {c0, c1, c2, a3}, [a_+32]; \
      CROSS(u0, u1, u2, b0, b1, b2, c0, c1, c2)  DOT(t0, u0, u1, u2, nx, ny, nz) \
      CROSS(u0, u1, u2, c0, c1, c2, a0, a1, a2)  DOT(t1, u0, u1, u2, nx, ny, nz) \
      CROSS(u0, u1, u2, a0, a1, a2, b0, b1, b2)  DOT(t2, u0, u1, u2, nx, ny, nz) \
      mov.f32 nx, t0;  mov.f32 ny, t1;  mov.f32 nz, t2;  NORMALIZE(nx, ny, nz) } \
  NOROT: \
    DOT(dc, dx, dy, dz, nx, ny, nz)  setp.gt.f32 q_, dc, 0.0;  selp.f32 sn, -1.0, 1.0, q_; \
    mul.f32 nx, nx, sn;  mul.f32 ny, ny, sn;  mul.f32 nz, nz, sn; \
    fma.rn.f32 ox, dx, th, ox;  fma.rn.f32 oy, dy, th, oy;  fma.rn.f32 oz, dz, th, oz; \
  CLEND: }

// HashDAG descent at the voxel just below the surface -> palette colour (ar, ag, ab, aw)
#define VOXAXIS(v, o, n) { .reg .f32 t_;  fma.rn.f32 t_, n, -0.01, o;  mul.f32 t_, t_, 16.0; \
    max.f32 t_, t_, 0.0;  cvt.rmi.u32.f32 v, t_; }
// On an edge the position may round into the empty voxel next to it: then try the
// voxels across every border closer than 0.02 voxels.
#define ACROSS(v, b, o, n, bit) { .reg .f32 t_, f_;  .reg .u32 c_, m_;  .reg .pred q_; \
    fma.rn.f32 t_, n, -0.01, o;  mul.f32 t_, t_, 16.0;  cvt.rmi.f32.f32 f_, t_;  sub.f32 f_, t_, f_;  mov.u32 c_, b; \
    setp.lt.f32 q_, f_, 0.02;  @q_ sub.u32 c_, b, 1;  setp.gt.f32 q_, f_, 0.98;  @q_ add.u32 c_, b, 1; \
    and.b32 m_, att, bit;  setp.ne.u32 q_, m_, 0;  selp.b32 v, c_, b, q_; }
#define MATERIAL { .reg .u32 vx, vy, vz, bx, by, bz, att, s, ix, t, cnt, ptr;  .reg .u64 pool, a, mask, bit, bel;  .reg .pred q; \
    VOXAXIS(vx, ox, nx)  VOXAXIS(vy, oy, ny)  VOXAXIS(vz, oz, nz) \
    mov.u32 mat, trimat;  setp.ne.u32 q, trimat, 0;  @q bra DAGE; \
    CP(pool, P_POOL)  mov.u32 bx, vx;  mov.u32 by, vy;  mov.u32 bz, vz;  mov.u32 att, 0; \
  DAGS: CU(ptr, P_ROOT)  mov.u32 s, 12; \
  DAGL: bfe.u32 ix, vx, s, 2;  bfe.u32 t, vy, s, 2;  shl.b32 t, t, 2;  or.b32 ix, ix, t; \
    bfe.u32 t, vz, s, 2;  shl.b32 t, t, 4;  or.b32 ix, ix, t; \
    mad.wide.u32 a, ptr, 4, pool;  ld.global.u64 mask, [a]; \
    mov.u64 bit, 1;  shl.b64 bit, bit, ix;  and.b64 bel, mask, bit;  setp.eq.u64 q, bel, 0;  @q bra DAGR; \
    sub.u64 bit, bit, 1;  and.b64 bel, mask, bit;  popc.b64 cnt, bel; \
    mad.wide.u32 a, cnt, 4, a;  ld.global.u32 ptr, [a+8]; \
    sub.u32 s, s, 2;  setp.ne.u32 q, s, 0;  @q bra DAGL; \
    and.b32 ix, vx, 3;  bfi.b32 ix, vy, ix, 2, 2;  bfi.b32 ix, vz, ix, 4, 2; \
    mad.wide.u32 a, ptr, 4, pool;  cvt.u64.u32 bel, ix;  add.u64 a, a, bel;  ld.global.u8 mat, [a]; \
    setp.ne.u32 q, mat, 0;  @q bra DAGE; \
  DAGR: add.u32 att, att, 1;  setp.gt.u32 q, att, 7;  @q bra DAGE; \
    ACROSS(vx, bx, ox, nx, 1)  ACROSS(vy, by, oy, ny, 2)  ACROSS(vz, bz, oz, nz, 4)  bra DAGS; \
  DAGE: CP(a, P_PAL)  mad.wide.u32 a, mat, 16, a;  ld.global.v4.f32 {ar, ag, ab, aw}, [a]; }

#define SKY(r, g, b) { .reg .f32 h;  max.f32 h, dy, 0.0;  sqrt.approx.f32 h, h; \
    fma.rn.f32 r, h, -0.55, 0.80;  fma.rn.f32 g, h, -0.37, 0.82;  fma.rn.f32 b, h, -0.02, 0.98; }

// irradiance E of torch li at o (window reaches zero at 14 blocks); qx,qy,qz = vector to it
#define TORCH(E, li) { .reg .u64 a;  .reg .f32 it_, d2, w, c; \
    CP(a, P_LIGHTS)  mad.wide.u32 a, li, 32, a;  ld.global.v4.f32 {qx, qy, qz, it_}, [a]; \
    sub.f32 qx, qx, ox;  sub.f32 qy, qy, oy;  sub.f32 qz, qz, oz;  DOT(d2, qx, qy, qz, qx, qy, qz) \
    fma.rn.f32 w, d2, -0.00510204, 1.0;  max.f32 w, w, 0.0;  mul.f32 w, w, w; \
    DOT(c, qx, qy, qz, nx, ny, nz)  max.f32 c, c, 0.0;  add.f32 d2, d2, 0.05;  rsqrt.approx.f32 d2, d2; \
    mul.f32 c, c, d2;  mul.f32 d2, d2, d2;  mul.f32 E, it_, w;  mul.f32 E, E, c;  mul.f32 E, E, d2; }
#define LIGHTCOL(r, g, b, li) { .reg .u64 a;  .reg .f32 z_;  CP(a, P_LIGHTS)  mad.wide.u32 a, li, 32, a; \
    ld.global.v4.f32 {r, g, b, z_}, [a+16]; }
#define RESADD(id, weight, pp) { .reg .f32 x_;  .reg .pred q_;  add.f32 wsum, wsum, weight;  RND(x_) \
    mul.f32 x_, x_, wsum;  setp.lt.f32 q_, x_, weight;  selp.b32 sel, id, sel, q_;  selp.f32 selp_, pp, selp_, q_; }
// ncand torches of this 16-block light cell
#define TORCHES(ncand) { .reg .u32 cx, cy, cz, n, i, j;  .reg .u64 a, b;  .reg .f32 E, w, sc, k_;  .reg .pred q; \
    max.f32 E, ox, 0.0;  cvt.rmi.u32.f32 cx, E;  max.f32 E, oy, 0.0;  cvt.rmi.u32.f32 cy, E; \
    max.f32 E, oz, 0.0;  cvt.rmi.u32.f32 cz, E;  shr.u32 cx, cx, 4;  shr.u32 cy, cy, 4;  shr.u32 cz, cz, 4; \
    CU(i, P_GX)  sub.u32 j, i, 1;  min.u32 cx, cx, j;  CU(n, P_GZ)  sub.u32 j, n, 1;  min.u32 cz, cz, j; \
    CU(j, P_GY)  sub.u32 j, j, 1;  min.u32 cy, cy, j; \
    mad.lo.u32 cz, cy, n, cz;  mad.lo.u32 cx, cz, i, cx; \
    CP(a, P_GRID)  mad.wide.u32 a, cx, 128, a;  ld.global.u32 n, [a];  setp.eq.u32 q, n, 0;  @q bra TEND; \
    cvt.rn.f32.u32 sc, n;  mov.u32 i, ncand;  cvt.rn.f32.u32 k_, i;  rcp.approx.f32 k_, k_;  mul.f32 sc, sc, k_; \
  TL: RNDU(j)  mul.hi.u32 j, j, n;  mad.wide.u32 b, j, 4, a;  ld.global.u32 j, [b+4]; \
    TORCH(E, j)  mul.f32 w, E, sc;  RESADD(j, w, E) \
    sub.u32 i, i, 1;  setp.ne.u32 q, i, 0;  @q bra TL; \
  TEND: }

.visible .entry __raygen__render()
{
    .reg .u32 px, py, pw, ph, pix, rng, nq, nid0, trimat, mat, alb8, nmir, sel, b, nb, flags, tu, ncand, w0, w1, rm, ppi;
    .reg .u64 as, a;
    .reg .f32 ox, oy, oz, dx, dy, dz, nx, ny, nz, th, u, v, uu, vv, tsum, m, zv;
    .reg .f32 ar, ag, ab, aw, er, eg, eb, ir, ig, ib, tr, tg, tb, r0, r1, r2, r3, F;
    .reg .f32 sx, sy, sz, si, scr, scg, scb, qx, qy, qz, wsum, selp_, W;
    .reg .f32 d0x, d0y, d0z, ppx, ppy, pz, hr, hg, hb, hl, hw;
    .reg .pred hit, p, vis, haspp;

    call (px), _optix_get_launch_index_x, ();
    call (py), _optix_get_launch_index_y, ();
    CU(pw, P_W)  CU(ph, P_H)  CP(as, P_AS)  CU(flags, P_FLAGS)
    mad.lo.u32 pix, py, pw, px;
    CU(rng, P_FRAME)
    mad.lo.u32 rng, rng, 747796405, 2891336453;
    xor.b32 rng, rng, pix;
    RNDU(tu)
    mov.u32 rng, tu;
    RNDU(tu)

    cvt.rn.f32.u32 u, px;  cvt.rn.f32.u32 v, py;  cvt.rn.f32.u32 r0, pw;  cvt.rn.f32.u32 r1, ph;
    add.f32 u, u, 0.5;  add.f32 v, v, 0.5;
    div.approx.f32 u, u, r0;  div.approx.f32 v, v, r1;
    fma.rn.f32 u, u, 2.0, -1.0;  fma.rn.f32 v, v, -2.0, 1.0;
    CV3(dx, dy, dz, P_WD)
    CV3(r0, r1, r2, P_U)  fma.rn.f32 dx, r0, u, dx;  fma.rn.f32 dy, r1, u, dy;  fma.rn.f32 dz, r2, u, dz;
    CV3(r0, r1, r2, P_V)  fma.rn.f32 dx, r0, v, dx;  fma.rn.f32 dy, r1, v, dy;  fma.rn.f32 dz, r2, v, dz;
    DOT(zv, dx, dy, dz, dx, dy, dz)
    rsqrt.approx.f32 zv, zv;                               // view depth per unit distance
    mul.f32 dx, dx, zv;  mul.f32 dy, dy, zv;  mul.f32 dz, dz, zv;
    mov.f32 d0x, dx;  mov.f32 d0y, dy;  mov.f32 d0z, dz;
    CV3(ox, oy, oz, P_EYE)
    CV3(sx, sy, sz, P_SUN)  CV3(scr, scg, scb, P_SUNC)
    mov.f32 m, 1.0;  mov.f32 tsum, 0.0;  mov.u32 nmir, 0;
    mov.f32 er, 0.0;  mov.f32 eg, 0.0;  mov.f32 eb, 0.0;
    mov.f32 ir, 0.0;  mov.f32 ig, 0.0;  mov.f32 ib, 0.0;

    // ---------------- primary visibility, followed through water mirrors
PRIM:
    CLOSEST
    @hit bra PHIT;
    SKY(r0, r1, r2)
    fma.rn.f32 er, m, r0, er;  fma.rn.f32 eg, m, r1, eg;  fma.rn.f32 eb, m, r2, eb;
    DOT(r0, dx, dy, dz, sx, sy, sz)                        // sun disc and glow
    max.f32 r0, r0, 0.0;  mul.f32 r0, r0, r0;  mul.f32 r0, r0, r0;  mul.f32 r0, r0, r0;  mul.f32 r0, r0, r0;
    mul.f32 r1, r0, r0;  mul.f32 r1, r1, r1;  mul.f32 r1, r1, r1;  mul.f32 r1, r1, r1;
    mul.f32 r1, r1, r1;  mul.f32 r1, r1, r1;
    mul.f32 r0, r0, 0.12;  fma.rn.f32 r0, r1, 4.0, r0;  mul.f32 r0, r0, m;
    fma.rn.f32 er, r0, scr, er;  fma.rn.f32 eg, r0, scg, eg;  fma.rn.f32 eb, r0, scb, eb;
    mov.f32 zv, 1e6;
    mov.u32 nid0, 255;  mov.u32 nq, 0;
    mov.u32 alb8, 0;
    mov.f32 hl, 0.0;
    mov.u32 sel, 0;  mov.f32 W, 0.0;  mov.u32 rm, 0;
    bra STORE;
PHIT:
    add.f32 tsum, tsum, th;
    MATERIAL
    fma.rn.f32 ox, nx, 1e-3, ox;  fma.rn.f32 oy, ny, 1e-3, oy;  fma.rn.f32 oz, nz, 1e-3, oz;
    setp.neu.f32 p, aw, 1.0;
    @p bra SOLID;
    setp.ge.u32 p, nmir, 2;
    @p bra SOLID;
    DOT(r0, dx, dy, dz, nx, ny, nz)                        // water: Fresnel mirror + body colour
    add.f32 r1, r0, 1.0;  max.f32 r1, r1, 0.0;  mul.f32 r2, r1, r1;  mul.f32 r2, r2, r2;  mul.f32 r2, r2, r1;
    fma.rn.f32 F, r2, 0.96, 0.04;
    sub.f32 r1, 1.0, F;  mul.f32 r1, r1, m;
    fma.rn.f32 er, r1, ar, er;  fma.rn.f32 eg, r1, ag, eg;  fma.rn.f32 eb, r1, ab, eb;
    mul.f32 m, m, F;
    mul.f32 r0, r0, -2.0;
    fma.rn.f32 dx, nx, r0, dx;  fma.rn.f32 dy, ny, r0, dy;  fma.rn.f32 dz, nz, r0, dz;
    add.u32 nmir, nmir, 1;
    bra PRIM;
SOLID:
    // ---------------- guides, fog, emission
    mov.u32 nid0, nmir;
    OCT8(nq, nx, ny, nz)
    mul.f32 zv, zv, tsum;
    setp.gt.f32 p, aw, 1.0;
    selp.f32 r0, aw, 0.0, p;  mul.f32 r0, r0, m;
    fma.rn.f32 er, r0, ar, er;  fma.rn.f32 eg, r0, ag, eg;  fma.rn.f32 eb, r0, ab, eb;
    mul.f32 r0, tsum, -0.0022;
    ex2.approx.f32 r0, r0;
    sub.f32 r1, 1.0, r0;  mul.f32 r1, r1, m;
    fma.rn.f32 er, r1, 0.72, er;  fma.rn.f32 eg, r1, 0.78, eg;  fma.rn.f32 eb, r1, 0.92, eb;
    mul.f32 r0, r0, m;
    mul.f32 ar, ar, r0;  mul.f32 ag, ag, r0;  mul.f32 ab, ab, r0;
    // ---------------- sun on the primary surface: exact, not denoised
    DOT(r3, nx, ny, nz, sx, sy, sz)
    setp.le.f32 p, r3, 0.0;
    @p bra NOSUN;
    SHADOW(ox, oy, oz, sx, sy, sz, 1e5)
    @!vis bra NOSUN;
    mul.f32 r0, ar, r3;  fma.rn.f32 er, r0, scr, er;
    mul.f32 r0, ag, r3;  fma.rn.f32 eg, r0, scg, eg;
    mul.f32 r0, ab, r3;  fma.rn.f32 eb, r0, scb, eb;
NOSUN:
    // albedo as 3 x 8 bit (square root coded) + normal id
    sqrt.approx.f32 r0, ar;  sqrt.approx.f32 r1, ag;  sqrt.approx.f32 r2, ab;
    fma.rn.f32 r0, r0, 255.0, 0.5;  fma.rn.f32 r1, r1, 255.0, 0.5;  fma.rn.f32 r2, r2, 255.0, 0.5;
    cvt.rmi.u32.f32 alb8, r0;  min.u32 alb8, alb8, 255;
    cvt.rmi.u32.f32 tu, r1;    min.u32 tu, tu, 255;  bfi.b32 alb8, tu, alb8, 8, 8;
    cvt.rmi.u32.f32 tu, r2;    min.u32 tu, tu, 255;  bfi.b32 alb8, tu, alb8, 16, 8;

    // ---------------- reproject the (virtual) hit point into the previous frame
    CV3(r0, r1, r2, P_EYE)
    fma.rn.f32 r0, d0x, tsum, r0;  fma.rn.f32 r1, d0y, tsum, r1;  fma.rn.f32 r2, d0z, tsum, r2;
    CV3(hr, hg, hb, P_PEYE)
    sub.f32 r0, r0, hr;  sub.f32 r1, r1, hg;  sub.f32 r2, r2, hb;
    CV3(hr, hg, hb, P_PW)  DOT(pz, r0, r1, r2, hr, hg, hb)
    max.f32 r3, pz, 1e-3;  rcp.approx.f32 r3, r3;
    CV3(hr, hg, hb, P_PU)  DOT(ppx, r0, r1, r2, hr, hg, hb)  mul.f32 ppx, ppx, r3;
    CV3(hr, hg, hb, P_PV)  DOT(ppy, r0, r1, r2, hr, hg, hb)  mul.f32 ppy, ppy, r3;
    cvt.rn.f32.u32 r0, pw;  cvt.rn.f32.u32 r1, ph;
    fma.rn.f32 ppx, ppx, 0.5, 0.5;  mul.f32 ppx, ppx, r0;
    fma.rn.f32 ppy, ppy, -0.5, 0.5;  mul.f32 ppy, ppy, r1;
    and.b32 tu, flags, 8;
    setp.eq.u32 haspp, tu, 0;
    setp.gt.and.f32 haspp, ppx, 0.0, haspp;  setp.gt.and.f32 haspp, ppy, 0.0, haspp;
    setp.lt.and.f32 haspp, ppx, r0, haspp;   setp.lt.and.f32 haspp, ppy, r1, haspp;
    setp.gt.and.f32 haspp, pz, 0.01, haspp;

    // ---------------- torches on the primary surface: RIS + temporal reservoir (ReSTIR DI)
    mov.f32 wsum, 0.0;  mov.f32 selp_, 0.0;  mov.u32 sel, 0;  mov.u32 rm, 1;
    CU(ncand, P_K)
    TORCHES(ncand)
    and.b32 tu, flags, 1;
    setp.ne.and.u32 p, tu, 0, haspp;
    @!p bra NOTEMP;
    cvt.rmi.u32.f32 w0, ppx;  cvt.rmi.u32.f32 w1, ppy;
    mad.lo.u32 ppi, w1, pw, w0;
    CP(a, P_GP)  mad.wide.u32 a, ppi, 16, a;  ld.global.v2.u32 {w0, w1}, [a];  ld.global.u32 tu, [a+12];
    NDIFF(tu, nq, tu)
    mov.b32 r0, w0;  shr.u32 w1, w1, 24;
    sub.f32 r0, r0, pz;  abs.f32 r0, r0;  mul.f32 r1, pz, 0.03;
    setp.lt.f32 p, r0, r1;  setp.eq.and.u32 p, w1, nid0, p;  setp.lt.and.u32 p, tu, 24, p;
    @!p bra NOTEMP;
    CP(a, P_RESP)  mad.wide.u32 a, ppi, 8, a;  ld.global.v2.u32 {w0, w1}, [a];
    shr.u32 tu, w0, 24;  and.b32 w0, w0, 0xffffff;
    setp.eq.u32 p, tu, 0;
    @p bra NOTEMP;
    min.u32 tu, tu, 12;
    add.u32 rm, rm, tu;
    CU(ppi, P_NL)  setp.ge.u32 p, w0, ppi;
    @p bra NOTEMP0;
    TORCH(r0, w0)
    mov.b32 r1, w1;  cvt.rn.f32.u32 r2, tu;
    mul.f32 r1, r1, r0;  mul.f32 r1, r1, r2;
    RESADD(w0, r1, r0)
    bra NOTEMP;
NOTEMP0:
    mov.u32 rm, 1;
NOTEMP:
    mov.f32 W, 0.0;
    setp.le.f32 p, selp_, 0.0;
    @p bra NOTORCH;
    cvt.rn.f32.u32 r0, rm;  mul.f32 r0, r0, selp_;  rcp.approx.f32 r0, r0;  mul.f32 W, wsum, r0;
    TORCH(r3, sel)
    SHADOW(ox, oy, oz, qx, qy, qz, 0.98)
    @!vis bra NOTORCH;
    mul.f32 r0, r3, W;
    LIGHTCOL(ir, ig, ib, sel)
    mul.f32 ir, ir, r0;  mul.f32 ig, ig, r0;  mul.f32 ib, ib, r0;
NOTORCH:
    shl.b32 rm, rm, 24;  or.b32 sel, sel, rm;
    CP(a, P_RES)  mad.wide.u32 a, pix, 8, a;  mov.b32 w1, W;  st.global.v2.u32 [a], {sel, w1};

    // ---------------- indirect light
    mov.f32 tr, 1.0;  mov.f32 tg, 1.0;  mov.f32 tb, 1.0;
    mov.u32 b, 0;
    CU(nb, P_BOUNCES)
BOUNCE:
    setp.ge.u32 p, b, nb;
    @p bra PATHEND;
    add.u32 b, b, 1;
    setp.eq.u32 p, b, 1;
    @p bra NORR;                                           // Russian roulette from bounce 2 on
    max.f32 r0, tr, tg;  max.f32 r0, r0, tb;  mul.f32 r0, r0, 1.5;  min.f32 r0, r0, 1.0;  max.f32 r0, r0, 0.05;
    RND(r1)
    setp.ge.f32 p, r1, r0;
    @p bra PATHEND;
    rcp.approx.f32 r0, r0;
    mul.f32 tr, tr, r0;  mul.f32 tg, tg, r0;  mul.f32 tb, tb, r0;
NORR:
    RND(r0)  RND(r1)
    fma.rn.f32 r0, r0, -2.0, 1.0;  mul.f32 r1, r1, 6.2831853;
    mul.f32 r2, r0, r0;  sub.f32 r2, 1.0, r2;  max.f32 r2, r2, 0.0;  sqrt.approx.f32 r2, r2;
    cos.approx.f32 r3, r1;  sin.approx.f32 r1, r1;
    fma.rn.f32 dx, r3, r2, nx;  fma.rn.f32 dy, r1, r2, ny;  add.f32 dz, r0, nz;
    fma.rn.f32 dx, nx, 1e-3, dx;  fma.rn.f32 dy, ny, 1e-3, dy;  fma.rn.f32 dz, nz, 1e-3, dz;
    NORMALIZE(dx, dy, dz)
    CLOSEST
    @hit bra BHIT;
    SKY(r0, r1, r2)
    fma.rn.f32 ir, tr, r0, ir;  fma.rn.f32 ig, tg, r1, ig;  fma.rn.f32 ib, tb, r2, ib;
    bra PATHEND;
BHIT:
    MATERIAL
    fma.rn.f32 ox, nx, 1e-3, ox;  fma.rn.f32 oy, ny, 1e-3, oy;  fma.rn.f32 oz, nz, 1e-3, oz;
    mul.f32 tr, tr, ar;  mul.f32 tg, tg, ag;  mul.f32 tb, tb, ab;
    // one shadow ray for sun or torch, chosen by RIS
    DOT(r3, nx, ny, nz, sx, sy, sz)
    max.f32 r3, r3, 0.0;
    mul.f32 wsum, r3, scr;
    mov.f32 selp_, wsum;
    mov.u32 sel, 0xffffffff;
    TORCHES(2)
    setp.le.f32 p, wsum, 0.0;
    @p bra BOUNCE;
    setp.eq.u32 p, sel, 0xffffffff;
    @!p bra BTORCH;
    SHADOW(ox, oy, oz, sx, sy, sz, 1e5)
    @!vis bra BOUNCE;
    rcp.approx.f32 r0, scr;  mul.f32 r0, r0, wsum;
    mul.f32 r1, r0, scr;  fma.rn.f32 ir, tr, r1, ir;
    mul.f32 r1, r0, scg;  fma.rn.f32 ig, tg, r1, ig;
    mul.f32 r1, r0, scb;  fma.rn.f32 ib, tb, r1, ib;
    bra BOUNCE;
BTORCH:
    TORCH(r3, sel)
    SHADOW(ox, oy, oz, qx, qy, qz, 0.98)
    @!vis bra BOUNCE;
    LIGHTCOL(r0, r1, r2, sel)
    mul.f32 r0, r0, wsum;  fma.rn.f32 ir, tr, r0, ir;
    mul.f32 r1, r1, wsum;  fma.rn.f32 ig, tg, r1, ig;
    mul.f32 r2, r2, wsum;  fma.rn.f32 ib, tb, r2, ib;
    bra BOUNCE;
PATHEND:
    // ---------------- reference mode: plain average, no reuse, no filter
    and.b32 tu, flags, 2;
    setp.eq.u32 p, tu, 0;
    @p bra HISTORY;
    CP(a, P_ACC)  mad.wide.u32 a, pix, 16, a;
    ld.global.v4.f32 {hr, hg, hb, hl}, [a];
    add.f32 hr, hr, ir;  add.f32 hg, hg, ig;  add.f32 hb, hb, ib;  add.f32 hl, hl, 1.0;
    st.global.v4.f32 [a], {hr, hg, hb, hl};
HISTORY:
    // ---------------- temporal accumulation, bilinear with surface test
    mov.f32 hr, 0.0;  mov.f32 hg, 0.0;  mov.f32 hb, 0.0;  mov.f32 hl, 0.0;  mov.f32 hw, 0.0;
    @!haspp bra BLEND;
    {
        .reg .f32 fx, fy, w, wx, wy, c0, c1, c2, c3;
        .reg .s32 ix, iy, i, jx, jy, sw, sh;
        .reg .u32 q0, q1, q2, idx;
        .reg .u64 gp, hp, aa;
        .reg .pred q;
        CP(gp, P_GP)  CP(hp, P_HIST)
        mov.b32 sw, pw;  mov.b32 sh, ph;
        add.f32 fx, ppx, -0.5;  add.f32 fy, ppy, -0.5;
        cvt.rmi.s32.f32 ix, fx;  cvt.rmi.s32.f32 iy, fy;
        cvt.rn.f32.s32 wx, ix;  cvt.rn.f32.s32 wy, iy;
        sub.f32 fx, fx, wx;  sub.f32 fy, fy, wy;
        mov.s32 i, 0;
      TAP:
        and.b32 jx, i, 1;  shr.s32 jy, i, 1;
        setp.eq.s32 q, jx, 1;  sub.f32 w, 1.0, fx;  selp.f32 w, fx, w, q;
        setp.eq.s32 q, jy, 1;  sub.f32 wy, 1.0, fy;  selp.f32 wy, fy, wy, q;
        mul.f32 w, w, wy;
        add.s32 jx, jx, ix;  add.s32 jy, jy, iy;
        setp.ge.s32 q, jx, 0;  setp.ge.and.s32 q, jy, 0, q;  setp.lt.and.s32 q, jx, sw, q;  setp.lt.and.s32 q, jy, sh, q;
        @!q bra TAPN;
        mad.lo.s32 jy, jy, sw, jx;  mov.b32 idx, jy;
        mad.wide.u32 aa, idx, 16, gp;  ld.global.v2.u32 {q0, q1}, [aa];  ld.global.u32 q2, [aa+12];
        NDIFF(q2, nq, q2)
        mov.b32 c0, q0;  shr.u32 q1, q1, 24;
        sub.f32 c0, c0, pz;  abs.f32 c0, c0;  mul.f32 c1, pz, 0.03;
        setp.lt.f32 q, c0, c1;  setp.eq.and.u32 q, q1, nid0, q;  setp.lt.and.u32 q, q2, 24, q;
        @!q bra TAPN;
        mad.wide.u32 aa, idx, 8, hp;  ld.global.v2.u32 {q0, q1}, [aa];
        UNHALF2(c0, c1, q0)
        UNHALF2(c2, c3, q1)
        fma.rn.f32 hr, w, c0, hr;  fma.rn.f32 hg, w, c1, hg;  fma.rn.f32 hb, w, c2, hb;  fma.rn.f32 hl, w, c3, hl;
        add.f32 hw, hw, w;
      TAPN:
        add.s32 i, i, 1;
        setp.lt.s32 q, i, 4;
        @q bra TAP;
    }
    setp.lt.f32 p, hw, 0.01;
    @p bra BLENDRST;
    rcp.approx.f32 r0, hw;
    mul.f32 hr, hr, r0;  mul.f32 hg, hg, r0;  mul.f32 hb, hb, r0;  mul.f32 hl, hl, r0;
    bra BLEND;
BLENDRST:
    mov.f32 hl, 0.0;
BLEND:
    CU(tu, P_MAXH)  cvt.rn.f32.u32 r1, tu;
    add.f32 hl, hl, 1.0;  min.f32 hl, hl, r1;
    rcp.approx.f32 r0, hl;
    sub.f32 r1, ir, hr;  fma.rn.f32 ir, r1, r0, hr;
    sub.f32 r1, ig, hg;  fma.rn.f32 ig, r1, r0, hg;
    sub.f32 r1, ib, hb;  fma.rn.f32 ib, r1, r0, hb;
STORE:
    HALF2(w0, ir, ig)
    HALF2(w1, ib, hl)
    CP(a, P_IRR)  mad.wide.u32 a, pix, 8, a;  st.global.v2.u32 [a], {w0, w1};
    HALF2(w0, er, eg)
    HALF2(w1, eb, eb)
    bfi.b32 w1, nq, w1, 16, 16;
    shl.b32 nid0, nid0, 24;  or.b32 alb8, alb8, nid0;
    mov.b32 tu, zv;
    CP(a, P_G)  mad.wide.u32 a, pix, 16, a;  st.global.v4.u32 [a], {tu, alb8, w0, w1};
    ret;
}

// Edge-aware a-trous filter on demodulated light; the last pass also composes and tonemaps
.visible .entry __raygen__filter()
{
    .reg .u32 px, py, pw, ph, pix, nid, w0, w1, g0, g1, g2, g3, last, tu, q0, q1, q2, nq, t0, t1, idx;
    .reg .s32 i, j, sx, sy, step, sw, sh, spx, spy;
    .reg .u64 X, G, a;
    .reg .f32 r, g, b, len, l0, lum, z, zc, c0, c, k, kz, w, ws, sr, sg, sb, cr, cg, cb, cl, u, v;
    .reg .f32 ua, va, wa, iw, ih, er, eg, eb, ar, ag, ab, x;
    .reg .pred p, q;
    call (px), _optix_get_launch_index_x, ();
    call (py), _optix_get_launch_index_y, ();
    CU(pw, P_W)  CU(ph, P_H)  CP(X, P_X)  CP(G, P_G)  CU(tu, P_STEP)  mov.b32 step, tu;
    mov.b32 sw, pw;  mov.b32 sh, ph;  mov.b32 spx, px;  mov.b32 spy, py;
    mad.lo.u32 pix, py, pw, px;
    mad.wide.u32 a, pix, 16, G;  ld.global.v4.u32 {g0, g1, g2, g3}, [a];
    mad.wide.u32 a, pix, 8, X;   ld.global.v2.u32 {w0, w1}, [a];
    UNHALF2(r, g, w0)
    UNHALF2(b, len, w1)
    mov.b32 z, g0;
    shr.u32 nid, g1, 24;
    mov.f32 sr, r;  mov.f32 sg, g;  mov.f32 sb, b;
    setp.eq.u32 p, nid, 255;
    @p bra FDONE;
    // signed distance along the surface normal: n.eye + (n.W + u n.U + v n.V) * z
    shr.u32 nq, g3, 16;
    UNOCT8(ar, ag, ab, nq)
    CV3(er, eg, eb, P_U)   DOT(ua, er, eg, eb, ar, ag, ab)
    CV3(er, eg, eb, P_V)   DOT(va, er, eg, eb, ar, ag, ab)
    CV3(er, eg, eb, P_WD)  DOT(wa, er, eg, eb, ar, ag, ab)
    cvt.rn.f32.u32 iw, pw;  rcp.approx.f32 iw, iw;  cvt.rn.f32.u32 ih, ph;  rcp.approx.f32 ih, ih;
    mul.f32 iw, iw, 2.0;  mul.f32 ih, ih, -2.0;
    // plane(x, y) = wa + (x+.5)*iw*ua - ua + (y+.5)*ih*va + va
    mul.f32 ua, ua, iw;  mul.f32 va, va, ih;
    { .reg .f32 t;  mul.f32 t, iw, 0.5;  rcp.approx.f32 t, iw;  mul.f32 t, t, ua;  sub.f32 wa, wa, t;
      rcp.approx.f32 t, ih;  mul.f32 t, t, va;  sub.f32 wa, wa, t; }
    fma.rn.f32 wa, ua, 0.5, wa;  fma.rn.f32 wa, va, 0.5, wa;
    cvt.rn.f32.s32 u, spx;  cvt.rn.f32.s32 v, spy;
    fma.rn.f32 c0, u, ua, wa;  fma.rn.f32 c0, v, va, c0;  mul.f32 c0, c0, z;
    fma.rn.f32 kz, z, 0.015, 0.08;  rcp.approx.f32 kz, kz;
    mul.f32 l0, r, 0.3;  fma.rn.f32 l0, g, 0.6, l0;  fma.rn.f32 l0, b, 0.1, l0;
    max.f32 k, len, 1.0;  rcp.approx.f32 k, k;  fma.rn.f32 k, k, 4.0, 0.35;      // wide while history is short
    add.f32 x, l0, 0.05;  mul.f32 k, k, x;  rcp.approx.f32 k, k;
    mov.f32 ws, 1.0;
    mov.s32 j, -1;
YL: mov.s32 i, -1;
XL: or.b32 sx, i, j;
    setp.eq.s32 p, sx, 0;
    @p bra XN;
    mad.lo.s32 sx, i, step, spx;  mad.lo.s32 sy, j, step, spy;
    setp.ge.s32 p, sx, 0;  setp.ge.and.s32 p, sy, 0, p;  setp.lt.and.s32 p, sx, sw, p;  setp.lt.and.s32 p, sy, sh, p;
    @!p bra XN;
    cvt.rn.f32.s32 u, sx;  cvt.rn.f32.s32 v, sy;
    mad.lo.s32 sy, sy, sw, sx;  mov.b32 idx, sy;
    mad.wide.u32 a, idx, 16, G;  ld.global.v2.u32 {q0, q1}, [a];  ld.global.u32 q2, [a+12];
    shr.u32 q1, q1, 24;  NDIFF(q2, nq, q2)
    setp.ne.u32 p, q1, nid;  setp.gt.or.u32 p, q2, 40, p;
    @p bra XN;
    mad.wide.u32 a, idx, 8, X;  ld.global.v2.u32 {t0, t1}, [a];
    UNHALF2(cr, cg, t0)
    UNHALF2(cb, cl, t1)
    mov.b32 zc, q0;
    fma.rn.f32 c, u, ua, wa;  fma.rn.f32 c, v, va, c;  mul.f32 c, c, zc;
    sub.f32 c, c, c0;  abs.f32 c, c;  mul.f32 c, c, kz;
    sub.f32 x, zc, z;  abs.f32 x, x;  mul.f32 x, x, kz;  fma.rn.f32 c, x, 0.05, c;
    mul.f32 lum, cr, 0.3;  fma.rn.f32 lum, cg, 0.6, lum;  fma.rn.f32 lum, cb, 0.1, lum;
    sub.f32 lum, lum, l0;  abs.f32 lum, lum;  fma.rn.f32 c, lum, k, c;
    neg.f32 c, c;  ex2.approx.f32 w, c;
    mul.lo.s32 sx, i, j;  setp.eq.s32 p, sx, 0;  selp.f32 x, 0.6, 0.36, p;  mul.f32 w, w, x;
    fma.rn.f32 sr, w, cr, sr;  fma.rn.f32 sg, w, cg, sg;  fma.rn.f32 sb, w, cb, sb;  add.f32 ws, ws, w;
XN: add.s32 i, i, 1;  setp.le.s32 p, i, 1;  @p bra XL;
    add.s32 j, j, 1;  setp.le.s32 p, j, 1;  @p bra YL;
    rcp.approx.f32 ws, ws;
    mul.f32 sr, sr, ws;  mul.f32 sg, sg, ws;  mul.f32 sb, sb, ws;
FDONE:
    CU(last, P_LAST)
    setp.ne.u32 p, last, 0;
    @p bra COMPOSE;
    HALF2(w0, sr, sg)
    HALF2(w1, sb, len)
    CP(a, P_Y)  mad.wide.u32 a, pix, 8, a;  st.global.v2.u32 [a], {w0, w1};
    ret;
COMPOSE:
    UNHALF2(er, eg, g2)
    UNHALF2(eb, x, g3)
#define ALBCH(d, pos) bfe.u32 tu, g1, pos, 8;  cvt.rn.f32.u32 d, tu;  mul.f32 d, d, 0.00392157;  mul.f32 d, d, d;
    ALBCH(ar, 0)  ALBCH(ag, 8)  ALBCH(ab, 16)
    fma.rn.f32 er, ar, sr, er;  fma.rn.f32 eg, ag, sg, eg;  fma.rn.f32 eb, ab, sb, eb;
#define TONE(d, sh) { .reg .f32 n_, d_;  mul.f32 d, d, 0.75;  fma.rn.f32 n_, d, 2.51, 0.03;  mul.f32 n_, n_, d; \
    fma.rn.f32 d_, d, 2.43, 0.59;  fma.rn.f32 d_, d_, d, 0.14;  div.approx.f32 d, n_, d_; \
    min.f32 d, d, 1.0;  max.f32 d, d, 0.0;  sqrt.approx.f32 d, d;  fma.rn.f32 d, d, 255.0, 0.5; \
    cvt.rmi.u32.f32 tu, d;  shl.b32 tu, tu, sh;  or.b32 w0, w0, tu; }
    mov.u32 w0, 0xff000000;
    TONE(er, 16)                                           // BGRA
    TONE(eg, 8)
    TONE(eb, 0)
    CP(a, P_RGBA)  mad.wide.u32 a, pix, 4, a;  st.global.u32 [a], w0;
    ret;
}

.visible .entry __miss__ms() { ret; }
.visible .entry __closesthit__ch() { ret; }
