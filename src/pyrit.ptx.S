// Pyrit GPU code: path tracer, denoiser and image resolve, hand-written PTX
// (C preprocessor for macros).
//
// Geometry: triangles in one OptiX graph. They are either extracted from the voxel
// HashDAG by the host or come from free meshes; rays do not know the difference.
// Materials: per triangle, or looked up in the HashDAG at the hit point.
//
// Light: every pixel traces one bounce. What the bounce ray hits is lit from a
// world-space cache (hash table over position and side) that a quarter of the
// pixels keeps up to date, so light travels any number of bounces over time.
// The reference mode traces full paths instead and never reads the cache.
//
// Two rules that cost us bugs (driver 620):
//   - no decimal literals inside vector stores: they are written as f64 bits. Use registers.
//   - no mov.b32 {f16, f16}: halves got swapped. Use shifts (HALF2/UNHALF2).
.version 8.0
.target sm_80
.address_size 64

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
#define P_JX 320
#define P_JY 324
#define P_ACC 328
#define P_INST 336
#define P_GX 344
#define P_GY 348
#define P_GZ 352
#define P_NL 356
#define P_SKY 360
#define P_SKYLO 368
#define P_SKYN 376
#define P_SKYLON 380
#define P_NOISE 384
#define P_CACHE 392
#define P_CMASK 400
#define P_CCAP 404
#define P_SMOOTH 408
#define P_TIME 416
#define P_EXPO 420
#define P_BLOOM 424
#define P_SUNR 428
#define P_FOG 432
#define P_HDR 448
#define P_BUF 456
#define P_BW 464
#define P_BH 468
#define P_METER 472
#define P_ADAPT 480
#define P_NODES 488
#define P_SH 496
#define P_SHQ 504
// 512..559: the field, see field.ptx.S

#define P_MOVERS 560
#define P_MINST 568
#define P_MOTION 576
#define P_MPIX 584
// particles: sorted list, their light, what they saw before, how they look on the screen, tiles, lists of the tiles, images
#define P_DUST 592
#define P_DUSTL 600
#define P_DUSTM 608
#define P_DUSTS 616
#define P_DUSTT 624
#define P_DUSTI 632
#define P_SPRITES 640
#define P_DUSTN 648
#define P_DUSTB 652
#define P_DUSTW 656
#define P_DUSTC 660
#define P_FRONT 664
#define P_VEIL 672
#define P_BALLS 680
#define P_BALLOF 688
#define P_GLOWN 696
#define P_GLOWLEAST 700
#define P_SUNA 704
#define P_SUNB 720
#define P_GLOWS 736
#define P_LENS 864
#define P_OW 872
#define P_OH 876
#define P_AMBIENT 880
#define P_BOUNCE 896
#define P_WET 904
#define P_SEA 484
#define P_DROPS 908
#define P_SNOW 912
#define P_SHADES 916
#define P_SHADEMAP 920
#define P_SHADEAT 928
#define P_FLASH 944
#define P_FLASHC 960
#define P_RINGN 976
#define P_FOAM 980
#define P_FLICKER 984
#define P_SHADOWED 988
#define P_RING 992
#define P_REACH 1504
#define P_MOVED 1508
#define P_WAVE 1512
// ---------------- light gathered by bodies of glass (caustic.zig). Around each a map across the sun, 6 radii wide,
// holds how much sunlight arrives there and how deep; `cast` sends a lattice of rays through the body, `splat`
// lays each mesh of it on the map as densely as it was squeezed, `settle` averages over the disc of the sun
#define LATTICE 384
#define LENSMAP 512
#define LENSTEXEL 0.01171875
// share of the straight way through a body at X that its map replaces
#define INLENS(W, X, Y, Z) { .reg .u64 a_, h_;  .reg .u32 n_;  .reg .f32 x_, y_, z_, r_, w_;  .reg .pred q_; \
    mov.f32 W, 0.0;  CP(h_, P_LENS)  setp.eq.u64 q_, h_, 0;  @q_ bra ILEND;  ld.global.u32 n_, [h_];  add.u64 a_, h_, 64; \
  ILNEXT: setp.eq.u32 q_, n_, 0;  @q_ bra ILEND;  sub.u32 n_, n_, 1;  ld.global.v4.f32 {x_, y_, z_, r_}, [a_];  ld.global.f32 w_, [a_+16];  add.u64 a_, a_, 32; \
    sub.f32 x_, x_, X;  sub.f32 y_, y_, Y;  sub.f32 z_, z_, Z;  mul.f32 x_, x_, x_;  fma.rn.f32 x_, y_, y_, x_;  fma.rn.f32 x_, z_, z_, x_;  mul.f32 r_, r_, r_;  mul.f32 r_, r_, 1.02; \
    setp.gt.f32 q_, x_, r_;  @q_ bra ILNEXT;  max.f32 W, W, w_;  bra ILNEXT; \
  ILEND: }
// sunlight that bodies of glass send to (X, Y, Z), as a multiple of the open sun
#define LENSLIGHT(CR, CG, CB, X, Y, Z) { .reg .u64 a_, h_, m_, t_;  .reg .u32 n_, i_, x_, y_, c_, q0, q1;  .reg .f32 px_, py_, pz_, r_, w_, u_, v_, d_, e_, fu_, fv_, k_, s0, s1, s2, lr_, lg_, lb_, ld_;  .reg .pred q_; \
    mov.f32 CR, 0.0;  mov.f32 CG, 0.0;  mov.f32 CB, 0.0;  CP(h_, P_LENS)  setp.eq.u64 q_, h_, 0;  @q_ bra LLEND;  ld.global.u32 n_, [h_];  mov.u32 i_, 0; \
  LLNEXT: setp.ge.u32 q_, i_, n_;  @q_ bra LLEND;  mad.wide.u32 a_, i_, 32, h_;  mad.wide.u32 m_, i_, 2097152, 0;  add.u32 i_, i_, 1; \
    ld.global.v4.f32 {px_, py_, pz_, r_}, [a_+64];  ld.global.f32 w_, [a_+80];  setp.eq.f32 q_, w_, 0.0;  @q_ bra LLNEXT; \
    sub.f32 px_, X, px_;  sub.f32 py_, Y, py_;  sub.f32 pz_, Z, pz_;  rcp.approx.f32 r_, r_; \
    CV3(s0, s1, s2, P_SUNA)  DOT(u_, px_, py_, pz_, s0, s1, s2)  mul.f32 u_, u_, r_;  abs.f32 e_, u_;  setp.gt.f32 q_, e_, 2.97;  @q_ bra LLNEXT; \
    CV3(s0, s1, s2, P_SUNB)  DOT(v_, px_, py_, pz_, s0, s1, s2)  mul.f32 v_, v_, r_;  abs.f32 d_, v_;  max.f32 e_, e_, d_;  setp.gt.f32 q_, e_, 2.97;  @q_ bra LLNEXT; \
    sub.f32 e_, 2.97, e_;  mul.f32 e_, e_, 3.0;  min.f32 e_, e_, 1.0;  mul.f32 w_, w_, e_;                          /* fades out towards the rim */ \
    CV3(s0, s1, s2, P_SUN)  DOT(d_, px_, py_, pz_, s0, s1, s2)  mul.f32 d_, d_, r_; \
    ld.global.u64 t_, [h_+16];  add.u64 m_, m_, t_;  div.approx.f32 u_, u_, LENSTEXEL;  add.f32 u_, u_, 255.5;  div.approx.f32 v_, v_, LENSTEXEL;  add.f32 v_, v_, 255.5; \
    cvt.rmi.f32.f32 fu_, u_;  cvt.rzi.u32.f32 x_, fu_;  sub.f32 fu_, u_, fu_;  cvt.rmi.f32.f32 fv_, v_;  cvt.rzi.u32.f32 y_, fv_;  sub.f32 fv_, v_, fv_;  mov.u32 c_, 0; \
  LLTAP: and.b32 q0, c_, 1;  shr.u32 q1, c_, 1;  setp.eq.u32 q_, q0, 0;  sub.f32 k_, 1.0, fu_;  selp.f32 k_, k_, fu_, q_;  setp.eq.u32 q_, q1, 0;  sub.f32 e_, 1.0, fv_;  selp.f32 e_, e_, fv_, q_;  mul.f32 k_, k_, e_; \
    add.u32 q0, q0, x_;  add.u32 q1, q1, y_;  mad.lo.u32 q0, q1, LENSMAP, q0;  mad.wide.u32 a_, q0, 8, m_;  ld.global.v2.u32 {q0, q1}, [a_];  UNHALF2(lr_, lg_, q0)  UNHALF2(lb_, ld_, q1) \
    sub.f32 e_, ld_, d_;  abs.f32 e_, e_;  fma.rn.f32 e_, e_, -8.0, 2.0;  max.f32 e_, e_, 0.0;  min.f32 e_, e_, 1.0;  mul.f32 k_, k_, e_;  mul.f32 k_, k_, w_; \
    fma.rn.f32 CR, lr_, k_, CR;  fma.rn.f32 CG, lg_, k_, CG;  fma.rn.f32 CB, lb_, k_, CB;  add.u32 c_, c_, 1;  setp.lt.u32 q_, c_, 4;  @q_ bra LLTAP;  bra LLNEXT; \
  LLEND: }
// what moves at each pixel, instance + 1: CUR in this picture, OLD in the last; WAS: where that point was
// Three of them and two of where it was: the late passes of the picture before may still read theirs.
#define MOVERPIX(CUR, OLD, WAS) { .reg .u32 f_, n_, m_;  CP(CUR, P_MPIX)  CU(n_, P_W)  CU(m_, P_H)  mul.lo.u32 n_, n_, m_;  add.u32 n_, n_, 3;  and.b32 n_, n_, 0xfffffffc;  \
    CU(f_, P_FRAME)  and.b32 m_, f_, 1;  mul.lo.u32 m_, m_, n_;  shl.b32 m_, m_, 2;  mad.lo.u32 m_, n_, 3, m_;  mad.wide.u32 WAS, m_, 4, CUR;  add.u32 m_, f_, 2;  rem.u32 m_, m_, 3;  mul.lo.u32 m_, m_, n_;  mad.wide.u32 OLD, m_, 4, CUR;  rem.u32 m_, f_, 3;  mul.lo.u32 m_, m_, n_;  mad.wide.u32 CUR, m_, 4, CUR; }
// What the sun still sees of a point behind particles, 0 to 1. The map lies across the sun, 512 x 512 texels of
// 1/8, 1/2 and 2 units, and repeats itself. Texel: optical depth, highest top and lowest end of it along the sun
#define VEIL(T, X, Y, Z) { .reg .f32 vx, vy, vz, va, vb, vc, ea, eb, ec, t0, t1, t2, fi, fj, w0, w1, sum, size, k0, k1;  .reg .u64 m, a;  .reg .u32 l, i, j, c, x, y, q0, q1, q2, q3, vq;  .reg .pred p_; \
    mov.f32 T, 1.0;  CP(m, P_VEIL)  setp.eq.u64 p_, m, 0;  @p_ bra VEND; \
    CV3(t0, t1, t2, P_EYE)  sub.f32 vx, X, t0;  sub.f32 vy, Y, t1;  sub.f32 vz, Z, t2;  CV3(k0, k1, w0, P_SUNA)  DOT(va, vx, vy, vz, k0, k1, w0)  DOT(ea, t0, t1, t2, k0, k1, w0) \
    CV3(k0, k1, w0, P_SUNB)  DOT(vb, vx, vy, vz, k0, k1, w0)  DOT(eb, t0, t1, t2, k0, k1, w0)  CV3(k0, k1, w0, P_SUN)  DOT(vc, vx, vy, vz, k0, k1, w0) \
    add.f32 vc, vc, 4096.0;  mul.f32 vc, vc, 256.0;  max.f32 vc, vc, 0.0;  cvt.rzi.s32.f32 vq, vc; \
    mov.f32 sum, 0.0;  mov.f32 size, 0.125;  mov.u32 l, 0; \
  VLEVEL: mul.f32 k0, size, 250.0;  abs.f32 t0, va;  abs.f32 t1, vb;  max.f32 t0, t0, t1;  setp.gt.f32 p_, t0, k0;  @p_ bra VNEXT; \
    rcp.approx.f32 k0, size;  add.f32 fi, ea, va;  fma.rn.f32 fi, fi, k0, -0.5;  cvt.rmi.f32.f32 t0, fi;  cvt.rmi.s32.f32 i, fi;  sub.f32 fi, fi, t0; \
    add.f32 fj, eb, vb;  fma.rn.f32 fj, fj, k0, -0.5;  cvt.rmi.f32.f32 t0, fj;  cvt.rmi.s32.f32 j, fj;  sub.f32 fj, fj, t0;  mov.u32 c, 0; \
  VTAP: and.b32 x, c, 1;  shr.u32 y, c, 1;  setp.eq.u32 p_, x, 0;  sub.f32 w0, 1.0, fi;  selp.f32 w0, w0, fi, p_;  setp.eq.u32 p_, y, 0;  sub.f32 w1, 1.0, fj;  selp.f32 w1, w1, fj, p_;  mul.f32 w0, w0, w1; \
    add.u32 x, x, i;  and.b32 x, x, 511;  add.u32 y, y, j;  and.b32 y, y, 511;  mad.lo.u32 x, y, 512, x;  mad.lo.u32 x, l, 262144, x;  mad.wide.u32 a, x, 16, m; \
    ld.global.v4.u32 {q0, q1, q2, q3}, [a];  setp.eq.u32 p_, q0, 0;  @p_ bra VTAPPED; \
    sub.s32 y, 0x7fffffff, q2;  sub.s32 y, q1, y;  max.s32 y, y, 16;  cvt.rn.f32.s32 t1, y;  sub.s32 x, q1, vq;  cvt.rn.f32.s32 t0, x;  div.approx.f32 t0, t0, t1; \
    max.f32 t0, t0, 0.0;  min.f32 t0, t0, 1.0;  mov.b32 t1, q0;  mul.f32 t0, t0, t1;  fma.rn.f32 sum, t0, w0, sum; \
  VTAPPED: add.u32 c, c, 1;  setp.lt.u32 p_, c, 4;  @p_ bra VTAP; \
  VNEXT: mul.f32 size, size, 4.0;  add.u32 l, l, 1;  setp.lt.u32 p_, l, 3;  @p_ bra VLEVEL; \
    mul.f32 sum, sum, -1.442695;  ex2.approx.f32 T, sum; \
  VEND: }
// This file is built twice. The path tracer runs in OptiX; the image passes (IMAGE) trace no
// rays and run as plain CUDA kernels, which start faster and get registers of their own.
#ifdef IMAGE
#define ENTRY(name) .visible .entry name(.param .align 16 .b8 params[1536])
#define FROM ld.param
#define INDEX(px, py) { .reg .u32 a_, b_;  .reg .pred q_; \
    mov.u32 a_, %ctaid.x;  mov.u32 b_, %ntid.x;  mul.lo.u32 px, a_, b_;  mov.u32 a_, %tid.x;  add.u32 px, px, a_; \
    mov.u32 a_, %ctaid.y;  mov.u32 b_, %ntid.y;  mul.lo.u32 py, a_, b_;  mov.u32 a_, %tid.y;  add.u32 py, py, a_; \
    ld.param.u32 a_, [params+1520];  ld.param.u32 b_, [params+1524]; \
    setp.ge.u32 q_, px, a_;  setp.ge.or.u32 q_, py, b_, q_;  @q_ ret; }
#else
.const .align 16 .b8 params[1520];
#define ENTRY(name) .visible .entry __raygen__##name()
#define FROM ld.const
#define INDEX(px, py) call (px), _optix_get_launch_index_x, ();  call (py), _optix_get_launch_index_y, ();
#endif
#define CF(r, off) FROM.f32 r, [params+off];
#define CU(r, off) FROM.u32 r, [params+off];
#define CP(r, off) FROM.u64 r, [params+off];
#define CV3(x, y, z, off) { .reg .f32 pad_;  FROM.v4.f32 {x, y, z, pad_}, [params+off]; }
#define CV4(x, y, z, w, off) FROM.v4.f32 {x, y, z, w}, [params+off];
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

#define TRAVERSE(X, Y, Z, DX, DY, DZ, TMAX, FLAGS, MASK) TRAVERSE_IN(as, X, Y, Z, DX, DY, DZ, TMAX, FLAGS, MASK)
#define TRAVERSE_IN(scene, X, Y, Z, DX, DY, DZ, TMAX, FLAGS, MASK) { .reg .b32 g<32>; .reg .u32 zz, one, msk, flg; \
    .reg .f32 tmin, tmx, tim;  mov.u32 zz, 0;  mov.u32 one, 1;  mov.u32 msk, MASK; \
    mov.u32 flg, FLAGS;  mov.f32 tmin, 0.0;  mov.f32 tmx, TMAX;  mov.f32 tim, 0.0; \
    call (g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15, g16, \
      g17, g18, g19, g20, g21, g22, g23, g24, g25, g26, g27, g28, g29, g30, g31), _optix_hitobject_traverse, \
      (zz, scene, X, Y, Z, DX, DY, DZ, tmin, tmx, tim, msk, flg, zz, zz, zz, zz, \
       zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, \
       zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz); }
#ifdef MOVERS                                                 // again a kernel of its own, without movers 0.5 ms faster
#define MOVING(...) __VA_ARGS__
#else
#define MOVING(...)
#endif
#ifdef TEXTURES
#define TEXTURED(...) __VA_ARGS__
#else
#define TEXTURED(...)
#endif
#ifdef GLASS                                                  // bodies that bend light; the rest pays nothing for them
#define BENDING(...) __VA_ARGS__
#else
#define BENDING(...)
#endif
// What moves lies in the same scene behind a bit of the mask of its own (32; 16: only the eye sees it).
// `crowd` holds that bit for rays that may meet it
#ifdef MOVERS
#define CROWDED(M, MASK) .reg .u32 M;  mov.u32 M, MASK;  or.b32 M, M, crowd;
#else
#define CROWDED(M, MASK) .reg .u32 M;  mov.u32 M, MASK;
#endif
#define SHADOW(X, Y, Z, DX, DY, DZ, TMAX) { CROWDED(cm_, 1)  .reg .u32 h_;  TRAVERSE(X, Y, Z, DX, DY, DZ, TMAX, 13, cm_) \
      call (h_), _optix_hitobject_is_hit, ();  setp.eq.u32 vis, h_, 0; }
// the same towards the sun; STAINED: there is glass on the way. One ray where there is none
#define SUNSHADOW(STAINED) { CROWDED(cs_, 9)  .reg .u32 h_;  .reg .u64 a_;  .reg .pred q_;  TRAVERSE(ox, oy, oz, sx, sy, sz, 1e6, 13, cs_) \
      mov.u32 STAINED, 0;  call (h_), _optix_hitobject_is_hit, ();  setp.eq.u32 vis, h_, 0;  @vis bra BLOCKED_; \
      call (h_), _optix_hitobject_get_instance_idx, ();  CP(a_, P_INST)  mad.wide.u32 a_, h_, 80, a_;  ld.global.u32 h_, [a_+56];  and.b32 STAINED, h_, 8; \
      setp.eq.u32 q_, STAINED, 0;  @q_ bra BLOCKED_;  SHADOW(ox, oy, oz, sx, sy, sz, 1e6) \
    BLOCKED_: }
// unit normal <-> 2 x 8 bit octahedral (exact for axis directions); compare without decoding
#define OCT8(dst, x, y, z) { .reg .f32 s_, u_, v_, au, av;  .reg .u32 iu, iv;  .reg .pred q_; \
    abs.f32 s_, x;  abs.f32 u_, y;  add.f32 s_, s_, u_;  abs.f32 u_, z;  add.f32 s_, s_, u_;  rcp.approx.f32 s_, s_; \
    mul.f32 u_, x, s_;  mul.f32 v_, y, s_;  abs.f32 au, u_;  abs.f32 av, v_; \
    sub.f32 au, 1.0, au;  sub.f32 av, 1.0, av;  copysign.f32 av, u_, av;  copysign.f32 au, v_, au; \
    setp.lt.f32 q_, z, -1e-4;  selp.f32 u_, av, u_, q_;  selp.f32 v_, au, v_, q_; \
    fma.rn.f32 u_, u_, 127.0, 127.5;  fma.rn.f32 v_, v_, 127.0, 127.5; \
    cvt.rmi.u32.f32 iu, u_;  cvt.rmi.u32.f32 iv, v_;  shl.b32 iv, iv, 8;  or.b32 dst, iu, iv; }
#define OCT16(dst, x, y, z) { .reg .f32 s_, u_, v_, au, av;  .reg .s32 iu, iv;  .reg .pred q_; \
    abs.f32 s_, x;  abs.f32 u_, y;  add.f32 s_, s_, u_;  abs.f32 u_, z;  add.f32 s_, s_, u_;  rcp.approx.f32 s_, s_; \
    mul.f32 u_, x, s_;  mul.f32 v_, y, s_;  abs.f32 au, u_;  abs.f32 av, v_; \
    sub.f32 au, 1.0, au;  sub.f32 av, 1.0, av;  copysign.f32 av, u_, av;  copysign.f32 au, v_, au; \
    setp.lt.f32 q_, z, 0.0;  selp.f32 u_, av, u_, q_;  selp.f32 v_, au, v_, q_; \
    mul.f32 u_, u_, 32767.0;  mul.f32 v_, v_, 32767.0;  cvt.rni.s32.f32 iu, u_;  cvt.rni.s32.f32 iv, v_; \
    and.b32 iu, iu, 0xffff;  shl.b32 iv, iv, 16;  or.b32 dst, iu, iv; }
#define OCTFOLD(x, y, z) { .reg .f32 au, av;  .reg .pred q_;  abs.f32 au, x;  abs.f32 av, y; \
    sub.f32 z, 1.0, au;  sub.f32 z, z, av;  sub.f32 au, 1.0, au;  sub.f32 av, 1.0, av; \
    copysign.f32 av, x, av;  copysign.f32 au, y, au;  setp.lt.f32 q_, z, -1e-4; \
    selp.f32 x, av, x, q_;  selp.f32 y, au, y, q_;  NORMALIZE(x, y, z) }
#define UNOCT8(x, y, z, src) { .reg .u32 iu;  bfe.u32 iu, src, 0, 8;  cvt.rn.f32.u32 x, iu;  bfe.u32 iu, src, 8, 8; \
    cvt.rn.f32.u32 y, iu;  fma.rn.f32 x, x, 0.00787402, -1.0;  fma.rn.f32 y, y, 0.00787402, -1.0;  OCTFOLD(x, y, z) }
#define UNOCT16(x, y, z, src) { .reg .s32 iu;  shl.b32 iu, src, 16;  shr.s32 iu, iu, 16;  cvt.rn.f32.s32 x, iu; \
    mov.b32 iu, src;  shr.s32 iu, iu, 16;  cvt.rn.f32.s32 y, iu; \
    mul.f32 x, x, 3.05185095e-5;  mul.f32 y, y, 3.05185095e-5;  OCTFOLD(x, y, z) }
#define UNOCT12(x, y, z, src) { .reg .s32 iu;  shl.b32 iu, src, 20;  shr.s32 iu, iu, 20;  cvt.rn.f32.s32 x, iu; \
    shl.b32 iu, src, 8;  shr.s32 iu, iu, 20;  cvt.rn.f32.s32 y, iu; \
    mul.f32 x, x, 4.88519785e-4;  mul.f32 y, y, 4.88519785e-4;  OCTFOLD(x, y, z) }
// distance of two packed normals; a: value in bits 0-15, b: value in bits 16-31
#define NDIFF(d, a, b) { .reg .s32 x_, y_;  .reg .u32 t_, e_;  bfe.u32 t_, b, 16, 8;  mov.b32 x_, t_;  bfe.u32 t_, a, 0, 8; \
    mov.b32 y_, t_;  sub.s32 x_, x_, y_;  abs.s32 x_, x_;  mov.b32 e_, x_;  bfe.u32 t_, b, 24, 8;  mov.b32 x_, t_; \
    bfe.u32 t_, a, 8, 8;  mov.b32 y_, t_;  sub.s32 x_, x_, y_;  abs.s32 x_, x_;  mov.b32 t_, x_;  add.u32 d, e_, t_; }

// normal of a transformed instance: cofactor matrix
#define COFACTOR(nx, ny, nz) { .reg .f32 u0, u1, u2, t0, t1, t2; \
      CROSS(u0, u1, u2, b0, b1, b2, c0, c1, c2)  DOT(t0, u0, u1, u2, nx, ny, nz) \
      CROSS(u0, u1, u2, c0, c1, c2, a0, a1, a2)  DOT(t1, u0, u1, u2, nx, ny, nz) \
      CROSS(u0, u1, u2, a0, a1, a2, b0, b1, b2)  DOT(t2, u0, u1, u2, nx, ny, nz) \
      mov.f32 nx, t0;  mov.f32 ny, t1;  mov.f32 nz, t2;  NORMALIZE(nx, ny, nz) }
// A body that sways with the wind (kernel `sway`): (swx, swz) is how far this point of it is off its place. Its material
// and texture are those of the place, light and shadow fall where it is
#define SWAYED { .reg .f32 m_, r_, y_;  call (ii), _optix_hitobject_get_instance_idx, ();  CP(a_, P_INST)  mad.wide.u32 a_, ii, 80, a_; \
    ld.global.f32 y_, [a_+28];  sub.f32 y_, oy, y_; \
    ld.global.f32 m_, [a_+12];  cvt.rni.f32.f32 r_, m_;  sub.f32 swx, m_, r_;  ld.global.f32 m_, [a_+4];  fma.rn.f32 swx, m_, y_, swx; \
    ld.global.f32 m_, [a_+44];  cvt.rni.f32.f32 r_, m_;  sub.f32 swz, m_, r_;  ld.global.f32 m_, [a_+36];  fma.rn.f32 swz, m_, y_, swz; }
// One hit path for every geometry. Per triangle: normal (24 bits), material (16), smooth normals (24).
// Material 0 = ask the DAG; the upper bits then number the cell (or, with bit 23, section). Leaves the true normal in n and the smooth one in s_n; both
// face the ray. MASK 1: everything but water, 3: all.
// under water: solid ground, and glass
#ifdef GLASS
#define UNDER 9
#else
#define UNDER 1
#endif
#define SEEK(MASK) SEEK_TO(MASK, 1e6)
#define SEEK_TO(MASK, FAR) { CROWDED(cm_, MASK)  TRAVERSE(ox, oy, oz, dx, dy, dz, FAR, 1, cm_) }
#define CLOSEST(MASK) SEEK(MASK)  SURFACE
// what the last ray has hit
#define SURFACE { .reg .u32 h_, pr, ii, on, sg_, sm, o0, o1, o2, b0_, b1_;  .reg .u64 a_;  .reg .f32 dc, sn;  .reg .pred q_; \
    mov.u32 mover, 0;  MOVING(.reg .u32 sw_;  mov.u32 limp, 0;  mov.u32 sw_, 0;  mov.f32 swx, 0.0;  mov.f32 swz, 0.0;)  mov.u32 pr, 0;  mov.u32 ii, 0;  mov.u32 b0_, 0;  mov.u32 b1_, 0;  BENDING(.reg .u32 a_l;  mov.u32 coarse, 0;) \
    call (h_), _optix_hitobject_is_hit, ();  setp.ne.u32 hit, h_, 0;  @!hit bra CLEND; \
    call (th), _optix_hitobject_get_ray_tmax, (); \
    call (ii), _optix_hitobject_get_hitkind, ();  setp.gt.u32 q_, ii, 127;  @q_ bra MESH; \
    /* the field: its own program found face and material already */ \
    { .reg .u32 zero_, one_;  mov.u32 zero_, 0;  mov.u32 one_, 1; \
      call (b0_), _optix_hitobject_get_attribute, (zero_);  call (b1_), _optix_hitobject_get_attribute, (one_); \
      and.b32 trimat, b1_, 0xfff;  shr.u32 num, b1_, 12; \
      setp.eq.u32 q_, b0_, 0;  selp.f32 nx, 1.0, 0.0, q_;  setp.eq.u32 q_, b0_, 1;  selp.f32 ny, 1.0, 0.0, q_;  setp.eq.u32 q_, b0_, 2;  selp.f32 nz, 1.0, 0.0, q_; \
      setp.le.u32 q_, b0_, 2;  @q_ bra STRAIGHTFACE; \
      { .reg .s32 iu;  shl.b32 iu, b0_, 17;  shr.s32 iu, iu, 17;  cvt.rn.f32.s32 nx, iu;  shl.b32 iu, b0_, 2;  shr.s32 iu, iu, 17;  cvt.rn.f32.s32 ny, iu; \
        mul.f32 nx, nx, 6.10388817e-5;  mul.f32 ny, ny, 6.10388817e-5;  OCTFOLD(nx, ny, nz) } \
    STRAIGHTFACE: \
      mov.f32 snx, nx;  mov.f32 sny, ny;  mov.f32 snz, nz;  BENDING(mov.u32 coarse, 1;)  bra NOROT; } \
  MESH: \
    call (pr), _optix_hitobject_get_primitive_idx, (); \
    call (ii), _optix_hitobject_get_instance_id, (); \
    MOVING({ .reg .u32 n_, zero_, one_;  call (n_), _optix_hitobject_get_instance_idx, ();  CU(zero_, P_MINST)  setp.lt.u32 q_, n_, zero_;  @q_ bra RESTING; \
      sub.u32 mover, n_, zero_;  add.u32 mover, mover, 1;  mov.u32 mprim, pr;  mov.u32 zero_, 0;  mov.u32 one_, 1; \
      call (b0_), _optix_hitobject_get_attribute, (zero_);  call (b1_), _optix_hitobject_get_attribute, (one_);  mov.b32 mvu, b0_;  mov.b32 mvv, b1_; \
    RESTING: }) \
    add.u32 pr, pr, ii;  CP(a_, P_ATTR)  mad.wide.u32 a_, pr, 8, a_;  ld.global.v2.u32 {on, sm}, [a_]; \
    MOVING(and.b32 sw_, sm, 64;  or.b32 limp, sw_, mover;)  and.b32 sg_, sm, 32;  and.b32 trimat, sm, 31;  shl.b32 trimat, trimat, 8;  shr.u32 o0, on, 24;  or.b32 trimat, trimat, o0;  and.b32 on, on, 0xffffff;  shr.u32 sm, sm, 8;  mov.u32 num, sm; \
    { .reg .f32 px, py, pz, pr_, qx_, qy_, qz_, qr_; \
      .reg .f32 a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, i0, i1, i2, det, vx_, vy_, vz_, l2, al, k_, h_l;  .reg .u32 in_; \
    setp.eq.u32 q_, on, 0x800800;  @q_ bra BALL;  setp.eq.u32 q_, on, 0x800801;  @q_ bra TUBE; \
    UNOCT12(nx, ny, nz, on)  bra NORMAL1; \
    /* sphere or swept sphere: normal from the nearest point of the axis, in object space */ \
  BALL: \
      call (px, py, pz, pr_), _optix_hitobject_get_sphere_data, (); \
      mov.f32 qx_, px;  mov.f32 qy_, py;  mov.f32 qz_, pz;  mov.f32 qr_, pr_;  bra ROUND; \
  TUBE: \
      call (px, py, pz, pr_, qx_, qy_, qz_, qr_), _optix_hitobject_get_linear_curve_vertex_data, (); \
  ROUND: \
      call (in_), _optix_hitobject_get_instance_idx, ();  CP(a_, P_INST)  mad.wide.u32 a_, in_, 80, a_; \
      ld.global.v4.f32 {a0, a1, a2, a3}, [a_];  ld.global.v4.f32 {b0, b1, b2, b3}, [a_+16];  ld.global.v4.f32 {c0, c1, c2, c3}, [a_+32]; \
      sub.f32 a3, ox, a3;  fma.rn.f32 a3, dx, th, a3;  sub.f32 b3, oy, b3;  fma.rn.f32 b3, dy, th, b3;  sub.f32 c3, oz, c3;  fma.rn.f32 c3, dz, th, c3; \
      CROSS(i0, i1, i2, b0, b1, b2, c0, c1, c2)  DOT(det, a0, a1, a2, i0, i1, i2)  rcp.approx.f32 det, det; \
      mul.f32 vx_, i0, a3;  mul.f32 vy_, i1, a3;  mul.f32 vz_, i2, a3; \
      CROSS(i0, i1, i2, c0, c1, c2, a0, a1, a2)  fma.rn.f32 vx_, i0, b3, vx_;  fma.rn.f32 vy_, i1, b3, vy_;  fma.rn.f32 vz_, i2, b3, vz_; \
      CROSS(i0, i1, i2, a0, a1, a2, b0, b1, b2)  fma.rn.f32 vx_, i0, c3, vx_;  fma.rn.f32 vy_, i1, c3, vy_;  fma.rn.f32 vz_, i2, c3, vz_; \
      neg.f32 px, px;  neg.f32 py, py;  neg.f32 pz, pz; \
      fma.rn.f32 nx, vx_, det, px;  fma.rn.f32 ny, vy_, det, py;  fma.rn.f32 nz, vz_, det, pz; \
      add.f32 qx_, qx_, px;  add.f32 qy_, qy_, py;  add.f32 qz_, qz_, pz;  sub.f32 qr_, qr_, pr_; \
      /* touching sphere: foot of the point, shifted along the axis by the taper */ \
      DOT(l2, qx_, qy_, qz_, qx_, qy_, qz_)  setp.eq.f32 q_, l2, 0.0;  @q_ bra NORMAL0; \
      rcp.approx.f32 l2, l2;  DOT(al, nx, ny, nz, qx_, qy_, qz_)  mul.f32 al, al, l2; \
      mul.f32 k_, al, qx_;  sub.f32 i0, nx, k_;  mul.f32 k_, al, qy_;  sub.f32 i1, ny, k_;  mul.f32 k_, al, qz_;  sub.f32 i2, nz, k_; \
      DOT(h_l, i0, i1, i2, i0, i1, i2)  mul.f32 h_l, h_l, l2;  sqrt.approx.f32 h_l, h_l; \
      mul.f32 k_, qr_, qr_;  mul.f32 k_, k_, l2;  sub.f32 k_, 1.0, k_;  max.f32 k_, k_, 1e-6;  rsqrt.approx.f32 k_, k_; \
      mul.f32 k_, k_, h_l;  mul.f32 k_, k_, qr_;  sqrt.approx.f32 h_l, l2;  fma.rn.f32 al, k_, h_l, al; \
      max.f32 al, al, 0.0;  min.f32 al, al, 1.0;  neg.f32 al, al; \
      fma.rn.f32 nx, qx_, al, nx;  fma.rn.f32 ny, qy_, al, ny;  fma.rn.f32 nz, qz_, al, nz; \
  NORMAL0: NORMALIZE(nx, ny, nz) \
  NORMAL1: } \
    mov.f32 snx, nx;  mov.f32 sny, ny;  mov.f32 snz, nz; \
    setp.eq.u32 q_, sm, 0;  setp.eq.or.u32 q_, trimat, 0, q_;  setp.gt.or.u32 q_, trimat, 4095, q_;  @q_ bra FLAT; \
    { .reg .f32 bu, bv, bw, x_, y_, z_;  .reg .u32 zero_, one_;  mov.u32 zero_, 0;  mov.u32 one_, 1; \
      call (b0_), _optix_hitobject_get_attribute, (zero_);  call (b1_), _optix_hitobject_get_attribute, (one_); \
      mov.b32 bu, b0_;  mov.b32 bv, b1_;  sub.f32 bw, 1.0, bu;  sub.f32 bw, bw, bv; \
      CP(a_, P_SMOOTH)  mad.wide.u32 a_, sm, 12, a_;  ld.global.u32 o0, [a_+-12];  ld.global.u32 o1, [a_+-8];  ld.global.u32 o2, [a_+-4]; \
      UNOCT16(x_, y_, z_, o0)  mul.f32 snx, x_, bw;  mul.f32 sny, y_, bw;  mul.f32 snz, z_, bw; \
      UNOCT16(x_, y_, z_, o1)  fma.rn.f32 snx, x_, bu, snx;  fma.rn.f32 sny, y_, bu, sny;  fma.rn.f32 snz, z_, bu, snz; \
      UNOCT16(x_, y_, z_, o2)  fma.rn.f32 snx, x_, bv, snx;  fma.rn.f32 sny, y_, bv, sny;  fma.rn.f32 snz, z_, bv, snz; \
      NORMALIZE(snx, sny, snz) } \
  FLAT: \
    setp.eq.u32 q_, sg_, 0;  @q_ bra NOROT; \
    { .reg .f32 a0, a1, a2, a3, b0, b1, b2, c0, c1, c2; \
      call (ii), _optix_hitobject_get_instance_idx, ();  CP(a_, P_INST) \
      mad.wide.u32 a_, ii, 80, a_; \
      ld.global.v4.f32 {a0, a1, a2, a3}, [a_];  ld.global.v4.f32 {b0, b1, b2, a3}, [a_+16];  ld.global.v4.f32 {c0, c1, c2, a3}, [a_+32]; \
      COFACTOR(nx, ny, nz)  COFACTOR(snx, sny, snz) } \
  NOROT: \
    DOT(dc, dx, dy, dz, nx, ny, nz)  setp.gt.f32 q_, dc, 0.0;  selp.f32 sn, -1.0, 1.0, q_;  BENDING(selp.b32 leaves, 1, 0, q_;  sub.u32 a_l, 1, coarse;  and.b32 leaves, leaves, a_l;) /* the field knows no inside */ \
    mul.f32 nx, nx, sn;  mul.f32 ny, ny, sn;  mul.f32 nz, nz, sn; \
    DOT(dc, nx, ny, nz, snx, sny, snz)  setp.lt.f32 q_, dc, 0.0;  selp.f32 sn, -1.0, 1.0, q_; \
    mul.f32 snx, snx, sn;  mul.f32 sny, sny, sn;  mul.f32 snz, snz, sn; \
    fma.rn.f32 ox, dx, th, ox;  fma.rn.f32 oy, dy, th, oy;  fma.rn.f32 oz, dz, th, oz; \
    MOVING(setp.eq.u32 q_, sw_, 0;  @q_ bra CLEND;  SWAYED) \
  CLEND: }

// HashDAG descent at the voxel just below the surface -> palette colour (ar, ag, ab, aw)
#define VOXAXIS(v, o, n) { .reg .f32 t_;  fma.rn.f32 t_, n, -0.01, o;  mul.f32 t_, t_, 16.0;  cvt.rmi.s32.f32 v, t_; }
// On an edge the position may round into the empty voxel next to it: then try the
// voxels across every border closer than 0.02 voxels.
#define ACROSS(v, b, o, n, bit) { .reg .f32 t_, f_;  .reg .u32 c_, m_;  .reg .pred q_; \
    fma.rn.f32 t_, n, -0.01, o;  mul.f32 t_, t_, 16.0;  cvt.rmi.f32.f32 f_, t_;  sub.f32 f_, t_, f_;  mov.u32 c_, b; \
    setp.lt.f32 q_, f_, 0.02;  @q_ sub.u32 c_, b, 1;  setp.gt.f32 q_, f_, 0.98;  @q_ add.u32 c_, b, 1; \
    and.b32 m_, att, bit;  setp.ne.u32 q_, m_, 0;  selp.b32 v, c_, b, q_; }
#define MATERIAL { .reg .u32 vx, vy, vz, bx, by, bz, att, s, ix, t, cnt, ptr;  .reg .u64 pool, a, mask, bit, bel;  .reg .pred q; \
    MOVING(.reg .f32 ox_, oz_;  mov.f32 ox_, ox;  mov.f32 oz_, oz;  sub.f32 ox, ox, swx;  sub.f32 oz, oz, swz;) \
    VOXAXIS(vx, ox, nx)  VOXAXIS(vy, oy, ny)  VOXAXIS(vz, oz, nz) \
    mov.u32 mat, trimat;  setp.gt.u32 q, trimat, 4095;  @!q bra DAGN; \
    /* the triangle carries its colour itself, square root coded */ \
    mov.u32 mat, 0;  mov.f32 aw, 0.0;  and.b32 t, trimat, 4095;  setp.eq.u32 q, t, 0;  @q bra GLOWLESS;  CP(a, P_PAL)  mad.wide.u32 a, t, 16, a;  ld.global.f32 aw, [a+12];  max.f32 aw, aw, 0.0;  GLOWLESS: bfe.u32 t, num, 0, 8;  cvt.rn.f32.u32 ar, t;  bfe.u32 t, num, 8, 8;  cvt.rn.f32.u32 ag, t;  bfe.u32 t, num, 16, 8;  cvt.rn.f32.u32 ab, t; \
    mul.f32 ar, ar, ar;  mul.f32 ar, ar, 1.5378701e-5;  mul.f32 ag, ag, ag;  mul.f32 ag, ag, 1.5378701e-5;  mul.f32 ab, ab, ab;  mul.f32 ab, ab, 1.5378701e-5;  bra DAGF; \
  DAGN: setp.ne.u32 q, trimat, 0;  @q bra DAGE; \
    CP(pool, P_POOL)  mov.u32 bx, vx;  mov.u32 by, vy;  mov.u32 bz, vz;  mov.u32 att, 0; \
    /* start at the node of the cell that was hit, not at the root */ \
    and.b32 s, num, 0x7fffff;  CP(a, P_NODES)  mad.wide.u32 a, s, 4, a;  ld.global.u32 ptr, [a]; \
    shr.u32 s, num, 23;  mad.lo.u32 s, s, 4, 2;  bra DAGL; \
  DAGS: CU(ptr, P_ROOT)  mov.u32 s, 12; \
  DAGL: bfe.u32 ix, vx, s, 2;  bfe.u32 t, vy, s, 2;  shl.b32 t, t, 2;  or.b32 ix, ix, t; \
    bfe.u32 t, vz, s, 2;  shl.b32 t, t, 4;  or.b32 ix, ix, t; \
    mad.wide.u32 a, ptr, 4, pool;  ld.global.u64 mask, [a]; \
    mov.u64 bit, 1;  shl.b64 bit, bit, ix;  and.b64 bel, mask, bit;  setp.eq.u64 q, bel, 0;  @q bra DAGR; \
    sub.u64 bit, bit, 1;  and.b64 bel, mask, bit;  popc.b64 cnt, bel; \
    mad.wide.u32 a, cnt, 4, a;  ld.global.u32 ptr, [a+8]; \
    sub.u32 s, s, 2;  setp.ne.u32 q, s, 0;  @q bra DAGL; \
    and.b32 ix, vx, 3;  bfi.b32 ix, vy, ix, 2, 2;  bfi.b32 ix, vz, ix, 4, 2; \
    mad.wide.u32 a, ptr, 4, pool;  mad.wide.u32 a, ix, 2, a;  ld.global.u16 mat, [a]; \
    setp.ne.u32 q, mat, 0;  @q bra DAGE; \
  DAGR: add.u32 att, att, 1;  setp.gt.u32 q, att, 7;  @q bra DAGE; \
    ACROSS(vx, bx, ox, nx, 1)  ACROSS(vy, by, oy, ny, 2)  ACROSS(vz, bz, oz, nz, 4)  bra DAGS; \
  DAGE: CP(a, P_PAL)  mad.wide.u32 a, mat, 16, a;  ld.global.v4.f32 {ar, ag, ab, aw}, [a]; \
  DAGF: MOVING(mov.f32 ox, ox_;  mov.f32 oz, oz_;) }

// step off the surface and switch to the smooth normal
// (further, where coordinates are large and rounded)
#define LIFT { .reg .f32 e_, f_;  abs.f32 e_, ox;  abs.f32 f_, oz;  max.f32 e_, e_, f_;  fma.rn.f32 e_, e_, 3e-7, 1e-3; \
    fma.rn.f32 ox, nx, e_, ox;  fma.rn.f32 oy, ny, e_, oy;  fma.rn.f32 oz, nz, e_, oz; } \
    mov.f32 nx, snx;  mov.f32 ny, sny;  mov.f32 nz, snz;

// environment: octahedral map, up = centre; w = how much of the sun disc shines through
#define ENV(r, g, b, w, X, Y, Z, PTR, SIZE) { .reg .f32 s_, u_, v_, au, av, fx, fy, N, c0, c1, c2, c3, k0, k1, k2, k3; \
    .reg .u32 n_, m_, iu, iv, ju, jv, q0, q1;  .reg .u64 a_, e_;  .reg .pred q_; \
    abs.f32 s_, X;  abs.f32 u_, Y;  add.f32 s_, s_, u_;  abs.f32 u_, Z;  add.f32 s_, s_, u_;  rcp.approx.f32 s_, s_; \
    mul.f32 u_, X, s_;  mul.f32 v_, Z, s_;  abs.f32 au, u_;  abs.f32 av, v_; \
    sub.f32 au, 1.0, au;  sub.f32 av, 1.0, av;  copysign.f32 av, u_, av;  copysign.f32 au, v_, au; \
    setp.lt.f32 q_, Y, 0.0;  selp.f32 u_, av, u_, q_;  selp.f32 v_, au, v_, q_; \
    CU(n_, SIZE)  CP(a_, PTR)  cvt.rn.f32.u32 N, n_;  mul.f32 N, N, 0.5;  sub.u32 m_, n_, 1; \
    add.f32 u_, u_, 1.0;  add.f32 v_, v_, 1.0;  fma.rn.f32 u_, u_, N, -0.5;  fma.rn.f32 v_, v_, N, -0.5; \
    max.f32 u_, u_, 0.0;  max.f32 v_, v_, 0.0;  cvt.rmi.u32.f32 iu, u_;  cvt.rmi.u32.f32 iv, v_; \
    cvt.rn.f32.u32 fx, iu;  sub.f32 fx, u_, fx;  cvt.rn.f32.u32 fy, iv;  sub.f32 fy, v_, fy; \
    min.u32 iu, iu, m_;  min.u32 iv, iv, m_;  add.u32 ju, iu, 1;  min.u32 ju, ju, m_;  add.u32 jv, iv, 1;  min.u32 jv, jv, m_; \
    sub.f32 k0, 1.0, fx;  sub.f32 k2, 1.0, fy;  mul.f32 k1, fx, k2;  mul.f32 k3, fx, fy;  mul.f32 fx, k0, fy;  mul.f32 k0, k0, k2; \
    mov.f32 r, 0.0;  mov.f32 g, 0.0;  mov.f32 b, 0.0;  mov.f32 w, 0.0; \
    ENVTAP(r, g, b, w, iu, iv, k0)  ENVTAP(r, g, b, w, ju, iv, k1)  ENVTAP(r, g, b, w, iu, jv, fx)  ENVTAP(r, g, b, w, ju, jv, k3) }
#define ENVTAP(r, g, b, w, I, J, k) mad.lo.u32 q0, J, n_, I;  mad.wide.u32 e_, q0, 8, a_;  ld.global.v2.u32 {q0, q1}, [e_]; \
    UNHALF2(c0, c1, q0)  UNHALF2(c2, c3, q1) \
    fma.rn.f32 r, c0, k, r;  fma.rn.f32 g, c1, k, g;  fma.rn.f32 b, c2, k, b;  fma.rn.f32 w, c3, k, w;
#define SKYMAP(r, g, b, w, X, Y, Z) ENV(r, g, b, w, X, Y, Z, P_SKY, P_SKYN)
// Which geometry scattered light asks. Well inside the part of the field that is there as triangles
// (4) the rest is so far away that BEYOND will do; towards its border more and more rays ask it, too.
#define NEARBY(m) { .reg .f32 a_, b_, c_, d_;  .reg .pred q_; \
    FROM.f32 a_, [params+P_U+12];  FROM.f32 b_, [params+P_V+12];  sub.f32 d_, b_, a_;  sub.f32 a_, ox, a_;  sub.f32 b_, b_, ox;  min.f32 c_, a_, b_; \
    FROM.f32 a_, [params+P_W+12];  FROM.f32 b_, [params+P_SUN+12];  sub.f32 a_, oz, a_;  sub.f32 b_, b_, oz;  min.f32 c_, c_, a_;  min.f32 c_, c_, b_; \
    RND(a_)  fma.rn.f32 a_, a_, 0.125, 0.125;  mul.f32 d_, d_, a_;  setp.gt.f32 q_, c_, d_;  setp.gt.and.f32 q_, d_, 0.0, q_;  selp.b32 m, 4, 1, q_; }
// what such a ray finds: above the horizon the sky, below it ground of common brightness, a good half of it in the sun
#define BEYOND(r, g, b, m) { .reg .f32 down_, lit_;  .reg .pred under_;  setp.eq.u32 under_, m, 4;  setp.lt.and.f32 under_, dy, 0.0, under_;  mov.f32 down_, dy;  @under_ mov.f32 down_, 0.0; \
    SKYLOW(r, g, b, dx, down_, dz)  @!under_ bra KNOWN_;  SKYLOW(r, g, b, 0.0, 1.0, 0.0)  max.f32 lit_, sy, 0.0;  mul.f32 lit_, lit_, 0.6; \
    fma.rn.f32 r, lit_, scr, r;  fma.rn.f32 g, lit_, scg, g;  fma.rn.f32 b, lit_, scb, b;  mul.f32 r, r, 0.15;  mul.f32 g, g, 0.16;  mul.f32 b, b, 0.10; \
  KNOWN_: }
#define SKYLOW(r, g, b, X, Y, Z) { .reg .f32 w_;  ENV(r, g, b, w_, X, Y, Z, P_SKYLO, P_SKYLON) }

// transmittance of height fog over distance t from the eye along (X, Y, Z). Air scatters blue
// more than red, so what is far turns blue
#define FOG(TR, TG, TB, t, Y) { .reg .f32 k_, h_, y_, z_, a_, b_, e_;  .reg .pred q_;  CV4(k_, h_, y_, z_, P_FOG) \
    FROM.f32 a_, [params+P_EYE+4];  sub.f32 a_, a_, y_;  max.f32 a_, a_, 0.0;  mul.f32 a_, a_, h_;  neg.f32 a_, a_;  ex2.approx.f32 a_, a_; \
    mul.f32 b_, Y, t;  mul.f32 b_, b_, h_;  max.f32 b_, b_, -8.0; \
    abs.f32 e_, b_;  setp.lt.f32 q_, e_, 1e-3;  selp.f32 b_, 1e-3, b_, q_; \
    neg.f32 e_, b_;  ex2.approx.f32 e_, e_;  sub.f32 e_, 1.0, e_;  rcp.approx.f32 b_, b_;  mul.f32 e_, e_, b_; \
    mul.f32 e_, e_, a_;  mul.f32 e_, e_, k_;  mul.f32 e_, e_, t;  neg.f32 e_, e_; \
    ex2.approx.f32 TG, e_;  mul.f32 k_, e_, 0.62;  ex2.approx.f32 TR, k_;  mul.f32 k_, e_, 1.75;  ex2.approx.f32 TB, k_; }

// two blue noise values, another pair per slot, golden-ratio sequence over time
#define BLUE(a, b, slot) { .reg .u32 i_, j_;  .reg .u64 a_;  .reg .f32 f_, t_; \
    add.u32 i_, px, slot*23;  and.b32 i_, i_, 63;  add.u32 j_, py, slot*41;  and.b32 j_, j_, 63;  mad.lo.u32 i_, j_, 64, i_; \
    CP(a_, P_NOISE)  mad.wide.u32 a_, i_, 8, a_;  ld.global.v2.f32 {a, b}, [a_]; \
    CU(i_, P_FRAME)  and.b32 i_, i_, 1023;  cvt.rn.f32.u32 f_, i_; \
    fma.rn.f32 a, f_, 0.75487767, a;  cvt.rmi.f32.f32 t_, a;  sub.f32 a, a, t_; \
    fma.rn.f32 b, f_, 0.56984029, b;  cvt.rmi.f32.f32 t_, b;  sub.f32 b, b, t_; }
// cosine-weighted direction around n from two random numbers
#define COSDIR(a, b) { .reg .f32 z_, r_, c_, s_; \
    fma.rn.f32 z_, a, -2.0, 1.0;  mul.f32 s_, b, 6.2831853; \
    mul.f32 r_, z_, z_;  sub.f32 r_, 1.0, r_;  max.f32 r_, r_, 0.0;  sqrt.approx.f32 r_, r_; \
    cos.approx.f32 c_, s_;  sin.approx.f32 s_, s_; \
    fma.rn.f32 dx, c_, r_, nx;  fma.rn.f32 dy, s_, r_, ny;  add.f32 dz, z_, nz; \
    fma.rn.f32 dx, nx, 1e-3, dx;  fma.rn.f32 dy, ny, 1e-3, dy;  fma.rn.f32 dz, nz, 1e-3, dz;  NORMALIZE(dx, dy, dz) }

// ---- light cache. Entry: check word | rg | b, share of sun | count (16) + last frame (16)
// The sun is kept as visibility, so its direction can change without waiting.
// Races lose an update now and then; entries are written in one 16-byte store.
#define CACHEFIND(SLOT, CK, FOUND, CNT, r, g, b, v) { .reg .u32 cx, cy, cz, e_, h_, w0_, w1_, w2_, w3_, fr, m_, i_, age;  .reg .f32 x_, y_, z_, k_; \
    .reg .u64 a_, c_, best;  .reg .pred q_, f_; \
    CV3(x_, y_, z_, P_EYE)  sub.f32 x_, ox, x_;  sub.f32 y_, oy, y_;  sub.f32 z_, oz, z_;  DOT(k_, x_, y_, z_, x_, y_, z_) \
    mul.f32 k_, k_, 0.0069444;  max.f32 k_, k_, 1.0;  lg2.approx.f32 k_, k_;  mul.f32 k_, k_, 0.5;  cvt.rmi.u32.f32 e_, k_;  min.u32 e_, e_, 11; \
    cvt.rn.f32.u32 k_, e_;  sub.f32 k_, 3.0, k_;  ex2.approx.f32 k_, k_;  cvt.rni.f32.f32 x_, k_;  setp.ge.f32 q_, k_, 0.9;  selp.f32 k_, x_, k_, q_; \
    mul.f32 x_, ox, k_;  cvt.rmi.s32.f32 cx, x_;  mul.f32 x_, oy, k_;  cvt.rmi.s32.f32 cy, x_;  mul.f32 x_, oz, k_;  cvt.rmi.s32.f32 cz, x_; \
    CU(w1_, P_MOVED)  sub.u32 w2_, 13, e_;  bfe.s32 w3_, w1_, 0, 16;  shl.b32 w3_, w3_, w2_;  add.u32 cx, cx, w3_;  bfe.s32 w3_, w1_, 16, 16;  shl.b32 w3_, w3_, w2_;  add.u32 cz, cz, w3_; \
    abs.f32 x_, nx;  abs.f32 y_, ny;  abs.f32 z_, nz;  shl.b32 e_, e_, 3; \
    max.f32 k_, x_, y_;  max.f32 k_, k_, z_; \
    setp.eq.f32 q_, k_, x_;  mov.f32 x_, nz;  mov.u32 h_, 4;  setp.eq.f32 f_, k_, y_;  selp.f32 x_, ny, x_, f_;  selp.b32 h_, 2, h_, f_; \
    selp.f32 x_, nx, x_, q_;  selp.b32 h_, 0, h_, q_;  setp.lt.f32 q_, x_, 0.0;  @q_ add.u32 h_, h_, 1;  or.b32 e_, e_, h_; \
    mul.lo.u32 h_, cx, 73856093;  mul.lo.u32 w0_, cy, 19349663;  xor.b32 h_, h_, w0_;  mul.lo.u32 w0_, cz, 83492791;  xor.b32 h_, h_, w0_; \
    mul.lo.u32 w0_, e_, 0x9E3779B1;  xor.b32 h_, h_, w0_;  shr.u32 w0_, h_, 15;  xor.b32 h_, h_, w0_;  mul.lo.u32 h_, h_, 0x85ebca6b;  shr.u32 w0_, h_, 13;  xor.b32 h_, h_, w0_; \
    mul.lo.u32 CK, cx, 0x8da6b343;  mad.lo.u32 CK, cy, 0xd8163841, CK;  mad.lo.u32 CK, cz, 0xcb1ab31f, CK;  mad.lo.u32 CK, e_, 0x165667b1, CK; \
    shr.u32 w0_, CK, 16;  xor.b32 CK, CK, w0_;  or.b32 CK, CK, 1; \
    CP(c_, P_CACHE)  CU(m_, P_CMASK)  CU(fr, P_FRAME)  and.b32 fr, fr, 0xffff; \
    mov.u32 i_, 0;  mov.u32 e_, 0;  mov.u32 CNT, 0;  mov.f32 r, 0.0;  mov.f32 g, 0.0;  mov.f32 b, 0.0;  mov.f32 v, 0.0;  mov.u64 best, c_; \
  CFL: add.u32 cx, h_, i_;  and.b32 cx, cx, m_;  mad.wide.u32 a_, cx, 16, c_;  ld.global.v4.u32 {w0_, w1_, w2_, w3_}, [a_]; \
    setp.eq.u32 FOUND, w0_, CK;  @FOUND bra CFHIT; \
    and.b32 age, w3_, 0xffff;  sub.u32 age, fr, age;  and.b32 age, age, 0xffff;  add.u32 age, age, 1; \
    setp.eq.u32 q_, w0_, 0;  selp.b32 age, 0x20000, age, q_; \
    setp.gt.u32 q_, age, e_;  selp.b32 e_, age, e_, q_;  selp.b64 best, a_, best, q_; /* empty or oldest */ \
    add.u32 i_, i_, 1;  setp.lt.u32 q_, i_, 4;  @q_ bra CFL; \
    mov.u64 SLOT, best;  bra CFEND; \
  CFHIT: mov.u64 SLOT, a_;  shr.u32 CNT, w3_, 16;  UNHALF2(r, g, w1_)  UNHALF2(b, v, w2_) \
  CFEND: }
#define CACHEPUT(SLOT, CK, CNT, r, g, b, v, SR, SG, SB, SV) { .reg .u32 w1_, w2_, w3_, c_;  .reg .f32 k_, t_; \
    CU(c_, P_CCAP)  add.u32 CNT, CNT, 1;  min.u32 CNT, CNT, c_;  cvt.rn.f32.u32 k_, CNT;  rcp.approx.f32 k_, k_; \
    sub.f32 t_, SR, r;  fma.rn.f32 r, t_, k_, r;  sub.f32 t_, SG, g;  fma.rn.f32 g, t_, k_, g; \
    sub.f32 t_, SB, b;  fma.rn.f32 b, t_, k_, b;  sub.f32 t_, SV, v;  fma.rn.f32 v, t_, k_, v; \
    HALF2(w1_, r, g)  HALF2(w2_, b, v)  CU(w3_, P_FRAME)  and.b32 w3_, w3_, 0xffff;  shl.b32 c_, CNT, 16;  or.b32 w3_, w3_, c_; \
    st.global.v4.u32 [SLOT], {CK, w1_, w2_, w3_}; }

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
// ncand torches of this 16-block light cell; the grid repeats, torches out of reach give nothing
#define TORCHES(ncand) { .reg .u32 cx, cy, cz, n, i, j;  .reg .u64 a, b;  .reg .f32 E, w, sc, k_;  .reg .pred q; \
    cvt.rmi.s32.f32 cx, ox;  cvt.rmi.s32.f32 cy, oy;  cvt.rmi.s32.f32 cz, oz;  shr.u32 cx, cx, 4;  shr.u32 cy, cy, 4;  shr.u32 cz, cz, 4; \
    CU(i, P_GX)  sub.u32 j, i, 1;  and.b32 cx, cx, j;  CU(n, P_GZ)  sub.u32 j, n, 1;  and.b32 cz, cz, j; \
    CU(j, P_GY)  sub.u32 j, j, 1;  and.b32 cy, cy, j; \
    mad.lo.u32 cz, cy, n, cz;  mad.lo.u32 cx, cz, i, cx; \
    CP(a, P_GRID)  mad.wide.u32 a, cx, 128, a;  ld.global.u32 n, [a];  setp.eq.u32 q, n, 0;  @q bra TEND; \
    cvt.rn.f32.u32 sc, n;  mov.u32 i, ncand;  cvt.rn.f32.u32 k_, i;  rcp.approx.f32 k_, k_;  mul.f32 sc, sc, k_; \
  TL: RNDU(j)  mul.hi.u32 j, j, n;  mad.wide.u32 b, j, 4, a;  ld.global.u32 j, [b+4]; \
    TORCH(E, j)  mul.f32 w, E, sc;  RESADD(j, w, E) \
    sub.u32 i, i, 1;  setp.ne.u32 q, i, 0;  @q bra TL; \
  TEND: }

#ifdef DUST
#define DUSTY(...) __VA_ARGS__
// the particles along a ray that did not come straight from the eye: light CR CG CB, and T of what lies behind. One ray meets them
// all in any order (`__anyhit__dust`); they gather in four depths that blend into each other, which are then laid over one another
#define DUSTRAY(X, Y, Z, DX, DY, DZ, TM, CR, CG, CB, T) { .reg .u64 scene_;  .reg .f32 k_, l_;  .reg .pred p_; \
    mov.f32 CR, 0.0;  mov.f32 CG, 0.0;  mov.f32 CB, 0.0;  mov.f32 T, 1.0;  CP(scene_, P_BALLS)  setp.eq.u64 p_, scene_, 0;  @p_ bra DREND; \
    .reg .b32 g<32>;  .reg .u32 zz, one;  .reg .f32 tmin, tmx, tim;  .reg .u32 lo_, hi_, two;  .reg .u64 at_;  .local .align 16 .b8 heap[80]; \
    mov.u32 zz, 0;  mov.u32 one, 1;  mov.u32 two, 2;  mov.f32 tmin, 0.0;  mov.f32 tmx, 1e6;  mov.f32 tim, 0.0;  mov.u64 at_, heap;  cvta.local.u64 at_, at_; \
    st.v4.u32 [at_], {zz, zz, zz, zz};  st.v4.u32 [at_+16], {zz, zz, zz, zz};  st.v4.u32 [at_+32], {zz, zz, zz, zz};  st.v4.u32 [at_+48], {zz, zz, zz, zz};  st.f32 [at_+64], TM; \
    cvt.u32.u64 lo_, at_;  shr.u64 scene_, at_, 32;  cvt.u32.u64 hi_, scene_;  CP(scene_, P_BALLS) \
    call (g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15, g16, \
      g17, g18, g19, g20, g21, g22, g23, g24, g25, g26, g27, g28, g29, g30, g31), _optix_hitobject_traverse, \
      (zz, scene_, X, Y, Z, DX, DY, DZ, tmin, tmx, tim, one, zz, zz, zz, zz, \
       two, lo_, hi_, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, \
       zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz, zz); \
    DUSTDEPTH(0, CR, CG, CB, T)  DUSTDEPTH(16, CR, CG, CB, T) \
    DUSTDEPTH(32, CR, CG, CB, T)  DUSTDEPTH(48, CR, CG, CB, T) \
  DREND: }
#define DUSTDEPTH(N, CR, CG, CB, T) { .reg .f32 d_, a_, c_, r_, g_, b_;  .reg .pred q_; \
    ld.v4.f32 {d_, r_, g_, b_}, [at_+N];  mul.f32 a_, d_, -1.442695;  ex2.approx.f32 a_, a_;  sub.f32 c_, 1.0, a_;  setp.gt.f32 q_, d_, 1e-3;  max.f32 d_, d_, 1e-3;  div.approx.f32 c_, c_, d_;  selp.f32 c_, c_, 1.0, q_; \
    mul.f32 c_, c_, T;  fma.rn.f32 CR, r_, c_, CR;  fma.rn.f32 CG, g_, c_, CG;  fma.rn.f32 CB, b_, c_, CB;  mul.f32 T, T, a_; }
// light of glowing particles at o with normal n, times colour R G B
#define GLOWING(R, G, B, CR, CG, CB) { .reg .u32 n_, i_;  .reg .u64 a_;  .reg .f32 x_, y_, z_, w_, d_, c_, e0_, e1_, e2_, f_;  .reg .pred p_; \
    CU(n_, P_GLOWN)  mov.u32 i_, 0; \
  GLNEXT: setp.ge.u32 p_, i_, n_;  @p_ bra GLEND;  mul.wide.u32 a_, i_, 32;  { .reg .u64 b_;  mov.u64 b_, params;  add.u64 a_, a_, b_; }  add.u32 i_, i_, 1; \
    ld.const.v4.f32 {x_, y_, z_, w_}, [a_+P_GLOWS];  ld.const.v4.f32 {e0_, e1_, e2_, f_}, [a_+P_GLOWS+16]; \
    sub.f32 x_, x_, ox;  sub.f32 y_, y_, oy;  sub.f32 z_, z_, oz;  DOT(d_, x_, y_, z_, x_, y_, z_)  DOT(c_, x_, y_, z_, nx, ny, nz)  setp.le.f32 p_, c_, 0.0;  @p_ bra GLNEXT; \
    rsqrt.approx.f32 f_, d_;  mul.f32 c_, c_, f_;  add.f32 w_, w_, d_;  div.approx.f32 c_, c_, w_;  max.f32 f_, e0_, e1_;  max.f32 f_, f_, e2_;  mul.f32 f_, f_, c_;  CF(w_, P_GLOWLEAST)  sub.f32 f_, f_, w_;  setp.le.f32 p_, f_, 0.0;  @p_ bra GLNEXT; \
    div.approx.f32 w_, f_, w_;  mul.f32 w_, w_, 0.2;   min.f32 w_, w_, 1.0;  mul.f32 c_, c_, w_;                                       /* fades out, no edge */ \
    SHADOW(ox, oy, oz, x_, y_, z_, 0.95)  @!vis bra GLNEXT; \
    mul.f32 f_, c_, CR;  fma.rn.f32 R, f_, e0_, R;  mul.f32 f_, c_, CG;  fma.rn.f32 G, f_, e1_, G;  mul.f32 f_, c_, CB;  fma.rn.f32 B, f_, e2_, B;  bra GLNEXT; \
  GLEND: }
#else
#define DUSTY(...)
#endif

// Rings of raindrops on still water: a drop per cell of 1/INV units and 1/RATE seconds, where and whether hangs on both.
// Adds to the slope (gx, gz); gone where a ring is narrower than a pixel
#define SCRAMBLE(h) { .reg .u32 v_;  shr.u32 v_, h, 15;  xor.b32 h, h, v_;  mul.lo.u32 h, h, 0x2c1b3c6d;  shr.u32 v_, h, 12;  xor.b32 h, h, v_;  mul.lo.u32 h, h, 0x297a2d39;  shr.u32 v_, h, 15;  xor.b32 h, h, v_; }
#define RINGS(INV, RATE, SEED) { .reg .f32 u_, w_, a_, t_, k_, c_, r_, d_;  .reg .s32 i_, j_;  .reg .u32 h_, n_;  .reg .pred q_; \
    mul.f32 u_, ox, INV;  cvt.rmi.f32.f32 a_, u_;  sub.f32 u_, u_, a_;  cvt.rmi.s32.f32 i_, a_;  mul.f32 w_, oz, INV;  cvt.rmi.f32.f32 a_, w_;  sub.f32 w_, w_, a_;  cvt.rmi.s32.f32 j_, a_; \
    mul.lo.s32 i_, i_, 73856093;  mul.lo.s32 j_, j_, 19349663;  xor.b32 i_, i_, j_;  mov.b32 h_, i_;  add.u32 h_, h_, SEED;  SCRAMBLE(h_) \
    shr.u32 n_, h_, 8;  cvt.rn.f32.u32 t_, n_;  mul.f32 t_, t_, 5.9604645e-8;  CF(k_, P_TIME)  fma.rn.f32 t_, k_, RATE, t_;  cvt.rmi.f32.f32 a_, t_;  sub.f32 t_, t_, a_;  cvt.rmi.u32.f32 n_, a_; \
    mul.lo.u32 n_, n_, 83492791;  xor.b32 h_, h_, n_;  SCRAMBLE(h_) \
    and.b32 n_, h_, 1023;  cvt.rn.f32.u32 a_, n_;  fma.rn.f32 a_, a_, -3.9e-4, -0.3;  add.f32 u_, u_, a_;  bfe.u32 n_, h_, 10, 10;  cvt.rn.f32.u32 a_, n_;  fma.rn.f32 a_, a_, -3.9e-4, -0.3;  add.f32 w_, w_, a_; \
    shr.u32 n_, h_, 22;  cvt.rn.f32.u32 a_, n_;  mul.f32 a_, a_, 9.765625e-4;  CF(k_, P_DROPS)  setp.ge.f32 q_, a_, k_;  @q_ bra NODROP; \
    mul.f32 r_, u_, u_;  fma.rn.f32 r_, w_, w_, r_;  add.f32 r_, r_, 1e-6;  sqrt.approx.f32 r_, r_;  fma.rn.f32 d_, t_, -0.3, r_;  mul.f32 d_, d_, 32.0; \
    fma.rn.f32 a_, d_, d_, 1.0;  mul.f32 a_, a_, a_;  div.approx.f32 d_, d_, a_;  sub.f32 a_, 1.0, t_;  mul.f32 d_, d_, a_;  mul.f32 a_, t_, 8.0;  min.f32 a_, a_, 1.0;  mul.f32 d_, d_, a_; \
    CF(k_, P_EYE+12)  mul.f32 k_, k_, tsum;  mul.f32 k_, k_, INV;  fma.rn.f32 k_, k_, -25.0, 1.25;  max.f32 k_, k_, 0.0;  min.f32 k_, k_, 1.0;  mul.f32 d_, d_, k_;  mul.f32 d_, d_, 0.9;  div.approx.f32 d_, d_, r_; \
    fma.rn.f32 gx, u_, d_, gx;  fma.rn.f32 gz, w_, d_, gz; \
  NODROP: }
#define RAINED { .reg .f32 k_;  .reg .pred q_;  CF(k_, P_DROPS)  setp.le.f32 q_, k_, 0.0;  @q_ bra NORAIN;  RINGS(2.6, 1.3, 11)  RINGS(3.7, 1.7, 5077)  RINGS(1.9, 1.1, 90001)  NORAIN: }

// share of the sun that the clouds leave at (X, Y, Z); clouds.zig, kernel `shade`
#define CLOUDED(K, X, Y, Z) { .reg .u64 m_, a_;  .reg .f32 cx_, cz_, kx_, kz_, s_, u_, v_, t0_, t1_, t2_, t3_;  .reg .u32 i_, j_;  .reg .pred q_; \
    mov.f32 K, 1.0;  CP(m_, P_SHADEMAP)  setp.eq.u64 q_, m_, 0;  @q_ bra CLOUDLESS;  CV4(cx_, cz_, kx_, kz_, P_SHADEAT)  CF(s_, P_SHADES) \
    sub.f32 u_, X, cx_;  mul.f32 kx_, kx_, Y;  sub.f32 u_, u_, kx_;  fma.rn.f32 u_, u_, s_, 255.5;  max.f32 u_, u_, 0.0;  min.f32 u_, u_, 510.99; \
    sub.f32 v_, Z, cz_;  mul.f32 kz_, kz_, Y;  sub.f32 v_, v_, kz_;  fma.rn.f32 v_, v_, s_, 255.5;  max.f32 v_, v_, 0.0;  min.f32 v_, v_, 510.99; \
    cvt.rmi.f32.f32 t0_, u_;  cvt.rzi.u32.f32 i_, t0_;  sub.f32 u_, u_, t0_;  cvt.rmi.f32.f32 t0_, v_;  cvt.rzi.u32.f32 j_, t0_;  sub.f32 v_, v_, t0_; \
    mad.lo.u32 i_, j_, 512, i_;  mad.wide.u32 a_, i_, 4, m_;  ld.global.f32 t0_, [a_];  ld.global.f32 t1_, [a_+4];  ld.global.f32 t2_, [a_+2048];  ld.global.f32 t3_, [a_+2052]; \
    sub.f32 t1_, t1_, t0_;  fma.rn.f32 t0_, t1_, u_, t0_;  sub.f32 t3_, t3_, t2_;  fma.rn.f32 t2_, t3_, u_, t2_;  sub.f32 t2_, t2_, t0_;  fma.rn.f32 t0_, t2_, v_, t0_; \
    CF(s_, P_SHADOWED)  add.f32 t0_, t0_, -1.0;  fma.rn.f32 K, t0_, s_, 1.0; \
  CLOUDLESS: }
// how bright the fire in the cell of (X, Y, Z) burns just now, around 1
#define FLAME(F, X, Y, Z) { .reg .f32 t_, a_, h_;  cvt.rmi.f32.f32 a_, X;  mul.f32 h_, a_, 0.7548777;  cvt.rmi.f32.f32 a_, Y;  fma.rn.f32 h_, a_, 0.5698403, h_;  cvt.rmi.f32.f32 a_, Z;  fma.rn.f32 h_, a_, 0.3247180, h_; \
    cvt.rmi.f32.f32 a_, h_;  sub.f32 h_, h_, a_;  mul.f32 h_, h_, 6.2831853;  CF(t_, P_TIME) \
    fma.rn.f32 a_, t_, 8.3, h_;  sin.approx.f32 a_, a_;  fma.rn.f32 F, a_, 0.16, 1.0;  mul.f32 h_, h_, 3.0;  fma.rn.f32 a_, t_, 13.1, h_;  sin.approx.f32 a_, a_;  fma.rn.f32 F, a_, 0.11, F; \
    mul.f32 h_, h_, 1.6666667;  fma.rn.f32 a_, t_, 4.1, h_;  sin.approx.f32 a_, a_;  fma.rn.f32 F, a_, 0.13, F; }
// a restless pattern of place and time, -1.35 to 1.35: where foam holds together
#define LACE(P, X, Z) { .reg .f32 t_, a_, b_;  CF(t_, P_TIME) \
    mul.f32 a_, Z, 5.0;  fma.rn.f32 a_, t_, 0.8, a_;  sin.approx.f32 a_, a_;  mul.f32 a_, a_, 1.3;  fma.rn.f32 a_, X, 7.0, a_;  fma.rn.f32 a_, t_, 0.6, a_;  sin.approx.f32 a_, a_; \
    mul.f32 b_, X, 6.0;  fma.rn.f32 b_, t_, -0.7, b_;  sin.approx.f32 b_, b_;  mul.f32 b_, b_, 1.2;  fma.rn.f32 b_, Z, 8.0, b_;  sin.approx.f32 b_, b_;  mul.f32 P, a_, b_; \
    mul.f32 a_, X, 23.0;  fma.rn.f32 a_, Z, 9.0, a_;  fma.rn.f32 a_, t_, 1.7, a_;  sin.approx.f32 a_, a_;  mul.f32 b_, X, -11.0;  fma.rn.f32 b_, Z, 26.0, b_;  fma.rn.f32 b_, t_, -1.3, b_;  sin.approx.f32 b_, b_;  mul.f32 a_, a_, b_;  fma.rn.f32 P, a_, 0.35, P; }
// Foam where something stands in the water (NEAR: distance to it), and where the surface is steep
#define SHORERAY(DX_, DZ_) { CROWDED(cm_, 1)  .reg .u32 h_;  .reg .f32 x_, y_, z_, dx_, dy_, dz_, l_;  .reg .pred q_;  mov.f32 x_, ox;  add.f32 y_, oy, 0.03;  mov.f32 z_, oz;  mov.f32 dx_, DX_;  mov.f32 dy_, 0.0;  mov.f32 dz_, DZ_; \
    TRAVERSE(x_, y_, z_, dx_, dy_, dz_, 0.5, 1, cm_)  call (h_), _optix_hitobject_is_hit, ();  setp.eq.u32 q_, h_, 0;  @q_ bra AFLOAT;  call (l_), _optix_hitobject_get_ray_tmax, ();  min.f32 near_, near_, l_;  AFLOAT: }
#define SHORE { .reg .f32 k_, near_, p_, f_, e_;  .reg .pred q;  CF(k_, P_FOAM)  setp.le.f32 q, k_, 0.0;  setp.gt.or.f32 q, tsum, 48.0, q;  @q bra LANDLESS; \
    mov.f32 near_, 0.5;  SHORERAY(1.0, 0.0)  SHORERAY(-1.0, 0.0)  SHORERAY(0.0, 1.0)  SHORERAY(0.0, -1.0) \
    LACE(p_, ox, oz)  mul.f32 near_, near_, -3.0;  fma.rn.f32 f_, p_, 0.45, near_;  add.f32 f_, f_, 0.86;  mul.f32 f_, f_, 3.0; \
    sub.f32 e_, 1.0, ny;  mul.f32 e_, e_, 9.0;  min.f32 e_, e_, 1.0;  mul.f32 p_, p_, e_;  fma.rn.f32 e_, p_, 0.5, e_;  add.f32 e_, e_, -0.45;  add.f32 e_, e_, e_;  max.f32 f_, f_, e_; \
    max.f32 f_, f_, 0.0;  min.f32 f_, f_, 1.0;  fma.rn.f32 e_, tsum, -0.0416667, 2.0;  max.f32 e_, e_, 0.0;  min.f32 e_, e_, 1.0;  mul.f32 f_, f_, e_;  mul.f32 foam, f_, k_;  mul.f32 foam, foam, 0.8; \
  LANDLESS: }
// water that falls: streaks that rush down
#define FALLING { .reg .f32 k_, h_, y_, t_, a_, b_;  .reg .pred q;  CF(k_, P_FOAM)  setp.le.f32 q, k_, 0.0;  @q bra NOFALL;  CF(t_, P_TIME) \
    abs.f32 a_, nx;  abs.f32 b_, nz;  setp.gt.f32 q, a_, b_;  selp.f32 h_, oz, ox, q;  fma.rn.f32 y_, t_, 5.0, oy; \
    mul.f32 a_, y_, 1.3;  fma.rn.f32 a_, h_, 3.1, a_;  sin.approx.f32 a_, a_;  mul.f32 b_, h_, 5.3;  sin.approx.f32 b_, b_;  mul.f32 b_, b_, 2.6;  fma.rn.f32 a_, a_, 1.1, b_;  fma.rn.f32 a_, h_, 13.0, a_;  sin.approx.f32 a_, a_;  fma.rn.f32 b_, h_, 7.3, 1.0;  sin.approx.f32 b_, b_;  mul.f32 a_, a_, b_; \
    mul.f32 b_, h_, 11.0;  sin.approx.f32 b_, b_;  add.f32 b_, b_, b_;  fma.rn.f32 b_, y_, 2.1, b_;  sin.approx.f32 b_, b_;  fma.rn.f32 a_, b_, 0.6, a_; \
    fma.rn.f32 b_, tsum, -0.02, 1.6;  max.f32 b_, b_, 0.0;  min.f32 b_, b_, 1.0;  mul.f32 a_, a_, b_;  fma.rn.f32 a_, a_, 0.30, 0.20;  max.f32 a_, a_, 0.0;  min.f32 a_, a_, 0.7;  mul.f32 foam, a_, k_; \
  NOFALL: }
// rings that bodies leave behind them (P_RING), many of them make a wake. Adds to the slope and, where they are young, foam
#define WAKES { .reg .u32 n_, i_;  .reg .u64 a_;  .reg .f32 x_, y_, z_, w_, k_, r_, d_, e_;  .reg .pred q_;  CU(n_, P_RINGN)  mov.u32 i_, 0; \
  WAKE: setp.ge.u32 q_, i_, n_;  @q_ bra WAKED;  mul.wide.u32 a_, i_, 16;  { .reg .u64 b_;  mov.u64 b_, params;  add.u64 a_, a_, b_; }  add.u32 i_, i_, 1;  ld.const.v4.f32 {x_, y_, z_, w_}, [a_+P_RING]; \
    sub.f32 y_, y_, oy;  abs.f32 y_, y_;  setp.gt.f32 q_, y_, 1.2;  @q_ bra WAKE;  sub.f32 x_, ox, x_;  sub.f32 z_, oz, z_;  mul.f32 r_, x_, x_;  fma.rn.f32 r_, z_, z_, r_;  setp.gt.f32 q_, r_, 16.0;  @q_ bra WAKE; \
    cvt.rmi.f32.f32 k_, w_;  sub.f32 w_, w_, k_;  mul.f32 k_, k_, 0.003921569;  add.f32 r_, r_, 1e-4;  sqrt.approx.f32 r_, r_; \
    fma.rn.f32 d_, w_, -2.8, r_;  add.f32 d_, d_, -0.15;  mul.f32 d_, d_, 6.0;  fma.rn.f32 e_, d_, d_, 1.0;  mul.f32 e_, e_, e_;  div.approx.f32 d_, d_, e_; \
    sub.f32 e_, 1.0, w_;  mul.f32 e_, e_, e_;  mul.f32 d_, d_, e_;  mul.f32 e_, w_, 14.0;  min.f32 e_, e_, 1.0;  mul.f32 d_, d_, e_;  mul.f32 d_, d_, k_;  mul.f32 d_, d_, 0.9; \
    CF(e_, P_EYE+12)  mul.f32 e_, e_, tsum;  fma.rn.f32 e_, e_, -30.0, 1.25;  max.f32 e_, e_, 0.0;  min.f32 e_, e_, 1.0;  mul.f32 d_, d_, e_;  div.approx.f32 e_, d_, r_;  fma.rn.f32 gx, x_, e_, gx;  fma.rn.f32 gz, z_, e_, gz; \
    fma.rn.f32 e_, w_, -3.0, 1.0;  mul.f32 e_, e_, k_;  setp.le.f32 q_, e_, 0.0;  @q_ bra WAKE;  fma.rn.f32 d_, r_, -1.7, 1.0;  max.f32 d_, d_, 0.0;  mul.f32 d_, d_, e_;  setp.le.f32 q_, d_, 0.0;  @q_ bra WAKE; \
    LACE(e_, ox, oz)  fma.rn.f32 e_, e_, 0.5, 0.4;  max.f32 e_, e_, 0.0;  mul.f32 d_, d_, e_;  CF(e_, P_FOAM)  mul.f32 d_, d_, e_;  add.f32 foam, foam, d_;  min.f32 foam, foam, 0.9;  bra WAKE; \
  WAKED: }

// slope of the water surface at (ox, oz): sum of travelling sines, calmer with distance. Where the surface
// itself is tilted, small ones run downhill: twice, each starting over while only the other one shows
#define WAVE(kx, kz, om, amp) mul.f32 w_, wx_, kx;  fma.rn.f32 w_, wz_, kz, w_;  fma.rn.f32 w_, tm, om, w_;  cos.approx.f32 w_, w_; \
    mul.f32 w_, w_, amp;  mul.f32 w_, w_, much_;  fma.rn.f32 gx, w_, kx, gx;  fma.rn.f32 gz, w_, kz, gz;
#define SWELL \
    WAVE(0.55, 0.31, 0.9, 0.024)  WAVE(-0.42, 0.93, 1.25, 0.018)  WAVE(1.63, -0.74, 1.7, 0.009)  WAVE(0.81, 2.17, 2.1, 0.0065) \
    WAVE(-3.1, 1.9, 2.7, 0.0032)  WAVE(3.7, 3.3, 3.2, 0.0024)  WAVE(-2.3, -5.6, 3.6, 0.0018)
#define SHALLOWS WAVE(9.1, 4.3, 4.0, 0.004)  WAVE(-6.7, 11.3, 4.4, 0.0032)  WAVE(3.9, -14.7, 5.0, 0.0024)
// moves the ripples by the phase t_ and weighs them so that the jump at its end is never seen
#define DOWNHILL cvt.rmi.f32.f32 f_, t_;  sub.f32 t_, t_, f_;  sub.f32 f_, 0.5, t_;  mul.f32 f_, f_, 5.0; \
    CF(wx_, P_WAVE)  add.f32 wx_, wx_, ox;  fma.rn.f32 wx_, sx_, f_, wx_;  CF(wz_, P_WAVE+4)  add.f32 wz_, wz_, oz;  fma.rn.f32 wz_, sz_, f_, wz_;  fma.rn.f32 much_, t_, 2.0, -1.0;  abs.f32 much_, much_; \
    sub.f32 much_, 1.0, much_;  mul.f32 much_, much_, tilt_;  SHALLOWS
#define WAVES { .reg .f32 w_, tm, gx, gz, f_, wx_, wz_, much_, sx_, sz_, t_, tilt_;  CF(tm, P_TIME)  mov.f32 gx, 0.0;  mov.f32 gz, 0.0; \
    div.approx.f32 sx_, nx, ny;  div.approx.f32 sz_, nz, ny;  CF(wx_, P_WAVE)  add.f32 wx_, wx_, ox;  CF(wz_, P_WAVE+4)  add.f32 wz_, wz_, oz;  mov.f32 much_, 1.0;  SWELL \
    abs.f32 f_, sx_;  abs.f32 t_, sz_;  add.f32 f_, f_, t_;  mul.f32 f_, f_, 8.0;  min.f32 tilt_, f_, 1.0; \
    mul.f32 t_, tm, 0.5;  DOWNHILL  add.f32 t_, t_, 0.5;  DOWNHILL \
    fma.rn.f32 f_, tsum, 0.012, 1.0;  rcp.approx.f32 f_, f_;  mul.f32 gx, gx, f_;  mul.f32 gz, gz, f_;  RAINED  WAKES \
    sub.f32 nx, sx_, gx;  mov.f32 ny, 1.0;  sub.f32 nz, sz_, gz;  NORMALIZE(nx, ny, nz) }

// how the waves above gather the sun on the ground at (X, Y, Z), YS the level of the water: K = 1 without waves.
// The surface point that lights it is where x = xs - D t + a grad h(xs), t the way of the sun in calm water; there the
// light is as much denser as the map xs -> x contracts
#define CWAVE(kx, kz, om, amp) mul.f32 w_, xs_, kx;  fma.rn.f32 w_, zs_, kz, w_;  fma.rn.f32 w_, tm, om, w_;  sin.approx.f32 v_, w_;  cos.approx.f32 w_, w_;  mul.f32 v_, v_, amp;  neg.f32 v_, v_;  mul.f32 w_, w_, amp; \
    fma.rn.f32 gx, w_, kx, gx;  fma.rn.f32 gz, w_, kz, gz;  mul.f32 w_, v_, kx;  mul.f32 v_, v_, kz;  fma.rn.f32 hxx, w_, kx, hxx;  fma.rn.f32 hxz, w_, kz, hxz;  fma.rn.f32 hzz, v_, kz, hzz;
#define RIPPLES(K, X, Y, Z, YS) { .reg .f32 w_, v_, tm, gx, gz, f_, xs_, zs_, D, tx_, tz_, hxx, hxz, hzz;  .reg .u32 n_;  .reg .pred q; \
    CF(tm, P_TIME)  sub.f32 D, YS, Y;  CV3(tx_, w_, tz_, P_SUN)  mul.f32 tx_, tx_, 0.7519;  mul.f32 tz_, tz_, 0.7519; \
    mul.f32 w_, tx_, tx_;  fma.rn.f32 w_, tz_, tz_, w_;  sub.f32 w_, 1.0, w_;  rsqrt.approx.f32 w_, w_;  mul.f32 v_, w_, D;  fma.rn.f32 tx_, tx_, v_, X;  fma.rn.f32 tz_, tz_, v_, Z; \
    fma.rn.f32 f_, D, 0.04, 1.0;  fma.rn.f32 w_, tsum, 0.012, 1.0;  mul.f32 f_, f_, w_;  div.approx.f32 f_, v_, f_;  mul.f32 f_, f_, 0.2481;        /* deep down light is scattered, far off a pixel sees many waves */ \
    CF(w_, P_WAVE)  add.f32 tx_, tx_, w_;  CF(w_, P_WAVE+4)  add.f32 tz_, tz_, w_; \
    mov.f32 xs_, tx_;  mov.f32 zs_, tz_;  mov.u32 n_, 0; \
  RIPPLE: mov.f32 gx, 0.0;  mov.f32 gz, 0.0;  mov.f32 hxx, 0.0;  mov.f32 hxz, 0.0;  mov.f32 hzz, 0.0; \
    CWAVE(0.55, 0.31, 0.9, 0.024)  CWAVE(-0.42, 0.93, 1.25, 0.018)  CWAVE(1.63, -0.74, 1.7, 0.009)  CWAVE(0.81, 2.17, 2.1, 0.0065) \
    CWAVE(-3.1, 1.9, 2.7, 0.0032)  CWAVE(3.7, 3.3, 3.2, 0.0024)  CWAVE(-2.3, -5.6, 3.6, 0.0018) \
    add.u32 n_, n_, 1;  setp.ge.u32 q, n_, 5;  @q bra RIPPLED;  mul.f32 w_, f_, gx;  sub.f32 xs_, tx_, w_;  mul.f32 w_, f_, gz;  sub.f32 zs_, tz_, w_;  bra RIPPLE; \
  RIPPLED: fma.rn.f32 w_, f_, hxx, 1.0;  fma.rn.f32 v_, f_, hzz, 1.0;  mul.f32 w_, w_, v_;  mul.f32 v_, f_, hxz;  mul.f32 v_, v_, v_;  sub.f32 w_, w_, v_; \
    abs.f32 w_, w_;  max.f32 w_, w_, 0.2;  rcp.approx.f32 K, w_; }

// light arriving along d at o -> (gr, gg, gb); GLITTER: strength of the sun's own mirror image
#define REFLECTION(GLITTER) { DUSTY(.reg .f32 sx_, sy_, sz_, sw_, dustr_, dustg_, dustb_, st_;  mov.f32 sx_, ox;  mov.f32 sy_, oy;  mov.f32 sz_, oz;) \
    CLOSEST(1) \
    DUSTY(selp.f32 sw_, th, 1e4, hit;  DUSTRAY(sx_, sy_, sz_, dx, dy, dz, sw_, dustr_, dustg_, dustb_, st_)) \
    @hit bra MIRHIT; \
    SKYMAP(gr, gg, gb, r3, dx, dy, dz) \
    CV3(qx, qy, qz, P_SUN)  DOT(r0, dx, dy, dz, qx, qy, qz) \
    sub.f32 r0, r0, 0.9994;  mul.f32 r0, r0, 2500.0;  max.f32 r0, r0, 0.0;  min.f32 r0, r0, 1.0;  mul.f32 r0, r0, r0;  mul.f32 r0, r0, r3;  mul.f32 r0, r0, GLITTER; \
    fma.rn.f32 gr, r0, scr, gr;  fma.rn.f32 gg, r0, scg, gg;  fma.rn.f32 gb, r0, scb, gb; \
    bra MIRDONE; \
MIRHIT: \
    mov.f32 r4, th; \
    MATERIAL \
    LIFT \
    max.f32 r0, aw, 0.0;  add.f32 r0, r0, 0.0; \
    mul.f32 gr, ar, r0;  mul.f32 gg, ag, r0;  mul.f32 gb, ab, r0; \
    CACHEFIND(sl1, ck1, f1, cn1, c2r, c2g, c2b, c2v) \
    /* cells that saw the sun fully or never need no ray of their own, only those a shadow crosses */ \
    @f1 bra MIRLIT; \
    SKYLOW(c2r, c2g, c2b, nx, ny, nz)  mul.f32 c2r, c2r, 0.5;  mul.f32 c2g, c2g, 0.5;  mul.f32 c2b, c2b, 0.5; \
MIRLIT: \
    DOT(r3, nx, ny, nz, sx, sy, sz) \
    setp.le.f32 p, r3, 0.0; \
    @p bra MIRSHADE; \
    setp.lt.u32 p, cn1, 8;  @p bra MIRASK;  setp.lt.f32 p, c2v, 0.01;  @p bra MIRSHADE;  setp.gt.f32 p, c2v, 0.99;  @p bra MIRSUN; \
MIRASK: \
    SHADOW(ox, oy, oz, sx, sy, sz, 1e6) \
    @!vis bra MIRSHADE; \
MIRSUN: \
    { .reg .f32 k_;  CLOUDED(k_, ox, oy, oz)  mul.f32 r3, r3, k_; } \
    fma.rn.f32 c2r, r3, scr, c2r;  fma.rn.f32 c2g, r3, scg, c2g;  fma.rn.f32 c2b, r3, scb, c2b; \
MIRSHADE: \
    fma.rn.f32 gr, ar, c2r, gr;  fma.rn.f32 gg, ag, c2g, gg;  fma.rn.f32 gb, ab, c2b, gb; \
    { .reg .f32 fr_, fg_, fb_;  FOG(fr_, fg_, fb_, r4, dy) \
    max.f32 r4, dy, 0.03;  SKYLOW(r0, r1, r2, dx, r4, dz) \
    mul.f32 gr, gr, fr_;  sub.f32 r4, 1.0, fr_;  fma.rn.f32 gr, r0, r4, gr;  mul.f32 gg, gg, fg_;  sub.f32 r4, 1.0, fg_;  fma.rn.f32 gg, r1, r4, gg; \
    mul.f32 gb, gb, fb_;  sub.f32 r4, 1.0, fb_;  fma.rn.f32 gb, r2, r4, gb; } \
  MIRDONE: DUSTY(fma.rn.f32 gr, gr, st_, dustr_;  fma.rn.f32 gg, gg, st_, dustg_;  fma.rn.f32 gb, gb, st_, dustb_;) }

// the colour map of material `mat` at o, seen along d through the footprint of the pixel; k: its alpha
// Smooth noise of a place in the plane, -1 .. 1, `F` cells per unit: a random value in each corner of a grid
#define DRIFTCORNER(R, I, J) { .reg .u32 h_;  mul.lo.u32 h_, I, 73856093;  { .reg .u32 k_;  mul.lo.u32 k_, J, 19349663;  xor.b32 h_, h_, k_; }  SCRAMBLE(h_)  shr.u32 h_, h_, 8;  cvt.rn.f32.u32 R, h_;  fma.rn.f32 R, R, 1.1920929e-7, -1.0; }
#define DRIFT(R, U, V, F) { .reg .f32 a_, b_, c_, d_, s_, t_, e_;  .reg .s32 i_, j_, m_, n_; \
    mul.f32 s_, U, F;  cvt.rmi.f32.f32 e_, s_;  sub.f32 s_, s_, e_;  cvt.rzi.s32.f32 i_, e_;  mul.f32 t_, V, F;  cvt.rmi.f32.f32 e_, t_;  sub.f32 t_, t_, e_;  cvt.rzi.s32.f32 j_, e_;  add.s32 m_, i_, 1;  add.s32 n_, j_, 1; \
    DRIFTCORNER(a_, i_, j_)  DRIFTCORNER(b_, m_, j_)  DRIFTCORNER(c_, i_, n_)  DRIFTCORNER(d_, m_, n_) \
    fma.rn.f32 e_, s_, -2.0, 3.0;  mul.f32 s_, s_, s_;  mul.f32 s_, s_, e_;  fma.rn.f32 e_, t_, -2.0, 3.0;  mul.f32 t_, t_, t_;  mul.f32 t_, t_, e_; \
    sub.f32 b_, b_, a_;  fma.rn.f32 a_, b_, s_, a_;  sub.f32 d_, d_, c_;  fma.rn.f32 c_, d_, s_, c_;  sub.f32 c_, c_, a_;  fma.rn.f32 R, c_, t_, a_; }

#define LOOKUP(CR, CG, CB, NONE) \
    CP(ta, P_PAL)  add.u64 ta, ta, 65536;  mad.wide.u32 ta, mat, 48, ta; \
    setp.gt.f32 q, ny, 0.5;  selp.u32 fc, 1, 0, q;  setp.lt.f32 q, ny, -0.5;  selp.u32 fc, 2, fc, q; \
    mad.wide.u32 ta, fc, 16, ta;  ld.global.v2.u64 {tc, ts}, [ta]; \
    setp.eq.u64 q, tc, 0;  @q bra NONE; \
    setp.ne.u32 level, fc, 0;  abs.f32 s, nx;  abs.f32 t, nz;  setp.gt.f32 xs, s, t; \
    MOVING(.reg .f32 ox_, oz_;  mov.f32 ox_, ox;  mov.f32 oz_, oz;  sub.f32 ox, ox, swx;  sub.f32 oz, oz, swz;) \
    selp.f32 s, oz, ox, xs;  selp.f32 ds, dz, dx, xs;  neg.f32 t, oy;  neg.f32 dt, dy; \
    selp.f32 s, ox, s, level;  selp.f32 ds, dx, ds, level;  selp.f32 t, oz, t, level;  selp.f32 dt, dz, dt, level;  MOVING(mov.f32 ox, ox_;  mov.f32 oz, oz_;) \
    CV3(bx, by, bz, P_U)  DOT(w, bx, by, bz, bx, by, bz)  sqrt.approx.f32 w, w;  { .reg .u32 u_;  CU(u_, P_OW)  cvt.rn.f32.u32 l, u_; }  div.approx.f32 w, w, l; \
    mul.f32 w, w, 1.4;  mul.f32 w, w, tsum;                      /* 0.7 pixels: the resolve pass averages the rest */ \
    DOT(co, dx, dy, dz, nx, ny, nz)  neg.f32 co, co;  max.f32 co, co, 0.05;  rcp.approx.f32 co, co; \
    mul.f32 l, ds, ds;  fma.rn.f32 l, dt, dt, l;  add.f32 l, l, 1e-8;  rsqrt.approx.f32 l, l;  mul.f32 l, l, w; \
    mul.f32 b1, ds, l;  mul.f32 b0, dt, l;  neg.f32 b0, b0;  mul.f32 l, l, co;  mul.f32 a0, ds, l;  mul.f32 a1, dt, l; \
    tex.grad.2d.v4.f32.f32 {CR, CG, CB, k}, [tc, {s, t}], {a0, a1}, {b0, b1};

// History of one neighbour, `N` of four. Loaded for all of them at once: what is asked for together is waited for once
#define TAPLOAD(N) .reg .u32 g0##N, g1##N, g2##N, h0##N, h1##N, s0##N, s1##N;  mad.wide.u32 aa, i##N, 16, gp;  ld.global.v2.u32 {g0##N, g1##N}, [aa];  ld.global.u32 g2##N, [aa+12]; \
    mad.wide.u32 aa, i##N, 8, hp;  ld.global.v2.u32 {h0##N, h1##N}, [aa];  mad.wide.u32 aa, i##N, 8, sp;  ld.global.v2.u32 {s0##N, s1##N}, [aa];
#define TAP(N, I, J) \
    mov.s32 jx, I;  mov.s32 jy, J; \
    setp.eq.s32 q, jx, 1;  sub.f32 w, 1.0, fx;  selp.f32 w, fx, w, q; \
    setp.eq.s32 q, jy, 1;  sub.f32 wy, 1.0, fy;  selp.f32 wy, fy, wy, q; \
    mul.f32 w, w, wy; \
    add.s32 jx, jx, ix;  add.s32 jy, jy, iy; \
    setp.ge.s32 q, jx, 0;  setp.ge.and.s32 q, jy, 0, q;  setp.lt.and.s32 q, jx, sw, q;  setp.lt.and.s32 q, jy, sh, q; \
    @!q bra TAPN##N; \
    mad.lo.s32 jy, jy, sw, jx;  mov.b32 idx, jy; \
    mov.u32 q0, g0##N;  mov.u32 q1, g1##N;  mov.u32 q2, g2##N; \
    NDIFF(q2, nq, q2) \
    mov.b32 c0, q0;  shr.u32 q1, q1, 24; \
    sub.f32 c0, c0, pz;  abs.f32 c0, c0;  mul.f32 c1, pz, 0.03; \
    setp.lt.f32 q, c0, c1;  setp.eq.and.u32 q, q1, nid0, q;  setp.lt.and.u32 q, q2, 24, q; \
    @!q bra TAPN##N; \
    MOVING(setp.eq.u64 q, am, 0;  @q bra SAMEBODY##N;         { .reg .u64 c_, o_, w_;  MOVERPIX(c_, o_, w_)  mad.wide.u32 o_, idx, 4, o_;  ld.global.u32 q0, [o_]; }         setp.ne.u32 q, q0, mold;  @q bra TAPN##N;  SAMEBODY##N:) \
    mov.u32 q0, h0##N;  mov.u32 q1, h1##N; \
    UNHALF2(c0, c1, q0) \
    UNHALF2(c2, c3, q1) \
    fma.rn.f32 hr, w, c0, hr;  fma.rn.f32 hg, w, c1, hg;  fma.rn.f32 hb, w, c2, hb;  fma.rn.f32 hl, w, c3, hl; \
    mov.u32 q0, s0##N;  mov.u32 q1, s1##N; \
    UNHALF2(c0, c1, q0) \
    UNHALF2(c2, c3, q1) \
    fma.rn.f32 hv, w, c0, hv;  fma.rn.f32 hd, w, c2, hd;  fma.rn.f32 hn, w, c3, hn; \
    add.f32 hw, hw, w; \
  TAPN##N:
#ifndef IMAGE
ENTRY(render)
{
    .reg .u32 num;
    .reg .f32 sns, sdist, hv, hd, hn;                      // sun: n.s, distance to what blocks it, history
    .reg .f32 level_;                                       // of the water the view went through
    .reg .f32 shd, foam;                                    // sun the clouds let through; foam on the water
    .reg .f32 trt, trd, trf, spark;  .reg .u32 trc;          // traits of the material (clouds of foliage, wax, film ...), glitter of snow
    .reg .f32 pnl, spr, spg, spb;                          // textured: n.s of the bent normal, glint of the sun
    .reg .f32 glr, glg, glb;                               // what rough surfaces mirror, as light on their colour
    .reg .pred fresh;
    .reg .u32 px, py, pw, ph, pix, rng, nq, nid0, trimat, mat, alb8, nmir, sel, b, nb, flags, tu, ncand, w0, w1, rm, ppi, mask0;
    .reg .u32 ck0, cn0, ck1, cn1, ck2, cn2, wet;
    .reg .u64 as, a, sl0, sl1, sl2;
    .reg .f32 ox, oy, oz, dx, dy, dz, nx, ny, nz, snx, sny, snz, th, u, v, tsum, mr, mg, mb, zv;
    .reg .f32 ar, ag, ab, aw, er, eg, eb, ir, ig, ib, tr, tg, tb, r0, r1, r2, r3, r4, F;
    .reg .f32 sx, sy, sz, scr, scg, scb, qx, qy, qz, wsum, selp_, W, sv0;
    .reg .f32 clarity;  .reg .u32 below;  .reg .pred brink;   // how much the water around the eye absorbs; the ray is still in it, and leaves it here
#ifdef GLASS
    .reg .u32 skin;                                        // a texture lies on the glass here
    .reg .u32 coarse, leaves, within, faces;               // hit the field; from inside; in glass; surfaces of glass so far
    .reg .f32 gz, gsr, gsg, gsb, eta, f0_, eps;            // depth of the first; log2 of what is left after one unit
#endif
    .reg .u32 reach, mover, pmov, mprim, mold;
    .reg .f32 mvu, mvv, mvx, mvy, mvz;  MOVING(.reg .f32 swx, swz;  .reg .u32 limp;)
    DUSTY(.reg .u32 bent;  .reg .f32 fromx, fromy, fromz;)
    .reg .u64 am;  MOVING(.reg .u32 crowd;)
    .reg .f32 mz, d0x, d0y, d0z, ppx, ppy, pz, hr, hg, hb, hl, hw, ex, ey, ez;
    .reg .f32 c0r, c0g, c0b, c0v, c1r, c1g, c1b, c1v, c2r, c2g, c2b, c2v, gr, gg, gb, a1r, a1g, a1b, ns1, sr, sg, sb, sv;
    .reg .pred hit, p, vis, rest, haspp, f0, f1, f2, sent;  MOVING(.reg .pred q0_;)

    // The first ray goes out before anything else is set: what is alive while a ray is on its way has to be kept for it,
    // and here that is only the ray itself (3 % of the pass)
    INDEX(px, py)
#ifdef DUST
    // the rows below the picture belong to the particles. They leave here for good: led past the first ray
    // and on through what follows it, the pipeline read an illegal address
    { .reg .u32 h_;  .reg .pred p_;  CU(h_, P_H)  setp.ge.u32 p_, py, h_;  @p_ bra PARTICLE; }
#endif
    CU(pw, P_W)  CU(ph, P_H)  CP(as, P_AS)  MOVING(mov.u32 crowd, 48;)
    cvt.rn.f32.u32 u, px;  cvt.rn.f32.u32 v, py;  cvt.rn.f32.u32 r0, pw;  cvt.rn.f32.u32 r1, ph;
    CF(r2, P_JX)  add.f32 u, u, r2;  CF(r2, P_JY)  add.f32 v, v, r2;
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
    { .reg .u32 k_;  .reg .f32 tq;  .reg .pred q_;  CU(k_, P_SEA)  setp.eq.u32 q_, k_, 0;  selp.b32 k_, 3, UNDER, q_;  \
      mul.f32 tq, dx, dx;  fma.rn.f32 tq, dz, dz, tq;  max.f32 tq, tq, 1e-12;  rsqrt.approx.f32 tq, tq;  CF(r0, P_REACH) \
      mul.f32 tq, tq, r0;  min.f32 tq, tq, 1e6;  SEEK_TO(k_, tq) }
    setp.eq.u32 sent, 0, 0;

    // some ways through the kernel read these before a hit has set them; bench/uninit.py finds such registers
    TEXTURED(mov.f32 glr, 0.0;  mov.f32 glg, 0.0;  mov.f32 glb, 0.0;)
    setp.ne.u32 haspp, 0, 0;  mov.u32 num, 0;  mov.u32 trimat, 0;  mov.u32 mprim, 0;
    mov.f32 ppx, 0.0;  mov.f32 ppy, 0.0;  mov.f32 pz, 0.0;  mov.f32 th, 0.0;  mov.f32 nx, 0.0;  mov.f32 ny, 0.0;  mov.f32 nz, 0.0;  mov.f32 snx, 0.0;  mov.f32 sny, 0.0;
    mov.f32 snz, 0.0;  mov.f32 c0r, 0.0;  mov.f32 c0g, 0.0;  mov.f32 c0b, 0.0;  mov.f32 hr, 0.0;  mov.f32 hg, 0.0;  mov.f32 hb, 0.0;  mov.f32 mvu, 0.0;  mov.f32 mvv, 0.0;
    BENDING(mov.u32 skin, 0;  mov.u32 leaves, 0;  mov.f32 gsr, 0.0;  mov.f32 gsg, 0.0;  mov.f32 gsb, 0.0;)
    CP(am, P_MOVERS)  CU(flags, P_FLAGS)
    mad.lo.u32 pix, py, pw, px;
    CU(rng, P_FRAME)
    mad.lo.u32 rng, rng, 747796405, 2891336453;
    xor.b32 rng, rng, pix;
    RNDU(tu)
    mov.u32 rng, tu;
    RNDU(tu)

    CV3(sx, sy, sz, P_SUN)  CV3(scr, scg, scb, P_SUNC)
    // a point on the sun disc for this pixel: soft shadow edges
    BLUE(r0, r1, 3)
    CF(r2, P_SUNR)  sqrt.approx.f32 r0, r0;  mul.f32 r0, r0, r2;  mul.f32 r1, r1, 6.2831853;
    cos.approx.f32 r2, r1;  sin.approx.f32 r3, r1;  mul.f32 r2, r2, r0;  mul.f32 r3, r3, r0;
    { .reg .f32 tx, tz, l;                                 // t = (sz, 0, -sx) / |.|, second axis s x t
      mul.f32 l, sx, sx;  fma.rn.f32 l, sz, sz, l;  add.f32 l, l, 1e-6;  rsqrt.approx.f32 l, l;
      mul.f32 tx, sz, l;  mul.f32 tz, sx, l;  neg.f32 tz, tz;
      CROSS(ex, ey, ez, sx, sy, sz, tx, 0.0, tz)
      fma.rn.f32 sx, tx, r2, sx;  fma.rn.f32 sz, tz, r2, sz;
      fma.rn.f32 sx, ex, r3, sx;  fma.rn.f32 sy, ey, r3, sy;  fma.rn.f32 sz, ez, r3, sz;  NORMALIZE(sx, sy, sz) }
    mov.f32 mr, 1.0;  mov.f32 mg, 1.0;  mov.f32 mb, 1.0;  mov.f32 tsum, 0.0;  mov.u32 nmir, 0;  mov.u32 wet, 0;  mov.u32 mask0, 3;  mov.f32 mz, 0.0;  mov.f32 level_, -1e9;
    mov.f32 shd, 1.0;  mov.f32 trt, 0.0;  mov.f32 trd, 0.0;  mov.f32 trf, 0.0;  mov.u32 trc, 0;  mov.f32 spark, 0.0;
    DUSTY(mov.u32 bent, 0;)
    BENDING(mov.u32 within, 0;  mov.u32 faces, 0;  mov.f32 gz, 0.0;  mov.f32 eps, 2e-3;)
    mov.f32 er, 0.0;  mov.f32 eg, 0.0;  mov.f32 eb, 0.0;
    mov.f32 ir, 0.0;  mov.f32 ig, 0.0;  mov.f32 ib, 0.0;
    mov.f32 sns, 0.0;  mov.f32 sdist, 0.0;  mov.f32 sv0, 0.0;  mov.f32 hw, 0.0;  mov.f32 hv, 0.0;  mov.f32 hd, 0.0;  mov.f32 hn, 0.0;

    // an eye in the water: the way to the first surface leads through it. It is four times as clear as from above. Where it
    // ends above the eye it ends everywhere: rays look for solid ground only, and the surface is a plane
    mov.f32 clarity, 1.0;  mov.u32 below, 0;  setp.ne.u32 brink, 0, 0;  CU(tu, P_SEA)  setp.eq.u32 p, tu, 0;  @p bra ASHORE;
    mov.f32 clarity, 0.25;  mov.u32 wet, 1;  mov.u32 below, 1;  mov.u32 mask0, UNDER;
    { .reg .u32 k_;  .reg .f32 f_, o_;  and.b32 k_, tu, 4095;  CP(a, P_PAL)  mad.wide.u32 a, k_, 16, a;  ld.global.v4.f32 {c0r, c0g, c0b, f_}, [a];
      shr.u32 k_, tu, 24;  cvt.rn.f32.u32 o_, k_;  mul.f32 o_, o_, 0.003921569;
      SKYLOW(r0, r1, r2, 0.0, 1.0, 0.0)  CLOUDED(r3, ox, oy, oz)  mul.f32 r4, r3, 0.35;
      fma.rn.f32 r0, scr, r4, r0;  fma.rn.f32 r1, scg, r4, r1;  fma.rn.f32 r2, scb, r4, r2;  mul.f32 r0, r0, o_;  mul.f32 r1, r1, o_;  mul.f32 r2, r2, o_;
      mul.f32 c0r, c0r, r0;  mul.f32 c0g, c0g, r1;  mul.f32 c0b, c0b, r2;
      shr.u32 k_, tu, 12;  and.b32 k_, k_, 4095;  cvt.rn.f32.u32 o_, k_;  mul.f32 f_, oy, 16.0;  cvt.rmi.f32.f32 f_, f_;  add.f32 f_, f_, o_;  mul.f32 level_, f_, 0.0625; }
ASHORE:
    // ---------------- primary visibility, followed through water and metal
PRIM:
    DUSTY(mov.f32 fromx, ox;  mov.f32 fromy, oy;  mov.f32 fromz, oz;)
    @sent bra SEEN;
    SEEK(mask0)
SEEN:
    SURFACE  setp.ne.u32 sent, 0, 0;  MOVING(mov.u32 crowd, 32;)
    setp.ne.u32 brink, below, 0;  setp.gt.and.f32 brink, dy, 1e-4, brink;  @!brink bra SUNKEN;
    { .reg .f32 t_, b_;  selp.f32 b_, th, 0.0, hit;  neg.f32 b_, b_;  fma.rn.f32 t_, dy, b_, oy;  sub.f32 t_, level_, t_;  max.f32 t_, t_, 0.0;  div.approx.f32 t_, t_, dy;
      add.f32 b_, b_, t_;  setp.lt.f32 brink, b_, 0.0;  not.pred p, hit;  or.pred brink, brink, p;  @!brink bra SUNKEN;
      fma.rn.f32 ox, dx, b_, ox;  fma.rn.f32 oy, dy, b_, oy;  fma.rn.f32 oz, dz, b_, oz;  mov.f32 th, t_;  setp.eq.u32 hit, 0, 0;
      mov.u32 mover, 0;  MOVING(mov.f32 swx, 0.0;  mov.f32 swz, 0.0;) }
SUNKEN:
    mov.u32 pmov, mover;  mov.u32 mold, 0;  mov.f32 mvx, 0.0;  mov.f32 mvy, 0.0;  mov.f32 mvz, 0.0;
#ifdef MOVERS
    setp.ne.u32 p, mover, 0;  @p bra MOVES;
    // swaying: the shift since the last picture lies at the end of its instance, at its foot and at its top
    setp.eq.f32 p, swx, 0.0;  setp.eq.and.f32 p, swz, 0.0, p;  not.pred q0_, hit;  or.pred p, p, q0_;  @p bra STANDS;
    { .reg .u32 i_, k_;  .reg .u64 a_;  .reg .f32 y_, lx_, lz_, hx_, hz_;
      call (i_), _optix_hitobject_get_instance_idx, ();  CP(a_, P_INST)  mad.wide.u32 a_, i_, 80, a_;  ld.global.v2.u32 {i_, k_}, [a_+72];
      ld.global.f32 y_, [a_+28];  sub.f32 y_, oy, y_;  UNHALF2(lx_, lz_, i_)  UNHALF2(hx_, hz_, k_)
      sub.f32 hx_, hx_, lx_;  fma.rn.f32 mvx, hx_, y_, lx_;  sub.f32 hz_, hz_, lz_;  fma.rn.f32 mvz, hz_, y_, lz_;
      mov.u32 pmov, 0x80000000;  mov.u32 mold, pmov;  bra STANDS; }
MOVES:
    // on something that moves: where was this point in the previous picture?
    { .reg .u64 a_, c_;  .reg .f32 m0, m1, m2, m3, x_, y_, z_, x0, y0, z0, k_;
      mov.f32 x0, ox;  mov.f32 y0, oy;  mov.f32 z0, oz;  mov.f32 x_, x0;  mov.f32 y_, y0;  mov.f32 z_, z0;    // CLOSEST has moved on to the hit
      CP(a_, P_MOTION)  mad.wide.u32 a_, mover, 64, a_;  ld.global.u64 c_, [a_+48];  ld.global.u32 mold, [a_+56];
      setp.eq.u64 p, c_, 0;  @p bra RIGID;
      mad.wide.u32 c_, mprim, 36, c_;  sub.f32 k_, 1.0, mvu;  sub.f32 k_, k_, mvv;
      ld.global.f32 m0, [c_];  ld.global.f32 m1, [c_+4];  ld.global.f32 m2, [c_+8];  mul.f32 x_, m0, k_;  mul.f32 y_, m1, k_;  mul.f32 z_, m2, k_;
      ld.global.f32 m0, [c_+12];  ld.global.f32 m1, [c_+16];  ld.global.f32 m2, [c_+20];  fma.rn.f32 x_, m0, mvu, x_;  fma.rn.f32 y_, m1, mvu, y_;  fma.rn.f32 z_, m2, mvu, z_;
      ld.global.f32 m0, [c_+24];  ld.global.f32 m1, [c_+28];  ld.global.f32 m2, [c_+32];  fma.rn.f32 x_, m0, mvv, x_;  fma.rn.f32 y_, m1, mvv, y_;  fma.rn.f32 z_, m2, mvv, z_;
    RIGID:
      ld.global.v4.f32 {m0, m1, m2, m3}, [a_];  DOT(mvx, m0, m1, m2, x_, y_, z_)  add.f32 mvx, mvx, m3;  sub.f32 mvx, mvx, x0;
      ld.global.v4.f32 {m0, m1, m2, m3}, [a_+16];  DOT(mvy, m0, m1, m2, x_, y_, z_)  add.f32 mvy, mvy, m3;  sub.f32 mvy, mvy, y0;
      ld.global.v4.f32 {m0, m1, m2, m3}, [a_+32];  DOT(mvz, m0, m1, m2, x_, y_, z_)  add.f32 mvz, mvz, m3;  sub.f32 mvz, mvz, z0; }
STANDS:
#endif
#ifdef DUST
    // straight from the eye, `blend` lays the particles over the picture, up to this depth
    setp.ne.u32 p, bent, 0;  @p bra BENTWAY;  mov.u32 bent, 1;
    mul.f32 r0, zv, th;  selp.f32 r0, r0, 1e6, hit;  CP(a, P_FRONT)  setp.eq.u64 p, a, 0;  @p bra NODUST;  mad.wide.u32 a, pix, 4, a;  st.global.f32 [a], r0;  bra NODUST;
BENTWAY:
    { .reg .f32 cr, cg, cb, t;  selp.f32 r0, th, 1e4, hit;
      DUSTRAY(fromx, fromy, fromz, dx, dy, dz, r0, cr, cg, cb, t)
      fma.rn.f32 er, mr, cr, er;  fma.rn.f32 eg, mg, cg, eg;  fma.rn.f32 eb, mb, cb, eb;  mul.f32 mr, mr, t;  mul.f32 mg, mg, t;  mul.f32 mb, mb, t; }
NODUST:
#endif
    setp.eq.u32 p, wet, 0;
    @p bra DRY;
    // the way through water: absorption, and light scattered back in the body colour
    selp.f32 r3, th, 60.0, hit;  mov.u32 wet, 0;  mul.f32 r3, r3, clarity;
    mul.f32 r0, r3, -0.62;  mul.f32 r1, r3, -0.26;  mul.f32 r2, r3, -0.22;
    ex2.approx.f32 r0, r0;  ex2.approx.f32 r1, r1;  ex2.approx.f32 r2, r2;
    mul.f32 r3, r3, -0.30;  ex2.approx.f32 r3, r3;  sub.f32 r3, 1.0, r3;
    mul.f32 c0v, mr, r3;  fma.rn.f32 er, c0v, c0r, er;  mul.f32 c0v, mg, r3;  fma.rn.f32 eg, c0v, c0g, eg;
    mul.f32 c0v, mb, r3;  fma.rn.f32 eb, c0v, c0b, eb;
    mul.f32 mr, mr, r0;  mul.f32 mg, mg, r1;  mul.f32 mb, mb, r2;
DRY:
#ifdef GLASS
    setp.eq.u32 p, within, 0;  not.pred p, p;  and.pred p, p, hit;  not.pred p, p;  @p bra CLEARWAY;
    mul.f32 r0, gsr, th;  mul.f32 r1, gsg, th;  mul.f32 r2, gsb, th;  ex2.approx.f32 r0, r0;  ex2.approx.f32 r1, r1;  ex2.approx.f32 r2, r2;
    mul.f32 mr, mr, r0;  mul.f32 mg, mg, r1;  mul.f32 mb, mb, r2;
CLEARWAY:
#endif
    @!brink bra UNBROKEN;
    // the surface from below: overhead the whole world above in a disc of light, further out a mirror
    add.f32 tsum, tsum, th;  BENDING(setp.eq.f32 p, gz, 0.0;  @p mul.f32 gz, zv, tsum;)
    mov.f32 foam, 0.0;  mov.f32 nx, 0.0;  mov.f32 ny, 1.0;  mov.f32 nz, 0.0;  WAVES
    { .reg .f32 c, k;  DOT(c, dx, dy, dz, nx, ny, nz)  max.f32 c, c, 1e-3;
      mul.f32 k, c, c;  sub.f32 k, 1.0, k;  fma.rn.f32 k, k, -1.7689, 1.0;  setp.gt.f32 p, k, 0.0;  @p bra ABOVE;
      mul.f32 k, c, -2.0;  fma.rn.f32 dx, nx, k, dx;  fma.rn.f32 dy, ny, k, dy;  fma.rn.f32 dz, nz, k, dz;  min.f32 dy, dy, -5e-3;  NORMALIZE(dx, dy, dz)
      mov.u32 wet, 1;  add.f32 oy, oy, -2e-3;  bra PRIM;
    ABOVE:
      sqrt.approx.f32 k, k;  mul.f32 c, c, -1.33;  add.f32 k, c, k;
      mul.f32 dx, dx, 1.33;  fma.rn.f32 dx, nx, k, dx;  mul.f32 dy, dy, 1.33;  fma.rn.f32 dy, ny, k, dy;  mul.f32 dz, dz, 1.33;  fma.rn.f32 dz, nz, k, dz;  max.f32 dy, dy, 5e-3;  NORMALIZE(dx, dy, dz) }
    mov.u32 below, 0;  mov.f32 clarity, 1.0;  mov.f32 level_, -1e9;  mov.u32 mask0, 3;  add.f32 oy, oy, 0.03;
    bra PRIM;
UNBROKEN:
    @hit bra PHIT;
OPENSKY:
#ifdef GLASS
    // a bent view moves with the glass, a straight one with what is behind it
    setp.eq.f32 p, gz, 0.0;  @p bra SKYBENT;  DOT(r0, dx, dy, dz, d0x, d0y, d0z)  setp.gt.f32 p, r0, 0.9999;  @!p mov.f32 mz, gz;
SKYBENT:
#endif
    SKYMAP(r0, r1, r2, r3, dx, dy, dz)
    fma.rn.f32 er, mr, r0, er;  fma.rn.f32 eg, mg, r1, eg;  fma.rn.f32 eb, mb, r2, eb;
    CV3(qx, qy, qz, P_SUN)  DOT(r0, dx, dy, dz, qx, qy, qz)          // sun disc behind the clouds
    sub.f32 r0, r0, 0.99993;  mul.f32 r0, r0, 50000.0;  max.f32 r0, r0, 0.0;  min.f32 r0, r0, 1.0;
    mul.f32 r0, r0, r3;  mul.f32 r0, r0, 60.0;
    mul.f32 r1, r0, mr;  fma.rn.f32 er, r1, scr, er;  mul.f32 r1, r0, mg;  fma.rn.f32 eg, r1, scg, eg;  mul.f32 r1, r0, mb;  fma.rn.f32 eb, r1, scb, eb;
    mov.f32 zv, 1e6;
    mov.u32 nid0, 255;  mov.u32 nq, 0;
    setp.gt.f32 p, mz, 0.0;  selp.u32 alb8, 1, 0, p;
    mov.f32 hl, 0.0;
    CP(a, P_RES)  mad.wide.u32 a, pix, 8, a;  mov.u32 w0, 0;  st.global.v2.u32 [a], {w0, w0};
    bra GUIDES;
PHIT:
    add.f32 tsum, tsum, th;
#ifdef GLASS
    // leaving: the voxel in question lies on this side of the surface
    setp.eq.u32 p, leaves, 1;  @p neg.f32 nx, nx;  @p neg.f32 ny, ny;  @p neg.f32 nz, nz;
    MATERIAL
    setp.eq.u32 p, leaves, 1;  @p neg.f32 nx, nx;  @p neg.f32 ny, ny;  @p neg.f32 nz, nz;
    setp.lt.f32 p, aw, -2.5;  setp.ne.and.u32 p, mask0, 1, p;
    @p bra GLASSY;
#else
    MATERIAL
#endif
    setp.ge.f32 p, aw, 0.0;
    @p bra SOLID;
    setp.ge.u32 p, nmir, 3;
    @p bra SOLID;
    setp.eq.f32 p, aw, -2.0;
    @p bra METAL;
#ifdef GLASS
    // water may share its geometry with glass: seen from below its inner faces are nothing, the way through it goes on
    setp.eq.f32 p, aw, -1.0;  setp.eq.and.u32 p, mask0, UNDER, p;  setp.lt.and.u32 p, faces, 24, p;  @!p bra NOTINSIDE;
    add.u32 faces, faces, 1;  mov.u32 wet, 1;  fma.rn.f32 ox, dx, 2e-3, ox;  fma.rn.f32 oy, dy, 2e-3, oy;  fma.rn.f32 oz, dz, 2e-3, oz;  bra PRIM;
NOTINSIDE:
#endif
    setp.ne.u32 p, mask0, 3;                               // lookup failed on solid ground: grey
    @p bra SOLID;
    setp.eq.f32 p, aw, -1.0;
    mov.u32 mask0, UNDER;                                  // under water: solid ground, and glass
    @p bra WATER;
    fma.rn.f32 ox, dx, 2e-3, ox;  fma.rn.f32 oy, dy, 2e-3, oy;  fma.rn.f32 oz, dz, 2e-3, oz;   // leaving water: straight on
    bra PRIM;
#ifdef GLASS
    // ---------------- glass: bent on the way in and out by its index (aw = -2.5 - index), or thrown back inside.
    // The mirror image on the outside is shaded like that of water
GLASSY:
    abs.f32 r0, ox;  abs.f32 r1, oz;  max.f32 r0, r0, r1;  fma.rn.f32 eps, r0, 6e-7, 2e-3;
#ifdef TEXTURES
    // Where its texture covers most of it (alpha: ice, the frame of a window) the body is a surface like any other,
    // with relief, gloss and light of its own; what lies behind only shines through the rest
    { .reg .u64 ta, tc, ts;  .reg .u32 fc, km;  .reg .pred q, level, xs;
      .reg .f32 s, t, ds, dt, w, l, co, a0, a1, b0, b1, bx, by, bz, k, kx, ky, kz, ka, kb, kc, kd, ke, kf, kr, kg, kh;
      LOOKUP(kr, kg, kh, UNCOVERED)
      // its normal map tilts the surface that bends the light
      mov.f32 bx, snx;  mov.f32 by, sny;  mov.f32 bz, snz;  setp.eq.u64 q, ts, 0;  @q bra EVEN;
      tex.grad.2d.v4.f32.f32 {ds, dt, l, w}, [ts, {s, t}], {a0, a1}, {b0, b1};
      fma.rn.f32 ds, ds, 2.0, -1.0;  fma.rn.f32 dt, dt, 2.0, -1.0;
      // through a clear pane the least grain of the map would show as noise: only what is steeper counts
      mul.f32 l, ds, ds;  fma.rn.f32 l, dt, dt, l;  setp.lt.f32 q, l, 1e-4;  @q bra EVEN;
      rsqrt.approx.f32 l, l;  fma.rn.f32 l, l, -0.06, 1.0;  max.f32 l, l, 0.0;  setp.ge.f32 q, k, 0.5;  @q mov.f32 l, 1.0;  mul.f32 ds, ds, l;  mul.f32 dt, dt, l;
      mul.f32 l, ds, ds;  fma.rn.f32 l, dt, dt, l;  sub.f32 l, 1.0, l;  max.f32 l, l, 0.05;  sqrt.approx.f32 l, l;
      mul.f32 bx, bx, l;  mul.f32 by, by, l;  mul.f32 bz, bz, l;  not.pred q, level;  and.pred xs, xs, q;
      @xs add.f32 bz, bz, ds;  @!xs add.f32 bx, bx, ds;  @level add.f32 bz, bz, dt;  @!level sub.f32 by, by, dt;
      NORMALIZE(bx, by, bz)
    EVEN:
      setp.ge.f32 q, k, 0.5;  @q bra COVERS;
      mov.f32 snx, bx;  mov.f32 sny, by;  mov.f32 snz, bz;  bra UNCOVERED;
    COVERS:
      mov.u32 skin, 1;  setp.gt.f32 q, k, 0.98;  @q bra COVERED;
      mov.f32 kx, ox;  mov.f32 ky, oy;  mov.f32 kz, oz;  mov.f32 ka, nx;  mov.f32 kb, ny;  mov.f32 kc, nz;  mov.f32 kd, snx;  mov.f32 ke, sny;  mov.f32 kf, snz;
      mov.f32 kr, ar;  mov.f32 kg, ag;  mov.f32 kh, ab;  mov.u32 km, mat;  mov.f32 s, dx;  mov.f32 t, dy;  mov.f32 a0, dz;  mov.f32 a1, 0.0;
      neg.f32 co, aw;  add.f32 co, co, -2.5;  setp.eq.u32 q, mask0, UNDER;  mul.f32 l, co, 0.7519;  @q mov.f32 co, l;           // the index, against water
      setp.ne.u32 q, leaves, 0;  @q bra BEHIND;
      // bent on the way in ...
      rcp.approx.f32 b0, co;  DOT(w, dx, dy, dz, bx, by, bz)  neg.f32 w, w;  max.f32 w, w, 1e-3;
      mul.f32 l, w, w;  sub.f32 l, 1.0, l;  mul.f32 l, l, b0;  mul.f32 l, l, b0;  sub.f32 l, 1.0, l;  max.f32 l, l, 0.0;  sqrt.approx.f32 l, l;  mul.f32 w, w, b0;  sub.f32 w, w, l;
      mul.f32 dx, dx, b0;  fma.rn.f32 dx, bx, w, dx;  mul.f32 dy, dy, b0;  fma.rn.f32 dy, by, w, dy;  mul.f32 dz, dz, b0;  fma.rn.f32 dz, bz, w, dz;
      DOT(w, dx, dy, dz, nx, ny, nz)  add.f32 w, w, 0.01;  max.f32 w, w, 0.0;  neg.f32 w, w;  fma.rn.f32 dx, nx, w, dx;  fma.rn.f32 dy, ny, w, dy;  fma.rn.f32 dz, nz, w, dz;  NORMALIZE(dx, dy, dz)
      fma.rn.f32 ox, dx, eps, ox;  fma.rn.f32 oy, dy, eps, oy;  fma.rn.f32 oz, dz, eps, oz;
      MOVING(mov.u32 crowd, 0;)  CLOSEST(8)  MOVING(mov.u32 crowd, 32;)  // only its own faces: the way out
      @!hit bra BEHIND;  mov.f32 a1, th;
      setp.ne.u32 q, leaves, 0;  @q bra OUTSIDE;
    OUTSIDE:                                                             // ... and out, or thrown back inside
      // start just inside: ground may touch the glass, and the next ray does not see glass
      mul.f32 w, eps, -2.0;  fma.rn.f32 ox, dx, w, ox;  fma.rn.f32 oy, dy, w, oy;  fma.rn.f32 oz, dz, w, oz;
      DOT(w, dx, dy, dz, snx, sny, snz)  neg.f32 w, w;  max.f32 w, w, 1e-3;
      mul.f32 l, w, w;  sub.f32 l, 1.0, l;  mul.f32 l, l, co;  mul.f32 l, l, co;  sub.f32 l, 1.0, l;  setp.gt.f32 q, l, 0.0;  @q bra THROUGH;
      add.f32 l, w, w;  fma.rn.f32 dx, snx, l, dx;  fma.rn.f32 dy, sny, l, dy;  fma.rn.f32 dz, snz, l, dz;  NORMALIZE(dx, dy, dz)  bra BEHIND;
    THROUGH:
      sqrt.approx.f32 l, l;  mul.f32 w, w, co;  sub.f32 l, w, l;
      mul.f32 dx, dx, co;  fma.rn.f32 dx, snx, l, dx;  mul.f32 dy, dy, co;  fma.rn.f32 dy, sny, l, dy;  mul.f32 dz, dz, co;  fma.rn.f32 dz, snz, l, dz;  NORMALIZE(dx, dy, dz)
    BEHIND:
      fma.rn.f32 ox, dx, eps, ox;  fma.rn.f32 oy, dy, eps, oy;  fma.rn.f32 oz, dz, eps, oz;
      // coloured by the length of the way
#define FADES(c) max.f32 c, c, 1e-4;  lg2.approx.f32 c, c;  mul.f32 c, c, a1;  ex2.approx.f32 c, c;
      FADES(kr)  FADES(kg)  FADES(kh)
      REFLECTION(0.0)
      sub.f32 l, 1.0, k;  mul.f32 r0, l, mr;  mul.f32 r0, r0, kr;  fma.rn.f32 er, r0, gr, er;  mul.f32 r0, l, mg;  mul.f32 r0, r0, kg;  fma.rn.f32 eg, r0, gg, eg;  mul.f32 r0, l, mb;  mul.f32 r0, r0, kh;  fma.rn.f32 eb, r0, gb, eb;
      mov.f32 dx, s;  mov.f32 dy, t;  mov.f32 dz, a0;
      mov.f32 ox, kx;  mov.f32 oy, ky;  mov.f32 oz, kz;  mov.f32 nx, ka;  mov.f32 ny, kb;  mov.f32 nz, kc;  mov.f32 snx, kd;  mov.f32 sny, ke;  mov.f32 snz, kf;  mov.u32 mat, km;
    COVERED:
      mul.f32 mr, mr, k;  mul.f32 mg, mg, k;  mul.f32 mb, mb, k;  mov.f32 aw, 0.0;  mov.u32 leaves, 0;  mov.u32 trimat, mat;  bra SOLID;
    UNCOVERED: }
#endif
    setp.eq.f32 p, gz, 0.0;  @p mul.f32 gz, zv, tsum;
    add.u32 faces, faces, 1;  setp.gt.u32 p, faces, 24;  @p bra OPENSKY;
    neg.f32 eta, aw;  add.f32 eta, eta, -2.5;                         // the index
    setp.eq.u32 p, mask0, UNDER;  mul.f32 r0, eta, 0.7519;  @p mov.f32 eta, r0;                                   // against water
    sub.f32 r0, eta, 1.0;  add.f32 r1, eta, 1.0;  div.approx.f32 f0_, r0, r1;  mul.f32 f0_, f0_, f0_;
    setp.eq.u32 p, coarse, 0;  @p bra FINE;
    // so far away that only its colour counts
    mul.f32 mr, mr, ar;  mul.f32 mg, mg, ag;  mul.f32 mb, mb, ab;
    setp.eq.u32 p, mask0, UNDER;  mov.u32 mask0, 1;  @p mov.u32 wet, 1;  @p bra STRAIGHT;
    { .reg .f32 c, x, y, z;                                            // and the sky in it
      DOT(c, dx, dy, dz, nx, ny, nz)  add.f32 r0, c, 1.0;  max.f32 r0, r0, 0.0;  min.f32 r0, r0, 1.0;  mul.f32 r1, r0, r0;  mul.f32 r1, r1, r1;  mul.f32 r1, r1, r0;  sub.f32 r0, 1.0, f0_;  fma.rn.f32 F, r0, r1, f0_;
      mul.f32 c, c, -2.0;  fma.rn.f32 x, nx, c, dx;  fma.rn.f32 y, ny, c, dy;  max.f32 y, y, 0.03;  fma.rn.f32 z, nz, c, dz;  NORMALIZE(x, y, z)
      SKYMAP(r0, r1, r2, r3, x, y, z)
      mul.f32 r3, F, mr;  fma.rn.f32 er, r3, r0, er;  mul.f32 r3, F, mg;  fma.rn.f32 eg, r3, r1, eg;  mul.f32 r3, F, mb;  fma.rn.f32 eb, r3, r2, eb;
      sub.f32 r0, 1.0, F;  mul.f32 mr, mr, r0;  mul.f32 mg, mg, r0;  mul.f32 mb, mb, r0; }
STRAIGHT:
    setp.eq.u32 p, mask0, UNDER;  setp.eq.and.u32 p, within, 0, p;  @p mov.u32 wet, 1;                            // back in the water
    fma.rn.f32 ox, dx, eps, ox;  fma.rn.f32 oy, dy, eps, oy;  fma.rn.f32 oz, dz, eps, oz;
    bra PRIM;
FINE:
    setp.ne.u32 p, leaves, within;  @p bra STRAIGHT;                   // two bodies in one place, or the eye inside one
    setp.eq.u32 p, within, 0;  @p bra ENTERS;
    // where the next body begins at this very place there is no surface at all
    { .reg .u32 h_;  .reg .f32 x_, y_, z_, e_;
      mul.f32 e_, eps, -0.15;  fma.rn.f32 x_, dx, e_, ox;  fma.rn.f32 y_, dy, e_, oy;  fma.rn.f32 z_, dz, e_, oz;  mul.f32 e_, eps, 0.3;
      TRAVERSE(x_, y_, z_, dx, dy, dz, e_, 29, mask0)  call (h_), _optix_hitobject_is_hit, ();  setp.eq.u32 p, h_, 0;  @p bra FREE;
      { .reg .u32 m_;  and.b32 m_, mask0, 10;  TRAVERSE(x_, y_, z_, dx, dy, dz, e_, 29, m_) }  call (h_), _optix_hitobject_is_hit, ();  setp.ne.u32 p, h_, 0;  @p bra STRAIGHT;
      // solid ground touches the glass: it is seen directly, without a gap of air that would mirror
      mov.f32 ox, x_;  mov.f32 oy, y_;  mov.f32 oz, z_;  mov.u32 mask0, 1;  bra PRIM;
    FREE: }
    { .reg .f32 c, k, g;
      DOT(c, dx, dy, dz, snx, sny, snz)  neg.f32 c, c;  max.f32 c, c, 1e-3;
      mul.f32 k, c, c;  sub.f32 k, 1.0, k;  mul.f32 k, k, eta;  mul.f32 k, k, eta;  sub.f32 k, 1.0, k;
      setp.gt.f32 p, k, 0.0;  @p bra OUTWARD;
      add.f32 k, c, c;  fma.rn.f32 dx, snx, k, dx;  fma.rn.f32 dy, sny, k, dy;  fma.rn.f32 dz, snz, k, dz;
      DOT(g, dx, dy, dz, nx, ny, nz)  sub.f32 g, 0.01, g;  max.f32 g, g, 0.0;                      // stays inside
      fma.rn.f32 dx, nx, g, dx;  fma.rn.f32 dy, ny, g, dy;  fma.rn.f32 dz, nz, g, dz;  NORMALIZE(dx, dy, dz)
      fma.rn.f32 ox, nx, eps, ox;  fma.rn.f32 oy, ny, eps, oy;  fma.rn.f32 oz, nz, eps, oz;
      bra PRIM;
    OUTWARD:
      sqrt.approx.f32 k, k;  mul.f32 c, c, eta;  sub.f32 k, c, k;
      mul.f32 dx, dx, eta;  mul.f32 dy, dy, eta;  mul.f32 dz, dz, eta;
      fma.rn.f32 dx, snx, k, dx;  fma.rn.f32 dy, sny, k, dy;  fma.rn.f32 dz, snz, k, dz;
      DOT(g, dx, dy, dz, nx, ny, nz)  add.f32 g, g, 0.01;  max.f32 g, g, 0.0;  neg.f32 g, g;
      fma.rn.f32 dx, nx, g, dx;  fma.rn.f32 dy, ny, g, dy;  fma.rn.f32 dz, nz, g, dz;  NORMALIZE(dx, dy, dz) }
    mov.u32 within, 0;
    bra STRAIGHT;
ENTERS:
    max.f32 r0, ar, 1e-4;  lg2.approx.f32 gsr, r0;  max.f32 r0, ag, 1e-4;  lg2.approx.f32 gsg, r0;  max.f32 r0, ab, 1e-4;  lg2.approx.f32 gsb, r0;
    rcp.approx.f32 eta, eta;
    { .reg .f32 c, k, g;
      DOT(c, dx, dy, dz, snx, sny, snz)  neg.f32 c, c;  max.f32 c, c, 1e-3;  min.f32 c, c, 1.0;
      sub.f32 k, 1.0, c;  mul.f32 g, k, k;  mul.f32 g, g, g;  mul.f32 k, g, k;  mul.f32 g, f0_, 50.0;  min.f32 g, g, 1.0;  sub.f32 g, g, f0_;  fma.rn.f32 F, g, k, f0_;
      mul.f32 k, c, c;  sub.f32 k, 1.0, k;  mul.f32 k, k, eta;  mul.f32 k, k, eta;  sub.f32 k, 1.0, k;  sqrt.approx.f32 k, k;
      mul.f32 g, c, eta;  sub.f32 k, g, k;
      mul.f32 ex, dx, eta;  fma.rn.f32 ex, snx, k, ex;  mul.f32 ey, dy, eta;  fma.rn.f32 ey, sny, k, ey;  mul.f32 ez, dz, eta;  fma.rn.f32 ez, snz, k, ez;
      DOT(g, ex, ey, ez, nx, ny, nz)  add.f32 g, g, 0.01;  max.f32 g, g, 0.0;  neg.f32 g, g;
      fma.rn.f32 ex, nx, g, ex;  fma.rn.f32 ey, ny, g, ey;  fma.rn.f32 ez, nz, g, ez;  NORMALIZE(ex, ey, ez)
      add.f32 k, c, c;  fma.rn.f32 dx, snx, k, dx;  fma.rn.f32 dy, sny, k, dy;  fma.rn.f32 dz, snz, k, dz;
      DOT(g, dx, dy, dz, nx, ny, nz)  sub.f32 g, 0.01, g;  max.f32 g, g, 0.0;
      fma.rn.f32 dx, nx, g, dx;  fma.rn.f32 dy, ny, g, dy;  fma.rn.f32 dz, nz, g, dz;  NORMALIZE(dx, dy, dz) }
    mov.f32 c1r, ox;  mov.f32 c1g, oy;  mov.f32 c1b, oz;
    fma.rn.f32 ox, nx, eps, ox;  fma.rn.f32 oy, ny, eps, oy;  fma.rn.f32 oz, nz, eps, oz;
    mov.u32 within, 1;
    bra MIRRORED;
#endif
METAL:
    LIFT
    setp.eq.f32 p, mz, 0.0;  @p mul.f32 mz, zv, tsum;                 // a curved mirror moves with its surface
    DOT(r0, dx, dy, dz, nx, ny, nz)
    add.f32 r1, r0, 1.0;  max.f32 r1, r1, 0.0;  min.f32 r1, r1, 1.0;  mul.f32 r2, r1, r1;  mul.f32 r2, r2, r2;  mul.f32 r2, r2, r1;
    sub.f32 r3, 1.0, ar;  fma.rn.f32 ar, r3, r2, ar;  sub.f32 r3, 1.0, ag;  fma.rn.f32 ag, r3, r2, ag;  sub.f32 r3, 1.0, ab;  fma.rn.f32 ab, r3, r2, ab;
    mul.f32 mr, mr, ar;  mul.f32 mg, mg, ag;  mul.f32 mb, mb, ab;
    mul.f32 r0, r0, -2.0;
    fma.rn.f32 dx, nx, r0, dx;  fma.rn.f32 dy, ny, r0, dy;  fma.rn.f32 dz, nz, r0, dz;  NORMALIZE(dx, dy, dz)
    add.u32 nmir, nmir, 1;
    bra PRIM;
WATER:
    // body colour lit by the sky; used by the refracted ray above
    SKYLOW(r0, r1, r2, 0.0, 1.0, 0.0)
    CLOUDED(r3, ox, oy, oz)  mul.f32 r4, r3, 0.35;
    fma.rn.f32 r0, scr, r4, r0;  fma.rn.f32 r1, scg, r4, r1;  fma.rn.f32 r2, scb, r4, r2;
    mul.f32 c0r, ar, r0;  mul.f32 c0g, ag, r1;  mul.f32 c0b, ab, r2;
    mov.f32 clarity, 1.0;  BENDING(mov.u32 within, 0;)
    mov.f32 foam, 0.0;
    setp.lt.f32 p, ny, 0.2;
    @p bra STEEP;
    mov.f32 level_, oy;
    SHORE
    mov.f32 nx, snx;  mov.f32 ny, sny;  mov.f32 nz, snz;  max.f32 ny, ny, 0.1;    // the smooth one: no facets in bent water
    WAVES
    bra CALM;
STEEP:
    FALLING
CALM:
    setp.le.f32 p, foam, 0.01;  @p bra FOAMLESS;
    // foam: white, lit by sun and sky where nothing covers it; it hides what is below
    { .reg .f32 x_, y_, z_, f0_, f1_;  .reg .u32 h_;  fma.rn.f32 x_, nx, 0.02, ox;  fma.rn.f32 y_, ny, 0.02, oy;  fma.rn.f32 z_, nz, 0.02, oz;  mov.f32 f0_, 0.0;  mov.f32 f1_, 1.0;
      { CROWDED(cm_, 11)  TRAVERSE(x_, y_, z_, f0_, f1_, f0_, 1e6, 13, cm_) }  call (h_), _optix_hitobject_is_hit, ();  setp.ne.u32 p, h_, 0;  @p bra FOAMLESS;
      SKYLOW(r0, r1, r2, 0.0, 1.0, 0.0)  mov.f32 f1_, 0.0;
      { CROWDED(cm_, 1)  TRAVERSE(x_, y_, z_, sx, sy, sz, 1e6, 13, cm_) }  call (h_), _optix_hitobject_is_hit, ();  setp.ne.u32 p, h_, 0;  @p bra FOAMSHADE;
      DOT(f1_, nx, ny, nz, sx, sy, sz)  max.f32 f1_, f1_, 0.0;  fma.rn.f32 f1_, f1_, 0.8, 0.2;  mul.f32 f1_, f1_, r3;
    FOAMSHADE:
      fma.rn.f32 r0, scr, f1_, r0;  fma.rn.f32 r1, scg, f1_, r1;  fma.rn.f32 r2, scb, f1_, r2;  mul.f32 f0_, foam, 0.82;
      mul.f32 r0, r0, f0_;  fma.rn.f32 er, r0, mr, er;  mul.f32 r1, r1, f0_;  fma.rn.f32 eg, r1, mg, eg;  mul.f32 r2, r2, f0_;  fma.rn.f32 eb, r2, mb, eb;
      sub.f32 f0_, 1.0, foam;  mul.f32 mr, mr, f0_;  mul.f32 mg, mg, f0_;  mul.f32 mb, mb, f0_; }
FOAMLESS:
    DOT(r0, dx, dy, dz, nx, ny, nz)
    min.f32 r0, r0, -0.01;
    add.f32 r1, r0, 1.0;  mul.f32 r2, r1, r1;  mul.f32 r2, r2, r2;  mul.f32 r2, r2, r1;  fma.rn.f32 F, r2, 0.98, 0.02;
    // refracted direction, kept while the mirror image is shaded
    { .reg .f32 k, c;  mul.f32 k, r0, r0;  sub.f32 k, 1.0, k;  fma.rn.f32 k, k, -0.5653, 1.0;  sqrt.approx.f32 k, k;
      fma.rn.f32 c, r0, -0.7519, 0.0;  sub.f32 c, c, k;
      mul.f32 ex, dx, 0.7519;  fma.rn.f32 ex, nx, c, ex;  mul.f32 ey, dy, 0.7519;  fma.rn.f32 ey, ny, c, ey;  mul.f32 ez, dz, 0.7519;  fma.rn.f32 ez, nz, c, ez; }
    mov.f32 c1r, ox;  mov.f32 c1g, oy;  mov.f32 c1b, oz;
    mul.f32 r0, r0, -2.0;
    fma.rn.f32 dx, nx, r0, dx;  fma.rn.f32 dy, ny, r0, dy;  fma.rn.f32 dz, nz, r0, dz;  max.f32 dy, dy, 5e-3;  NORMALIZE(dx, dy, dz)
    add.f32 oy, oy, 2e-3;
    BENDING(mov.f32 eps, 2e-3;)
MIRRORED:
    REFLECTION(14.0)
    mul.f32 r0, F, mr;  fma.rn.f32 er, r0, gr, er;  mul.f32 r0, F, mg;  fma.rn.f32 eg, r0, gg, eg;  mul.f32 r0, F, mb;  fma.rn.f32 eb, r0, gb, eb;
    sub.f32 r0, 1.0, F;  mul.f32 mr, mr, r0;  mul.f32 mg, mg, r0;  mul.f32 mb, mb, r0;
    mov.f32 dx, ex;  mov.f32 dy, ey;  mov.f32 dz, ez;
#ifdef GLASS
    fma.rn.f32 ox, dx, eps, c1r;  fma.rn.f32 oy, dy, eps, c1g;  fma.rn.f32 oz, dz, eps, c1b;
    setp.eq.u32 p, within, 1;  @p bra PRIM;
#else
    fma.rn.f32 ox, dx, 2e-3, c1r;  fma.rn.f32 oy, dy, 2e-3, c1g;  fma.rn.f32 oz, dz, 2e-3, c1b;
#endif
    mov.u32 wet, 1;
    add.u32 nmir, nmir, 1;
    bra PRIM;
SOLID:
    LIFT
    // what this material does beyond its colour (pyr_set_trait): light through it, a film of colours, a flickering glow
    and.b32 tu, flags, 64;  setp.eq.u32 p, tu, 0;  @p bra PLAIN;
    { .reg .u32 k_;  .reg .f32 f_;  setp.gt.u32 p, trimat, 4095;  sub.u32 k_, trimat, 4096;  selp.b32 k_, k_, mat, p;  setp.eq.u32 p, k_, 0;  @p bra PLAIN;
      CP(a, P_PAL)  mad.wide.u32 a, k_, 16, a;  ld.global.f32 trt, [a+262144];  ld.global.f32 trd, [a+262148];  ld.global.f32 trf, [a+262152];  ld.global.u32 trc, [a+262156];
      shr.u32 k_, trc, 24;  setp.eq.u32 p, k_, 0;  @p bra PLAIN;  cvt.rn.f32.u32 r1, k_;  mul.f32 r1, r1, 0.003921569;  FLAME(f_, ox, oy, oz)  add.f32 f_, f_, -1.0;  fma.rn.f32 f_, f_, r1, 1.0;  setp.gt.f32 p, aw, 0.0;  @p mul.f32 aw, aw, f_; }
PLAIN:
#ifdef TEXTURES                                               // a kernel of its own: untextured worlds are 0.6 ms faster without
    // ---------------- textures: one tile per unit on the plane the surface faces, seen through the
    // footprint of the pixel. Surface map: normal x y, roughness, reflectance (from 230/255: metal).
    // The normal bends sun and mirror image, not the filtered light.
    mov.f32 pnl, -1.0;  mov.f32 spr, 0.0;  mov.f32 spg, 0.0;  mov.f32 spb, 0.0;
    mov.f32 glr, 0.0;  mov.f32 glg, 0.0;  mov.f32 glb, 0.0;
    {
        .reg .u64 ta, tc, ts;
        .reg .u32 fc;
        .reg .pred q, level, xs, metal;
        .reg .f32 dent, m;                                     // sunlight left in the relief, share of the soft mirror
        .reg .f32 s, t, ds, dt, w, l, co, a0, a1, b0, b1, bx, by, bz, rough, f0, fr, fg, fb, nv, nl, nh, k, a2, hx, hy, hz;
        LOOKUP(ar, ag, ab, TEXEND)
        // relief: alpha is the height, 0 lies a quarter unit below. Walk down the ray until it is
        // under the relief; flat texels end here, and so does what is too small to show depth
        mov.f32 dent, 1.0;
        setp.gt.f32 q, k, 0.98;  setp.gt.or.f32 q, w, 0.02, q;  BENDING(setp.ne.or.u32 q, skin, 0, q;)  @q bra RELIEFEND;
        {
            .reg .f32 z, h, hp, ps, pt, qs, qt, D, ls, lt;
            .reg .u32 i;
            mul.f32 D, w, -50.0;  fma.rn.f32 D, D, 0.25, 0.25;
            min.f32 l, co, 5.0;  mul.f32 l, l, D;  mul.f32 ps, ds, l;  mul.f32 pt, dt, l;
            mov.f32 z, 0.0;  sub.f32 h, 1.0, k;  mov.u32 i, 0;
          RELIEF:
            add.f32 z, z, 0.05;
            fma.rn.f32 qs, ps, z, s;  fma.rn.f32 qt, pt, z, t;
            tex.grad.2d.v4.f32.f32 {ar, ag, ab, k}, [tc, {qs, qt}], {a0, a1}, {b0, b1};
            sub.f32 h, 1.0, k;  add.u32 i, i, 1;
            setp.gt.f32 q, h, z;  setp.lt.and.u32 q, i, 20, q;  @q bra RELIEF;
            mov.f32 hp, 0.05;  mov.u32 i, 0;                        // halve the last step
          RELIEFIN:
            mul.f32 hp, hp, 0.5;  setp.gt.f32 q, h, z;  neg.f32 h, hp;  selp.f32 h, hp, h, q;  add.f32 z, z, h;
            fma.rn.f32 qs, ps, z, s;  fma.rn.f32 qt, pt, z, t;
            tex.grad.2d.v4.f32.f32 {ar, ag, ab, k}, [tc, {qs, qt}], {a0, a1}, {b0, b1};
            sub.f32 h, 1.0, k;  add.u32 i, i, 1;  setp.lt.u32 q, i, 5;  @q bra RELIEFIN;
            mov.f32 s, qs;  mov.f32 t, qt;
            // the same way up to the sun
            DOT(l, nx, ny, nz, sx, sy, sz)  setp.lt.f32 q, l, 0.05;  setp.lt.or.f32 q, z, 0.02, q;  @q bra RELIEFEND;
            max.f32 l, l, 0.2;  div.approx.f32 l, D, l;  mul.f32 l, l, z;
            selp.f32 ls, sz, sx, xs;  selp.f32 ls, sx, ls, level;  neg.f32 lt, sy;  selp.f32 lt, sz, lt, level;
            mul.f32 ls, ls, l;  mul.f32 lt, lt, l;
            mov.f32 hp, 0.0;
            mov.u32 i, 1;
          SUNWARD:
            cvt.rn.f32.u32 l, i;  mul.f32 l, l, 0.2;
            fma.rn.f32 qs, ls, l, s;  fma.rn.f32 qt, lt, l, t;
            tex.grad.2d.v4.f32.f32 {h, h, h, k}, [tc, {qs, qt}], {a0, a1}, {b0, b1};
            sub.f32 l, 1.0, l;  mul.f32 l, l, z;  add.f32 k, k, -1.0;  add.f32 k, k, l;  max.f32 hp, hp, k;
            add.u32 i, i, 1;  setp.lt.u32 q, i, 5;  @q bra SUNWARD;
            fma.rn.f32 dent, hp, -14.0, 1.2;  max.f32 dent, dent, 0.0;  min.f32 dent, dent, 1.0;
        }
      RELIEFEND:
        setp.eq.u64 q, ts, 0;  @q bra TEXEND;
        tex.grad.2d.v4.f32.f32 {ds, dt, rough, f0}, [ts, {s, t}], {a0, a1}, {b0, b1};
        fma.rn.f32 ds, ds, 2.0, -1.0;  fma.rn.f32 dt, dt, 2.0, -1.0;
        // wet, where nothing is above: darker and smoother, and in hollows (a pattern of the place) water stands, level and
        // with rings of the drops in it. What sways or walks holds none
        .reg .f32 sno_;  CF(l, P_WET)  CF(sno_, P_SNOW)  max.f32 w, l, sno_;  setp.le.f32 q, w, 0.0;  setp.gt.or.f32 q, f0, 0.9, q;  @q bra DRYLAND;
        // foliage carries snow on its upright faces, too: `side_`
        .reg .u32 side_;  mov.u32 side_, 0;  setp.ge.f32 q, ny, 0.3;  @q bra CATCHES;
        setp.le.f32 q, sno_, 0.0;  setp.ge.or.f32 q, trd, 0.0, q;  setp.lt.or.f32 q, ny, -0.5, q;  MOVING(setp.ne.or.u32 q, mover, 0, q;)  @q bra DRYLAND;  mov.u32 side_, 1;
      CATCHES:
        {
            .reg .f32 up0_, up1_, x_, y_, z_, gx, gz, pool_;
            mov.f32 up0_, 0.0;  mov.f32 up1_, 1.0;
            // a leaning blade must not count as its own roof, or the wind would switch its snow on and off
            mov.f32 x_, ox;  mov.f32 y_, oy;  mov.f32 z_, oz;  setp.lt.f32 q, trd, 0.0;  @q fma.rn.f32 x_, nx, 0.06, x_;  @q fma.rn.f32 z_, nz, 0.06, z_;  setp.ne.u32 q, side_, 0;  @q add.f32 y_, y_, 0.6;
            { CROWDED(cm_, 11)  .reg .u32 h_;  TRAVERSE(x_, y_, z_, up0_, up1_, up0_, 1e6, 13, cm_)  call (h_), _optix_hitobject_is_hit, ();  setp.ne.u32 q, h_, 0; }  @q bra DRYLAND;   // water and glass cover, too
            setp.le.f32 q, sno_, 0.0;  MOVING(setp.ne.or.u32 q, mover, 0, q;)  @q bra THAWED;
            // snow: grows from patches to a closed blanket, evens out what it covers, and sparkles from near
            { .reg .f32 u_, v_;  fma.rn.f32 u_, oy, 0.7, ox;  fma.rn.f32 v_, oy, 0.6, oz;  DRIFT(z_, u_, v_, 0.55)  DRIFT(x_, u_, v_, 1.7)  fma.rn.f32 z_, x_, 0.5, z_;  DRIFT(x_, u_, v_, 6.3)  fma.rn.f32 z_, x_, 0.2, z_; }
            mul.f32 z_, z_, 0.35;  fma.rn.f32 z_, sno_, 2.0, z_;  add.f32 z_, z_, -0.5;  max.f32 x_, ar, ag;  fma.rn.f32 z_, x_, -0.25, z_;  mul.f32 z_, z_, 3.0;  max.f32 z_, z_, 0.0;  min.f32 z_, z_, 1.0;
            setp.eq.u32 q, side_, 0;  @q bra LEVELSNOW;
            // on upright foliage it lies along the upper edges: does the leaf go on a little higher up? Between them clumps stick to it
            { .reg .f32 h_, ax_, ay_, az_, bx_, by_, bz_, l_, o_;  .reg .u32 c_;  fma.rn.f32 h_, z_, 0.09, 0.03;  mul.f32 h_, h_, sno_;  add.f32 h_, h_, 0.004;
              fma.rn.f32 ax_, nx, 0.02, ox;  fma.rn.f32 ay_, ny, 0.02, oy;  fma.rn.f32 az_, nz, 0.02, oz;
              mul.f32 bx_, nx, -0.04;  fma.rn.f32 by_, ny, -0.04, h_;  mul.f32 bz_, nz, -0.04;  mov.f32 o_, 1.0;
              { CROWDED(cm_, 1)  TRAVERSE(ax_, ay_, az_, bx_, by_, bz_, o_, 13, cm_) }  call (c_), _optix_hitobject_is_hit, ();  setp.eq.u32 q, c_, 0;
              // clumps stick to what is lighter than the rest of its texture, so they follow what is drawn there
              { .reg .f32 u_, v_, n_, e_;  fma.rn.f32 u_, oz, 1.7, ox;  mul.f32 v_, oy, 1.4;  DRIFT(l_, u_, v_, 3.7)  mov.f32 n_, 1.0;  mov.f32 e_, 0.0;
                tex.grad.2d.v4.f32.f32 {u_, v_, e_, n_}, [tc, {s, t}], {n_, e_}, {e_, n_};  add.f32 u_, u_, v_;  add.f32 n_, ar, ag;  max.f32 u_, u_, 0.02;  div.approx.f32 n_, n_, u_;  add.f32 n_, n_, -1.0;  max.f32 n_, n_, -1.0;  min.f32 n_, n_, 1.0;  fma.rn.f32 l_, n_, 1.5, l_; }  fma.rn.f32 l_, sno_, 0.9, l_;  add.f32 l_, l_, -1.15;  mul.f32 l_, l_, 5.0;  max.f32 l_, l_, 0.0;  min.f32 l_, l_, 0.85;
              mul.f32 l_, l_, z_;  selp.f32 z_, 1.0, l_, q; }
            mov.f32 x_, 1.0;  bra SNOWED;
        LEVELSNOW:
            add.f32 x_, ny, -0.4;  mul.f32 x_, x_, 4.0;  max.f32 x_, x_, 0.0;  min.f32 x_, x_, 1.0;
        SNOWED:
            mul.f32 pool_, z_, x_;  fma.rn.f32 x_, pool_, -0.8, 1.0;  mul.f32 trt, trt, x_;
            sub.f32 x_, 0.86, ar;  fma.rn.f32 ar, x_, pool_, ar;  sub.f32 x_, 0.89, ag;  fma.rn.f32 ag, x_, pool_, ag;  sub.f32 x_, 0.94, ab;  fma.rn.f32 ab, x_, pool_, ab;
            fma.rn.f32 x_, pool_, -0.8, 1.0;  mul.f32 ds, ds, x_;  mul.f32 dt, dt, x_;  sub.f32 x_, 0.62, rough;  fma.rn.f32 rough, x_, pool_, rough;  sub.f32 x_, 0.03, f0;  fma.rn.f32 f0, x_, pool_, f0;  sub.f32 x_, 1.0, dent;  fma.rn.f32 dent, x_, pool_, dent;
            mul.f32 l, l, 0.0;
            CF(x_, P_EYE+12)  mul.f32 x_, x_, tsum;  fma.rn.f32 x_, x_, -60.0, 1.2;  setp.le.f32 q, x_, 0.0;  @q bra THAWED;  min.f32 x_, x_, 1.0;
            { .reg .s32 i_, j_;  .reg .u32 h_;  .reg .f32 e_, f_;  mul.f32 e_, ox, 70.0;  cvt.rmi.s32.f32 i_, e_;  mul.f32 e_, oz, 70.0;  cvt.rmi.s32.f32 j_, e_;  mul.lo.s32 i_, i_, 73856093;  mul.lo.s32 j_, j_, 19349663;  xor.b32 i_, i_, j_;  mov.b32 h_, i_;  SCRAMBLE(h_)
              shr.u32 h_, h_, 8;  cvt.rn.f32.u32 e_, h_;  mul.f32 e_, e_, 5.9604645e-8;  fma.rn.f32 e_, dx, 2.3, e_;  fma.rn.f32 e_, dy, 1.7, e_;  fma.rn.f32 e_, dz, 2.9, e_;  cvt.rmi.f32.f32 f_, e_;  sub.f32 e_, e_, f_;      // each grain mirrors the sun to its own side
              add.f32 e_, e_, -0.5;  abs.f32 e_, e_;  fma.rn.f32 e_, e_, -90.0, 1.0;  max.f32 e_, e_, 0.0;  mul.f32 e_, e_, x_;  mul.f32 e_, e_, pool_;  mul.f32 spark, e_, 2.5; }
        THAWED:
            setp.le.f32 q, l, 0.0;  @q bra DRYLAND;
            mov.f32 pool_, 0.0;  setp.lt.f32 q, ny, 0.95;  MOVING(setp.ne.or.u32 q, limp, 0, q;)  @q bra FILM;
            { .reg .f32 xw_, zw_;  CF(xw_, P_WAVE)  add.f32 xw_, xw_, ox;  CF(zw_, P_WAVE+4)  add.f32 zw_, zw_, oz;
            mul.f32 x_, zw_, 0.63;  sin.approx.f32 x_, x_;  mul.f32 x_, x_, 1.7;  fma.rn.f32 x_, xw_, 0.9, x_;  sin.approx.f32 x_, x_;
            mul.f32 y_, xw_, 0.47;  sin.approx.f32 y_, y_;  mul.f32 y_, y_, 1.3;  fma.rn.f32 y_, zw_, 0.8, y_;  sin.approx.f32 y_, y_;  mul.f32 z_, x_, y_;
            mul.f32 x_, zw_, 1.9;  fma.rn.f32 x_, xw_, 2.7, x_;  sin.approx.f32 x_, x_;  mul.f32 y_, xw_, -2.1;  fma.rn.f32 y_, zw_, 3.1, y_;  sin.approx.f32 y_, y_;  mul.f32 y_, y_, x_;  fma.rn.f32 z_, y_, 0.35, z_;
            mul.f32 x_, zw_, 7.3;  fma.rn.f32 x_, xw_, 6.1, x_;  sin.approx.f32 x_, x_;  fma.rn.f32 z_, x_, 0.05, z_; }
            fma.rn.f32 z_, l, 0.95, z_;  add.f32 z_, z_, -1.0;  mul.f32 z_, z_, 10.0;  max.f32 z_, z_, 0.0;  min.f32 z_, z_, 1.0;
            fma.rn.f32 x_, z_, -2.0, 3.0;  mul.f32 z_, z_, z_;  mul.f32 pool_, z_, x_;
            fma.rn.f32 x_, tsum, -0.02, 2.0;  max.f32 x_, x_, 0.0;  min.f32 x_, x_, 1.0;  mul.f32 pool_, pool_, x_;
        FILM:
            // what is rough stays too rough for a mirror ray
            mul.f32 x_, rough, -0.3;  fma.rn.f32 x_, x_, l, rough;  max.f32 x_, x_, 0.6;  min.f32 rough, rough, x_;
            mul.f32 y_, l, -0.38;  fma.rn.f32 y_, pool_, -0.12, y_;  add.f32 y_, y_, 1.0;  mul.f32 ar, ar, y_;  mul.f32 ag, ag, y_;  mul.f32 ab, ab, y_;
            setp.le.f32 q, pool_, 0.0;  @q bra DRYLAND;
            mov.f32 gx, 0.0;  mov.f32 gz, 0.0;  RAINED
            sub.f32 x_, 1.0, pool_;  mul.f32 ds, ds, x_;  mul.f32 dt, dt, x_;  neg.f32 y_, pool_;  fma.rn.f32 ds, gx, y_, ds;  fma.rn.f32 dt, gz, y_, dt;
            sub.f32 y_, 0.03, rough;  fma.rn.f32 rough, y_, pool_, rough;  sub.f32 y_, 0.02, f0;  fma.rn.f32 f0, y_, pool_, f0;  sub.f32 y_, 1.0, dent;  fma.rn.f32 dent, y_, pool_, dent;
        }
      DRYLAND:
        mul.f32 l, ds, ds;  fma.rn.f32 l, dt, dt, l;  sub.f32 l, 1.0, l;  max.f32 l, l, 0.05;  sqrt.approx.f32 l, l;
        mul.f32 bx, nx, l;  mul.f32 by, ny, l;  mul.f32 bz, nz, l;
        not.pred q, level;  and.pred xs, xs, q;
        @xs add.f32 bz, bz, ds;  @!xs add.f32 bx, bx, ds;  @level add.f32 bz, bz, dt;  @!level sub.f32 by, by, dt;
        NORMALIZE(bx, by, bz)
        setp.gt.f32 metal, f0, 0.9;
        selp.f32 fr, ar, f0, metal;  selp.f32 fg, ag, f0, metal;  selp.f32 fb, ab, f0, metal;
        DOT(nv, dx, dy, dz, bx, by, bz)  neg.f32 nv, nv;  max.f32 nv, nv, 0.05;
        // sun: GGX, in units of the diffuse light (pi cancels)
        DOT(nl, bx, by, bz, sx, sy, sz)  max.f32 nl, nl, 0.0;  mul.f32 nl, nl, dent;  mov.f32 pnl, nl;
        sub.f32 hx, sx, dx;  sub.f32 hy, sy, dy;  sub.f32 hz, sz, dz;  NORMALIZE(hx, hy, hz)
        DOT(nh, bx, by, bz, hx, hy, hz)  max.f32 nh, nh, 0.0;  DOT(k, sx, sy, sz, hx, hy, hz)  max.f32 k, k, 0.0;
        sub.f32 k, 1.0, k;  mul.f32 l, k, k;  mul.f32 l, l, l;  mul.f32 k, k, l;                      // Fresnel
        mul.f32 a0, rough, rough;  max.f32 a0, a0, 0.02;  mul.f32 a2, a0, a0;
        mul.f32 l, nh, nh;  add.f32 w, a2, -1.0;  fma.rn.f32 l, l, w, 1.0;  mul.f32 l, l, l;  max.f32 l, l, 1e-7;  div.approx.f32 w, a2, l;
        mul.f32 l, nl, nv;  add.f32 l, l, l;  add.f32 t, nl, nv;  sub.f32 t, t, l;  fma.rn.f32 l, t, a0, l;  add.f32 l, l, 1e-4;
        div.approx.f32 l, 0.5, l;  mul.f32 w, w, l;  mul.f32 w, w, nl;  min.f32 w, w, 20.0;
        sub.f32 l, 1.0, fr;  fma.rn.f32 l, l, k, fr;  mul.f32 l, l, w;  mul.f32 l, l, mr;  mul.f32 spr, l, scr;
        sub.f32 l, 1.0, fg;  fma.rn.f32 l, l, k, fg;  mul.f32 l, l, w;  mul.f32 l, l, mg;  mul.f32 spg, l, scg;
        sub.f32 l, 1.0, fb;  fma.rn.f32 l, l, k, fb;  mul.f32 l, l, w;  mul.f32 l, l, mb;  mul.f32 spb, l, scb;
        mul.f32 l, spark, nl;  mul.f32 w, l, mr;  fma.rn.f32 spr, w, scr, spr;  mul.f32 w, l, mg;  fma.rn.f32 spg, w, scg, spg;  mul.f32 w, l, mb;  fma.rn.f32 spb, w, scb, spb;
        // surroundings: a mirror ray. Rough surfaces scatter it by their microfacets (GGX); that is
        // noisy, so it goes with the light on the surface through history and filter, as far as
        // it is blurred anyway. The roughest stone does without
        fma.rn.f32 w, rough, -1.5384615, 1.0;  max.f32 w, w, 0.0;  selp.f32 w, 1.0, w, metal;
        setp.lt.f32 q, w, 0.1;  setp.gt.or.u32 q, nmir, 0, q;  @q bra TEXEND;
        sub.f32 k, 1.0, nv;  mul.f32 l, k, k;  mul.f32 l, l, l;  mul.f32 k, k, l;  sub.f32 l, 1.0, rough;
        max.f32 t, l, fr;  sub.f32 t, t, fr;  fma.rn.f32 fr, t, k, fr;  mul.f32 fr, fr, w;
        max.f32 t, l, fg;  sub.f32 t, t, fg;  fma.rn.f32 fg, t, k, fg;  mul.f32 fg, fg, w;
        max.f32 t, l, fb;  sub.f32 t, t, fb;  fma.rn.f32 fb, t, k, fb;  mul.f32 fb, fb, w;
        add.f32 m, rough, -0.12;  mul.f32 m, m, 7.0;  max.f32 m, m, 0.0;  min.f32 m, m, 1.0;
        // rough metal: half of it from this ray, half from the light that falls on it; the sun is
        // in the glint above
        mul.f32 l, m, 0.5;  @metal mov.f32 pnl, 0.0;
        @metal mul.f32 ar, fr, l;  @metal mul.f32 ag, fg, l;  @metal mul.f32 ab, fb, l;
        {
            .reg .f32 c, d, tx, ty, tz, vx, vy, vz;
            BLUE(c, d, 2)
            mul.f32 c, c, 0.9;  sub.f32 l, 1.0, c;  div.approx.f32 c, c, l;  mul.f32 c, c, a2;
            setp.gt.f32 q, a0, 0.021;  selp.f32 c, c, 0.0, q;  sqrt.approx.f32 c, c;
            mul.f32 d, d, 6.2831853;  sin.approx.f32 l, d;  cos.approx.f32 d, d;  mul.f32 l, l, c;  mul.f32 d, d, c;
            abs.f32 t, bz;  setp.lt.f32 q, t, 0.9;
            selp.f32 tx, by, 0.0, q;  neg.f32 ty, bx;  selp.f32 ty, ty, bz, q;  neg.f32 tz, by;  selp.f32 tz, 0.0, tz, q;
            NORMALIZE(tx, ty, tz)
            mul.f32 vx, by, tz;  mul.f32 t, bz, ty;  sub.f32 vx, vx, t;
            mul.f32 vy, bz, tx;  mul.f32 t, bx, tz;  sub.f32 vy, vy, t;
            mul.f32 vz, bx, ty;  mul.f32 t, by, tx;  sub.f32 vz, vz, t;
            fma.rn.f32 bx, tx, d, bx;  fma.rn.f32 by, ty, d, by;  fma.rn.f32 bz, tz, d, bz;
            fma.rn.f32 bx, vx, l, bx;  fma.rn.f32 by, vy, l, by;  fma.rn.f32 bz, vz, l, bz;
            NORMALIZE(bx, by, bz)
        }
        {
            .reg .f32 kx, ky, kz, lx, ly, lz, mx, my, mz_, kr, kg, kb, kw, kc;
            mov.f32 kx, ox;  mov.f32 ky, oy;  mov.f32 kz, oz;  mov.f32 lx, dx;  mov.f32 ly, dy;  mov.f32 lz, dz;
            mov.f32 mx, nx;  mov.f32 my, ny;  mov.f32 mz_, nz;  mov.f32 kr, ar;  mov.f32 kg, ag;  mov.f32 kb, ab;  mov.f32 kw, aw;
            DOT(l, dx, dy, dz, bx, by, bz)  mul.f32 l, l, -2.0;
            fma.rn.f32 dx, bx, l, dx;  fma.rn.f32 dy, by, l, dy;  fma.rn.f32 dz, bz, l, dz;
            DOT(l, dx, dy, dz, nx, ny, nz)  sub.f32 l, 0.02, l;  max.f32 l, l, 0.0;
            fma.rn.f32 dx, nx, l, dx;  fma.rn.f32 dy, ny, l, dy;  fma.rn.f32 dz, nz, l, dz;  NORMALIZE(dx, dy, dz)
            REFLECTION(0.0)
            max.f32 l, kr, 0.03;  div.approx.f32 l, fr, l;  mul.f32 l, l, m;  min.f32 kc, gr, 8.0;  mul.f32 glr, l, kc;
            max.f32 l, kg, 0.03;  div.approx.f32 l, fg, l;  mul.f32 l, l, m;  min.f32 kc, gg, 8.0;  mul.f32 glg, l, kc;
            max.f32 l, kb, 0.03;  div.approx.f32 l, fb, l;  mul.f32 l, l, m;  min.f32 kc, gb, 8.0;  mul.f32 glb, l, kc;
            @metal mul.f32 glr, glr, 0.5;  @metal mul.f32 glg, glg, 0.5;  @metal mul.f32 glb, glb, 0.5;
            sub.f32 m, 1.0, m;
            mul.f32 l, fr, mr;  mul.f32 l, l, m;  fma.rn.f32 er, l, gr, er;  mul.f32 l, fg, mg;  mul.f32 l, l, m;  fma.rn.f32 eg, l, gg, eg;
            mul.f32 l, fb, mb;  mul.f32 l, l, m;  fma.rn.f32 eb, l, gb, eb;
            mov.f32 ox, kx;  mov.f32 oy, ky;  mov.f32 oz, kz;  mov.f32 dx, lx;  mov.f32 dy, ly;  mov.f32 dz, lz;
            mov.f32 nx, mx;  mov.f32 ny, my;  mov.f32 nz, mz_;  mov.f32 ar, kr;  mov.f32 ag, kg;  mov.f32 ab, kb;  mov.f32 aw, kw;
        }
      TEXEND:
    }
#endif
    // ---------------- a film on the surface: its colour turns with the angle (> 0), or bands of light run over it (< 0)
    setp.eq.f32 p, trf, 0.0;  @p bra FILMLESS;
    { .reg .f32 c, k, t, a_, b_, h0, h1, h2;  .reg .u32 u_;  DOT(c, dx, dy, dz, nx, ny, nz)  abs.f32 c, c;  min.f32 c, c, 1.0;  setp.lt.f32 p, trf, 0.0;  @p bra BANDS;
      CF(t, P_WAVE)  add.f32 t, t, ox;  mul.f32 a_, t, 0.7;  fma.rn.f32 a_, oy, 1.1, a_;  CF(t, P_WAVE+4)  add.f32 t, t, oz;  fma.rn.f32 a_, t, 0.9, a_;  sin.approx.f32 a_, a_;  mul.f32 a_, a_, 0.6;  fma.rn.f32 a_, c, 9.0, a_;
      cos.approx.f32 h0, a_;  add.f32 b_, a_, 2.0944;  cos.approx.f32 h1, b_;  add.f32 b_, a_, 4.18879;  cos.approx.f32 h2, b_;  fma.rn.f32 h0, h0, 0.5, 0.5;  fma.rn.f32 h1, h1, 0.5, 0.5;  fma.rn.f32 h2, h2, 0.5, 0.5;
      sub.f32 k, 1.0, c;  fma.rn.f32 k, k, 0.7, 0.3;  mul.f32 k, k, trf;  sub.f32 t, 1.0, k;  add.f32 a_, k, k;
      fma.rn.f32 b_, h0, a_, t;  mul.f32 ar, ar, b_;  fma.rn.f32 b_, h1, a_, t;  mul.f32 ag, ag, b_;  fma.rn.f32 b_, h2, a_, t;  mul.f32 ab, ab, b_;  min.f32 ar, ar, 1.0;  min.f32 ag, ag, 1.0;  min.f32 ab, ab, 1.0;
      bra FILMLESS;
    BANDS:
      CF(t, P_TIME)  CF(h0, P_WAVE)  add.f32 h0, h0, ox;  CF(h1, P_WAVE+4)  add.f32 h1, h1, oz;  mul.f32 a_, h0, 5.1;  fma.rn.f32 a_, oy, 7.3, a_;  fma.rn.f32 a_, h1, 4.3, a_;  fma.rn.f32 a_, t, 1.9, a_;  sin.approx.f32 a_, a_;  mul.f32 b_, h0, -6.1;  fma.rn.f32 b_, oy, 3.7, b_;  fma.rn.f32 b_, h1, 6.7, b_;  fma.rn.f32 b_, t, -1.3, b_;  sin.approx.f32 b_, b_;
      add.f32 a_, a_, b_;  mul.f32 a_, a_, 0.5;  max.f32 a_, a_, 0.0;  mul.f32 a_, a_, a_;  fma.rn.f32 a_, a_, 1.4, 0.12;  mul.f32 k, a_, trf;  mul.f32 k, k, -0.015625;
      bfe.u32 u_, trc, 0, 8;  cvt.rn.f32.u32 h0, u_;  mul.f32 h0, h0, k;  fma.rn.f32 er, h0, mr, er;  bfe.u32 u_, trc, 8, 8;  cvt.rn.f32.u32 h1, u_;  mul.f32 h1, h1, k;  fma.rn.f32 eg, h1, mg, eg;  bfe.u32 u_, trc, 16, 8;  cvt.rn.f32.u32 h2, u_;  mul.f32 h2, h2, k;  fma.rn.f32 eb, h2, mb, eb; }
FILMLESS:
    // ---------------- guides, emission, fog
#ifdef GLASS
    setp.eq.f32 p, gz, 0.0;  @p bra UNBENT;  DOT(r0, dx, dy, dz, d0x, d0y, d0z)  setp.gt.f32 p, r0, 0.9999;  @!p mov.f32 mz, gz;
UNBENT:
#endif
    mov.u32 nid0, nmir;  setp.gt.f32 p, mz, 0.0;  @p or.b32 nid0, nid0, 16;
    BENDING(setp.gt.f32 p, gz, 0.0;  @p or.b32 nid0, nid0, 8;)
    OCT8(nq, nx, ny, nz)
    mul.f32 zv, zv, tsum;
    max.f32 r0, aw, 0.0;
    mul.f32 r1, r0, mr;  fma.rn.f32 er, r1, ar, er;  mul.f32 r1, r0, mg;  fma.rn.f32 eg, r1, ag, eg;  mul.f32 r1, r0, mb;  fma.rn.f32 eb, r1, ab, eb;
    mul.f32 ar, ar, mr;  mul.f32 ag, ag, mg;  mul.f32 ab, ab, mb;
    // ---------------- sun on the primary surface; the last filter pass adds it
    CLOUDED(shd, ox, oy, oz)  mul.f32 scr, scr, shd;  mul.f32 scg, scg, shd;  mul.f32 scb, scb, shd;
    DOT(r3, nx, ny, nz, sx, sy, sz)
    setp.gt.f32 p, trt, 0.0;  @p bra TRANSLUCENT;
    setp.le.f32 p, r3, 0.0;
    @p bra NOSUN;
    mov.f32 sns, r3;
#ifdef TEXTURES
    setp.ge.f32 p, pnl, 0.0;  @p mov.f32 sns, pnl;
#endif
#ifdef GLASS
    SUNSHADOW(tu)
#else
    SHADOW(ox, oy, oz, sx, sy, sz, 1e6)
#endif
    selp.f32 sv0, 1.0, 0.0, vis;
#ifdef TEXTURES
    mul.f32 r0, sv0, shd;  fma.rn.f32 er, spr, r0, er;  fma.rn.f32 eg, spg, r0, eg;  fma.rn.f32 eb, spb, r0, eb;
#endif
    @vis bra NOSUN;
    call (sdist), _optix_hitobject_get_ray_tmax, ();
    bra NOSUN;
    // ---------------- light that goes through. `sns` holds all that could arrive, on it and through it, `sv0` which part of that
    // does: so it takes the way of every other shadow through history and filter
TRANSLUCENT:
    { .reg .f32 k, f, x_, y_, z_;  .reg .u32 h_;
      max.f32 sns, r3, 0.0;
#ifdef TEXTURES
      setp.ge.f32 p, pnl, 0.0;  setp.gt.and.f32 p, r3, 0.0, p;  @p mov.f32 sns, pnl;
#endif
#ifdef GLASS
      mov.u32 tu, 0;
#endif
      setp.gt.f32 p, trd, 0.0;  @p bra MASSIVE;
      // loose foliage: what is behind this leaf counts from `-trd` on. Brightest against the sun
      DOT(f, dx, dy, dz, sx, sy, sz)  max.f32 f, f, 0.0;  mul.f32 k, f, f;  mul.f32 f, f, k;  fma.rn.f32 f, f, 1.5, 1.0;  abs.f32 k, r3;  fma.rn.f32 k, k, 0.65, 0.35;  mul.f32 k, k, f;  mul.f32 k, k, trt;
      // where the sun falls on it from the front there is little left to shine through
      mul.f32 f, r3, -2.5;  add.f32 f, f, 1.0;  max.f32 f, f, 0.0;  min.f32 f, f, 1.0;  mul.f32 k, k, f;  add.f32 sns, sns, k;  mul.f32 f, sns, 0.35;  max.f32 r4, k, f;  min.f32 f, trt, 1.0;  mul.f32 r4, r4, f;  max.f32 r4, r4, k;
      setp.le.f32 p, r3, 0.0;  @p bra BACKLIT;
#ifdef GLASS
      SUNSHADOW(tu)
#else
      SHADOW(ox, oy, oz, sx, sy, sz, 1e6)
#endif
      @!vis bra BACKLIT;  mov.f32 sv0, 1.0;  bra SHONE;
    BACKLIT:
      neg.f32 f, trd;  fma.rn.f32 x_, sx, f, ox;  fma.rn.f32 y_, sy, f, oy;  fma.rn.f32 z_, sz, f, oz;
      SHADOW(x_, y_, z_, sx, sy, sz, 1e6)  @!vis bra NOSUN;
      max.f32 f, sns, 1e-4;  div.approx.f32 sv0, r4, f;  bra SHONE;
    MASSIVE:
      // a dense body: on the bright side light spreads under the surface, on the dark side what the way through it leaves
      setp.le.f32 p, r3, 0.0;  @p bra DARKSIDE;
      sub.f32 k, 1.0, r3;  mul.f32 k, k, trt;  add.f32 sns, sns, k;
#ifdef GLASS
      SUNSHADOW(tu)
#else
      SHADOW(ox, oy, oz, sx, sy, sz, 1e6)
#endif
      selp.f32 sv0, 1.0, 0.0, vis;  @vis bra SHONE;  call (sdist), _optix_hitobject_get_ray_tmax, ();  bra NOSUN;
    DARKSIDE:
      mov.f32 k, trt;  mov.f32 sns, k;
      fma.rn.f32 x_, nx, -0.004, ox;  fma.rn.f32 y_, ny, -0.004, oy;  fma.rn.f32 z_, nz, -0.004, oz;  mov.f32 f, 0.0;
      { CROWDED(cm_, 1)  TRAVERSE(x_, y_, z_, sx, sy, sz, 1e6, 1, cm_) }  call (h_), _optix_hitobject_is_hit, ();  setp.eq.u32 p, h_, 0;  @p bra THIN;  call (f), _optix_hitobject_get_ray_tmax, ();
    THIN:
      div.approx.f32 r4, f, trd;  neg.f32 r4, r4;  ex2.approx.f32 r4, r4;  setp.lt.f32 p, r4, 0.01;  @p bra NOSUN;
      add.f32 f, f, 0.003;  fma.rn.f32 x_, sx, f, x_;  fma.rn.f32 y_, sy, f, y_;  fma.rn.f32 z_, sz, f, z_;  SHADOW(x_, y_, z_, sx, sy, sz, 1e6)  @!vis bra NOSUN;
      mov.f32 sv0, r4;
    SHONE:
      // coloured on the way
#define STAIN(E, A, S, SH) { .reg .u32 u_;  .reg .f32 t_, e_;  bfe.u32 u_, trc, SH, 8;  cvt.rn.f32.u32 t_, u_;  fma.rn.f32 t_, t_, 0.015625, -1.0;  mul.f32 e_, S, A;  mul.f32 e_, e_, f;  fma.rn.f32 E, e_, t_, E; }
      setp.gt.f32 p, trd, 0.0;  selp.f32 f, sv0, 1.0, p;  mul.f32 f, f, k;
      STAIN(er, ar, scr, 0)  STAIN(eg, ag, scg, 8)  STAIN(eb, ab, scb, 16)
#ifdef TEXTURES
      setp.le.f32 p, r3, 0.0;  @p bra NOSUN;  setp.lt.f32 p, sv0, 0.999;  @p bra NOSUN;
      fma.rn.f32 er, spr, shd, er;  fma.rn.f32 eg, spg, shd, eg;  fma.rn.f32 eb, spb, shd, eb;
#endif
    }
NOSUN:
#ifdef GLASS
    // the sun through glass is coloured by it; its visibility stays white in the filter, the difference goes here
    setp.eq.u32 p, tu, 0;  setp.eq.or.f32 p, sv0, 0.0, p;  @p bra UNTINTED;
    { .reg .f32 ox_, oy_, oz_, dx_, dy_, dz_, nx_, ny_, nz_, ar_, ag_, ab_, aw_, tr_, tg_, tb_, ix_, iy_, iz_, out_;  .reg .u32 n_, in_;
      mov.f32 ix_, 0.0;  mov.f32 iy_, 0.0;  mov.f32 iz_, 0.0;
      mov.f32 ox_, ox;  mov.f32 oy_, oy;  mov.f32 oz_, oz;  mov.f32 dx_, dx;  mov.f32 dy_, dy;  mov.f32 dz_, dz;  mov.f32 nx_, nx;  mov.f32 ny_, ny;  mov.f32 nz_, nz;
      mov.f32 ar_, ar;  mov.f32 ag_, ag;  mov.f32 ab_, ab;  mov.f32 aw_, aw;  mov.f32 tr_, 1.0;  mov.f32 tg_, 1.0;  mov.f32 tb_, 1.0;  mov.u32 n_, 0;  mov.u32 in_, 0;  mov.f32 out_, 1.0;  MOVING(mov.u32 crowd, 0;)
      mov.f32 dx, sx;  mov.f32 dy, sy;  mov.f32 dz, sz;
    TINT:
      CLOSEST(8)
      @!hit bra TINTED;
      setp.eq.u32 p, leaves, 1;  @p neg.f32 nx, nx;  @p neg.f32 ny, ny;  @p neg.f32 nz, nz;
      MATERIAL
      setp.gt.f32 p, aw, -2.5;  @p bra TINTED;
      INLENS(r0, ox, oy, oz)  sub.f32 r0, 1.0, r0;  mul.f32 out_, out_, r0;  setp.eq.f32 p, out_, 0.0;  @p bra TINTED;
      neg.f32 r4, aw;  add.f32 r4, r4, -2.5;                          // the index; what the surface lets through
      sub.f32 r0, r4, 1.0;  add.f32 r1, r4, 1.0;  div.approx.f32 r0, r0, r1;  mul.f32 r0, r0, r0;
      DOT(r1, dx, dy, dz, snx, sny, snz)  abs.f32 r1, r1;  min.f32 r1, r1, 1.0;  sub.f32 r1, 1.0, r1;  mul.f32 r2, r1, r1;  mul.f32 r2, r2, r2;  mul.f32 r2, r2, r1;
      mul.f32 r1, r0, 50.0;  min.f32 r1, r1, 1.0;  sub.f32 r1, r1, r0;  mul.f32 r1, r1, r2;  add.f32 r0, r0, r1;  sub.f32 r0, 1.0, r0;
      // where one body ends and the next begins at the same place, both are one
      setp.eq.u32 p, in_, 0;  setp.eq.and.u32 p, leaves, 0, p;  @p bra TINTIN;
      { .reg .u32 h_, w_;  .reg .f32 x_, y_, z_, e_;
        abs.f32 r1, ox;  abs.f32 r2, oz;  max.f32 r1, r1, r2;  fma.rn.f32 e_, r1, 6e-7, 2e-3;  mul.f32 r1, e_, -0.15;  mul.f32 e_, e_, 0.3;
        fma.rn.f32 x_, dx, r1, ox;  fma.rn.f32 y_, dy, r1, oy;  fma.rn.f32 z_, dz, r1, oz;
        setp.eq.u32 p, leaves, 1;  selp.u32 w_, 29, 45, p;
        TRAVERSE(x_, y_, z_, dx, dy, dz, e_, w_, 8)  call (h_), _optix_hitobject_is_hit, ();  mov.f32 r3, th;  setp.ne.u32 p, h_, 0;  @p bra TINTIT; }
      setp.eq.u32 p, leaves, 1;  @p bra TINTOUT;
    TINTIN:
      mul.f32 tr_, tr_, r0;  mul.f32 tg_, tg_, r0;  mul.f32 tb_, tb_, r0;
      mov.f32 ix_, snx;  mov.f32 iy_, sny;  mov.f32 iz_, snz;  mov.u32 in_, 1;  bra TINTON;
    TINTOUT:
      // light goes straight through where both faces are parallel; elsewhere it is bent away, the more the denser the glass
      mul.f32 out_, out_, r0;  setp.eq.u32 p, in_, 0;  @p bra TINTIT;
      DOT(r1, ix_, iy_, iz_, snx, sny, snz)  max.f32 r1, r1, 1e-4;  min.f32 r1, r1, 1.0;  lg2.approx.f32 r1, r1;
      sub.f32 r2, r4, 1.0;  mul.f32 r2, r2, 12.0;  mul.f32 r1, r1, r2;  ex2.approx.f32 r1, r1;  mul.f32 out_, out_, r1;  mov.u32 in_, 0;
    TINTIT:
      max.f32 r0, ar, 1e-4;  lg2.approx.f32 r0, r0;  mul.f32 r0, r0, r3;  ex2.approx.f32 r0, r0;  mul.f32 tr_, tr_, r0;
      max.f32 r0, ag, 1e-4;  lg2.approx.f32 r0, r0;  mul.f32 r0, r0, r3;  ex2.approx.f32 r0, r0;  mul.f32 tg_, tg_, r0;
      max.f32 r0, ab, 1e-4;  lg2.approx.f32 r0, r0;  mul.f32 r0, r0, r3;  ex2.approx.f32 r0, r0;  mul.f32 tb_, tb_, r0;
    TINTON:
      abs.f32 r0, ox;  abs.f32 r1, oz;  max.f32 r0, r0, r1;  fma.rn.f32 r0, r0, 1.5e-7, 4e-4;
      fma.rn.f32 ox, dx, r0, ox;  fma.rn.f32 oy, dy, r0, oy;  fma.rn.f32 oz, dz, r0, oz;
      add.u32 n_, n_, 1;  setp.lt.u32 p, n_, 12;  @p bra TINT;
    TINTED:
      MOVING(mov.u32 crowd, 32;)
      mul.f32 tr_, tr_, out_;  mul.f32 tg_, tg_, out_;  mul.f32 tb_, tb_, out_;
      mov.f32 ox, ox_;  mov.f32 oy, oy_;  mov.f32 oz, oz_;  mov.f32 dx, dx_;  mov.f32 dy, dy_;  mov.f32 dz, dz_;  mov.f32 nx, nx_;  mov.f32 ny, ny_;  mov.f32 nz, nz_;
      mov.f32 ar, ar_;  mov.f32 ag, ag_;  mov.f32 ab, ab_;  mov.f32 aw, aw_;
      add.f32 tr_, tr_, -1.0;  add.f32 tg_, tg_, -1.0;  add.f32 tb_, tb_, -1.0;
      mul.f32 r0, sns, scr;  mul.f32 r0, r0, ar;  fma.rn.f32 er, r0, tr_, er;  mul.f32 r0, sns, scg;  mul.f32 r0, r0, ag;  fma.rn.f32 eg, r0, tg_, eg;
      mul.f32 r0, sns, scb;  mul.f32 r0, r0, ab;  fma.rn.f32 eb, r0, tb_, eb;
    }
UNTINTED:
    setp.eq.f32 p, sns, 0.0;  @p bra NOLENS;
    LENSLIGHT(r0, r1, r2, ox, oy, oz)
    mul.f32 r3, sns, scr;  mul.f32 r3, r3, ar;  fma.rn.f32 er, r3, r0, er;  mul.f32 r3, sns, scg;  mul.f32 r3, r3, ag;  fma.rn.f32 eg, r3, r1, eg;
    mul.f32 r3, sns, scb;  mul.f32 r3, r3, ab;  fma.rn.f32 eb, r3, r2, eb;
NOLENS:
#endif
    // waves gather the sun on the ground, particles take from it: as the difference to the light the filter adds later
    setp.eq.f32 p, sv0, 0.0;  @p bra UNVEILED;
    mov.f32 r3, 1.0;  sub.f32 r0, level_, oy;  setp.lt.f32 p, r0, 0.01;  @p bra STILL;
    RIPPLES(r3, ox, oy, oz, level_)
STILL:
#ifdef DUST
    VEIL(r0, ox, oy, oz)  mul.f32 r3, r3, r0;
#endif
    add.f32 r3, r3, -1.0;  setp.eq.f32 p, r3, 0.0;  @p bra UNVEILED;  mul.f32 r3, r3, sns;
    mul.f32 r0, r3, scr;  fma.rn.f32 er, r0, ar, er;  mul.f32 r0, r3, scg;  fma.rn.f32 eg, r0, ag, eg;  mul.f32 r0, r3, scb;  fma.rn.f32 eb, r0, ab, eb;
UNVEILED:
    { .reg .f32 a_, b_, c_, w_;  CV4(a_, b_, c_, w_, P_AMBIENT)  setp.eq.f32 p, w_, 0.0;  @p bra UNLIT;
      fma.rn.f32 r0, ny, 0.25, 0.75;  fma.rn.f32 r1, nx, nx, 0.0;  fma.rn.f32 r0, r1, -0.12, r0;   // faces stay apart
      mul.f32 r1, r0, a_;  fma.rn.f32 er, r1, ar, er;  mul.f32 r1, r0, b_;  fma.rn.f32 eg, r1, ag, eg;  mul.f32 r1, r0, c_;  fma.rn.f32 eb, r1, ab, eb; }
UNLIT:
    // a flash of lightning: too short for any history, so it adds itself
    { .reg .f32 x_, y_, z_, w_, k_, l_;  CV4(x_, y_, z_, w_, P_FLASH)  setp.eq.f32 p, w_, 0.0;  @p bra FLASHLESS;
      sub.f32 x_, x_, ox;  sub.f32 y_, y_, oy;  sub.f32 z_, z_, oz;  DOT(l_, x_, y_, z_, x_, y_, z_)  rsqrt.approx.f32 l_, l_;  DOT(k_, x_, y_, z_, nx, ny, nz)  mul.f32 k_, k_, l_;  setp.gt.f32 p, trt, 0.0;  abs.f32 w_, k_;  @p mul.f32 k_, w_, 0.8;
      setp.le.f32 p, k_, 0.0;  @p bra FLASHLESS;  SHADOW(ox, oy, oz, x_, y_, z_, 0.98)  @!vis bra FLASHLESS;
      CV3(x_, y_, z_, P_FLASHC)  mul.f32 x_, x_, k_;  fma.rn.f32 er, x_, ar, er;  mul.f32 y_, y_, k_;  fma.rn.f32 eg, y_, ag, eg;  mul.f32 z_, z_, k_;  fma.rn.f32 eb, z_, ab, eb; }
FLASHLESS:
    DUSTY(GLOWING(er, eg, eb, ar, ag, ab))
    { .reg .f32 fr_, fg_, fb_;  FOG(fr_, fg_, fb_, tsum, d0y)
    max.f32 r4, d0y, 0.03;  SKYLOW(r0, r1, r2, d0x, r4, d0z)
    mul.f32 er, er, fr_;  sub.f32 r4, 1.0, fr_;  fma.rn.f32 er, r0, r4, er;  mul.f32 eg, eg, fg_;  sub.f32 r4, 1.0, fg_;  fma.rn.f32 eg, r1, r4, eg;
    mul.f32 eb, eb, fb_;  sub.f32 r4, 1.0, fb_;  fma.rn.f32 eb, r2, r4, eb;
    mul.f32 ar, ar, fr_;  mul.f32 ag, ag, fg_;  mul.f32 ab, ab, fb_; }
    // albedo as 3 x 8 bit (square root coded) + normal id
    sqrt.approx.f32 r0, ar;  sqrt.approx.f32 r1, ag;  sqrt.approx.f32 r2, ab;
    fma.rn.f32 r0, r0, 255.0, 0.5;  fma.rn.f32 r1, r1, 255.0, 0.5;  fma.rn.f32 r2, r2, 255.0, 0.5;
    cvt.rmi.u32.f32 alb8, r0;  min.u32 alb8, alb8, 255;
    cvt.rmi.u32.f32 tu, r1;    min.u32 tu, tu, 255;  bfi.b32 alb8, tu, alb8, 8, 8;
    cvt.rmi.u32.f32 tu, r2;    min.u32 tu, tu, 255;  bfi.b32 alb8, tu, alb8, 16, 8;

    // ---------------- reproject the (virtual) hit point into the previous frame
    // (relative to the eye of that frame: far from the origin, positions are too coarse for a fraction of a pixel)
    CV3(r0, r1, r2, P_EYE)  CV3(hr, hg, hb, P_PEYE)  sub.f32 r0, r0, hr;  sub.f32 r1, r1, hg;  sub.f32 r2, r2, hb;
    fma.rn.f32 r0, d0x, tsum, r0;  fma.rn.f32 r1, d0y, tsum, r1;  fma.rn.f32 r2, d0z, tsum, r2;
#ifdef MOVERS
    add.f32 r0, r0, mvx;  add.f32 r1, r1, mvy;  add.f32 r2, r2, mvz;
    setp.eq.u64 p, am, 0;  @p bra NOMOVERS;
    { .reg .u64 c_, o_, w_;  MOVERPIX(c_, o_, w_)
      mad.wide.u32 c_, pix, 4, c_;  st.global.u32 [c_], pmov;  setp.eq.u32 p, pmov, 0;  @p bra NOMOVERS;
      mad.wide.u32 w_, pix, 16, w_;  mov.f32 r3, 0.0;  st.global.v4.f32 [w_], {r0, r1, r2, r3}; }
NOMOVERS:
#endif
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
    setp.gt.and.f32 haspp, pz, 0.01, haspp;  setp.eq.and.f32 haspp, mz, 0.0, haspp;

    // Everything that only the primary surface needs is finished here, before the rays that
    // follow: what is not alive across a trace call does not have to be saved for it.
    // ---------------- temporal accumulation, bilinear with surface test
    mov.f32 hr, 0.0;  mov.f32 hg, 0.0;  mov.f32 hb, 0.0;  mov.f32 hl, 0.0;  mov.f32 hw, 0.0;
    @!haspp bra GUIDES;
    {
        .reg .f32 fx, fy, w, wx, wy, c0, c1, c2, c3;
        .reg .s32 ix, iy, i, jx, jy, sw, sh;
        .reg .u32 q0, q1, q2, idx;
        .reg .u64 gp, hp, aa, sp;
        .reg .pred q;
        CP(gp, P_GP)  CP(hp, P_HIST)  CP(sp, P_SHQ)
        mov.b32 sw, pw;  mov.b32 sh, ph;
        add.f32 fx, ppx, -0.5;  add.f32 fy, ppy, -0.5;
        cvt.rmi.s32.f32 ix, fx;  cvt.rmi.s32.f32 iy, fy;
        cvt.rn.f32.s32 wx, ix;  cvt.rn.f32.s32 wy, iy;
        sub.f32 fx, fx, wx;  sub.f32 fy, fy, wy;
        .reg .u32 i0, i1, i2, i3;  .reg .s32 x0_, x1_, y0_, y1_;
        sub.s32 i, sw, 1;  max.s32 x0_, ix, 0;  add.s32 x1_, ix, 1;  max.s32 x1_, x1_, 0;  min.s32 x0_, x0_, i;  min.s32 x1_, x1_, i;
        sub.s32 i, sh, 1;  max.s32 y0_, iy, 0;  add.s32 y1_, iy, 1;  max.s32 y1_, y1_, 0;  min.s32 y0_, y0_, i;  min.s32 y1_, y1_, i;
        mad.lo.s32 i, y0_, sw, x0_;  mov.b32 i0, i;  mad.lo.s32 i, y0_, sw, x1_;  mov.b32 i1, i;  mad.lo.s32 i, y1_, sw, x0_;  mov.b32 i2, i;  mad.lo.s32 i, y1_, sw, x1_;  mov.b32 i3, i;
        TAPLOAD(0) TAPLOAD(1) TAPLOAD(2) TAPLOAD(3)
        TAP(0, 0, 0) TAP(1, 1, 0) TAP(2, 0, 1) TAP(3, 1, 1)
    }
    setp.lt.f32 p, hw, 0.01;
    @p bra GUIDES;
    rcp.approx.f32 r0, hw;
    mul.f32 hr, hr, r0;  mul.f32 hg, hg, r0;  mul.f32 hb, hb, r0;  mul.f32 hl, hl, r0;
GUIDES:
    // ---------------- how much of the sun is seen, averaged over time where its shadow is soft.
    // Entry: visibility, n.s | width of the half shadow in units, frames
    {
        .reg .f32 k, n, d, e, ux, uy, uz;
        setp.lt.f32 p, hw, 0.01;  max.f32 k, hw, 0.01;  rcp.approx.f32 k, k;  selp.f32 k, 0.0, k, p;
        mul.f32 hv, hv, k;  mul.f32 hd, hd, k;  mul.f32 hn, hn, k;
        CF(e, P_SUNR)  mul.f32 e, e, 2.0;  mul.f32 e, e, sdist;
        setp.gt.f32 p, hd, 0.0;  sub.f32 d, e, hd;  fma.rn.f32 d, d, 0.2, hd;  selp.f32 d, d, e, p;
        mul.f32 e, hd, 0.97;  setp.gt.f32 p, sdist, 0.0;  selp.f32 d, d, e, p;
        // in pixels; sharp edges keep no history, they would blur
        CV3(ux, uy, uz, P_U)  DOT(k, ux, uy, uz, ux, uy, uz)  sqrt.approx.f32 k, k;  mul.f32 k, k, 2.0;  mul.f32 k, k, zv;
        cvt.rn.f32.u32 e, pw;  mul.f32 e, e, d;  max.f32 k, k, 1e-6;  div.approx.f32 e, e, k;
        add.f32 e, e, -1.0;  fma.rn.f32 e, e, 8.0, 1.0;  max.f32 e, e, 1.0;
        CU(tu, P_CCAP)  setp.lt.u32 p, tu, 64;  selp.f32 n, 6.0, 24.0, p;
        CP(a, P_MOVERS)  setp.ne.u64 p, a, 0;  @p min.f32 n, n, 10.0;  min.f32 e, e, n;
        add.f32 n, hn, 1.0;  min.f32 n, n, e;  rcp.approx.f32 k, n;
        sub.f32 e, sv0, hv;  fma.rn.f32 hv, e, k, hv;
        mul.f32 e, sns, shd;  HALF2(w0, hv, e)  HALF2(w1, d, n)
        CP(a, P_SH)  mad.wide.u32 a, pix, 8, a;  st.global.v2.u32 [a], {w0, w1};
    }
    HALF2(w0, er, eg)
    HALF2(w1, eb, eb)
    bfi.b32 w1, nq, w1, 16, 16;
    shl.b32 tu, nid0, 24;  or.b32 alb8, alb8, tu;
    setp.gt.f32 p, mz, 0.0;  selp.f32 zv, mz, zv, p;  mov.b32 tu, zv;
    CP(a, P_G)  mad.wide.u32 a, pix, 16, a;  st.global.v4.u32 [a], {tu, alb8, w0, w1};
    setp.eq.u32 p, nid0, 255;  @p bra STORE;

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
    setp.le.f32 vis, selp_, 0.0;
    @vis bra KEPT;
    cvt.rn.f32.u32 r0, rm;  mul.f32 r0, r0, selp_;  rcp.approx.f32 r0, r0;  mul.f32 W, wsum, r0;
KEPT:
    shl.b32 rm, rm, 24;  or.b32 w0, sel, rm;
    CP(a, P_RES)  mad.wide.u32 a, pix, 8, a;  mov.b32 w1, W;  st.global.v2.u32 [a], {w0, w1};

    // ---------------- then one bounce and the cache. Where the cache knows the place well,
    // a pixel traces every other frame (checkerboard) and lives on its history in between
    // New on screen: this entry becomes the first light of the pixel. Ask up to half a cell
    // beside it, so that cells still being learned show as grain, which the filter removes,
    // and not as tiles, which it takes for lighting.
    mov.f32 ex, 0.0;  mov.f32 ey, 0.0;  mov.f32 ez, 0.0;
    setp.ge.f32 p, hw, 0.01;
    @p bra PLACED;
    RND(ex)  RND(ey)  RND(ez)
    add.f32 ex, ex, -0.5;  add.f32 ey, ey, -0.5;  add.f32 ez, ez, -0.5;
    DOT(r0, ex, ey, ez, nx, ny, nz)  neg.f32 r0, r0;
    fma.rn.f32 ex, nx, r0, ex;  fma.rn.f32 ey, ny, r0, ey;  fma.rn.f32 ez, nz, r0, ez;
    mul.f32 r0, tsum, 0.0104;  max.f32 r0, r0, 0.125;
    mul.f32 ex, ex, r0;  mul.f32 ey, ey, r0;  mul.f32 ez, ez, r0;
PLACED:
    add.f32 ox, ox, ex;  add.f32 oy, oy, ey;  add.f32 oz, oz, ez;
    CACHEFIND(sl0, ck0, f0, cn0, c0r, c0g, c0b, c0v)
    sub.f32 ox, ox, ex;  sub.f32 oy, oy, ey;  sub.f32 oz, oz, ez;
    shr.u32 tu, px, 3;  shr.u32 w0, py, 2;  add.u32 tu, tu, w0;  CU(w0, P_FRAME)  add.u32 tu, tu, w0;
    // in a hurry (the last frame took longer than wanted) three of four rest
    and.b32 w1, flags, 32;  setp.ne.u32 p, w1, 0;  @p add.u32 tu, tu, w0;  @p shr.u32 w0, py, 2;  @p add.u32 tu, tu, w0;  selp.b32 w1, 3, 1, p;  and.b32 tu, tu, w1;
    // it must know the light: from its own past, or from a cell that has learnt enough
    setp.ge.f32 p, hw, 0.01;  setp.gt.or.u32 p, cn0, 32, p;  setp.gt.and.u32 rest, cn0, 3, p;
    setp.ge.f32 p, hw, 0.01;  setp.ge.and.f32 p, hl, 4.0, p;  or.pred rest, rest, p;
    setp.ne.and.u32 rest, tu, w1, rest;  and.b32 tu, flags, 2;  setp.eq.and.u32 rest, tu, 0, rest;
    @rest bra HISTORY;
    setp.eq.f32 p, W, 0.0;
    @p bra NOTORCH;
    TORCH(r3, sel)
    SHADOW(ox, oy, oz, qx, qy, qz, 0.98)
    @!vis bra NOTORCH;
    mul.f32 r0, r3, W;
    LIGHTCOL(ir, ig, ib, sel)
    mul.f32 ir, ir, r0;  mul.f32 ig, ig, r0;  mul.f32 ib, ib, r0;
NOTORCH:
    and.b32 tu, flags, 2;
    setp.ne.u32 p, tu, 0;
    @p bra REFPATH;

#ifdef SPLIT
    // the bounce is left to a pass of its own, which adds its light to what is stored below
    {
        .reg .u32 n_, k_;  .reg .u64 b_, c_;
        CU(n_, P_W)  CU(k_, P_H)  mul.lo.u32 n_, n_, k_;  CP(b_, P_BOUNCE)
        mad.wide.u32 c_, n_, 32, b_;  mad.wide.u32 c_, pix, 4, c_;  CU(k_, P_FRAME)  shl.b32 k_, k_, 1;  setp.lt.u32 p, cn0, 8;  @p or.b32 k_, k_, 1;  st.global.u32 [c_], k_;
        mad.wide.u32 b_, pix, 32, b_;  mov.b32 w0, ox;  mov.b32 w1, oy;  mov.b32 n_, oz;  OCT16(k_, nx, ny, nz)  st.global.v4.u32 [b_], {w0, w1, n_, k_};
        RNDU(tu)  HALF2(w0, ir, ig)  HALF2(w1, ib, sv0)  st.global.v4.u32 [b_+16], {tu, 0, w0, w1};
    }
    bra HISTORY;
#else
    BLUE(r0, r1, 0)
    COSDIR(r0, r1)
    mov.f32 gr, 0.0;  mov.f32 gg, 0.0;  mov.f32 gb, 0.0;
    NEARBY(reach)
    CLOSEST(reach)
    @hit bra GHIT;
    BEYOND(gr, gg, gb, reach)
    bra GIDONE;
GHIT:
    MATERIAL
    LIFT
    mov.f32 a1r, ar;  mov.f32 a1g, ag;  mov.f32 a1b, ab;
    DOT(ns1, nx, ny, nz, sx, sy, sz)  max.f32 ns1, ns1, 0.0;
    CACHEFIND(sl1, ck1, f1, cn1, c1r, c1g, c1b, c1v)
    RNDU(tu)  shr.u32 tu, tu, 24;  mov.u32 w0, 12;                 // of 256: new entries always, settled ones rarely
    setp.lt.u32 p, cn1, 16;  @p mov.u32 w0, 40;  setp.lt.u32 p, cn1, 3;  @p mov.u32 w0, 96;  setp.eq.u32 p, cn1, 0;  @p mov.u32 w0, 256;
    setp.lt.u32 fresh, tu, w0;
    // where a cell of the cache is partly in the sun, its mean would light up gaps: ask for this point
    mov.f32 sv, c1v;
    setp.lt.f32 p, c1v, 0.98;  setp.gt.and.f32 p, c1v, 0.02, p;  or.pred p, p, fresh;
    @!p bra GNOSUN;
    mov.f32 sv, 0.0;
    setp.le.f32 p, ns1, 0.0;
    @p bra GNOSUN;
    SHADOW(ox, oy, oz, sx, sy, sz, 1e6)
    @!vis bra GNOSUN;
    mov.f32 sv, 1.0;
GNOSUN:
    @!fresh bra GUSE;
    MOVING(mov.u32 crowd, 0;)                                      // what passes by is not to be remembered
    // refresh the entry: sun, one torch, one more bounce
    mov.f32 sr, 0.0;  mov.f32 sg, 0.0;  mov.f32 sb, 0.0;
    mov.f32 wsum, 0.0;  mov.f32 selp_, 0.0;  mov.u32 sel, 0;
    TORCHES(2)
    setp.le.f32 p, wsum, 0.0;
    @p bra GNOTORCH;
    TORCH(r3, sel)
    SHADOW(ox, oy, oz, qx, qy, qz, 0.98)
    @!vis bra GNOTORCH;
    LIGHTCOL(sr, sg, sb, sel)
    mul.f32 sr, sr, wsum;  mul.f32 sg, sg, wsum;  mul.f32 sb, sb, wsum;
GNOTORCH:
    RND(r0)  RND(r1)
    COSDIR(r0, r1)
    NEARBY(reach)
    CLOSEST(reach)
    @hit bra GHIT2;
    BEYOND(r0, r1, r2, reach)
    bra GADD2;
GHIT2:
    MATERIAL
    LIFT
    CACHEFIND(sl2, ck2, f2, cn2, c2r, c2g, c2b, c2v)
    @f2 bra GLIT2;
    SKYLOW(c2r, c2g, c2b, 0.0, 1.0, 0.0)  mul.f32 c2r, c2r, 0.3;  mul.f32 c2g, c2g, 0.3;  mul.f32 c2b, c2b, 0.3;
GLIT2:
    DOT(r3, nx, ny, nz, sx, sy, sz)  max.f32 r3, r3, 0.0;  mul.f32 r3, r3, c2v;
    fma.rn.f32 c2r, r3, scr, c2r;  fma.rn.f32 c2g, r3, scg, c2g;  fma.rn.f32 c2b, r3, scb, c2b;
    mul.f32 r0, c2r, ar;  mul.f32 r1, c2g, ag;  mul.f32 r2, c2b, ab;
GADD2:
    add.f32 sr, sr, r0;  add.f32 sg, sg, r1;  add.f32 sb, sb, r2;
    CACHEPUT(sl1, ck1, cn1, c1r, c1g, c1b, c1v, sr, sg, sb, sv)
    MOVING(mov.u32 crowd, 32;)
GUSE:
    mul.f32 ns1, ns1, sv;
    fma.rn.f32 c1r, ns1, scr, c1r;  fma.rn.f32 c1g, ns1, scg, c1g;  fma.rn.f32 c1b, ns1, scb, c1b;
    mul.f32 gr, a1r, c1r;  mul.f32 gg, a1g, c1g;  mul.f32 gb, a1b, c1b;
    min.f32 gr, gr, 12.0;  min.f32 gg, gg, 12.0;  min.f32 gb, gb, 12.0;
GIDONE:
    add.f32 ir, ir, gr;  add.f32 ig, ig, gg;  add.f32 ib, ib, gb;
    // visible surfaces feed the cache too
    RNDU(tu)  and.b32 tu, tu, 7;  setp.eq.u32 p, tu, 0;  setp.lt.or.u32 p, cn0, 8, p;
    @!p bra HISTORY;
    CACHEPUT(sl0, ck0, cn0, c0r, c0g, c0b, c0v, ir, ig, ib, sv0)
    bra HISTORY;
#endif

    // ---------------- reference: full paths
REFPATH:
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
    COSDIR(r0, r1)
    CLOSEST(1)
    @hit bra BHIT;
    SKYLOW(r0, r1, r2, dx, dy, dz)
    fma.rn.f32 ir, tr, r0, ir;  fma.rn.f32 ig, tg, r1, ig;  fma.rn.f32 ib, tb, r2, ib;
    bra PATHEND;
BHIT:
    MATERIAL
    LIFT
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
    SHADOW(ox, oy, oz, sx, sy, sz, 1e6)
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
#ifdef TEXTURES
    add.f32 ir, ir, glr;  add.f32 ig, ig, glg;  add.f32 ib, ib, glb;
#endif
    // ---------------- reference mode: plain average, no reuse, no filter
    CP(a, P_ACC)  mad.wide.u32 a, pix, 16, a;
    ld.global.v4.f32 {hr, hg, hb, hl}, [a];
    add.f32 hr, hr, ir;  add.f32 hg, hg, ig;  add.f32 hb, hb, ib;  add.f32 hl, hl, 1.0;
    st.global.v4.f32 [a], {hr, hg, hb, hl};
HISTORY:
#ifdef TEXTURES
    add.f32 ir, ir, glr;  add.f32 ig, ig, glg;  add.f32 ib, ib, glb;
#endif
    setp.lt.f32 p, hw, 0.01;
    @p bra SEED;
    @!rest bra BLEND;
    mov.f32 ir, hr;  mov.f32 ig, hg;  mov.f32 ib, hb;
    bra STORE;
SEED:
    // nothing to reuse (new on screen, thin foliage): start from the cache instead of noise
    mov.f32 hl, 0.0;
    and.b32 tu, flags, 4;  setp.ne.u32 p, tu, 0;  setp.lt.or.u32 p, cn0, 4, p;
    @p bra BLEND;
    mov.f32 hr, c0r;  mov.f32 hg, c0g;  mov.f32 hb, c0b;
    cvt.rn.f32.u32 hl, cn0;  mul.f32 hl, hl, 0.0625;          // its error is shared by the whole cell: trust it late
    @!rest bra BLEND;
    mov.f32 ir, hr;  mov.f32 ig, hg;  mov.f32 ib, hb;
    bra STORE;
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
    ret;
#ifdef DUST
// ---------------- light for particles, one ray of each kind per picture: from anywhere, from the sun,
// from one lamp. What a particle has seen before is kept under its id.
PARTICLE: {
    .reg .u32 px, py, i, count, rng, trimat, mat, num, mover, mprim, coarse, leaves, id, left, n, w0, w1, w2, w3, ck1, cn1, tu;  MOVING(.reg .f32 swx, swz;  .reg .u32 limp;)
    .reg .u64 as, am, a, m, sl1;  MOVING(.reg .u32 crowd;)
    .reg .f32 ox, oy, oz, dx, dy, dz, nx, ny, nz, snx, sny, snz, th, ar, ag, ab, aw, r0, r1, r2, r3, r4, qx, qy, qz, gr, gg, gb, mvu, mvv;
    .reg .f32 sx, sy, sz, scr, scg, scb, c2r, c2g, c2b, c2v, lr, lg, lb, lv, sr, sg, sb, k, cr, cg, cb, glow, fr, fg, fb, x0, y0, z0;
    .reg .pred hit, p, vis, f1;
    mov.f32 nx, 0.0;  mov.f32 ny, 0.0;  mov.f32 nz, 0.0;  mov.f32 snx, 0.0;  mov.f32 sny, 0.0;  mov.f32 snz, 0.0;  mov.u32 trimat, 0;  mov.u32 num, 0;  mov.u32 leaves, 0;  mov.f32 th, 0.0;  mov.f32 scr, 0.0;  mov.f32 scg, 0.0;  mov.f32 scb, 0.0;
    INDEX(px, py)
    CU(i, P_H)  sub.u32 i, py, i;  CU(count, P_W)  mad.lo.u32 i, i, count, px;  CU(count, P_DUSTN)  setp.ge.u32 p, i, count;  @p ret;
    // only what `collect` left in a list, or what a mirror showed in the picture before
    CP(a, P_DUST)  mad.wide.u32 a, i, 64, a;  ld.global.u32 id, [a+60];  mul.lo.u32 tu, id, 0x9E3779B1;  shr.u32 tu, tu, 13;  CP(m, P_DUSTM)  mad.wide.u32 m, tu, 4, m;  ld.global.u32 w1, [m+8388608];
    CP(a, P_DUSTS)  mad.wide.u32 a, i, 64, a;  ld.global.u32 tu, [a+52];  CU(w0, P_FRAME)  not.b32 w0, w0;  add.u32 w2, w0, 1;  setp.ne.u32 p, tu, w0;  setp.ne.and.u32 p, w1, w2, p;  @p ret;
    CP(as, P_AS)  CP(am, P_MOVERS)  MOVING(mov.u32 crowd, 32;)
    CP(a, P_DUST)  mad.wide.u32 a, i, 64, a;  ld.global.v4.f32 {x0, y0, z0, r0}, [a];  ld.global.v4.f32 {cr, cg, cb, r0}, [a+32];  ld.global.f32 glow, [a+48];  ld.global.u32 id, [a+60];
    CU(rng, P_FRAME)  mad.lo.u32 rng, rng, 747796405, 2891336453;  xor.b32 rng, rng, i;  RNDU(tu)  mov.u32 rng, tu;
    // what it saw before
    mov.f32 lr, 0.0;  mov.f32 lg, 0.0;  mov.f32 lb, 0.0;  mov.f32 lv, 0.0;  mov.u32 n, 0;
    mul.lo.u32 tu, id, 0x9E3779B1;  shr.u32 tu, tu, 13;  CP(m, P_DUSTM)  mad.wide.u32 m, tu, 16, m;
    ld.global.v4.u32 {w0, w1, w2, w3}, [m];  setp.eq.u32 p, w0, id;  setp.ne.and.u32 p, id, 0, p;  @!p bra NEW;
    CU(tu, P_FRAME)  shr.u32 w0, w3, 16;  sub.u32 tu, tu, w0;  and.b32 tu, tu, 0xffff;  setp.gt.u32 p, tu, 8;  @p bra NEW;
    UNHALF2(lr, lg, w1)  UNHALF2(lb, lv, w2)  and.b32 n, w3, 0xffff;
    // known well enough: a new look every fourth picture, in turns
    CU(tu, P_FRAME)  add.u32 tu, tu, id;  and.b32 tu, tu, 3;  setp.ne.u32 p, tu, 0;  setp.ge.and.u32 p, n, 4, p;  @p bra NAMELESS;
NEW:
    setp.eq.u32 p, n, 0;  selp.b32 left, 8, 1, p;
    CV3(sx, sy, sz, P_SUN)  CV3(scr, scg, scb, P_SUNC)
    mov.f32 sr, 0.0;  mov.f32 sg, 0.0;  mov.f32 sb, 0.0;  cvt.rn.f32.u32 k, left;  rcp.approx.f32 k, k;
RAY:
    mov.f32 ox, x0;  mov.f32 oy, y0;  mov.f32 oz, z0;
    { .reg .f32 a_, b_, s_, c_;  RND(a_)  RND(b_)  fma.rn.f32 dy, a_, 2.0, -1.0;  mul.f32 a_, dy, dy;  sub.f32 a_, 1.0, a_;  max.f32 a_, a_, 0.0;  sqrt.approx.f32 a_, a_;
      mul.f32 b_, b_, 6.2831853;  cos.approx.f32 c_, b_;  sin.approx.f32 s_, b_;  mul.f32 dx, a_, c_;  mul.f32 dz, a_, s_; }
    REFLECTION(0.0)
    min.f32 gr, gr, 20.0;  min.f32 gg, gg, 20.0;  min.f32 gb, gb, 20.0;
    fma.rn.f32 sr, gr, k, sr;  fma.rn.f32 sg, gg, k, sg;  fma.rn.f32 sb, gb, k, sb;
    // a lamp of this region, any one of them stands for all
    mov.f32 ox, x0;  mov.f32 oy, y0;  mov.f32 oz, z0;
    { .reg .u32 cx, cy, cz, n_, i_, j_;  .reg .u64 a_, b_;  .reg .f32 e_, d_, w_;  .reg .pred q;
      cvt.rmi.s32.f32 cx, ox;  cvt.rmi.s32.f32 cy, oy;  cvt.rmi.s32.f32 cz, oz;  shr.u32 cx, cx, 4;  shr.u32 cy, cy, 4;  shr.u32 cz, cz, 4;
      CU(i_, P_GX)  sub.u32 j_, i_, 1;  and.b32 cx, cx, j_;  CU(n_, P_GZ)  sub.u32 j_, n_, 1;  and.b32 cz, cz, j_;
      CU(j_, P_GY)  sub.u32 j_, j_, 1;  and.b32 cy, cy, j_;
      mad.lo.u32 cz, cy, n_, cz;  mad.lo.u32 cx, cz, i_, cx;
      CP(a_, P_GRID)  setp.eq.u64 q, a_, 0;  @q bra DARK;  mad.wide.u32 a_, cx, 128, a_;  ld.global.u32 n_, [a_];  setp.eq.u32 q, n_, 0;  @q bra DARK;
      RNDU(j_)  mul.hi.u32 j_, j_, n_;  mad.wide.u32 b_, j_, 4, a_;  ld.global.u32 j_, [b_+4];
      CP(a_, P_LIGHTS)  mad.wide.u32 a_, j_, 32, a_;  ld.global.v4.f32 {qx, qy, qz, e_}, [a_];
      sub.f32 qx, qx, ox;  sub.f32 qy, qy, oy;  sub.f32 qz, qz, oz;  DOT(d_, qx, qy, qz, qx, qy, qz)
      fma.rn.f32 w_, d_, -0.00510204, 1.0;  max.f32 w_, w_, 0.0;  mul.f32 w_, w_, w_;  setp.eq.f32 q, w_, 0.0;  @q bra DARK;
      add.f32 d_, d_, 0.05;  rcp.approx.f32 d_, d_;  mul.f32 e_, e_, w_;  mul.f32 e_, e_, d_;  cvt.rn.f32.u32 w_, n_;  mul.f32 e_, e_, w_;  mul.f32 e_, e_, k;  mul.f32 e_, e_, 0.35;
      LIGHTCOL(gr, gg, gb, j_)
      SHADOW(ox, oy, oz, qx, qy, qz, 0.98)  @!vis bra DARK;
      fma.rn.f32 sr, gr, e_, sr;  fma.rn.f32 sg, gg, e_, sg;  fma.rn.f32 sb, gb, e_, sb;
    DARK: }
    sub.u32 left, left, 1;  setp.ne.u32 p, left, 0;  @p bra RAY;
    { .reg .f32 v_, t_;  SHADOW(ox, oy, oz, sx, sy, sz, 1e6)  selp.f32 v_, 1.0, 0.0, vis;  VEIL(t_, x0, y0, z0)  mul.f32 v_, v_, t_;
      add.u32 n, n, 1;  min.u32 n, n, 16;  cvt.rn.f32.u32 k, n;  rcp.approx.f32 k, k;
      sub.f32 r0, sr, lr;  fma.rn.f32 lr, r0, k, lr;  sub.f32 r0, sg, lg;  fma.rn.f32 lg, r0, k, lg;  sub.f32 r0, sb, lb;  fma.rn.f32 lb, r0, k, lb;
      max.f32 k, k, 0.25;  sub.f32 r0, v_, lv;  fma.rn.f32 lv, r0, k, lv; }
    setp.eq.u32 p, id, 0;  @p bra NAMELESS;
    HALF2(w1, lr, lg)  HALF2(w2, lb, lv)  CU(w3, P_FRAME)  shl.b32 w3, w3, 16;  or.b32 w3, w3, n;  st.global.v4.u32 [m], {id, w1, w2, w3};
NAMELESS:
    // the air in between
    CV3(r0, r1, r2, P_EYE)  sub.f32 dx, x0, r0;  sub.f32 dy, y0, r1;  sub.f32 dz, z0, r2;  DOT(r3, dx, dy, dz, dx, dy, dz)  sqrt.approx.f32 r3, r3;  max.f32 r3, r3, 1e-3;
    rcp.approx.f32 r4, r3;  mul.f32 dx, dx, r4;  mul.f32 dy, dy, r4;  mul.f32 dz, dz, r4;
    FOG(fr, fg, fb, r3, dy)
    max.f32 r4, dy, 0.03;  SKYLOW(r0, r1, r2, dx, r4, dz)
    mul.f32 lr, lr, cr;  mul.f32 lr, lr, fr;  sub.f32 r3, 1.0, fr;  fma.rn.f32 lr, r0, r3, lr;
    mul.f32 lg, lg, cg;  mul.f32 lg, lg, fg;  sub.f32 r3, 1.0, fg;  fma.rn.f32 lg, r1, r3, lg;
    mul.f32 lb, lb, cb;  mul.f32 lb, lb, fb;  sub.f32 r3, 1.0, fb;  fma.rn.f32 lb, r2, r3, lb;
    CP(a, P_DUSTL)  mad.wide.u32 a, i, 48, a;  mov.f32 r4, 0.0;
    st.global.v4.f32 [a], {lr, lg, lb, r4};
    mul.f32 r0, cr, fr;  mul.f32 r1, cg, fg;  mul.f32 r2, cb, fb;
    CV3(scr, scg, scb, P_SUNC)  CLOUDED(r3, x0, y0, z0)  mul.f32 lv, lv, r3;
    mul.f32 sr, r0, scr;  mul.f32 sr, sr, lv;  mul.f32 sg, r1, scg;  mul.f32 sg, sg, lv;  mul.f32 sb, r2, scb;  mul.f32 sb, sb, lv;
    st.global.v4.f32 [a+16], {sr, sg, sb, r4};
    mul.f32 r0, r0, glow;  mul.f32 r1, r1, glow;  mul.f32 r2, r2, glow;
    st.global.v4.f32 [a+32], {r0, r1, r2, r4};
    ret;
}
#endif
}


// ---------------- one ray of the lattice through a body of glass, from the sun to the ground behind it.
// Leaves place (across and along the sun, in radii), what is left of the light, and by which kind of faces it went
#ifdef SPLIT
#define BOUNCELIGHT \
    BLUE(r0, r1, 0) \
    COSDIR(r0, r1) \
    mov.f32 gr, 0.0;  mov.f32 gg, 0.0;  mov.f32 gb, 0.0; \
    NEARBY(reach) \
    CLOSEST(reach) \
    @hit bra GHIT; \
    BEYOND(gr, gg, gb, reach) \
    bra GIDONE; \
GHIT: \
    MATERIAL \
    LIFT \
    mov.f32 a1r, ar;  mov.f32 a1g, ag;  mov.f32 a1b, ab; \
    DOT(ns1, nx, ny, nz, sx, sy, sz)  max.f32 ns1, ns1, 0.0; \
    CACHEFIND(sl1, ck1, f1, cn1, c1r, c1g, c1b, c1v) \
    RNDU(tu)  shr.u32 tu, tu, 24;  mov.u32 w0, 12; \
    setp.lt.u32 p, cn1, 16;  @p mov.u32 w0, 40;  setp.lt.u32 p, cn1, 3;  @p mov.u32 w0, 96;  setp.eq.u32 p, cn1, 0;  @p mov.u32 w0, 256; \
    setp.lt.u32 fresh, tu, w0; \
    mov.f32 sv, c1v; \
    setp.lt.f32 p, c1v, 0.98;  setp.gt.and.f32 p, c1v, 0.02, p;  or.pred p, p, fresh; \
    @!p bra GNOSUN; \
    mov.f32 sv, 0.0; \
    setp.le.f32 p, ns1, 0.0; \
    @p bra GNOSUN; \
    SHADOW(ox, oy, oz, sx, sy, sz, 1e6) \
    @!vis bra GNOSUN; \
    mov.f32 sv, 1.0; \
GNOSUN: \
    @!fresh bra GUSE; \
    MOVING(mov.u32 crowd, 0;) \
    mov.f32 sr, 0.0;  mov.f32 sg, 0.0;  mov.f32 sb, 0.0; \
    mov.f32 wsum, 0.0;  mov.f32 selp_, 0.0;  mov.u32 sel, 0; \
    TORCHES(2) \
    setp.le.f32 p, wsum, 0.0; \
    @p bra GNOTORCH; \
    TORCH(r3, sel) \
    SHADOW(ox, oy, oz, qx, qy, qz, 0.98) \
    @!vis bra GNOTORCH; \
    LIGHTCOL(sr, sg, sb, sel) \
    mul.f32 sr, sr, wsum;  mul.f32 sg, sg, wsum;  mul.f32 sb, sb, wsum; \
GNOTORCH: \
    RND(r0)  RND(r1) \
    COSDIR(r0, r1) \
    NEARBY(reach) \
    CLOSEST(reach) \
    @hit bra GHIT2; \
    BEYOND(r0, r1, r2, reach) \
    bra GADD2; \
GHIT2: \
    MATERIAL \
    LIFT \
    CACHEFIND(sl2, ck2, f2, cn2, c2r, c2g, c2b, c2v) \
    @f2 bra GLIT2; \
    SKYLOW(c2r, c2g, c2b, 0.0, 1.0, 0.0)  mul.f32 c2r, c2r, 0.3;  mul.f32 c2g, c2g, 0.3;  mul.f32 c2b, c2b, 0.3; \
GLIT2: \
    DOT(r3, nx, ny, nz, sx, sy, sz)  max.f32 r3, r3, 0.0;  mul.f32 r3, r3, c2v; \
    fma.rn.f32 c2r, r3, scr, c2r;  fma.rn.f32 c2g, r3, scg, c2g;  fma.rn.f32 c2b, r3, scb, c2b; \
    mul.f32 r0, c2r, ar;  mul.f32 r1, c2g, ag;  mul.f32 r2, c2b, ab; \
GADD2: \
    add.f32 sr, sr, r0;  add.f32 sg, sg, r1;  add.f32 sb, sb, r2; \
    CACHEPUT(sl1, ck1, cn1, c1r, c1g, c1b, c1v, sr, sg, sb, sv) \
    MOVING(mov.u32 crowd, 32;) \
GUSE: \
    mul.f32 ns1, ns1, sv; \
    fma.rn.f32 c1r, ns1, scr, c1r;  fma.rn.f32 c1g, ns1, scg, c1g;  fma.rn.f32 c1b, ns1, scb, c1b; \
    mul.f32 gr, a1r, c1r;  mul.f32 gg, a1g, c1g;  mul.f32 gb, a1b, c1b; \
    min.f32 gr, gr, 12.0;  min.f32 gg, gg, 12.0;  min.f32 gb, gb, 12.0; \
GIDONE:
#endif
#ifdef SPLIT
// ---------------- one bounce and the cache, for the pixels in the list `gather` made. A pass of its own: what a ray
// has to keep here is small, and every lane of a warp has work
ENTRY(bounce)
{
    .reg .u32 px, py, i, few, pix, rng, trimat, mat, num, mover, mprim, coarse, leaves, sel, w0, w1, w2, w3, ck0, cn0, ck1, cn1, ck2, cn2, tu, reach;  MOVING(.reg .f32 swx, swz;  .reg .u32 limp;)
    .reg .u64 as, am, a, m, rec, sl0, sl1, sl2;  MOVING(.reg .u32 crowd;)
    .reg .f32 ox, oy, oz, dx, dy, dz, nx, ny, nz, snx, sny, snz, th, ar, ag, ab, aw, r0, r1, r2, r3, r4, qx, qy, qz, gr, gg, gb, mvu, mvv, wsum, selp_;
    .reg .f32 sx, sy, sz, scr, scg, scb, c0r, c0g, c0b, c0v, c1r, c1g, c1b, c1v, c2r, c2g, c2b, c2v, sr, sg, sb, sv, a1r, a1g, a1b, ns1, sv0, ir, ig, ib;
    .reg .pred hit, p, vis, fresh, f0, f1, f2;
    call (i), _optix_get_launch_index_x, ();
    CU(w0, P_W)  CU(w1, P_H)  mul.lo.u32 tu, w0, w1;
    CP(rec, P_BOUNCE)  mad.wide.u32 a, tu, 40, rec;  ld.global.u32 w1, [a];  setp.ge.u32 p, i, w1;  @p ret;
    mad.wide.u32 a, tu, 36, rec;  mad.wide.u32 a, i, 4, a;  ld.global.u32 pix, [a];  and.b32 few, pix, 1;  shr.u32 pix, pix, 1;
    div.u32 py, pix, w0;  mul.lo.u32 px, py, w0;  sub.u32 px, pix, px;
    mad.wide.u32 rec, pix, 32, rec;
    ld.global.v4.u32 {w0, w1, w2, w3}, [rec];  mov.b32 ox, w0;  mov.b32 oy, w1;  mov.b32 oz, w2;  UNOCT16(nx, ny, nz, w3)
    ld.global.u32 rng, [rec+16];
    CP(as, P_AS)  CP(am, P_MOVERS)  MOVING(mov.u32 crowd, 32;)
    CV3(sx, sy, sz, P_SUN)  CV3(scr, scg, scb, P_SUNC)
    CLOUDED(r0, ox, oy, oz)  mul.f32 scr, scr, r0;  mul.f32 scg, scg, r0;  mul.f32 scb, scb, r0;
    mov.f32 snx, nx;  mov.f32 sny, ny;  mov.f32 snz, nz;  mov.u32 trimat, 0;  mov.u32 num, 0;  mov.u32 leaves, 0;  mov.f32 th, 0.0;
    BOUNCELIGHT
    // on top of what the first pass blended, with the same weight
    CP(a, P_IRR)  mad.wide.u32 a, pix, 8, a;  ld.global.v2.u32 {w0, w1}, [a];  UNHALF2(ir, ig, w0)  UNHALF2(ib, r1, w1)
    max.f32 r0, r1, 1.0;  rcp.approx.f32 r0, r0;
    fma.rn.f32 ir, gr, r0, ir;  fma.rn.f32 ig, gg, r0, ig;  fma.rn.f32 ib, gb, r0, ib;
    HALF2(w0, ir, ig)  HALF2(w1, ib, r1)  st.global.v2.u32 [a], {w0, w1};
    // visible surfaces feed the cache too
    RNDU(tu)  and.b32 tu, tu, 7;  setp.eq.u32 p, tu, 0;  setp.ne.or.u32 p, few, 0, p;
    @!p ret;
    ld.global.v4.u32 {w0, w1, w2, w3}, [rec];  mov.b32 ox, w0;  mov.b32 oy, w1;  mov.b32 oz, w2;  UNOCT16(nx, ny, nz, w3)
    CACHEFIND(sl0, ck0, f0, cn0, c0r, c0g, c0b, c0v)
    ld.global.v2.u32 {w0, w1}, [rec+24];  UNHALF2(ir, ig, w0)  UNHALF2(ib, sv0, w1)
    add.f32 ir, ir, gr;  add.f32 ig, ig, gg;  add.f32 ib, ib, gb;
    CACHEPUT(sl0, ck0, cn0, c0r, c0g, c0b, c0v, ir, ig, ib, sv0)
    ret;
}
#endif
ENTRY(cast)
{
#ifdef GLASS
    .reg .u32 px, py, trimat, mat, num, mover, mprim, coarse, leaves, within, faces, sig, tu, look;  MOVING(.reg .f32 swx, swz;  .reg .u32 limp;)
    .reg .u64 as, am, a, h, to;
    .reg .f32 ox, oy, oz, dx, dy, dz, nx, ny, nz, snx, sny, snz, th, ar, ag, ab, aw, r0, r1, r2, r3, mvu, mvv, sx, sy, sz;
    .reg .f32 cx, cy, cz, R, ax, ay, az, bx, by, bz, wx, wy, wz, tr, tg, tb, gsr, gsg, gsb, eta, eps, f0_, u, v;
    .reg .pred hit, p, vis;
    mov.f32 nx, 0.0;  mov.f32 ny, 0.0;  mov.f32 nz, 0.0;  mov.f32 snx, 0.0;  mov.f32 sny, 0.0;  mov.f32 snz, 0.0;  mov.u32 trimat, 0;  mov.u32 num, 0;  mov.u32 leaves, 0;  mov.f32 th, 0.0;  mov.f32 gsr, 0.0;  mov.f32 gsg, 0.0;  mov.f32 gsb, 0.0;
    INDEX(px, py)
    CP(as, P_AS)  mov.u64 am, 0;  MOVING(.reg .u32 crowd;  mov.u32 crowd, 0;)  CP(h, P_LENS)  ld.global.u64 to, [h+32];  mad.lo.u32 tu, py, LATTICE, px;  mad.wide.u32 to, tu, 32, to;
    mov.u32 tu, 0;  st.global.u32 [to+12], tu;
    ld.global.u32 tu, [h+4];  mad.wide.u32 a, tu, 32, h;  ld.global.v4.f32 {cx, cy, cz, R}, [a+64];
    CV3(ax, ay, az, P_SUNA)  CV3(bx, by, bz, P_SUNB)  CV3(wx, wy, wz, P_SUN)
    ld.global.v4.f32 {r0, r1, r2, r3}, [h+48];                         // point on the disc of the sun, place within a mesh
    fma.rn.f32 sx, ax, r0, wx;  fma.rn.f32 sx, bx, r1, sx;  fma.rn.f32 sy, ay, r0, wy;  fma.rn.f32 sy, by, r1, sy;  fma.rn.f32 sz, az, r0, wz;  fma.rn.f32 sz, bz, r1, sz;  NORMALIZE(sx, sy, sz)
    cvt.rn.f32.u32 u, px;  add.f32 u, u, r2;  fma.rn.f32 u, u, 0.005319149, -1.02;  cvt.rn.f32.u32 v, py;  add.f32 v, v, r3;  fma.rn.f32 v, v, 0.005319149, -1.02;
    mul.f32 r0, u, u;  fma.rn.f32 r0, v, v, r0;  sub.f32 r0, 1.05, r0;  setp.lt.f32 p, r0, 0.0;  @p ret;  sqrt.approx.f32 r0, r0;
    mul.f32 u, u, R;  mul.f32 v, v, R;  mul.f32 r0, r0, R;
    fma.rn.f32 ox, ax, u, cx;  fma.rn.f32 ox, bx, v, ox;  fma.rn.f32 ox, sx, r0, ox;  fma.rn.f32 oy, ay, u, cy;  fma.rn.f32 oy, by, v, oy;  fma.rn.f32 oy, sy, r0, oy;
    fma.rn.f32 oz, az, u, cz;  fma.rn.f32 oz, bz, v, oz;  fma.rn.f32 oz, sz, r0, oz;
    // does the sun get here at all, and not through a body with a map of its own?
    SHADOW(ox, oy, oz, sx, sy, sz, 1e6)  @!vis ret;
    TRAVERSE(ox, oy, oz, sx, sy, sz, 1e6, 1, 8)  call (tu), _optix_hitobject_is_hit, ();  setp.eq.u32 p, tu, 0;  @p bra OPEN;
    call (r0), _optix_hitobject_get_ray_tmax, ();  fma.rn.f32 r1, sx, r0, ox;  fma.rn.f32 r2, sy, r0, oy;  fma.rn.f32 r3, sz, r0, oz;  INLENS(r0, r1, r2, r3)  setp.gt.f32 p, r0, 0.0;  @p ret;
OPEN:
    neg.f32 dx, sx;  neg.f32 dy, sy;  neg.f32 dz, sz;  mov.f32 tr, 1.0;  mov.f32 tg, 1.0;  mov.f32 tb, 1.0;  mov.u32 within, 0;  mov.u32 faces, 0;  mov.u32 sig, 1;  mov.u32 look, 9;
    CLOSEST(9)
    @!hit ret;
    sub.f32 r0, ox, cx;  sub.f32 r1, oy, cy;  sub.f32 r2, oz, cz;  DOT(r3, r0, r1, r2, r0, r1, r2)  mul.f32 r0, R, R;  mul.f32 r0, r0, 1.02;  setp.gt.f32 p, r3, r0;  @p ret;
    bra HITIT;
NEXT:
    CLOSEST(look)
    @!hit ret;
HITIT:
    setp.eq.u32 p, leaves, 1;  @p neg.f32 nx, nx;  @p neg.f32 ny, ny;  @p neg.f32 nz, nz;
    MATERIAL
    setp.eq.u32 p, leaves, 1;  @p neg.f32 nx, nx;  @p neg.f32 ny, ny;  @p neg.f32 nz, nz;
    setp.eq.u32 p, within, 0;  @p bra AIR;
    mul.f32 r0, gsr, th;  mul.f32 r1, gsg, th;  mul.f32 r2, gsb, th;  ex2.approx.f32 r0, r0;  ex2.approx.f32 r1, r1;  ex2.approx.f32 r2, r2;
    mul.f32 tr, tr, r0;  mul.f32 tg, tg, r1;  mul.f32 tb, tb, r2;
AIR:
    setp.gt.f32 p, aw, -2.5;  @p bra LAND;
    setp.ne.u32 p, coarse, 0;  @p ret;
    add.u32 faces, faces, 1;  setp.gt.u32 p, faces, 14;  @p ret;
    abs.f32 r0, ox;  abs.f32 r1, oz;  max.f32 r0, r0, r1;  fma.rn.f32 eps, r0, 6e-7, 2e-3;
    neg.f32 eta, aw;  add.f32 eta, eta, -2.5;  sub.f32 r0, eta, 1.0;  add.f32 r1, eta, 1.0;  div.approx.f32 f0_, r0, r1;  mul.f32 f0_, f0_, f0_;
    setp.ne.u32 p, leaves, within;  @p bra ON;
    setp.eq.u32 p, within, 0;  @p bra INTO;
    // where the next body begins at this very place there is no surface at all; solid ground is lit as it is
    { .reg .u32 h_;  .reg .f32 x_, y_, z_, e_;
      mul.f32 e_, eps, -0.15;  fma.rn.f32 x_, dx, e_, ox;  fma.rn.f32 y_, dy, e_, oy;  fma.rn.f32 z_, dz, e_, oz;  mul.f32 e_, eps, 0.3;
      TRAVERSE(x_, y_, z_, dx, dy, dz, e_, 29, 9)  call (h_), _optix_hitobject_is_hit, ();  setp.eq.u32 p, h_, 0;  @p bra FREE;
      TRAVERSE(x_, y_, z_, dx, dy, dz, e_, 29, 8)  call (h_), _optix_hitobject_is_hit, ();  setp.ne.u32 p, h_, 0;  @p bra ON;
      mov.f32 ox, x_;  mov.f32 oy, y_;  mov.f32 oz, z_;  mov.u32 look, 1;  bra NEXT;
    FREE: }
    { .reg .f32 c, k, g, o;
      DOT(c, dx, dy, dz, snx, sny, snz)  neg.f32 c, c;  max.f32 c, c, 1e-3;  min.f32 c, c, 1.0;
      mul.f32 k, c, c;  sub.f32 k, 1.0, k;  mul.f32 k, k, eta;  mul.f32 k, k, eta;  sub.f32 k, 1.0, k;
      setp.gt.f32 p, k, 0.0;  @p bra OUT;
      add.f32 k, c, c;  fma.rn.f32 dx, snx, k, dx;  fma.rn.f32 dy, sny, k, dy;  fma.rn.f32 dz, snz, k, dz;  NORMALIZE(dx, dy, dz)
      fma.rn.f32 ox, nx, eps, ox;  fma.rn.f32 oy, ny, eps, oy;  fma.rn.f32 oz, nz, eps, oz;  shl.b32 sig, sig, 2;  or.b32 sig, sig, 2;  bra NEXT;
    OUT:
      sqrt.approx.f32 o, k;  mul.f32 c, c, eta;  sub.f32 k, c, o;
      mul.f32 dx, dx, eta;  mul.f32 dy, dy, eta;  mul.f32 dz, dz, eta;  fma.rn.f32 dx, snx, k, dx;  fma.rn.f32 dy, sny, k, dy;  fma.rn.f32 dz, snz, k, dz;  NORMALIZE(dx, dy, dz)
      sub.f32 k, 1.0, o;  mul.f32 g, k, k;  mul.f32 g, g, g;  mul.f32 k, g, k;  mul.f32 g, f0_, 50.0;  min.f32 g, g, 1.0;  sub.f32 g, g, f0_;  fma.rn.f32 k, g, k, f0_;
      sub.f32 k, 1.0, k;  mul.f32 tr, tr, k;  mul.f32 tg, tg, k;  mul.f32 tb, tb, k; }
    mov.u32 within, 0;  shl.b32 sig, sig, 2;  or.b32 sig, sig, 3;  bra ON;
INTO:
    max.f32 r0, ar, 1e-4;  lg2.approx.f32 gsr, r0;  max.f32 r0, ag, 1e-4;  lg2.approx.f32 gsg, r0;  max.f32 r0, ab, 1e-4;  lg2.approx.f32 gsb, r0;
    rcp.approx.f32 eta, eta;
    { .reg .f32 c, k, g;
      DOT(c, dx, dy, dz, snx, sny, snz)  neg.f32 c, c;  max.f32 c, c, 1e-3;  min.f32 c, c, 1.0;
      sub.f32 k, 1.0, c;  mul.f32 g, k, k;  mul.f32 g, g, g;  mul.f32 k, g, k;  mul.f32 g, f0_, 50.0;  min.f32 g, g, 1.0;  sub.f32 g, g, f0_;  fma.rn.f32 k, g, k, f0_;
      sub.f32 k, 1.0, k;  mul.f32 tr, tr, k;  mul.f32 tg, tg, k;  mul.f32 tb, tb, k;
      mul.f32 k, c, c;  sub.f32 k, 1.0, k;  mul.f32 k, k, eta;  mul.f32 k, k, eta;  sub.f32 k, 1.0, k;  max.f32 k, k, 0.0;  sqrt.approx.f32 k, k;  mul.f32 g, c, eta;  sub.f32 k, g, k;
      mul.f32 dx, dx, eta;  mul.f32 dy, dy, eta;  mul.f32 dz, dz, eta;  fma.rn.f32 dx, snx, k, dx;  fma.rn.f32 dy, sny, k, dy;  fma.rn.f32 dz, snz, k, dz;  NORMALIZE(dx, dy, dz) }
    mov.u32 within, 1;  shl.b32 sig, sig, 2;  or.b32 sig, sig, 1;
ON: fma.rn.f32 ox, dx, eps, ox;  fma.rn.f32 oy, dy, eps, oy;  fma.rn.f32 oz, dz, eps, oz;
    bra NEXT;
LAND:
    setp.eq.u32 p, sig, 1;  @p ret;
    DOT(r0, nx, ny, nz, wx, wy, wz)  setp.lt.f32 p, r0, 0.01;  @p ret;                  // the light is told by the slope towards the sun
    rcp.approx.f32 r3, R;  sub.f32 ox, ox, cx;  sub.f32 oy, oy, cy;  sub.f32 oz, oz, cz;
    DOT(r0, ox, oy, oz, ax, ay, az)  mul.f32 r0, r0, r3;  DOT(r1, ox, oy, oz, bx, by, bz)  mul.f32 r1, r1, r3;  DOT(r2, ox, oy, oz, wx, wy, wz)  mul.f32 r2, r2, r3;
    abs.f32 u, r0;  abs.f32 v, r1;  max.f32 u, u, v;  setp.gt.f32 p, u, 3.5;  @p ret;
    mov.b32 r3, sig;  st.global.v4.f32 [to], {r0, r1, r2, r3};  st.global.v4.f32 [to+16], {tr, tg, tb, r3};
#endif
    ret;
}

#ifdef DUST
// one particle on the way of a DUSTRAY: a ball or streak as in `blend`. Its light is from the last pictures, and asked for if
// nobody else sees it
.visible .entry __anyhit__dust()
{
    .reg .u64 a, seen, heap;  .reg .u32 h, i, id, q0, q1, q2, q3, n;
    .reg .f32 X, Y, Z, DX, DY, DZ, t, TM, px, py, pz, size, ax, ay, az, an, cr, cg, cb, al, em, so, u, b, c, d, e, lr, lg, lb, lv, de, sr, sg, sb, w0, w1, w2, w3;  .reg .pred p, q;
    call (X), _optix_get_world_ray_origin_x, ();  call (Y), _optix_get_world_ray_origin_y, ();  call (Z), _optix_get_world_ray_origin_z, ();
    call (DX), _optix_get_world_ray_direction_x, ();  call (DY), _optix_get_world_ray_direction_y, ();  call (DZ), _optix_get_world_ray_direction_z, ();
    call (t), _optix_get_ray_tmax, ();  call (h), _optix_read_primitive_idx, ();  mov.u32 n, 0;  call (q0), _optix_get_payload, (n);  mov.u32 n, 1;  call (q1), _optix_get_payload, (n);
    cvt.u64.u32 heap, q1;  shl.b64 heap, heap, 32;  cvt.u64.u32 a, q0;  or.b64 heap, heap, a;  ld.f32 TM, [heap+64];
    CP(a, P_BALLOF)  mad.wide.u32 a, h, 4, a;  ld.global.u32 i, [a];  CP(a, P_DUST)  mad.wide.u32 a, i, 64, a;
    ld.global.v4.f32 {px, py, pz, size}, [a];  ld.global.v4.f32 {ax, ay, az, an}, [a+16];
    // entered and left: each counts once, at the entry if there is one
    sub.f32 px, px, X;  sub.f32 py, py, Y;  sub.f32 pz, pz, Z;  DOT(d, DX, DY, DZ, px, py, pz)  DOT(c, ax, ay, az, ax, ay, az)
    setp.lt.f32 q, t, d;  DOT(e, px, py, pz, px, py, pz)  sqrt.approx.f32 b, c;  add.f32 b, b, size;  mul.f32 b, b, 0.5;  mul.f32 b, b, b;  setp.lt.or.f32 q, e, b, q;  @!q bra OUT;
    // closest approach of ray and streak
    DOT(b, DX, DY, DZ, ax, ay, az)  DOT(e, ax, ay, az, px, py, pz)
    mul.f32 u, b, b;  sub.f32 c, c, u;  max.f32 c, c, 1e-8;  mul.f32 u, d, b;  sub.f32 u, u, e;  div.approx.f32 u, u, c;  max.f32 u, u, -0.5;  min.f32 u, u, 0.5;
    fma.rn.f32 d, u, b, d;  neg.f32 e, d;
    fma.rn.f32 px, ax, u, px;  fma.rn.f32 px, DX, e, px;  fma.rn.f32 py, ay, u, py;  fma.rn.f32 py, DY, e, py;  fma.rn.f32 pz, az, u, pz;  fma.rn.f32 pz, DZ, e, pz;
    DOT(e, px, py, pz, px, py, pz)  sqrt.approx.f32 e, e;  mul.f32 u, size, 0.5;  div.approx.f32 e, e, u;  sub.f32 e, 1.0, e;  setp.le.f32 p, e, 0.0;  @p bra OUT;
    ld.global.f32 so, [a+52];
    max.f32 c, so, 0.02;  div.approx.f32 e, e, c;  min.f32 e, e, 1.0;  fma.rn.f32 b, e, -2.0, 3.0;  mul.f32 e, e, e;  mul.f32 e, e, b;
    // the part of it between where the ray starts and where it ends
    mul.f32 c, c, u;  rcp.approx.f32 c, c;  fma.rn.f32 b, d, c, 0.5;  max.f32 b, b, 0.0;  min.f32 b, b, 1.0;  mul.f32 e, e, b;
    sub.f32 b, TM, d;  mul.f32 b, b, c;  max.f32 b, b, 0.0;  min.f32 b, b, 1.0;  mul.f32 e, e, b;  setp.le.f32 p, e, 0.0;  @p bra OUT;
    ld.global.v4.f32 {cr, cg, cb, al}, [a+32];  ld.global.f32 em, [a+48];  ld.global.u32 h, [a+56];  ld.global.u32 id, [a+60];
    mul.f32 al, al, e;  mul.f32 em, em, e;
    setp.eq.u32 p, h, 0;  @p bra PLAIN;  CP(a, P_SPRITES)  mad.wide.u32 a, h, 8, a;  ld.global.u64 a, [a];  setp.eq.u64 p, a, 0;  @p bra PLAIN;
    mov.f32 u, 0.5;  mov.f32 b, 1.0;  mov.f32 e, 0.0;  tex.grad.2d.v4.f32.f32 {lr, lg, lb, lv}, [a, {u, u}], {b, e}, {e, b};                 // its mean colour
    mul.f32 cr, cr, lr;  mul.f32 cg, cg, lg;  mul.f32 cb, cb, lb;
PLAIN:
    mul.lo.u32 h, id, 0x9E3779B1;  shr.u32 h, h, 13;  CP(a, P_DUSTM)  mad.wide.u32 a, h, 4, a;  CU(n, P_FRAME)  not.b32 n, n;  st.global.u32 [a+8388608], n;
     CP(a, P_DUSTM)  mad.wide.u32 a, h, 16, a;  ld.global.v4.u32 {q0, q1, q2, q3}, [a];
    setp.ne.u32 p, q0, id;  setp.eq.or.u32 p, id, 0, p;  @p bra NEW;  UNHALF2(lr, lg, q1)  UNHALF2(lb, lv, q2)  bra LIT;
NEW: SKYLOW(lr, lg, lb, 0.0, 1.0, 0.0)  mul.f32 lr, lr, 0.7;  mul.f32 lg, lg, 0.7;  mul.f32 lb, lb, 0.7;  mov.f32 lv, 1.0;
LIT:
    CV3(sr, sg, sb, P_SUNC)  mul.f32 lv, lv, 0.6;
    // de: optical depth; the light so that one alone gives just its own
    min.f32 al, al, 0.999;  sub.f32 de, 1.0, al;  lg2.approx.f32 de, de;  mul.f32 de, de, -0.6931472;  max.f32 u, al, 1e-3;  div.approx.f32 u, de, u;  setp.lt.f32 p, al, 1e-3;  selp.f32 u, 1.0, u, p;
    fma.rn.f32 lr, lv, sr, lr;  fma.rn.f32 lr, lr, al, em;  mul.f32 lr, lr, cr;  mul.f32 lr, lr, u;
    fma.rn.f32 lg, lv, sg, lg;  fma.rn.f32 lg, lg, al, em;  mul.f32 lg, lg, cg;  mul.f32 lg, lg, u;
    fma.rn.f32 lb, lv, sb, lb;  fma.rn.f32 lb, lb, al, em;  mul.f32 lb, lb, cb;  mul.f32 lb, lb, u;
    // the four depths lie at 0, 3, 15 and 63 units
    max.f32 d, d, 0.0;  add.f32 d, d, 1.0;  lg2.approx.f32 d, d;  mul.f32 d, d, 0.5;  min.f32 d, d, 3.0;
#define DEPTHWEIGHT(W, N) sub.f32 W, d, N;  abs.f32 W, W;  sub.f32 W, 1.0, W;  max.f32 W, W, 0.0;
    DEPTHWEIGHT(w0, 0.0)  DEPTHWEIGHT(w1, 1.0)  DEPTHWEIGHT(w2, 2.0)  DEPTHWEIGHT(w3, 3.0)
#define GATHER(N, W) setp.gt.f32 p, W, 0.0;  @!p bra NOT##N;  ld.v4.f32 {t, sr, sg, sb}, [heap+N]; \
    fma.rn.f32 t, W, de, t;  fma.rn.f32 sr, W, lr, sr;  fma.rn.f32 sg, W, lg, sg;  fma.rn.f32 sb, W, lb, sb;  st.v4.f32 [heap+N], {t, sr, sg, sb};  NOT##N:
    GATHER(0, w0)  GATHER(16, w1)  GATHER(32, w2)  GATHER(48, w3)
OUT:
    call _optix_ignore_intersection, ();
    ret;
}
#endif
.visible .entry __miss__ms() { ret; }
.visible .entry __closesthit__ch() { ret; }

#else
// how far each tile and what lies close around it reaches, in the picture before: 4 x 4 pixels at a time.
// Stands before `filter`: behind it, the compiler of driver 620.85 crashes
// ---------------- the pixels that wait for their bounce, without gaps, a warp at a time
ENTRY(gather)
{
    .reg .u32 px, py, w, h, n, k, f, all, have, below, rank, base;  .reg .u64 b, c, d;  .reg .pred p, q;
    INDEX(px, py)
    CU(w, P_W)  CU(h, P_H)  mul.lo.u32 n, w, h;  CP(b, P_BOUNCE)  mad.lo.u32 k, py, w, px;
    mad.wide.u32 c, n, 32, b;  mad.wide.u32 c, k, 4, c;  ld.global.u32 f, [c];  CU(h, P_FRAME)  shl.b32 h, h, 1;  xor.b32 f, f, h;  setp.lt.u32 p, f, 2;
    activemask.b32 all;  vote.sync.ballot.b32 have, p, all;
    setp.eq.u32 q, have, 0;  @q ret;
    mov.u32 below, %lanemask_lt;  and.b32 below, below, have;  popc.b32 rank, below;
    setp.eq.u32 q, rank, 0;  and.pred q, q, p;  mov.u32 base, 0;  popc.b32 h, have;
    mad.wide.u32 d, n, 40, b;  @q atom.global.add.u32 base, [d], h;
    { .reg .u32 l, m;  neg.s32 l, have;  and.b32 l, l, have;  bfind.u32 l, l;  shfl.sync.idx.b32 base, base, l, 31, all; }
    @!p ret;
    add.u32 base, base, rank;  mad.wide.u32 c, n, 36, b;  mad.wide.u32 c, base, 4, c;  shl.b32 k, k, 1;  or.b32 k, k, f;  st.global.u32 [c], k;
    ret;
}

ENTRY(reach)
{
    .reg .u32 px, py, x, y, pw, ph, wide, tall, tu, x0, x1, y0, y1;
    .reg .u64 a, G, far;
    .reg .f32 z, m0, m1, m2, m3;
    .reg .pred p;
    INDEX(px, py)
    CU(pw, P_W)  CU(ph, P_H)  shl.b32 x, px, 2;  shl.b32 y, py, 2;  setp.ge.u32 p, x, pw;  setp.ge.or.u32 p, y, ph, p;  @p ret;
    CP(G, P_FRONT)
#define FRONTROW(M, J) { .reg .f32 b_, c_, d_;  .reg .u32 i_, j_, e_;  add.u32 j_, y, J;  sub.u32 e_, ph, 1;  min.u32 j_, j_, e_;  mul.lo.u32 j_, j_, pw;  sub.u32 e_, pw, 1; \
      add.u32 i_, j_, x;  mad.wide.u32 a, i_, 4, G;  ld.global.f32 M, [a];  add.u32 i_, x, 1;  min.u32 i_, i_, e_;  add.u32 i_, i_, j_;  mad.wide.u32 a, i_, 4, G;  ld.global.f32 b_, [a]; \
      add.u32 i_, x, 2;  min.u32 i_, i_, e_;  add.u32 i_, i_, j_;  mad.wide.u32 a, i_, 4, G;  ld.global.f32 c_, [a];  add.u32 i_, x, 3;  min.u32 i_, i_, e_;  add.u32 i_, i_, j_;  mad.wide.u32 a, i_, 4, G;  ld.global.f32 d_, [a]; \
      max.f32 M, M, b_;  max.f32 c_, c_, d_;  max.f32 M, M, c_; }
    FRONTROW(m0, 0) FRONTROW(m1, 1) FRONTROW(m2, 2) FRONTROW(m3, 3)  max.f32 m0, m0, m1;  max.f32 m2, m2, m3;  max.f32 z, m0, m2;  max.f32 z, z, 0.0;
    CU(wide, P_DUSTW)  add.u32 tall, ph, 31;  shr.u32 tall, tall, 5;  mul.lo.u32 tu, wide, tall;  CP(far, P_DUSTT)  mul.wide.u32 a, tu, 1036;  sub.u64 far, far, a;
    // every tile within 16 pixels
    max.u32 x0, x, 16;  sub.u32 x0, x0, 16;  shr.u32 x0, x0, 5;  add.u32 x1, x, 16;  shr.u32 x1, x1, 5;  sub.u32 tu, wide, 1;  min.u32 x1, x1, tu;
    max.u32 y0, y, 16;  sub.u32 y0, y0, 16;  shr.u32 y0, y0, 5;  add.u32 y1, y, 16;  shr.u32 y1, y1, 5;  sub.u32 tu, tall, 1;  min.u32 y1, y1, tu;
ROW: mov.u32 x, x0;
TILE: mad.lo.u32 tu, y0, wide, x;  mad.wide.u32 a, tu, 4, far;  mov.b32 tu, z;  ld.global.u32 y, [a];  setp.le.u32 p, tu, y;  @p bra PAST;  atom.global.max.u32 y, [a], tu;
PAST: add.u32 x, x, 1;  setp.le.u32 p, x, x1;  @p bra TILE;
    add.u32 y0, y0, 1;  setp.le.u32 p, y0, y1;  @p bra ROW;
    ret;
}

// Edge-aware a-trous filter on demodulated light; the last pass also composes
ENTRY(filter)
{
    .reg .u32 px, py, pw, ph, pix, nid, w0, w1, g0, g1, g2, g3, last, tu, q0, q1, q2, nq, t0, t1, idx;
    .reg .s32 i, j, sx, sy, step, reach, sw, sh, spx, spy;
    .reg .u64 X, G, a;
    .reg .f32 r, g, b, len, l0, lum, z, zc, c0, c, k, kz, w, ws, sr, sg, sb, cr, cg, cb, cl, u, v;
    .reg .f32 ua, va, wa, iw, ih, er, eg, eb, ar, ag, ab, x;
    .reg .f32 sv, sns, sd, sn, lo, hi, ds, dn;
    .reg .u64 S;
    .reg .pred p, q;
    INDEX(px, py)
    CP(S, P_SH)  CU(pw, P_W)  CU(ph, P_H)  CP(X, P_X)  CP(G, P_G)  CU(tu, P_STEP)  mov.b32 step, tu;
    mov.b32 sw, pw;  mov.b32 sh, ph;  mov.b32 spx, px;  mov.b32 spy, py;
    mad.lo.u32 pix, py, pw, px;
    mad.wide.u32 a, pix, 16, G;  ld.global.v4.u32 {g0, g1, g2, g3}, [a];
    mad.wide.u32 a, pix, 8, X;   ld.global.v2.u32 {w0, w1}, [a];
    UNHALF2(r, g, w0)
    UNHALF2(b, len, w1)
    mov.b32 z, g0;
    shr.u32 nid, g1, 24;
    mov.f32 sr, r;  mov.f32 sg, g;  mov.f32 sb, b;
    mad.wide.u32 a, pix, 8, S;  ld.global.v2.u32 {t0, t1}, [a];
    UNHALF2(sv, sns, t0)
    UNHALF2(sd, sn, t1)
    mov.f32 lo, sv;  mov.f32 hi, sv;  max.f32 ds, sd, 1e-6;  rcp.approx.f32 ds, ds;  setp.gt.f32 p, sd, 0.0;  selp.f32 dn, 1.0, 0.0, p;  selp.f32 ds, ds, 0.0, p;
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
    fma.rn.f32 kz, z, 0.002, 0.015;  rcp.approx.f32 kz, kz;
    mul.f32 l0, r, 0.3;  fma.rn.f32 l0, g, 0.6, l0;  fma.rn.f32 l0, b, 0.1, l0;
    max.f32 k, len, 1.0;  rcp.approx.f32 k, k;  fma.rn.f32 k, k, 4.0, 0.35;      // wide while history is short
    add.f32 x, l0, 0.05;  mul.f32 k, k, x;  rcp.approx.f32 k, k;
    // later passes reach further where there is hardly any history yet
    mov.s32 reach, step;  setp.gt.s32 p, step, 1;  setp.lt.and.f32 p, len, 16.0, p;  @p mad.lo.s32 reach, step, 2, 1;
    mov.f32 ws, 1.0;
    mov.s32 j, -1;
YL: mov.s32 i, -1;
XL: or.b32 sx, i, j;
    setp.eq.s32 p, sx, 0;
    @p bra XN;
    mad.lo.s32 sx, i, reach, spx;  mad.lo.s32 sy, j, reach, spy;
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
    setp.ne.s32 p, step, 1;  @p bra XN;
    mad.wide.u32 a, idx, 8, S;  ld.global.v2.u32 {t0, t1}, [a];
    UNHALF2(cr, cg, t0)
    UNHALF2(cb, cl, t1)
    min.f32 lo, lo, cr;  max.f32 hi, hi, cr;  setp.gt.f32 p, cb, 0.0;  max.f32 cb, cb, 1e-6;  rcp.approx.f32 cb, cb;  @p add.f32 ds, ds, cb;  @p add.f32 dn, dn, 1.0;
XN: add.s32 i, i, 1;  setp.le.s32 p, i, 1;  @p bra XL;
    add.s32 j, j, 1;  setp.le.s32 p, j, 1;  @p bra YL;
    rcp.approx.f32 ws, ws;
    mul.f32 sr, sr, ws;  mul.f32 sg, sg, ws;  mul.f32 sb, sb, ws;
    // ---------------- soft shadow of the sun: average over a disc no wider than the half
    // shadow itself (from the distance to what blocks the sun), so contact shadows stay sharp
    // (the first pass looks around for one and hands its width on, 0 = none)
    setp.ne.s32 q, step, 1;  sub.f32 x, hi, lo;  setp.ge.or.f32 q, x, 0.004, q;
    setp.le.f32 p, sns, 0.0;  setp.eq.or.f32 p, dn, 0.0, p;  @!q mov.f32 sd, 0.0;
    @p bra FDONE;  @!q bra FDONE;
    { .reg .f32 ux, uy, uz, vx, vy, vz, wx, wy, wz, ox, oy, oz, tx, ty, tz, lx, ly, lz, rad, rho, phi, n, f, e, tv;
      .reg .u32 m, cnt;
      rcp.approx.f32 ds, ds;  mul.f32 sd, ds, dn;                                                      // harmonic mean: the near blocker draws the edge
      CV3(ux, uy, uz, P_U)  CV3(vx, vy, vz, P_V)  CV3(wx, wy, wz, P_WD)  CV3(lx, ly, lz, P_SUN)
      DOT(rad, ux, uy, uz, ux, uy, uz)  sqrt.approx.f32 rad, rad;  mul.f32 rad, rad, iw;  mul.f32 rad, rad, z;       // size of a pixel
      mul.f32 rho, sd, 0.5;  div.approx.f32 rad, rho, rad;
      setp.lt.f32 p, rad, 1.0;  @p mov.f32 sd, 0.0;  @p bra FDONE;
      min.f32 rad, rad, 32.0;
      mov.u32 cnt, 16;  setp.gt.s32 p, step, 1;  @p mov.u32 cnt, 8;  @p mul.f32 rad, rad, 0.5;
      cvt.rn.f32.u32 n, cnt;  rcp.approx.f32 n, n;
#define RAY(X_, Y_, zz, a0, a1, a2) fma.rn.f32 e, X_, iw, -1.0;  fma.rn.f32 f, Y_, ih, 1.0; \
      fma.rn.f32 a0, ux, e, wx;  fma.rn.f32 a0, vx, f, a0;  mul.f32 a0, a0, zz;  fma.rn.f32 a1, uy, e, wy;  fma.rn.f32 a1, vy, f, a1;  mul.f32 a1, a1, zz; \
      fma.rn.f32 a2, uz, e, wz;  fma.rn.f32 a2, vz, f, a2;  mul.f32 a2, a2, zz;
      cvt.rn.f32.s32 u, spx;  add.f32 u, u, 0.5;  cvt.rn.f32.s32 v, spy;  add.f32 v, v, 0.5;
      RAY(u, v, z, ox, oy, oz)
      BLUE(phi, f, 5)  mul.f32 phi, phi, 6.2831853;
      mul.f32 rho, rho, rho;  rcp.approx.f32 rho, rho;
      mov.f32 ws, 1.0;  mov.u32 m, 0;
    VL: cvt.rn.f32.u32 e, m;  fma.rn.f32 tx, e, 2.3999632, phi;  add.f32 e, e, f;  mul.f32 e, e, n;  sqrt.approx.f32 e, e;  mul.f32 e, e, rad;
      cos.approx.f32 ty, tx;  sin.approx.f32 tz, tx;  mul.f32 ty, ty, e;  mul.f32 tz, tz, e;  mov.f32 tv, f;
      cvt.rni.s32.f32 sx, ty;  cvt.rni.s32.f32 sy, tz;  add.s32 sx, sx, spx;  add.s32 sy, sy, spy;
      setp.ge.s32 p, sx, 0;  setp.ge.and.s32 p, sy, 0, p;  setp.lt.and.s32 p, sx, sw, p;  setp.lt.and.s32 p, sy, sh, p;
      @!p bra VN;
      cvt.rn.f32.s32 u, sx;  add.f32 u, u, 0.5;  cvt.rn.f32.s32 v, sy;  add.f32 v, v, 0.5;
      mad.lo.s32 sy, sy, sw, sx;  mov.b32 idx, sy;
      mad.wide.u32 a, idx, 16, G;  ld.global.v2.u32 {q0, q1}, [a];  ld.global.u32 q2, [a+12];
      shr.u32 q1, q1, 24;  NDIFF(q2, nq, q2)
      setp.ne.u32 p, q1, nid;  setp.gt.or.u32 p, q2, 40, p;
      @p bra VN;
      mov.b32 zc, q0;
      { .reg .f32 fk;  mov.f32 fk, f;  RAY(u, v, zc, tx, ty, tz)  mov.f32 f, fk; }
      sub.f32 tx, tx, ox;  sub.f32 ty, ty, oy;  sub.f32 tz, tz, oz;
      DOT(c, tx, ty, tz, ar, ag, ab)  abs.f32 c, c;  mul.f32 c, c, kz;                          // off the plane
      DOT(e, tx, ty, tz, tx, ty, tz)  DOT(x, tx, ty, tz, lx, ly, lz)  mul.f32 x, x, x;  sub.f32 e, e, x;   // across the light
      mul.f32 e, e, rho;  sub.f32 e, 1.0, e;  max.f32 e, e, 0.0;
      neg.f32 c, c;  ex2.approx.f32 c, c;  mul.f32 e, e, c;
      mad.wide.u32 a, idx, 8, S;  ld.global.u32 t0, [a];  UNHALF2(tv, x, t0)
      fma.rn.f32 sv, tv, e, sv;  add.f32 ws, ws, e;
    VN: add.u32 m, m, 1;  setp.lt.u32 p, m, cnt;  @p bra VL;
      rcp.approx.f32 ws, ws;  mul.f32 sv, sv, ws; }
FDONE:
    CU(last, P_LAST)
    setp.ne.u32 p, last, 0;
    @p bra COMPOSE;
    HALF2(w0, sr, sg)
    HALF2(w1, sb, len)
    CP(a, P_Y)  mad.wide.u32 a, pix, 8, a;  st.global.v2.u32 [a], {w0, w1};
    HALF2(w0, sv, sns)  HALF2(w1, sd, sn)
    CP(a, P_SHQ)  mad.wide.u32 a, pix, 8, a;  st.global.v2.u32 [a], {w0, w1};
    ret;
COMPOSE:
    // fire: what the lamps give goes up and down with it, on top of light that history keeps steady
    CU(tu, P_FLICKER)  setp.eq.u32 p, tu, 0;  setp.ne.or.u32 p, nid, 0, p;  setp.gt.or.f32 p, z, 90.0, p;  @p bra STEADY;
    { .reg .f32 e, f, ux, uy, uz, vx, vy, vz, wx, wy, wz, ox, oy, oz, x_, y_, z_, i_, d2, n_, sum, change;  .reg .u32 cx, cy, cz, n, k_, m_;  .reg .u64 c_, l_;
      CV3(ux, uy, uz, P_U)  CV3(vx, vy, vz, P_V)  CV3(wx, wy, wz, P_WD)  cvt.rn.f32.s32 u, spx;  add.f32 u, u, 0.5;  cvt.rn.f32.s32 v, spy;  add.f32 v, v, 0.5;  RAY(u, v, z, ox, oy, oz)
      CV3(x_, y_, z_, P_EYE)  add.f32 ox, ox, x_;  add.f32 oy, oy, y_;  add.f32 oz, oz, z_;  fma.rn.f32 ox, ar, 0.02, ox;  fma.rn.f32 oy, ag, 0.02, oy;  fma.rn.f32 oz, ab, 0.02, oz;
      cvt.rmi.s32.f32 cx, ox;  cvt.rmi.s32.f32 cy, oy;  cvt.rmi.s32.f32 cz, oz;  shr.u32 cx, cx, 4;  shr.u32 cy, cy, 4;  shr.u32 cz, cz, 4;
      CU(k_, P_GX)  sub.u32 m_, k_, 1;  and.b32 cx, cx, m_;  CU(n, P_GZ)  sub.u32 m_, n, 1;  and.b32 cz, cz, m_;  CU(m_, P_GY)  sub.u32 m_, m_, 1;  and.b32 cy, cy, m_;  mad.lo.u32 cz, cy, n, cz;  mad.lo.u32 cx, cz, k_, cx;
      CP(c_, P_GRID)  mad.wide.u32 c_, cx, 128, c_;  ld.global.u32 n, [c_];  min.u32 n, n, 31;  mov.f32 sum, 0.0;  mov.f32 change, 0.0;  CU(cx, P_NL)
    BURN: setp.eq.u32 p, n, 0;  @p bra BURNT;  sub.u32 n, n, 1;  add.u64 c_, c_, 4;  ld.global.u32 k_, [c_];  setp.ge.u32 p, k_, cx;  @p bra BURN;
      CP(l_, P_LIGHTS)  mad.wide.u32 l_, k_, 32, l_;  ld.global.v4.f32 {x_, y_, z_, i_}, [l_];  sub.f32 e, x_, ox;  sub.f32 f, y_, oy;  sub.f32 n_, z_, oz;  DOT(d2, e, f, n_, e, f, n_)
      fma.rn.f32 x, d2, -0.00510204, 1.0;  setp.le.f32 p, x, 0.0;  @p bra BURN;  mul.f32 x, x, x;  mul.f32 i_, i_, x;  DOT(x, e, f, n_, ar, ag, ab)  setp.le.f32 p, x, 0.0;  @p bra BURN;
      add.f32 d2, d2, 0.05;  rsqrt.approx.f32 d2, d2;  mul.f32 x, x, d2;  mul.f32 d2, d2, d2;  mul.f32 x, x, d2;  mul.f32 i_, i_, x;
      FLAME(f, x_, y_, z_)  add.f32 f, f, -1.0;  ld.global.v4.f32 {x_, y_, z_, e}, [l_+16];  mul.f32 f, f, e;  mul.f32 x_, x_, 0.3;  fma.rn.f32 x_, y_, 0.6, x_;  fma.rn.f32 x_, z_, 0.1, x_;  mul.f32 i_, i_, x_;  add.f32 sum, sum, i_;  fma.rn.f32 change, i_, f, change;  bra BURN;
    BURNT:
      mul.f32 x, sr, 0.3;  fma.rn.f32 x, sg, 0.6, x;  fma.rn.f32 x, sb, 0.1, x;  max.f32 x, x, sum;  max.f32 x, x, 1e-5;  div.approx.f32 x, change, x;  add.f32 x, x, 1.0;  mul.f32 sr, sr, x;  mul.f32 sg, sg, x;  mul.f32 sb, sb, x; }
STEADY:
    UNHALF2(er, eg, g2)
    UNHALF2(eb, x, g3)
#define ALBCH(d, pos) bfe.u32 tu, g1, pos, 8;  cvt.rn.f32.u32 d, tu;  mul.f32 d, d, 0.00392157;  mul.f32 d, d, d;
    ALBCH(ar, 0)  ALBCH(ag, 8)  ALBCH(ab, 16)
    { .reg .f32 x0, x1, x2;  CV3(x0, x1, x2, P_SUNC)  mul.f32 sv, sv, sns;
      fma.rn.f32 sr, x0, sv, sr;  fma.rn.f32 sg, x1, sv, sg;  fma.rn.f32 sb, x2, sv, sb; }
    fma.rn.f32 er, ar, sr, er;  fma.rn.f32 eg, ag, sg, eg;  fma.rn.f32 eb, ab, sb, eb;
    mov.f32 x, 1.0;  max.f32 er, er, 0.0;  max.f32 eg, eg, 0.0;  max.f32 eb, eb, 0.0;
    HALF2(w0, er, eg)  HALF2(w1, eb, x)
    CP(a, P_HDR)  mad.wide.u32 a, pix, 8, a;  st.global.v2.u32 [a], {w0, w1};
    ret;
}

#define PIXEL INDEX(px, py) \
    CU(pw, P_W)  CU(ph, P_H)  mov.b32 sw, pw;  mov.b32 sh, ph;  mov.b32 spx, px;  mov.b32 spy, py;  mad.lo.u32 pix, py, pw, px;
#define CLAMPXY(x, y, W, H) { .reg .s32 t_;  max.s32 x, x, 0;  sub.s32 t_, W, 1;  min.s32 x, x, t_;  max.s32 y, y, 0;  sub.s32 t_, H, 1;  min.s32 y, y, t_; }
#define LOAD4(r, g, b, w, BASE, x, y, W) { .reg .s32 i_;  .reg .u32 j_, q0_, q1_;  .reg .u64 a_;  mad.lo.s32 i_, y, W, x;  mov.b32 j_, i_; \
    mad.wide.u32 a_, j_, 8, BASE;  ld.global.v2.u32 {q0_, q1_}, [a_];  UNHALF2(r, g, q0_)  UNHALF2(b, w, q1_) }
// bright pixels must not dominate an average: work on c / (1 + max c)
#define SQUASH(r, g, b) { .reg .f32 k_;  max.f32 k_, r, g;  max.f32 k_, k_, b;  fma.rn.f32 k_, k_, 0.03, 1.0;  rcp.approx.f32 k_, k_;  mul.f32 r, r, k_;  mul.f32 g, g, k_;  mul.f32 b, b, k_; }
#define UNSQUASH(r, g, b) { .reg .f32 k_;  max.f32 k_, r, g;  max.f32 k_, k_, b;  mul.f32 k_, k_, 0.03;  min.f32 k_, k_, 0.9995;  sub.f32 k_, 1.0, k_;  rcp.approx.f32 k_, k_;  mul.f32 r, r, k_;  mul.f32 g, g, k_;  mul.f32 b, b, k_; }
#define YCOCG(r, g, b) { .reg .f32 y_, o_, g_;  add.f32 y_, r, b;  mul.f32 y_, y_, 0.25;  sub.f32 o_, r, b;  mul.f32 o_, o_, 0.5; \
    mul.f32 g_, g, 0.5;  sub.f32 b, g_, y_;  add.f32 r, y_, g_;  mov.f32 g, o_; }
#define UNYCOCG(y, o, g) { .reg .f32 t_, r_, b_;  sub.f32 t_, y, g;  add.f32 r_, t_, o;  sub.f32 b_, t_, o;  add.f32 o, y, g;  mov.f32 y, r_;  mov.f32 g, b_; }
#define CUBIC(w0, w1, w2, w3, f) { .reg .f32 f2, f3;  mul.f32 f2, f, f;  mul.f32 f3, f2, f; \
    mul.f32 w0, f3, -0.75;  fma.rn.f32 w0, f2, 1.5, w0;  fma.rn.f32 w0, f, -0.75, w0; \
    mul.f32 w1, f3, 1.25;  fma.rn.f32 w1, f2, -2.25, w1;  add.f32 w1, w1, 1.0; \
    mul.f32 w2, f3, -1.25;  fma.rn.f32 w2, f2, 1.5, w2;  fma.rn.f32 w2, f, 0.75, w2; \
    mul.f32 w3, f3, 0.75;  fma.rn.f32 w3, f2, -0.75, w3; }

// Temporal anti-aliasing: every frame looks through another point of the pixel; the
// history is fetched where the surface was and limited to colours seen around it now.
ENTRY(resolve)
{
    .reg .u32 px, py, pw, ph, pix, flags, tu, w0, w1;
    .reg .s32 sw, sh, spx, spy, i, j, x, y, qx, qy, ix, iy;
    .reg .u64 X, H, G, a;
    .reg .f32 r, g, b, w, k, ws, cr, cg, cb, m1r, m1g, m1b, m2r, m2g, m2b, jx, jy, z, zn, fx, fy, u, v, t;
    .reg .f32 mv, zfar, br, bg, bb, bw, pull, limit, p0, p1, p2, e0, e1, e2, iw, ih, cap, pzz, hr, hg, hb, hn, hw, a0, a1, a2, a3, b0, b1, b2, b3;
    .reg .pred p, q, alone;
    .reg .u32 body, around, allof, anyof;
    .reg .f32 zsum, zmid, mr, mg, mb;
    .reg .pred inside, plain;
    .reg .u64 before;
    // Of fewer rays than pixels the picture still gets all its detail: a pixel takes what was seen near its
    // own middle, for as much as it lies there, and waits for the next frames otherwise.
    .reg .u32 ow, oh, opix;  .reg .s32 osw, osh;  .reg .f32 ox, oy, ofw, ofh, big, small, subx, suby, gain;
    INDEX(px, py)
    CU(pw, P_W)  CU(ph, P_H)  mov.b32 sw, pw;  mov.b32 sh, ph;  CU(ow, P_OW)  CU(oh, P_OH)  mov.b32 osw, ow;  mov.b32 osh, oh;  mad.lo.u32 opix, py, ow, px;
    cvt.rn.f32.u32 ofw, ow;  cvt.rn.f32.u32 ofh, oh;  cvt.rn.f32.u32 small, pw;  div.approx.f32 small, small, ofw;  rcp.approx.f32 big, small;  setp.eq.u32 plain, pw, ow;
    cvt.rn.f32.u32 ox, px;  add.f32 subx, ox, 0.5;  mul.f32 subx, subx, small;  cvt.rmi.s32.f32 spx, subx;
    cvt.rn.f32.u32 oy, py;  add.f32 suby, oy, 0.5;  mul.f32 suby, suby, small;  cvt.rmi.s32.f32 spy, suby;  CLAMPXY(spx, spy, sw, sh)
    cvt.rn.f32.s32 t, spx;  sub.f32 subx, t, subx;  add.f32 subx, subx, 0.5;  cvt.rn.f32.s32 t, spy;  sub.f32 suby, t, suby;  add.f32 suby, suby, 0.5;
    @plain mov.f32 subx, 0.0;  @plain mov.f32 suby, 0.0;  @plain mov.b32 spx, px;  @plain mov.b32 spy, py;  @plain mov.f32 big, 1.0;  @plain mov.f32 small, 1.0;
    mad.lo.s32 x, spy, sw, spx;  mov.b32 pix, x;
    CP(X, P_X)  CP(H, P_HIST)  CP(G, P_G)  CF(jx, P_JX)  CF(jy, P_JY)
    mov.f32 cr, 0.0;  mov.f32 cg, 0.0;  mov.f32 cb, 0.0;  mov.f32 ws, 0.0;  mov.f32 z, 1e9;  mov.f32 zfar, 0.0;  mov.s32 qx, spx;  mov.s32 qy, spy;
    mov.f32 br, 0.0;  mov.f32 bg, 0.0;  mov.f32 bb, 0.0;  mov.f32 bw, 0.0;
    mov.f32 m1r, 0.0;  mov.f32 m1g, 0.0;  mov.f32 m1b, 0.0;  mov.f32 m2r, 0.0;  mov.f32 m2g, 0.0;  mov.f32 m2b, 0.0;
    mov.u32 allof, -1;  mov.u32 anyof, 0;  mov.f32 zsum, 0.0;  mov.f32 zmid, 0.0;
    mov.s32 j, -1;
NY: mov.s32 i, -1;
NX: add.s32 x, spx, i;  add.s32 y, spy, j;  CLAMPXY(x, y, sw, sh)
    LOAD4(r, g, b, w, X, x, y, sw)
    SQUASH(r, g, b)  YCOCG(r, g, b)
    add.f32 m1r, m1r, r;  add.f32 m1g, m1g, g;  add.f32 m1b, m1b, b;
    fma.rn.f32 m2r, r, r, m2r;  fma.rn.f32 m2g, g, g, m2g;  fma.rn.f32 m2b, b, b, m2b;
    cvt.rn.f32.s32 u, i;  add.f32 u, u, jx;  add.f32 u, u, subx;  mul.f32 u, u, big;  cvt.rn.f32.s32 v, j;  add.f32 v, v, jy;  add.f32 v, v, suby;  mul.f32 v, v, big;
    mul.f32 k, u, u;  fma.rn.f32 k, v, v, k;  mul.f32 t, k, -1.8;  ex2.approx.f32 t, t;  mul.f32 k, k, -6.0;  ex2.approx.f32 k, k;
    fma.rn.f32 br, r, t, br;  fma.rn.f32 bg, g, t, bg;  fma.rn.f32 bb, b, t, bb;  add.f32 bw, bw, t;
    fma.rn.f32 cr, r, k, cr;  fma.rn.f32 cg, g, k, cg;  fma.rn.f32 cb, b, k, cb;  add.f32 ws, ws, k;
    { .reg .s32 i_;  .reg .u32 j_, n_;  mad.lo.s32 i_, y, sw, x;  mov.b32 j_, i_;  mad.wide.u32 a, j_, 16, G;  ld.global.f32 zn, [a];
      ld.global.u32 j_, [a+4];  ld.global.u32 n_, [a+12];  shr.u32 j_, j_, 24;  shr.u32 n_, n_, 16;  shl.b32 n_, n_, 8;  or.b32 n_, n_, j_;  and.b32 allof, allof, n_;  or.b32 anyof, anyof, n_; }
    // 1/z runs straight across a plane
    rcp.approx.f32 t, zn;  fma.rn.f32 zsum, t, 0.11111111, zsum;  setp.eq.s32 p, i, 0;  setp.eq.and.s32 p, j, 0, p;  @p mov.f32 zmid, t;  @p mov.f32 mr, r;  @p mov.f32 mg, g;  @p mov.f32 mb, b;
    max.f32 zfar, zfar, zn;  setp.lt.f32 p, zn, z;  selp.f32 z, zn, z, p;  @p mov.s32 qx, x;  @p mov.s32 qy, y;
    add.s32 i, i, 1;  setp.le.s32 p, i, 1;  @p bra NX;
    add.s32 j, j, 1;  setp.le.s32 p, j, 1;  @p bra NY;
    max.f32 gain, ws, 1e-3;  min.f32 gain, gain, 1.0;  @plain mov.f32 gain, 1.0;
    max.f32 ws, ws, 1e-20;  rcp.approx.f32 ws, ws;  mul.f32 cr, cr, ws;  mul.f32 cg, cg, ws;  mul.f32 cb, cb, ws;
    mov.f32 hn, 0.0;  mov.f32 cap, 64.0;
    // in the middle of an even surface there is no edge to smooth
    sub.f32 t, zsum, zmid;  abs.f32 t, t;  mul.f32 u, zmid, 1e-3;  setp.lt.f32 inside, t, u;  setp.eq.and.u32 inside, allof, anyof, inside;  mov.f32 pull, 1.0;
    CU(flags, P_FLAGS)  and.b32 tu, flags, 16;  setp.eq.u32 p, tu, 0;
    @p bra AA;
    LOAD4(cr, cg, cb, w, X, spx, spy, sw)  SQUASH(cr, cg, cb)  YCOCG(cr, cg, cb)     // anti-aliasing off
    bra KEEP;
AA: and.b32 tu, flags, 8;  setp.ne.u32 p, tu, 0;
    @p bra KEEP;
    // where was the nearest surface around this pixel one frame ago
    cvt.rn.f32.u32 iw, pw;  cvt.rn.f32.u32 ih, ph;
    cvt.rn.f32.s32 u, qx;  add.f32 u, u, 0.5;  add.f32 u, u, jx;  div.approx.f32 u, u, iw;  fma.rn.f32 u, u, 2.0, -1.0;
    cvt.rn.f32.s32 v, qy;  add.f32 v, v, 0.5;  add.f32 v, v, jy;  div.approx.f32 v, v, ih;  fma.rn.f32 v, v, -2.0, 1.0;
    CV3(p0, p1, p2, P_WD)
    CV3(e0, e1, e2, P_U)  fma.rn.f32 p0, e0, u, p0;  fma.rn.f32 p1, e1, u, p1;  fma.rn.f32 p2, e2, u, p2;
    CV3(e0, e1, e2, P_V)  fma.rn.f32 p0, e0, v, p0;  fma.rn.f32 p1, e1, v, p1;  fma.rn.f32 p2, e2, v, p2;
    { .reg .f32 a_, b_, c_;  CV3(e0, e1, e2, P_EYE)  CV3(a_, b_, c_, P_PEYE)  sub.f32 e0, e0, a_;  sub.f32 e1, e1, b_;  sub.f32 e2, e2, c_; }   // as seen from the eye of that frame
    fma.rn.f32 p0, p0, z, e0;  fma.rn.f32 p1, p1, z, e1;  fma.rn.f32 p2, p2, z, e2;
    // what moved says itself where it was, and only its own history counts; around what stands
    // nothing may have moved unless it still does
    mov.u32 body, 0;  mov.u32 around, 0;  CP(a, P_MOVERS)  setp.eq.u64 alone, a, 0;  @alone bra RESTS;
    { .reg .u32 j_, m_;  .reg .u64 c_, b_;  MOVERPIX(c_, before, b_)
#define BODY(I, J) add.s32 x, spx, I;  add.s32 y, spy, J;  CLAMPXY(x, y, sw, sh)  mad.lo.s32 x, y, sw, x;  mov.b32 j_, x;  mad.wide.u32 a, j_, 4, c_;  ld.global.u32 m_, [a];  or.b32 around, around, m_;
      BODY(-1, -1) BODY(0, -1) BODY(1, -1) BODY(-1, 0) BODY(0, 0) BODY(1, 0) BODY(-1, 1) BODY(0, 1) BODY(1, 1)
      setp.eq.u32 p, around, 0;  @p bra RESTS;
      mad.lo.s32 x, qy, sw, qx;  mov.b32 j_, x;  mad.wide.u32 a, j_, 4, c_;  ld.global.u32 body, [a];  setp.eq.u32 p, body, 0;  @p bra RESTS;
      mad.wide.u32 a, j_, 16, b_;  ld.global.v4.f32 {p0, p1, p2, t}, [a];
      setp.eq.u32 p, body, 0x80000000;  @p bra RESTS;            // swaying: all of it is one body
      CP(a, P_MOTION)  mad.wide.u32 a, body, 64, a;  ld.global.u32 body, [a+56]; }
RESTS:
    CV3(e0, e1, e2, P_PW)  DOT(t, p0, p1, p2, e0, e1, e2)  setp.le.f32 p, t, 1e-3;  @p bra KEEP;  mul.f32 pzz, t, 0.98;  rcp.approx.f32 t, t;
    CV3(e0, e1, e2, P_PU)  DOT(fx, p0, p1, p2, e0, e1, e2)  mul.f32 fx, fx, t;
    CV3(e0, e1, e2, P_PV)  DOT(fy, p0, p1, p2, e0, e1, e2)  mul.f32 fy, fy, t;
    sub.f32 fx, fx, u;  mul.f32 fx, fx, 0.5;  mul.f32 fx, fx, ofw;  sub.f32 fy, v, fy;  mul.f32 fy, fy, 0.5;  mul.f32 fy, fy, ofh;
    abs.f32 mv, fx;  abs.f32 t, fy;  add.f32 mv, mv, t;
    add.f32 fx, fx, ox;  add.f32 fy, fy, oy;        // in pixel indices
    setp.lt.f32 p, fx, -0.5;  setp.lt.or.f32 p, fy, -0.5, p;  sub.f32 t, ofw, 0.5;  setp.gt.or.f32 p, fx, t, p;  sub.f32 t, ofh, 0.5;  setp.gt.or.f32 p, fy, t, p;
    @p bra KEEP;
    // something nearer stood here: its colours are no history for what it uncovers
    add.f32 t, fx, 0.5;  mul.f32 t, t, small;  cvt.rmi.s32.f32 x, t;  add.f32 t, fy, 0.5;  mul.f32 t, t, small;  cvt.rmi.s32.f32 y, t;  CLAMPXY(x, y, sw, sh)
    { .reg .s32 i_;  .reg .u32 j_;  mad.lo.s32 i_, y, sw, x;  mov.b32 j_, i_;  CP(a, P_GP)  mad.wide.u32 a, j_, 16, a;  ld.global.f32 zn, [a]; }
    setp.lt.f32 p, zn, pzz;  @p bra KEEP;
    @alone bra SAME;
    { .reg .u32 j_, m_, any, same;  mov.u32 any, 0;  mov.u32 same, 0;
#define WAS(I, J) add.s32 qx, x, I;  add.s32 qy, y, J;  CLAMPXY(qx, qy, sw, sh)  mad.lo.s32 qx, qy, sw, qx;  mov.b32 j_, qx;  mad.wide.u32 a, j_, 4, before;  ld.global.u32 m_, [a]; \
      or.b32 any, any, m_;  setp.eq.u32 p, m_, body;  @p mov.u32 same, 1;
      WAS(-1, -1) WAS(0, -1) WAS(1, -1) WAS(-1, 0) WAS(0, 0) WAS(1, 0) WAS(-1, 1) WAS(0, 1) WAS(1, 1)
      setp.eq.u32 p, same, 0;  setp.eq.u32 q, around, 0;  setp.ne.and.u32 q, any, 0, q;  or.pred p, p, q;  @p bra KEEP; }
SAME:
    // or right next to it: then its edge is mixed into the colour kept here. But an edge at rest is seen in one frame and
    // not in the next, as the ray moves within the pixel: that mixture is what smooths it. On the move it would leave a trail
    sub.f32 t, zfar, z;  sub.f32 pzz, pzz, t;
#define PDEPTH(I, J) { .reg .s32 i_;  .reg .u32 j_;  add.s32 qx, x, I;  add.s32 qy, y, J;  CLAMPXY(qx, qy, sw, sh)  mad.lo.s32 i_, qy, sw, qx;  mov.b32 j_, i_; \
    CP(a, P_GP)  mad.wide.u32 a, j_, 16, a;  ld.global.f32 t, [a];  min.f32 zn, zn, t; }
    PDEPTH(-1, -1) PDEPTH(0, -1) PDEPTH(1, -1) PDEPTH(-1, 0) PDEPTH(1, 0) PDEPTH(-1, 1) PDEPTH(0, 1) PDEPTH(1, 1)
    setp.lt.f32 p, zn, pzz;  setp.ge.and.f32 p, mv, 0.04, p;  @p bra KEEP;
    cvt.rmi.s32.f32 ix, fx;  cvt.rmi.s32.f32 iy, fy;  cvt.rn.f32.s32 t, ix;  sub.f32 fx, fx, t;  cvt.rn.f32.s32 t, iy;  sub.f32 fy, fy, t;
    // every fetch between pixels softens the history a little: rely on it for fewer frames
    sub.f32 t, 1.0, fx;  min.f32 t, t, fx;  sub.f32 u, 1.0, fy;  min.f32 u, u, fy;  add.f32 t, t, u;  fma.rn.f32 t, t, 5.0, -0.2;  max.f32 t, t, 0.0;  min.f32 t, t, 1.0;  mov.f32 u, -60.0;  mov.f32 v, -1.0;  @plain mov.f32 u, -54.0;  @plain mov.f32 v, -2.6;  fma.rn.f32 cap, t, u, cap;  fma.rn.f32 limit, t, v, 4.0;
    setp.gt.and.f32 p, t, 0.05, inside;  and.pred p, p, plain;  @p min.f32 cap, cap, 8.0;  @p mov.f32 cr, mr;  @p mov.f32 cg, mg;  @p mov.f32 cb, mb;
    // Camera at rest (rounding errors aside): the limit would throw away soft shadows, since now and then all nine
    // samples there are dark. Without it when the world rests too, else gently.
    setp.lt.f32 p, mv, 0.04;  @p mov.f32 pull, 0.3;
    CU(tu, P_CCAP)  setp.ge.and.u32 p, tu, 64, p;  CP(a, P_MOVERS)  setp.eq.and.u64 p, a, 0, p;  @p mov.f32 limit, 1e6;
    // the sky has no noise, but clouds, lightning and what flies before it: nothing may stay behind there. Nor of a flash (63) anywhere
    CU(tu, P_CCAP)  setp.gt.f32 p, z, 1e6;  setp.eq.or.u32 p, tu, 63, p;  @p min.f32 limit, limit, 1.5;  @p mov.f32 pull, 1.0;
    // reflections in curved metal slide over the surface: short memory
    mul.wide.u32 a, pix, 16;  add.u64 a, a, G;  ld.global.u32 tu, [a+4];
    setp.eq.u32 p, tu, 0xff000001;  shr.u32 w0, tu, 24;  and.b32 w1, w0, 16;  setp.ne.u32 q, w1, 0;  setp.ne.and.u32 q, w0, 255, q;
    @p min.f32 cap, cap, 5.0;  @q min.f32 cap, cap, 5.0;
    // seen through water: the waves move even when the camera does not
    setp.ne.u32 p, w0, 0;  setp.ne.and.u32 p, w0, 255, p;  @p min.f32 cap, cap, 10.0;  @p min.f32 limit, limit, 1.4;  @p mov.f32 pull, 1.0;
    CUBIC(a0, a1, a2, a3, fx)
    CUBIC(b0, b1, b2, b3, fy)
    mov.f32 hr, 0.0;  mov.f32 hg, 0.0;  mov.f32 hb, 0.0;  mov.f32 hn, 0.0;
#define HTAP(I, J, WX, WY) { .reg .f32 k_;  add.s32 x, ix, I;  add.s32 y, iy, J;  CLAMPXY(x, y, osw, osh)  LOAD4(r, g, b, w, H, x, y, osw) \
    mul.f32 k_, WX, WY;  fma.rn.f32 hr, r, k_, hr;  fma.rn.f32 hg, g, k_, hg;  fma.rn.f32 hb, b, k_, hb;  fma.rn.f32 hn, w, k_, hn; }
#define HROW(J, WY) HTAP(-1, J, a0, WY) HTAP(0, J, a1, WY) HTAP(1, J, a2, WY) HTAP(2, J, a3, WY)
#define RANGE min.f32 lr, lr, r;  max.f32 ur, ur, r;  min.f32 lg, lg, g;  max.f32 ug, ug, g;  min.f32 lb, lb, b;  max.f32 ub, ub, b;
#define HMID(J, WY) HTAP(-1, J, a0, WY) HTAP(0, J, a1, WY) RANGE HTAP(1, J, a2, WY) RANGE HTAP(2, J, a3, WY)
    { .reg .f32 lr, lg, lb, ur, ug, ub;
      mov.f32 lr, 1e9;  mov.f32 lg, 1e9;  mov.f32 lb, 1e9;  mov.f32 ur, 0.0;  mov.f32 ug, 0.0;  mov.f32 ub, 0.0;
      HROW(-1, b0) HMID(0, b1) HMID(1, b2) HROW(2, b3)
      // the cubic overshoots at edges, and frame after frame that adds up to dark seams
      min.f32 hr, hr, ur;  max.f32 hr, hr, lr;  min.f32 hg, hg, ug;  max.f32 hg, hg, lg;  min.f32 hb, hb, ub;  max.f32 hb, hb, lb; }
    max.f32 hr, hr, 0.0;  max.f32 hg, hg, 0.0;  max.f32 hb, hb, 0.0;  max.f32 hn, hn, 0.0;
    // limit to mean +- spread of the 3x3 neighbourhood
    YCOCG(hr, hg, hb)
    // (all channels shortened alike: one by one they would turn into a colour nobody saw)
#define SPREAD(h, m1, m2) { .reg .f32 s_, l_;  mul.f32 m1, m1, 0.11111111;  mul.f32 s_, m2, 0.11111111;  mul.f32 l_, m1, m1;  sub.f32 s_, s_, l_;  max.f32 s_, s_, 0.0; \
    sqrt.approx.f32 s_, s_;  fma.rn.f32 s_, s_, limit, 0.002;  sub.f32 l_, h, m1;  abs.f32 l_, l_;  max.f32 l_, l_, 1e-6;  div.approx.f32 s_, s_, l_;  min.f32 k, k, s_; }
    mov.f32 k, 1.0;
    SPREAD(hr, m1r, m2r)  SPREAD(hg, m1g, m2g)  SPREAD(hb, m1b, m2b)
    sub.f32 k, 1.0, k;  mul.f32 k, k, pull;
    sub.f32 t, m1r, hr;  fma.rn.f32 hr, t, k, hr;  sub.f32 t, m1g, hg;  fma.rn.f32 hg, t, k, hg;  sub.f32 t, m1b, hb;  fma.rn.f32 hb, t, k, hb;
KEEP:
    setp.eq.f32 alone, hn, 0.0;  add.f32 hn, hn, gain;  min.f32 hn, hn, cap;  rcp.approx.f32 k, hn;  mul.f32 k, k, gain;  min.f32 k, k, 1.0;
    and.b32 tu, flags, 16;  setp.ne.u32 p, tu, 0;  @p bra FIRST;
    // short memory (just uncovered): lean on the neighbours, else its edges are stairs
    rcp.approx.f32 bw, bw;  sub.f32 t, hn, 1.0;  fma.rn.f32 t, t, -0.25, 1.0;  max.f32 t, t, 0.0;  mul.f32 bw, bw, t;  sub.f32 t, 1.0, t;
    mul.f32 cr, cr, t;  fma.rn.f32 cr, br, bw, cr;  mul.f32 cg, cg, t;  fma.rn.f32 cg, bg, bw, cg;  mul.f32 cb, cb, t;  fma.rn.f32 cb, bb, bw, cb;
    @alone bra FIRST;
    sub.f32 t, cr, hr;  fma.rn.f32 cr, t, k, hr;  sub.f32 t, cg, hg;  fma.rn.f32 cg, t, k, hg;  sub.f32 t, cb, hb;  fma.rn.f32 cb, t, k, hb;
FIRST:
    UNYCOCG(cr, cg, cb)
    max.f32 cr, cr, 0.0;  max.f32 cg, cg, 0.0;  max.f32 cb, cb, 0.0;
    HALF2(w0, cr, cg)  HALF2(w1, cb, hn)
    CP(a, P_Y)  mad.wide.u32 a, opix, 8, a;  st.global.v2.u32 [a], {w0, w1};
    ret;
}

// Glow: image at 1/8 size ...
ENTRY(shrink)
{
    .reg .u32 px, py, bw, idx, w0, w1, pw, ph;
    .reg .s32 i, j, x, y, bx, by, sw, sh;
    .reg .u64 X, a;
    .reg .f32 r, g, b, w, sr, sg, sb;
    .reg .pred p;
    INDEX(px, py)
    CU(pw, P_W)  CU(ph, P_H)  mov.b32 sw, pw;  mov.b32 sh, ph;  CP(X, P_X)  CU(bw, P_BW)
    mov.b32 bx, px;  mov.b32 by, py;  shl.b32 bx, bx, 3;  shl.b32 by, by, 3;
    mov.f32 sr, 0.0;  mov.f32 sg, 0.0;  mov.f32 sb, 0.0;
    mov.s32 j, 0;
SY: mov.s32 i, 0;
SX: add.s32 x, bx, i;  add.s32 y, by, j;  CLAMPXY(x, y, sw, sh)
    LOAD4(r, g, b, w, X, x, y, sw)
    add.f32 sr, sr, r;  add.f32 sg, sg, g;  add.f32 sb, sb, b;
    add.s32 i, i, 2;  setp.lt.s32 p, i, 8;  @p bra SX;
    add.s32 j, j, 2;  setp.lt.s32 p, j, 8;  @p bra SY;
    mul.f32 sr, sr, 0.0625;  mul.f32 sg, sg, 0.0625;  mul.f32 sb, sb, 0.0625;
    UNSQUASH(sr, sg, sb)
    mov.f32 w, 1.0;  HALF2(w0, sr, sg)  HALF2(w1, sb, w)
    mad.lo.u32 idx, py, bw, px;  CP(a, P_Y)  mad.wide.u32 a, idx, 8, a;  st.global.v2.u32 [a], {w0, w1};
    ret;
}
// ... blurred with growing steps
ENTRY(blur)
{
    .reg .u32 px, py, bw, bh, idx, w0, w1, tu;
    .reg .s32 i, j, x, y, sx, sy, sw, sh, step;
    .reg .u64 X, a;
    .reg .f32 r, g, b, w, sr, sg, sb, ws, k, u;
    .reg .pred p;
    INDEX(px, py)
    CU(bw, P_BW)  CU(bh, P_BH)  mov.b32 sw, bw;  mov.b32 sh, bh;  CP(X, P_X)  CU(tu, P_STEP)  mov.b32 step, tu;
    mov.b32 sx, px;  mov.b32 sy, py;
    mov.f32 sr, 0.0;  mov.f32 sg, 0.0;  mov.f32 sb, 0.0;  mov.f32 ws, 0.0;
    mov.s32 j, -2;
BY: mov.s32 i, -2;
BX: mad.lo.s32 x, i, step, sx;  mad.lo.s32 y, j, step, sy;  CLAMPXY(x, y, sw, sh)
    LOAD4(r, g, b, w, X, x, y, sw)
    mul.lo.s32 x, i, i;  mad.lo.s32 x, j, j, x;  cvt.rn.f32.s32 k, x;  mul.f32 k, k, -0.6;  ex2.approx.f32 k, k;
    fma.rn.f32 sr, r, k, sr;  fma.rn.f32 sg, g, k, sg;  fma.rn.f32 sb, b, k, sb;  add.f32 ws, ws, k;
    add.s32 i, i, 1;  setp.le.s32 p, i, 2;  @p bra BX;
    add.s32 j, j, 1;  setp.le.s32 p, j, 2;  @p bra BY;
    rcp.approx.f32 ws, ws;  mul.f32 sr, sr, ws;  mul.f32 sg, sg, ws;  mul.f32 sb, sb, ws;
    mov.f32 w, 1.0;  HALF2(w0, sr, sg)  HALF2(w1, sb, w)
    mad.lo.u32 idx, py, bw, px;  CP(a, P_Y)  mad.wide.u32 a, idx, 8, a;  st.global.v2.u32 [a], {w0, w1};
    ret;
}

// The eye adapts: mean brightness (log) of 256 pixels sets the exposure of the next frames
ENTRY(meter)
{
    .reg .u32 pw, ph, i, x, y, idx, first, flags;
    .reg .u64 X, a;
    .reg .u32 q0, q1;
    .reg .f32 r, g, b, w, sum, k, old;
    .reg .pred p;
    CU(pw, P_W)  CU(ph, P_H)  CP(X, P_HDR)
    CU(first, P_FRAME)  shl.b32 first, first, 8;  mov.f32 sum, 0.0;  mov.u32 i, 0;
ML: add.u32 idx, i, first;  mad.lo.u32 x, idx, 3242174889, 0x80000000;  mul.hi.u32 x, x, pw;         // R2 sequence
    mad.lo.u32 y, idx, 2447445414, 0x80000000;  mul.hi.u32 y, y, ph;
    mad.lo.u32 idx, y, pw, x;  mad.wide.u32 a, idx, 8, X;  ld.global.v2.u32 {q0, q1}, [a];
    UNHALF2(r, g, q0)  UNHALF2(b, w, q1)
    mul.f32 r, r, 0.25;  fma.rn.f32 r, g, 0.65, r;  fma.rn.f32 r, b, 0.10, r;  max.f32 r, r, 0.004;  min.f32 r, r, 4.0;
    lg2.approx.f32 r, r;  add.f32 sum, sum, r;
    add.u32 i, i, 1;  setp.lt.u32 p, i, 256;  @p bra ML;
    mul.f32 sum, sum, -0.00390625;  add.f32 sum, sum, -2.0;                   // mean 1/4 stays as it is
    CF(k, P_ADAPT)  mul.f32 sum, sum, k;  ex2.approx.f32 sum, sum;  max.f32 sum, sum, 0.3;  min.f32 sum, sum, 6.0;
    CP(a, P_METER)  ld.global.f32 old, [a];
    CU(flags, P_FLAGS)  and.b32 flags, flags, 8;  setp.ne.u32 p, flags, 0;  setp.le.or.f32 p, old, 0.0, p;
    @p mov.f32 old, sum;
    sub.f32 sum, sum, old;  fma.rn.f32 sum, sum, 0.05, old;  st.global.f32 [a], sum;
    ret;
}

// Sharpen, glow, exposure, filmic curve (ACES fit by S. Hill), sRGB, dither
ENTRY(finish)
{
    .reg .u32 px, py, pw, ph, pix, tu, w0, bw_, bh_;
    .reg .s32 sw, sh, spx, spy, x, y, bw, bh, ix, iy, jx, jy;
    .reg .u64 X, B, a;
    .reg .f32 r, g, b, w, r0, g0, b0, r1, g1, b1, lr, lg, lb, hr, hg, hb, k, fx, fy, t, n0, n1;
    .reg .pred p;
    PIXEL
    CP(X, P_X)  CP(B, P_BUF)
    LOAD4(r, g, b, w, X, spx, spy, sw)
    fma.rn.f32 fx, w, -0.0125, 0.8;  max.f32 fx, fx, 0.3;  CU(tu, P_OW)  setp.ne.u32 p, tu, pw;  fma.rn.f32 fy, w, 0.1, -0.1;  @p add.f32 fx, fx, 0.5;  @p fma.rn.f32 fy, w, 0.3, -0.3;  min.f32 fx, fx, fy;   // more for a moving image, none without history
    mov.f32 lr, r;  mov.f32 lg, g;  mov.f32 lb, b;  mov.f32 hr, r;  mov.f32 hg, g;  mov.f32 hb, b;  mov.f32 r1, 0.0;  mov.f32 g1, 0.0;  mov.f32 b1, 0.0;
#define STAP(I, J) add.s32 x, spx, I;  add.s32 y, spy, J;  CLAMPXY(x, y, sw, sh)  LOAD4(r0, g0, b0, w, X, x, y, sw) \
    add.f32 r1, r1, r0;  add.f32 g1, g1, g0;  add.f32 b1, b1, b0; \
    min.f32 lr, lr, r0;  min.f32 lg, lg, g0;  min.f32 lb, lb, b0;  max.f32 hr, hr, r0;  max.f32 hg, hg, g0;  max.f32 hb, hb, b0;
    STAP(-1, 0) STAP(1, 0) STAP(0, -1) STAP(0, 1)
#define SHARP(c, s, l, h) { .reg .f32 d_;  fma.rn.f32 d_, s, -0.25, c;  fma.rn.f32 c, d_, fx, c;  max.f32 c, c, l;  min.f32 c, c, h; }
    SHARP(r, r1, lr, hr)  SHARP(g, g1, lg, hg)  SHARP(b, b1, lb, hb)
    UNSQUASH(r, g, b)
    CF(k, P_BLOOM)  setp.le.f32 p, k, 0.0;  @p bra NOGLOW;
    // glow, bilinear
    CU(bw_, P_BW)  CU(bh_, P_BH)  mov.b32 bw, bw_;  mov.b32 bh, bh_;
    cvt.rn.f32.u32 fx, px;  add.f32 fx, fx, 0.5;  fma.rn.f32 fx, fx, 0.125, -0.5;  cvt.rmi.s32.f32 ix, fx;  cvt.rn.f32.s32 t, ix;  sub.f32 fx, fx, t;
    cvt.rn.f32.u32 fy, py;  add.f32 fy, fy, 0.5;  fma.rn.f32 fy, fy, 0.125, -0.5;  cvt.rmi.s32.f32 iy, fy;  cvt.rn.f32.s32 t, iy;  sub.f32 fy, fy, t;
    mov.f32 r1, 0.0;  mov.f32 g1, 0.0;  mov.f32 b1, 0.0;
#define GTAP(I, J, WX, WY) add.s32 jx, ix, I;  add.s32 jy, iy, J;  CLAMPXY(jx, jy, bw, bh)  LOAD4(r0, g0, b0, w, B, jx, jy, bw) \
    mul.f32 k, WX, WY;  fma.rn.f32 r1, r0, k, r1;  fma.rn.f32 g1, g0, k, g1;  fma.rn.f32 b1, b0, k, b1;
    sub.f32 n0, 1.0, fx;  sub.f32 n1, 1.0, fy;
    GTAP(0, 0, n0, n1) GTAP(1, 0, fx, n1) GTAP(0, 1, n0, fy) GTAP(1, 1, fx, fy)
    CF(k, P_BLOOM)
    sub.f32 t, r1, r;  fma.rn.f32 r, t, k, r;  sub.f32 t, g1, g;  fma.rn.f32 g, t, k, g;  sub.f32 t, b1, b;  fma.rn.f32 b, t, k, b;
NOGLOW:
    CF(k, P_EXPO)  CF(t, P_ADAPT)  setp.le.f32 p, t, 0.0;  @p bra FIXED;
    CP(a, P_METER)  ld.global.f32 t, [a];  mul.f32 k, k, t;
FIXED:
    mul.f32 r, r, k;  mul.f32 g, g, k;  mul.f32 b, b, k;
    mul.f32 r0, r, 0.59719;  fma.rn.f32 r0, g, 0.35458, r0;  fma.rn.f32 r0, b, 0.04823, r0;
    mul.f32 g0, r, 0.07600;  fma.rn.f32 g0, g, 0.90834, g0;  fma.rn.f32 g0, b, 0.01566, g0;
    mul.f32 b0, r, 0.02840;  fma.rn.f32 b0, g, 0.13383, b0;  fma.rn.f32 b0, b, 0.83777, b0;
#define CURVE(c) { .reg .f32 n_, d_;  add.f32 n_, c, 0.0245786;  fma.rn.f32 n_, n_, c, -0.000090537; \
    fma.rn.f32 d_, c, 0.983729, 0.4329510;  fma.rn.f32 d_, d_, c, 0.238081;  div.approx.f32 c, n_, d_; }
    CURVE(r0)  CURVE(g0)  CURVE(b0)
    mul.f32 r, r0, 1.60475;  fma.rn.f32 r, g0, -0.53108, r;  fma.rn.f32 r, b0, -0.07367, r;
    mul.f32 g, r0, -0.10208;  fma.rn.f32 g, g0, 1.10813, g;  fma.rn.f32 g, b0, -0.00605, g;
    mul.f32 b, r0, -0.00327;  fma.rn.f32 b, g0, -0.07276, b;  fma.rn.f32 b, b0, 1.07602, b;
    { .reg .u32 i_, j_;  and.b32 i_, px, 63;  and.b32 j_, py, 63;  mad.lo.u32 i_, j_, 64, i_;  CP(a, P_NOISE)  mad.wide.u32 a, i_, 8, a;  ld.global.v2.f32 {n0, n1}, [a]; }
    mov.u32 w0, 0xff000000;
#define SRGB(c, sh_) { .reg .f32 lo_, l_;  .reg .pred q_;  min.f32 c, c, 1.0;  max.f32 c, c, 1e-6;  mul.f32 lo_, c, 12.92; \
    lg2.approx.f32 l_, c;  mul.f32 l_, l_, 0.41666667;  ex2.approx.f32 l_, l_;  fma.rn.f32 l_, l_, 1.055, -0.055; \
    setp.lt.f32 q_, c, 0.0031308;  selp.f32 l_, lo_, l_, q_;  fma.rn.f32 l_, l_, 255.0, n0;  min.f32 l_, l_, 255.0;  max.f32 l_, l_, 0.0; \
    cvt.rmi.u32.f32 tu, l_;  shl.b32 tu, tu, sh_;  or.b32 w0, w0, tu; }
    SRGB(r, 16)  SRGB(g, 8)  SRGB(b, 0)
    CP(a, P_RGBA)  mad.wide.u32 a, pix, 4, a;  st.global.u32 [a], w0;
    ret;
}

// ================ particles: drawn over the finished picture, so that nothing of them smears. They come
// sorted, near ones first; each marks the tiles of 32 x 32 pixels it touches, in a bit mask per tile.
// Seen: centre and depth | direction along, half length and width in pixels | opacity, picture, straight
// part, share of its light | depth over which it fades into what is behind
// particles as the sun sees them, see VEIL
ENTRY(veil)
{
    .reg .u32 px, py, i, count, l, x, y, x0, x1, y1, q, tu;
    .reg .u64 a, m;
    .reg .f32 X, Y, Z, size, alpha, soft, half, ea, eb, ec, va, vb, vc, t0, t1, t2, k0, k1, k2, texel, inv, fx, fy, d, w, sprite;
    .reg .pred p;
    INDEX(px, py)
    mad.lo.u32 i, py, 512, px;  CU(count, P_DUSTN)  setp.ge.u32 p, i, count;  @p ret;
    CP(a, P_DUST)  mad.wide.u32 a, i, 64, a;  ld.global.v4.f32 {X, Y, Z, size}, [a];  setp.lt.f32 p, size, 0.05;  @p ret;  ld.global.f32 alpha, [a+44];  ld.global.f32 soft, [a+52];
    setp.le.f32 p, alpha, 0.0;  @p ret;
    CV3(t0, t1, t2, P_EYE)  sub.f32 X, X, t0;  sub.f32 Y, Y, t1;  sub.f32 Z, Z, t2;
    CV3(k0, k1, k2, P_SUNA)  DOT(va, X, Y, Z, k0, k1, k2)  DOT(ea, t0, t1, t2, k0, k1, k2)  CV3(k0, k1, k2, P_SUNB)  DOT(vb, X, Y, Z, k0, k1, k2)  DOT(eb, t0, t1, t2, k0, k1, k2)  CV3(k0, k1, k2, P_SUN)  DOT(vc, X, Y, Z, k0, k1, k2)
    mul.f32 half, size, 0.5;  mov.f32 texel, 0.125;  mov.u32 l, 0;
FIT: mul.f32 t0, texel, 8.0;  setp.gt.f32 p, half, t0;  @p bra COARSER;  abs.f32 t0, va;  abs.f32 t1, vb;  max.f32 t0, t0, t1;  mul.f32 t1, texel, 240.0;  setp.le.f32 p, t0, t1;  @p bra FITS;
COARSER: mul.f32 texel, texel, 4.0;  add.u32 l, l, 1;  setp.lt.u32 p, l, 3;  @p bra FIT;  ret;
FITS:
    CP(m, P_VEIL)  mul.wide.u32 a, l, 4194304;  add.u64 m, m, a;
    rcp.approx.f32 inv, texel;  add.f32 va, va, ea;  mul.f32 va, va, inv;  add.f32 vb, vb, eb;  mul.f32 vb, vb, inv;  mul.f32 half, half, inv;                       // in texels
    max.f32 w, half, 0.5;  div.approx.f32 t0, half, w;  mul.f32 t0, t0, t0;  mul.f32 alpha, alpha, t0;                                                          // smaller than one: fainter
    sub.f32 t0, va, w;  cvt.rmi.s32.f32 x0, t0;  add.f32 t0, va, w;  cvt.rmi.s32.f32 x1, t0;  sub.f32 t0, vb, w;  cvt.rmi.s32.f32 y, t0;  add.f32 t0, vb, w;  cvt.rmi.s32.f32 y1, t0;
LINE: mov.u32 x, x0;
SPOT: cvt.rn.f32.s32 fx, x;  add.f32 fx, fx, 0.5;  sub.f32 fx, fx, va;  cvt.rn.f32.s32 fy, y;  add.f32 fy, fy, 0.5;  sub.f32 fy, fy, vb;  mul.f32 d, fx, fx;  fma.rn.f32 d, fy, fy, d;  sqrt.approx.f32 d, d;
    sub.f32 t0, w, d;  mul.f32 t1, soft, w;  max.f32 t1, t1, 1.0;  add.f32 t0, t0, 0.5;  div.approx.f32 t0, t0, t1;  max.f32 t0, t0, 0.0;  min.f32 t0, t0, 1.0;  setp.eq.f32 p, t0, 0.0;  @p bra PAST;
    fma.rn.f32 t1, t0, -2.0, 3.0;  mul.f32 t2, t0, t0;  mul.f32 t1, t1, t2;  mul.f32 t1, t1, alpha;  min.f32 t1, t1, 0.98;  sub.f32 t1, 1.0, t1;  lg2.approx.f32 t1, t1;  mul.f32 t1, t1, -0.6931472;
    and.b32 tu, y, 511;  and.b32 q, x, 511;  mad.lo.u32 tu, tu, 512, q;  mad.wide.u32 a, tu, 16, m;
    atom.global.add.f32 t2, [a], t1;
    fma.rn.f32 t1, size, 0.35, vc;  add.f32 t1, t1, 4096.0;  mul.f32 t1, t1, 256.0;  max.f32 t1, t1, 0.0;  cvt.rzi.u32.f32 q, t1;  atom.global.max.u32 tu, [a+4], q;
    fma.rn.f32 t1, size, -0.35, vc;  add.f32 t1, t1, 4096.0;  mul.f32 t1, t1, 256.0;  max.f32 t1, t1, 0.0;  cvt.rzi.u32.f32 q, t1;  sub.u32 q, 0x7fffffff, q;  atom.global.max.u32 tu, [a+8], q;
PAST: add.s32 x, x, 1;  setp.le.s32 p, x, x1;  @p bra SPOT;
    add.s32 y, y, 1;  setp.le.s32 p, y, y1;  @p bra LINE;
    ret;
}

ENTRY(project)
{
    .reg .u32 seen;  .reg .u64 far;  .reg .f32 near, z0;
    .reg .u32 px, py, i, count, tu, pw, ph, wide, words, tx, ty, x0, x1, y0, y1, tile, bit, over, sprite;
    .reg .u64 a, o, t, few;
    .reg .f32 x, y, z, size, ax, ay, az, angle, alpha, soft, ur, vr, dx, dy, dz, cx, cy, s, w, h, gx, gy, l, half, along, across, core, share, ex, ey, r0, r1, r2, ux, uy, uz, vx, vy, vz;
    .reg .pred p;
    INDEX(px, py)
    mad.lo.u32 i, py, 512, px;  CU(count, P_DUSTN)  setp.ge.u32 p, i, count;  @p ret;
    CP(a, P_DUST)  mad.wide.u32 a, i, 64, a;  ld.global.v4.f32 {x, y, z, size}, [a];  ld.global.v4.f32 {ax, ay, az, angle}, [a+16];  ld.global.f32 alpha, [a+44];  ld.global.f32 soft, [a+52];  ld.global.u32 sprite, [a+56];
    CV3(r0, r1, r2, P_EYE)  sub.f32 x, x, r0;  sub.f32 y, y, r1;  sub.f32 z, z, r2;
    CV3(ux, uy, uz, P_U)  CV3(vx, vy, vz, P_V)  CV3(r0, r1, r2, P_WD)
    DOT(dz, x, y, z, r0, r1, r2)  setp.gt.f32 p, dz, 0.05;  @!p ret;
    CU(pw, P_W)  CU(ph, P_H)  cvt.rn.f32.u32 w, pw;  cvt.rn.f32.u32 h, ph;
    DOT(ur, ux, uy, uz, ux, uy, uz)  DOT(vr, vx, vy, vz, vx, vy, vz)
    rcp.approx.f32 s, dz;
    DOT(dx, x, y, z, ux, uy, uz)  div.approx.f32 dx, dx, ur;  mul.f32 dx, dx, s;  fma.rn.f32 cx, dx, 0.5, 0.5;  mul.f32 cx, cx, w;
    DOT(dy, x, y, z, vx, vy, vz)  div.approx.f32 dy, dy, vr;  mul.f32 dy, dy, s;  fma.rn.f32 cy, dy, -0.5, 0.5;  mul.f32 cy, cy, h;
    rsqrt.approx.f32 ur, ur;  rsqrt.approx.f32 vr, vr;
    mul.f32 s, s, h;  mul.f32 s, s, 0.5;  mul.f32 s, s, vr;                // pixels per unit there
    mul.f32 half, size, 0.5;  mul.f32 across, half, s;
    // what comes close to the eye fades
    fma.rn.f32 r0, soft, size, 0.1;  add.f32 r1, dz, -0.05;  div.approx.f32 r1, r1, r0;  min.f32 r1, r1, 1.0;  mov.f32 share, r1;
    cos.approx.f32 gx, angle;  sin.approx.f32 gy, angle;  mov.f32 core, 0.0;
    DOT(r0, ax, ay, az, ax, ay, az)  setp.eq.f32 p, r0, 0.0;  @p bra ROUND;
    // stretched along an axis in the world, as far as it is seen from the side
    DOT(r0, ax, ay, az, ux, uy, uz)  mul.f32 r0, r0, ur;  DOT(r1, ax, ay, az, vx, vy, vz)  mul.f32 r1, r1, vr;  neg.f32 r1, r1;
    mul.f32 l, r0, r0;  fma.rn.f32 l, r1, r1, l;  max.f32 l, l, 1e-12;  sqrt.approx.f32 l, l;  div.approx.f32 gx, r0, l;  div.approx.f32 gy, r1, l;
    mul.f32 core, l, s;  mul.f32 core, core, 0.5;
ROUND:
    add.f32 along, core, across;
    // thinner than a pixel: a pixel wide, but fainter
    max.f32 r0, across, 0.6;  div.approx.f32 r1, across, r0;  mul.f32 share, share, r1;  mov.f32 across, r0;
    max.f32 r0, along, 0.6;  div.approx.f32 r1, along, r0;  mul.f32 share, share, r1;  mov.f32 along, r0;
    mul.f32 alpha, alpha, share;
    abs.f32 r0, gx;  abs.f32 r1, gy;  mul.f32 ex, r0, along;  fma.rn.f32 ex, r1, across, ex;  add.f32 ex, ex, 1.0;  mul.f32 ey, r1, along;  fma.rn.f32 ey, r0, across, ey;  add.f32 ey, ey, 1.0;
    sub.f32 r0, cx, ex;  add.f32 r1, cx, ex;  setp.lt.f32 p, r1, 0.0;  setp.ge.or.f32 p, r0, w, p;  @p ret;
    max.f32 r0, r0, 0.0;  sub.f32 r2, w, 1.0;  min.f32 r1, r1, r2;  cvt.rzi.u32.f32 x0, r0;  cvt.rzi.u32.f32 x1, r1;
    sub.f32 r0, cy, ey;  add.f32 r1, cy, ey;  setp.lt.f32 p, r1, 0.0;  setp.ge.or.f32 p, r0, h, p;  @p ret;
    max.f32 r0, r0, 0.0;  sub.f32 r2, h, 1.0;  min.f32 r1, r1, r2;  cvt.rzi.u32.f32 y0, r0;  cvt.rzi.u32.f32 y1, r1;
    mul.f32 soft, soft, half;
    CP(o, P_DUSTS)  mad.wide.u32 o, i, 64, o;
    st.global.v4.f32 [o], {cx, cy, dz, soft};  st.global.v4.f32 [o+16], {gx, gy, along, across};  st.global.f32 [o+32], alpha;  st.global.u32 [o+36], sprite;  st.global.f32 [o+40], core;  st.global.f32 [o+44], share;  st.global.f32 [o+48], half;
    shl.b32 tu, x1, 16;  or.b32 tu, tu, x0;  st.global.u32 [o+56], tu;  shl.b32 tu, y1, 16;  or.b32 tu, tu, y0;  st.global.u32 [o+60], tu;
    shr.u32 x0, x0, 5;  shr.u32 x1, x1, 5;  shr.u32 y0, y0, 5;  shr.u32 y1, y1, 5;
    CU(wide, P_DUSTW)  CU(words, P_DUSTB)  CP(t, P_DUSTT)
    and.b32 tu, i, 31;  mov.u32 bit, 1;  shl.b32 bit, bit, tu;  shr.u32 tu, i, 5;
    // which words of a tile hold anything, 256 words of 32 bits, before the lists' heads and those before the bits themselves
    add.u32 ty, ph, 31;  shr.u32 ty, ty, 5;  mul.lo.u32 ty, ty, wide;  mul.wide.u32 few, ty, 1032;  sub.u64 few, t, few;  mul.wide.u32 far, ty, 4;  sub.u64 far, few, far;  sub.f32 near, dz, half;  mov.u32 seen, 0;
    shr.u32 ty, tu, 5;  mad.wide.u32 few, ty, 4, few;  and.b32 ty, tu, 31;  mov.u32 over, 1;  shl.b32 over, over, ty;
    mad.wide.u32 t, tu, 4, t;
    mov.u32 ty, y0;
ROW: mov.u32 tx, x0;
TILE: mad.lo.u32 tile, ty, wide, tx;  mad.wide.u32 a, tile, 4, far;  ld.global.f32 z0, [a];  setp.gt.f32 p, near, z0;  @p bra HIDDEN;  mov.u32 seen, 1;  mad.wide.u32 a, tile, 1024, few;  atom.global.or.b32 tu, [a], over;  mul.lo.u32 tile, tile, words;  mad.wide.u32 a, tile, 4, t;  atom.global.or.b32 tu, [a], bit;
HIDDEN: add.u32 tx, tx, 1;  setp.le.u32 p, tx, x1;  @p bra TILE;
    add.u32 ty, ty, 1;  setp.le.u32 p, ty, y1;  @p bra ROW;
    setp.eq.u32 p, seen, 0;  @p ret;  CU(tu, P_FRAME)  not.b32 tu, tu;  st.global.u32 [o+52], tu;              // to be lit
    ret;
}

// one list per tile, in the order of the bits: near to far, without what the world hides anyway
ENTRY(collect)
{
    .reg .u32 px, py, tile, wide, words, w, x, n, m, off, i, j, b, tu, pw, ph, x0, y0, x1, y1, tall, s, o, row, u1, u2, u3;
    .reg .u64 t, a, list, seen, head, few;
    .reg .pred p;
    INDEX(px, py)
    CU(wide, P_DUSTW)  CU(words, P_DUSTB)  CP(t, P_DUSTT)  CP(list, P_DUSTI)  CP(seen, P_DUSTS)
    mad.lo.u32 tile, py, wide, px;  CU(ph, P_H)  CU(pw, P_W)  add.u32 tall, ph, 31;  shr.u32 tall, tall, 5;
    mul.lo.u32 n, wide, tall;  mul.wide.u32 head, n, 8;  sub.u64 head, t, head;  mul.wide.u32 few, n, 1024;  sub.u64 few, head, few;  mad.wide.u32 head, tile, 8, head;  mad.wide.u32 few, tile, 1024, few;
    add.u32 row, words, 31;  shr.u32 row, row, 5;
    mul.wide.u32 a, tile, words;  shl.b64 a, a, 2;  add.u64 t, t, a;
    mov.u32 n, 0;  mov.u32 s, 0;
COUNTS: mad.wide.u32 a, s, 4, few;  ld.global.u32 o, [a];  setp.eq.u32 p, o, 0;  @p bra COUNTED;
COUNT: sub.u32 b, o, 1;  not.b32 tu, o;  and.b32 tu, tu, b;  popc.b32 tu, tu;  and.b32 o, o, b;  mad.lo.u32 w, s, 32, tu;
    mad.wide.u32 a, w, 4, t;  ld.global.u32 x, [a];  popc.b32 x, x;  add.u32 n, n, x;  setp.ne.u32 p, o, 0;  @p bra COUNT;
COUNTED: add.u32 s, s, 1;  setp.lt.u32 p, s, row;  @p bra COUNTS;
    mov.u32 m, 0;  mov.u32 off, 0;  setp.eq.u32 p, n, 0;  @p bra DONE;
    atom.global.add.u32 off, [list], n;  add.u32 off, off, 1;  CU(tu, P_DUSTC)
    setp.ge.u32 p, off, tu;  @p mov.u32 off, tu;  sub.u32 tu, tu, off;  min.u32 n, n, tu;   // full: what is far away goes first
    mov.u32 s, 0;  shl.b32 x0, px, 5;  shl.b32 y0, py, 5;
WORDS: mad.wide.u32 a, s, 4, few;  ld.global.u32 o, [a];  setp.eq.u32 p, o, 0;  @p bra NEXTS;  st.global.u32 [a], 0;
WORD: sub.u32 b, o, 1;  not.b32 tu, o;  and.b32 tu, tu, b;  popc.b32 tu, tu;  and.b32 o, o, b;  mad.lo.u32 w, s, 32, tu;
    mad.wide.u32 a, w, 4, t;  ld.global.u32 x, [a];  st.global.u32 [a], 0;
BIT: setp.ge.u32 p, m, n;  @p bra NEXT;
    sub.u32 b, x, 1;  not.b32 tu, x;  and.b32 tu, tu, b;  popc.b32 tu, tu;  and.b32 x, x, b;  mad.lo.u32 i, w, 32, tu;
    // with it, which of the four columns and rows of 8 pixels it touches: most pixels pass it by on that alone
    mad.wide.u32 a, i, 64, seen;  ld.global.v2.u32 {u1, u2}, [a+56];
#define STRIPES(U, FROM, AT) { .reg .u32 a_, b_, c_;  and.b32 a_, U, 0xffff;  shr.u32 b_, U, 16;  sub.s32 a_, a_, FROM;  max.s32 a_, a_, 0;  shr.u32 a_, a_, 3;  sub.s32 b_, b_, FROM;  min.s32 b_, b_, 31;  shr.u32 b_, b_, 3; \
      add.u32 b_, b_, 1;  mov.u32 c_, 1;  shl.b32 b_, c_, b_;  shl.b32 a_, c_, a_;  sub.u32 b_, b_, a_;  shl.b32 b_, b_, AT;  or.b32 u3, u3, b_; }
    mov.u32 u3, i;  STRIPES(u1, x0, 18)  STRIPES(u2, y0, 22)
    add.u32 tu, off, m;  mad.wide.u32 a, tu, 4, list;  st.global.u32 [a], u3;  add.u32 m, m, 1;
    setp.ne.u32 p, x, 0;  @p bra BIT;
NEXT: setp.ne.u32 p, o, 0;  @p bra WORD;
NEXTS: add.u32 s, s, 1;  setp.lt.u32 p, s, row;  @p bra WORDS;
DONE:
    st.global.v2.u32 [head], {off, m};
    ret;
}

// a mesh of the lattice of light: spread evenly over where its corners have come to
ENTRY(splat)
{
    .reg .u32 px, py, i, j, n, m, x, y, s0, s1, s2, s3, tu;
    .reg .u64 a, h, to;
    .reg .f32 ax, ay, az, bx, by, bz, cx, cy, cz, ex, ey, ez, ar, ag, ab, br, bg, bb, k, l, f, fn, fm, s, t, u, v, w, fu, fv, r0;
    .reg .pred p;
    INDEX(px, py)
    CP(h, P_LENS)  ld.global.u64 a, [h+32];  ld.global.u64 to, [h+24];  mad.lo.u32 i, py, LATTICE, px;  mad.wide.u32 a, i, 32, a;
    ld.global.u32 s0, [a+12];  ld.global.u32 s1, [a+44];  ld.global.u32 s2, [a+12288+12];  ld.global.u32 s3, [a+12288+44];
    setp.eq.u32 p, s0, 0;  setp.ne.or.u32 p, s0, s1, p;  setp.ne.or.u32 p, s0, s2, p;  setp.ne.or.u32 p, s0, s3, p;  @p ret;
    ld.global.v4.f32 {ax, ay, az, r0}, [a];  ld.global.v4.f32 {bx, by, bz, r0}, [a+32];  ld.global.v4.f32 {cx, cy, cz, r0}, [a+12288];  ld.global.v4.f32 {ex, ey, ez, r0}, [a+12288+32];
    ld.global.v4.f32 {ar, ag, ab, r0}, [a+16];  ld.global.v4.f32 {br, bg, bb, r0}, [a+48];  add.f32 ar, ar, br;  add.f32 ag, ag, bg;  add.f32 ab, ab, bb;
    ld.global.v4.f32 {br, bg, bb, r0}, [a+12288+16];  add.f32 ar, ar, br;  add.f32 ag, ag, bg;  add.f32 ab, ab, bb;
    ld.global.v4.f32 {br, bg, bb, r0}, [a+12288+48];  add.f32 ar, ar, br;  add.f32 ag, ag, bg;  add.f32 ab, ab, bb;
    // the mesh as A, and three differences: P = A + s B + t C + s t E
    sub.f32 ex, ex, bx;  sub.f32 ex, ex, cx;  add.f32 ex, ex, ax;  sub.f32 ey, ey, by;  sub.f32 ey, ey, cy;  add.f32 ey, ey, ay;  sub.f32 ez, ez, bz;  sub.f32 ez, ez, cz;  add.f32 ez, ez, az;
    sub.f32 bx, bx, ax;  sub.f32 by, by, ay;  sub.f32 bz, bz, az;  sub.f32 cx, cx, ax;  sub.f32 cy, cy, ay;  sub.f32 cz, cz, az;
    // so many points that none is further than a texel from the next
    mul.f32 k, bx, bx;  fma.rn.f32 k, by, by, k;  add.f32 u, bx, ex;  add.f32 v, by, ey;  mul.f32 l, u, u;  fma.rn.f32 l, v, v, l;  max.f32 k, k, l;  sqrt.approx.f32 k, k;  div.approx.f32 k, k, LENSTEXEL;  cvt.rpi.f32.f32 fn, k;  max.f32 fn, fn, 1.0;
    mul.f32 k, cx, cx;  fma.rn.f32 k, cy, cy, k;  add.f32 u, cx, ex;  add.f32 v, cy, ey;  mul.f32 l, u, u;  fma.rn.f32 l, v, v, l;  max.f32 k, k, l;  sqrt.approx.f32 k, k;  div.approx.f32 k, k, LENSTEXEL;  cvt.rpi.f32.f32 fm, k;  max.f32 fm, fm, 1.0;
    mul.f32 k, fn, fm;  setp.gt.f32 p, k, 2048.0;  @p ret;                               // torn apart: next to nothing on much ground
    cvt.rzi.u32.f32 n, fn;  cvt.rzi.u32.f32 m, fm;  rcp.approx.f32 fn, fn;  rcp.approx.f32 fm, fm;
    mul.f32 f, fn, fm;  mul.f32 f, f, 0.05150750;                                       // (2 / 376 / texel)^2 / 4
    mul.f32 ar, ar, f;  mul.f32 ag, ag, f;  mul.f32 ab, ab, f;
    mov.u32 j, 0;
ROW: cvt.rn.f32.u32 t, j;  add.f32 t, t, 0.5;  mul.f32 t, t, fm;  mov.u32 i, 0;
DOTS: cvt.rn.f32.u32 s, i;  add.f32 s, s, 0.5;  mul.f32 s, s, fn;  mul.f32 k, s, t;
    fma.rn.f32 u, bx, s, ax;  fma.rn.f32 u, cx, t, u;  fma.rn.f32 u, ex, k, u;  fma.rn.f32 v, by, s, ay;  fma.rn.f32 v, cy, t, v;  fma.rn.f32 v, ey, k, v;  fma.rn.f32 w, bz, s, az;  fma.rn.f32 w, cz, t, w;  fma.rn.f32 w, ez, k, w;
    div.approx.f32 u, u, LENSTEXEL;  add.f32 u, u, 255.5;  div.approx.f32 v, v, LENSTEXEL;  add.f32 v, v, 255.5;
    setp.lt.f32 p, u, 0.0;  setp.lt.or.f32 p, v, 0.0, p;  setp.ge.or.f32 p, u, 511.0, p;  setp.ge.or.f32 p, v, 511.0, p;  @p bra MISSED;
    cvt.rmi.f32.f32 fu, u;  cvt.rzi.u32.f32 x, fu;  sub.f32 fu, u, fu;  cvt.rmi.f32.f32 fv, v;  cvt.rzi.u32.f32 y, fv;  sub.f32 fv, v, fv;
    mad.lo.u32 x, y, LENSMAP, x;  mad.wide.u32 a, x, 16, to;
#define PUT(OFF, WU, WV) mul.f32 k, WU, WV;  mul.f32 l, ar, k;  red.global.add.f32 [a+OFF], l;  mul.f32 u, ag, k;  red.global.add.f32 [a+OFF+4], u;  add.f32 l, l, u;  mul.f32 u, ab, k;  red.global.add.f32 [a+OFF+8], u;  add.f32 l, l, u;  mul.f32 l, l, w;  red.global.add.f32 [a+OFF+12], l;
    sub.f32 s, 1.0, fu;  sub.f32 r0, 1.0, fv;
    PUT(0, s, r0)  PUT(16, fu, r0)  PUT(8192, s, fv)  PUT(8208, fu, fv)
MISSED:
    add.u32 i, i, 1;  setp.lt.u32 p, i, n;  @p bra DOTS;
    add.u32 j, j, 1;  setp.lt.u32 p, j, m;  @p bra ROW;
    ret;
}
ENTRY(settle)
{
    .reg .u32 px, py, i, q0, q1;
    .reg .u64 a, h, to;
    .reg .f32 r, g, b, d, l, o0, o1, o2, od, ol, k, w;
    .reg .pred p;
    INDEX(px, py)
    CP(h, P_LENS)  ld.global.u64 a, [h+24];  ld.global.u64 to, [h+16];  ld.global.u32 i, [h+4];  ld.global.f32 k, [h+40];
    mad.wide.u32 to, i, 2097152, to;  mad.lo.u32 i, py, LENSMAP, px;  mad.wide.u32 a, i, 16, a;  mad.wide.u32 to, i, 8, to;
    ld.global.v4.f32 {r, g, b, d}, [a];  ld.global.v2.u32 {q0, q1}, [to];  UNHALF2(o0, o1, q0)  UNHALF2(o2, od, q1)
    add.f32 l, r, g;  add.f32 l, l, b;  add.f32 ol, o0, o1;  add.f32 ol, ol, o2;  sub.f32 w, 1.0, k;
    mul.f32 ol, ol, w;  mul.f32 d, d, k;  fma.rn.f32 d, od, ol, d;  fma.rn.f32 l, l, k, ol;  setp.gt.f32 p, l, 1e-7;  max.f32 l, l, 1e-7;  div.approx.f32 d, d, l;  selp.f32 d, d, od, p;
    sub.f32 r, r, o0;  fma.rn.f32 r, r, k, o0;  sub.f32 g, g, o1;  fma.rn.f32 g, g, k, o1;  sub.f32 b, b, o2;  fma.rn.f32 b, b, k, o2;
    HALF2(q0, r, g)  HALF2(q1, b, d)  st.global.v2.u32 [to], {q0, q1};
    ret;
}
ENTRY(blend)
{
    .reg .u32 px, py, pw, ph, pix, tu, tile, wide, words, off, n, i, w0, w1, sprite, spot;
    .reg .s32 sw, sh, spx, spy, x, y;
    .reg .u64 a, X, G, list, seen, lit, image, images;
    .reg .f32 r, g, b, w, fx, fy, cr, cg, cb, T, cx, cy, z, soft, gx, gy, along, across, alpha, core, share, half, dx, dy, u, v, cov, k, t, lx, ly, lz, s0, s1, s2, z0, z1, z2, z3, z4, tr, tg, tb, ta, ar, ag, ab, sr, sg, sb, er, eg, eb, e;
    .reg .pred p, q;
    PIXEL
    CP(X, P_X)  mad.wide.u32 a, pix, 8, X;  ld.global.v2.u32 {w0, w1}, [a];
    // the particles lie on the smaller picture of the rays
    cvt.rn.f32.u32 fx, px;  add.f32 fx, fx, 0.5;  cvt.rn.f32.u32 fy, py;  add.f32 fy, fy, 0.5;
    CU(tu, P_OW)  cvt.rn.f32.u32 t, tu;  mov.b32 sw, tu;  cvt.rn.f32.u32 k, pw;  div.approx.f32 t, t, k;  setp.eq.u32 p, tu, pw;  @p mov.f32 t, 1.0;  mul.f32 fx, fx, t;  mul.f32 fy, fy, t;
    CU(ph, P_OH)  mov.b32 sh, ph;  cvt.rmi.s32.f32 spx, fx;  cvt.rmi.s32.f32 spy, fy;  CLAMPXY(spx, spy, sw, sh)  mov.b32 px, spx;  mov.b32 py, spy;
    CU(wide, P_DUSTW)  CU(words, P_DUSTB)  CP(a, P_DUSTT)  shr.u32 tile, py, 5;  mul.lo.u32 tile, tile, wide;  shr.u32 tu, px, 5;  add.u32 tile, tile, tu;
    add.u32 tu, ph, 31;  shr.u32 tu, tu, 5;  mul.lo.u32 tu, tu, wide;  mul.wide.u32 list, tu, 8;  sub.u64 a, a, list;  mad.wide.u32 a, tile, 8, a;
    ld.global.v2.u32 {off, n}, [a];  setp.eq.u32 p, n, 0;  @p bra COPY;
    CP(list, P_DUSTI)  mad.wide.u32 list, off, 4, list;  CP(seen, P_DUSTS)  CP(lit, P_DUSTL)  CP(images, P_SPRITES)  CP(G, P_FRONT)
    // what is behind, with its neighbours: this picture was seen through a random spot of the pixel
#define BEHIND(d, I, J) add.s32 x, spx, I;  add.s32 y, spy, J;  CLAMPXY(x, y, sw, sh)  mad.lo.s32 x, y, sw, x;  mov.b32 tu, x;  mad.wide.u32 a, tu, 4, G;  ld.global.f32 d, [a];
    BEHIND(z0, 0, 0) BEHIND(z1, -1, 0) BEHIND(z2, 1, 0) BEHIND(z3, 0, -1) BEHIND(z4, 0, 1)
    // the sun as seen from the eye: right, up, towards us
    CV3(s0, s1, s2, P_SUN)
#define ALONG(d, OFF, SIGN) { .reg .f32 x_, y_, z_, l_;  CV3(x_, y_, z_, OFF)  DOT(d, s0, s1, s2, x_, y_, z_)  DOT(l_, x_, y_, z_, x_, y_, z_)  rsqrt.approx.f32 l_, l_;  mul.f32 d, d, l_;  mul.f32 d, d, SIGN; }
    ALONG(lx, P_U, 1.0)  ALONG(ly, P_V, -1.0)  ALONG(lz, P_WD, -1.0)
    mov.f32 cr, 0.0;  mov.f32 cg, 0.0;  mov.f32 cb, 0.0;  mov.f32 T, 1.0;
    { .reg .u32 a_, b_;  shr.u32 a_, px, 3;  and.b32 a_, a_, 3;  mov.u32 b_, 0x40000;  shl.b32 spot, b_, a_;  shr.u32 a_, py, 3;  and.b32 a_, a_, 3;  mov.u32 b_, 0x400000;  shl.b32 b_, b_, a_;  or.b32 spot, spot, b_; }
EACH:
    ld.global.u32 i, [list];  add.u64 list, list, 4;  sub.u32 n, n, 1;  and.b32 tu, i, spot;  setp.ne.u32 p, tu, spot;  @p bra AGAIN;  and.b32 i, i, 0x3ffff;
    mad.wide.u32 a, i, 64, seen;  ld.global.v4.f32 {cx, cy, z, soft}, [a];  ld.global.v4.f32 {gx, gy, along, across}, [a+16];
    sub.f32 dx, fx, cx;  sub.f32 dy, fy, cy;  mul.f32 u, dx, gx;  fma.rn.f32 u, dy, gy, u;  mul.f32 v, dy, gx;  neg.f32 t, gy;  fma.rn.f32 v, dx, t, v;
    abs.f32 t, u;  sub.f32 t, t, along;  abs.f32 k, v;  sub.f32 k, k, across;  max.f32 t, t, k;  setp.ge.f32 p, t, 0.5;  @p bra AGAIN;
    ld.global.f32 alpha, [a+32];  ld.global.u32 sprite, [a+36];  ld.global.f32 core, [a+40];  ld.global.f32 share, [a+44];
    // how much of it lies before what the picture shows
    max.f32 k, soft, 1e-3;  rcp.approx.f32 k, k;  mov.f32 e, 0.0;
#define BEFORE(d, W) sub.f32 t, d, z;  mul.f32 t, t, k;  max.f32 t, t, 0.0;  min.f32 t, t, 1.0;  fma.rn.f32 e, t, W, e;
    BEFORE(z0, 0.3333333) BEFORE(z1, 0.1666667) BEFORE(z2, 0.1666667) BEFORE(z3, 0.1666667) BEFORE(z4, 0.1666667)
    setp.eq.f32 p, e, 0.0;  @p bra AGAIN;
    mov.f32 tr, 1.0;  mov.f32 tg, 1.0;  mov.f32 tb, 1.0;  mov.f32 k, 0.5;
    setp.ne.u32 p, sprite, 0;  @p bra IMAGED;
    // a ball, or one swept along a line; soft: thinner and thinner towards its edge
    abs.f32 t, u;  sub.f32 t, t, core;  max.f32 t, t, 0.0;  mul.f32 cov, t, t;  fma.rn.f32 cov, v, v, cov;  sqrt.approx.f32 cov, cov;
    ld.global.f32 half, [a+48];  div.approx.f32 ta, soft, half;  mul.f32 ta, ta, across;  max.f32 ta, ta, 1.0;                // soft / half: from 0 to 1
    copysign.f32 t, u, t;  rcp.approx.f32 k, across;  mul.f32 t, t, k;  mul.f32 v, v, k;
    { .reg .f32 nx_, ny_, nz_;  mul.f32 nx_, t, gx;  neg.f32 nz_, v;  fma.rn.f32 nx_, nz_, gy, nx_;  mul.f32 ny_, t, gy;  fma.rn.f32 ny_, v, gx, ny_;
      mul.f32 nz_, t, t;  fma.rn.f32 nz_, v, v, nz_;  sub.f32 nz_, 1.0, nz_;  max.f32 nz_, nz_, 0.0;  sqrt.approx.f32 nz_, nz_;
      DOT(k, nx_, ny_, nz_, lx, ly, lz)  fma.rn.f32 k, k, 0.75, 0.25;  max.f32 k, k, 0.05;  min.f32 k, k, 1.0; }
    add.f32 t, across, 0.5;  sub.f32 cov, t, cov;  div.approx.f32 cov, cov, ta;  max.f32 cov, cov, 0.0;  min.f32 cov, cov, 1.0;
    setp.le.f32 p, ta, 1.0;  @p bra SHAPED;
    fma.rn.f32 t, cov, -2.0, 3.0;  mul.f32 cov, cov, cov;  mul.f32 cov, cov, t;
    bra SHAPED;
IMAGED:
    add.f32 cov, along, 0.5;  abs.f32 t, u;  sub.f32 cov, cov, t;  min.f32 cov, cov, 1.0;  add.f32 ta, across, 0.5;  abs.f32 t, v;  sub.f32 ta, ta, t;  min.f32 ta, ta, 1.0;  mul.f32 cov, cov, ta;
    { .reg .f32 s_, t_, a0, a1, b0, b1, k_;  mul.f32 k_, along, 2.0;  rcp.approx.f32 k_, k_;  fma.rn.f32 s_, u, k_, 0.5;  max.f32 s_, s_, 0.0;  min.f32 s_, s_, 0.9999;  mul.f32 a0, gx, k_;  mul.f32 b0, gy, k_;
      mul.f32 k_, across, 2.0;  rcp.approx.f32 k_, k_;  fma.rn.f32 t_, v, k_, 0.5;  max.f32 t_, t_, 0.0;  min.f32 t_, t_, 0.9999;  neg.f32 a1, gy;  mul.f32 a1, a1, k_;  mul.f32 b1, gx, k_;
      mad.wide.u32 image, sprite, 8, images;  ld.global.u64 image, [image];  setp.eq.u64 p, image, 0;  @p bra SHAPED;
      // enlarged, its pixels stay squares: between two of them it changes over one pixel of the picture
      mad.wide.u32 a, sprite, 4, images;  ld.global.f32 k_, [a+8192];
#define SQUARES(s_, A, B) { .reg .f32 t0_, m_, w_;  .reg .pred q_;  mul.f32 t0_, s_, k_;  abs.f32 w_, A;  abs.f32 m_, B;  add.f32 w_, w_, m_;  mul.f32 w_, w_, k_;  setp.ge.f32 q_, w_, 1.0;  @q_ bra KEEP; \
      add.f32 m_, t0_, 0.5;  cvt.rmi.f32.f32 m_, m_;  sub.f32 t0_, t0_, m_;  max.f32 w_, w_, 1e-4;  div.approx.f32 t0_, t0_, w_;  max.f32 t0_, t0_, -0.5;  min.f32 t0_, t0_, 0.5;  add.f32 t0_, t0_, m_; \
      max.f32 t0_, t0_, 0.5;  add.f32 m_, k_, -0.5;  min.f32 t0_, t0_, m_;  div.approx.f32 s_, t0_, k_;  KEEP: }
      SQUARES(s_, a0, b0)  SQUARES(t_, a1, b1)
      tex.grad.2d.v4.f32.f32 {tr, tg, tb, ta}, [image, {s_, t_}], {a0, a1}, {b0, b1};  mul.f32 cov, cov, ta; }
SHAPED:
    mul.f32 cov, cov, e;  mul.f32 alpha, alpha, cov;  mul.f32 share, share, cov;
    mad.wide.u32 a, i, 48, lit;  ld.global.v4.f32 {ar, ag, ab, w}, [a];  ld.global.v4.f32 {sr, sg, sb, w}, [a+16];  ld.global.v4.f32 {er, eg, eb, w}, [a+32];
    fma.rn.f32 ar, sr, k, ar;  mul.f32 ar, ar, alpha;  fma.rn.f32 ar, er, share, ar;  mul.f32 ar, ar, tr;  fma.rn.f32 cr, ar, T, cr;
    fma.rn.f32 ag, sg, k, ag;  mul.f32 ag, ag, alpha;  fma.rn.f32 ag, eg, share, ag;  mul.f32 ag, ag, tg;  fma.rn.f32 cg, ag, T, cg;
    fma.rn.f32 ab, sb, k, ab;  mul.f32 ab, ab, alpha;  fma.rn.f32 ab, eb, share, ab;  mul.f32 ab, ab, tb;  fma.rn.f32 cb, ab, T, cb;
    sub.f32 t, 1.0, alpha;  mul.f32 T, T, t;  setp.lt.f32 p, T, 0.004;  @p bra MIX;
AGAIN:
    setp.ne.u32 p, n, 0;  @p bra EACH;
MIX:
    UNHALF2(r, g, w0)  UNHALF2(b, w, w1)  UNSQUASH(r, g, b)
    fma.rn.f32 r, r, T, cr;  fma.rn.f32 g, g, T, cg;  fma.rn.f32 b, b, T, cb;
    SQUASH(r, g, b)  HALF2(w0, r, g)  HALF2(w1, b, w)
COPY:
    CP(a, P_Y)  mad.wide.u32 a, pix, 8, a;  st.global.v2.u32 [a], {w0, w1};
    ret;
}

// Wind. Copies the instances that sway from FROM to TO, bent: at height y in the cell by W * (low + (high - low) y), W the
// wind at the place of the cell. It depends on nothing but place and time, so its shift since the last picture is
// known without remembering any. What is less than a pixel away stands still, like what is only there as field.
//   0 from, 8 to, 16 count, 20 size of a pixel, 24 eye, 36 how strongly now and before, 44 direction, 52 near box, 68 three phases now, 80 before, 92 that of the current now, 96 before, 100 whether TO holds something else so far
#define WIND(X, Z, S, PH) { .reg .f32 g_, s_, c_, p_, u_, v_; \
    mul.f32 g_, across, 0.06;  sin.approx.f32 g_, g_;  mul.f32 g_, g_, 0.9;  fma.rn.f32 g_, along, 0.13, g_;  ld.param.f32 p_, [w+PH];  sub.f32 g_, g_, p_;  sin.approx.f32 g_, g_;  fma.rn.f32 g_, g_, 0.5, 0.5; \
    fma.rn.f32 u_, along, 0.9, high_y;  fma.rn.f32 u_, chance, 2.0, u_;  ld.param.f32 p_, [w+PH+4];  sub.f32 u_, u_, p_;  sin.approx.f32 u_, u_; \
    mul.f32 v_, high_y, 1.3;  fma.rn.f32 v_, across, 1.1, v_;  fma.rn.f32 v_, chance, 4.0, v_;  ld.param.f32 p_, [w+PH+8];  sub.f32 v_, v_, p_;  sin.approx.f32 v_, v_; \
    fma.rn.f32 s_, g_, 0.28, 0.12;  mul.f32 u_, u_, s_;  mul.f32 s_, g_, g_;  fma.rn.f32 s_, s_, 0.9, 0.25;  add.f32 u_, u_, s_;  fma.rn.f32 s_, g_, 0.18, 0.10;  mul.f32 v_, v_, s_; \
    ld.param.f32 s_, [w+S];  mul.f32 s_, s_, fade;  mul.f32 u_, u_, s_;  mul.f32 v_, v_, s_; \
    mul.f32 X, u_, wx;  fma.rn.f32 X, v_, wz, X;  mul.f32 Z, u_, wz;  neg.f32 v_, v_;  fma.rn.f32 Z, v_, wx, Z; }
#define BEND(d, W, by) mul.f32 d, W, by;  max.f32 d, d, -0.45;  min.f32 d, d, 0.45;
// A current in water instead (high + 4): slow waves that run up through the cell, whatever the wind does. Evaluated at the height of
// both ends, so that cells on top of each other stay together
#define TIDE(X, Z, Y, PH) { .reg .f32 u_, v_, p_;  ld.param.f32 p_, [w+PH]; \
    fma.rn.f32 u_, x, 0.35, lean;  fma.rn.f32 u_, z, 0.27, u_;  fma.rn.f32 u_, Y, 0.55, u_;  sub.f32 u_, u_, p_;  sin.approx.f32 u_, u_; \
    fma.rn.f32 v_, p_, -2.0, lean;  fma.rn.f32 v_, Y, 0.9, v_;  fma.rn.f32 v_, z, 0.4, v_;  sin.approx.f32 v_, v_;  fma.rn.f32 u_, v_, 0.35, u_;  mul.f32 u_, u_, fade; \
    fma.rn.f32 v_, p_, 2.0, lean;  fma.rn.f32 v_, Y, -0.7, v_;  fma.rn.f32 v_, x, 0.5, v_;  sin.approx.f32 v_, v_;  mul.f32 v_, v_, 0.5;  mul.f32 v_, v_, fade; \
    mul.f32 X, u_, wx;  fma.rn.f32 X, v_, wz, X;  mul.f32 Z, u_, wz;  neg.f32 v_, v_;  fma.rn.f32 Z, v_, wx, Z; }
// Copies the instances the list names, one behind the other
//   0 from, 8 list, 16 to, 24 count
.visible .entry pick_seen(.param .align 8 .b8 w[32])
{
    .reg .u32 i, n, k, v0, v1, v2, v3;  .reg .u64 from, list, to, a;  .reg .pred p;
    mov.u32 i, %ctaid.x;  mov.u32 n, %ntid.x;  mul.lo.u32 i, i, n;  mov.u32 n, %tid.x;  add.u32 i, i, n;
    ld.param.u32 n, [w+24];  setp.ge.u32 p, i, n;  @p ret;
    ld.param.u64 from, [w];  ld.param.u64 list, [w+8];  ld.param.u64 to, [w+16];
    mad.wide.u32 list, i, 4, list;  ld.global.u32 k, [list];  mad.wide.u32 from, k, 80, from;  mad.wide.u32 to, i, 80, to;
    ld.global.v4.u32 {v0, v1, v2, v3}, [from];  st.global.v4.u32 [to], {v0, v1, v2, v3};
    ld.global.v4.u32 {v0, v1, v2, v3}, [from+16];  st.global.v4.u32 [to+16], {v0, v1, v2, v3};
    ld.global.v4.u32 {v0, v1, v2, v3}, [from+32];  st.global.v4.u32 [to+32], {v0, v1, v2, v3};
    ld.global.v4.u32 {v0, v1, v2, v3}, [from+48];  st.global.v4.u32 [to+48], {v0, v1, v2, v3};
    ld.global.v4.u32 {v0, v1, v2, v3}, [from+64];  st.global.v4.u32 [to+64], {v0, v1, v2, v3};
    ret;
}
.visible .entry sway(.param .align 8 .b8 w[104])
{
    .reg .u32 i, n, h, a0, a1;  .reg .u64 from, to, a;  .reg .pred p;
    .reg .pred tide;  .reg .f32 lean, top, mx, mz, qx, qz, low, high, x, y, z, e0, e1, e2, d, t, fade, wx, wz, along, across, high_y, chance, nx, nz, ox, oz, lx, lz, hx, hz, bx, bz, cx, cz;
    mov.u32 i, %ctaid.x;  mov.u32 n, %ntid.x;  mul.lo.u32 i, i, n;  mov.u32 n, %tid.x;  add.u32 i, i, n;
    ld.param.u32 n, [w+16];  setp.ge.u32 p, i, n;  @p ret;
    ld.param.u64 from, [w];  ld.param.u64 to, [w+8];  mul.wide.u32 a, i, 80;  add.u64 from, from, a;  add.u64 to, to, a;
    ld.param.u32 n, [w+100];  setp.eq.u32 p, n, 0;  @p bra THERE;
    { .reg .u32 v0, v1, v2, v3;
      ld.global.v4.u32 {v0, v1, v2, v3}, [from];  st.global.v4.u32 [to], {v0, v1, v2, v3};
      ld.global.v4.u32 {v0, v1, v2, v3}, [from+16];  st.global.v4.u32 [to+16], {v0, v1, v2, v3};
      ld.global.v4.u32 {v0, v1, v2, v3}, [from+32];  st.global.v4.u32 [to+32], {v0, v1, v2, v3};
      ld.global.v4.u32 {v0, v1, v2, v3}, [from+48];  st.global.v4.u32 [to+48], {v0, v1, v2, v3};
      ld.global.v4.u32 {v0, v1, v2, v3}, [from+64];  st.global.v4.u32 [to+64], {v0, v1, v2, v3}; }
THERE:
    ld.global.v2.f32 {low, high}, [from+72];  setp.eq.f32 p, low, 0.0;  setp.eq.and.f32 p, high, 0.0, p;  @p ret;
    setp.gt.f32 tide, high, 2.0;  @tide sub.f32 high, high, 4.0;
    ld.global.f32 x, [from+12];  ld.global.f32 y, [from+28];  ld.global.f32 z, [from+44];
    // fades out where it is smaller than a pixel, and towards the end of what is there as triangles
    ld.param.f32 e0, [w+24];  sub.f32 e0, x, e0;  ld.param.f32 e1, [w+28];  sub.f32 e1, y, e1;  ld.param.f32 e2, [w+32];  sub.f32 e2, z, e2;
    DOT(d, e0, e1, e2, e0, e1, e2)  max.f32 d, d, 1.0;  rsqrt.approx.f32 d, d;  ld.param.f32 t, [w+20];  div.approx.f32 d, d, t;
    abs.f32 e0, low;  abs.f32 e1, high;  max.f32 e0, e0, e1;  mul.f32 d, d, e0;  add.f32 fade, d, -0.4;  max.f32 fade, fade, 0.0;  min.f32 fade, fade, 1.0;
    ld.param.f32 e0, [w+52];  ld.param.f32 e1, [w+56];  setp.ge.f32 p, e0, e1;  @p bra NOBOX;
    sub.f32 e0, x, e0;  sub.f32 e1, e1, x;  min.f32 d, e0, e1;  ld.param.f32 e0, [w+60];  sub.f32 e0, z, e0;  min.f32 d, d, e0;  ld.param.f32 e1, [w+64];  sub.f32 e1, e1, z;  min.f32 d, d, e1;
    mul.f32 d, d, 0.0625;  max.f32 d, d, 0.0;  min.f32 fade, fade, d;
NOBOX:
    ld.param.f32 wx, [w+44];  ld.param.f32 wz, [w+48];
    mul.f32 along, x, wx;  fma.rn.f32 along, z, wz, along;  mul.f32 across, z, wx;  neg.f32 across, across;  fma.rn.f32 across, x, wz, across;
    // what bends keeps its phase from foot to top, so that halves on top of each other stay together
    mul.f32 high_y, y, 0.9;  setp.eq.f32 p, low, high;  @!p mov.f32 high_y, 0.0;
    { .reg .s32 s_;  cvt.rni.s32.f32 s_, x;  mul.lo.s32 s_, s_, 73856093;  mov.b32 h, s_;  cvt.rni.s32.f32 s_, z;  mul.lo.s32 s_, s_, 19349663;  mov.b32 a0, s_; }
    xor.b32 h, h, a0;  shr.u32 a0, h, 15;  xor.b32 h, h, a0;  mul.lo.u32 h, h, 0x2c1b3c6d;  shr.u32 h, h, 8;  cvt.rn.f32.u32 chance, h;  mul.f32 chance, chance, 5.9604645e-8;
    @tide bra INWATER;
    WIND(nx, nz, 36, 68)  WIND(ox, oz, 40, 80)
    mov.f32 mx, nx;  mov.f32 mz, nz;  mov.f32 qx, ox;  mov.f32 qz, oz;  bra SWUNG;
INWATER:
    add.f32 top, y, 1.0;  mul.f32 lean, chance, 1.7;
    TIDE(nx, nz, y, 92)  TIDE(mx, mz, top, 92)  TIDE(ox, oz, y, 96)  TIDE(qx, qz, top, 96)
SWUNG:
    BEND(lx, nx, low)  BEND(lz, nz, low)  BEND(hx, mx, high)  BEND(hz, mz, high)
    add.f32 t, x, lx;  st.global.f32 [to+12], t;  add.f32 t, z, lz;  st.global.f32 [to+44], t;
    sub.f32 t, hx, lx;  st.global.f32 [to+4], t;  sub.f32 t, hz, lz;  st.global.f32 [to+36], t;
    // before minus now
    BEND(bx, ox, low)  sub.f32 bx, bx, lx;  BEND(bz, oz, low)  sub.f32 bz, bz, lz;  BEND(cx, qx, high)  sub.f32 cx, cx, hx;  BEND(cz, qz, high)  sub.f32 cz, cz, hz;
    HALF2(a0, bx, bz)  HALF2(a1, cx, cz)  st.global.v2.u32 [to+72], {a0, a1};
    ret;
}
// ================ clouds. A slab of them drifts over the world: one shape in space, seen in the sky and by the sun.
// `cloud` marches some rows of the sky map through it, `heaven` lays the last two maps over the clear sky, each shifted by
// how far clouds and eye have moved since, so that nothing jumps; `lower` averages that for scattered light; `shade` is
// how much sun comes through, as a map on the ground along its rays.
//   0 noise, 8 painted now, 16 the one before, 24 the last, 32 clear sky, 40 sky, 48 coarse sky, 56 shade, 64 size, 68 first row, 72 share of the last, 76 time,
//   80 shift since the one before, 88 since the last, 96 bottom, 100 top, 104 1 / size of a cloud, 108 cover, 112 light from, 128 its colour, 144 colour above,
//   160 eye among the clouds, 168 change of shape, 172 1 / distance where they fade, 176 rainbow, 180 aurora, 184 flash, 188 texel of the shade,
//   192 where the flash is, 208 its colour, 224 colour of the bow, 240 middle of the shade, 248 launch
#define SKYENTRY(name) .visible .entry name(.param .align 16 .b8 c[256])
#define SKYINDEX(px, py) { .reg .u32 a_, b_;  .reg .pred q_; \
    mov.u32 a_, %ctaid.x;  shl.b32 a_, a_, 3;  mov.u32 b_, %tid.x;  add.u32 px, a_, b_;  mov.u32 a_, %ctaid.y;  shl.b32 a_, a_, 3;  mov.u32 b_, %tid.y;  add.u32 py, a_, b_; \
    ld.param.u32 a_, [c+248];  ld.param.u32 b_, [c+252];  setp.ge.u32 q_, px, a_;  setp.ge.or.u32 q_, py, b_, q_;  @q_ ret; }
// smooth noise 0 to 1, repeats after 32
#define NOISE(R, X, Y, Z) { .reg .f32 f_, x_, y_, z_, w_, d1_, d2_, d3_; \
    cvt.rmi.f32.f32 f_, X;  sub.f32 x_, X, f_;  mul.f32 w_, x_, x_;  fma.rn.f32 x_, x_, -2.0, 3.0;  fma.rn.f32 x_, x_, w_, f_;  fma.rn.f32 x_, x_, 0.03125, 0.015625; \
    cvt.rmi.f32.f32 f_, Y;  sub.f32 y_, Y, f_;  mul.f32 w_, y_, y_;  fma.rn.f32 y_, y_, -2.0, 3.0;  fma.rn.f32 y_, y_, w_, f_;  fma.rn.f32 y_, y_, 0.03125, 0.015625; \
    cvt.rmi.f32.f32 f_, Z;  sub.f32 z_, Z, f_;  mul.f32 w_, z_, z_;  fma.rn.f32 z_, z_, -2.0, 3.0;  fma.rn.f32 z_, z_, w_, f_;  fma.rn.f32 z_, z_, 0.03125, 0.015625; \
    tex.3d.v4.f32.f32 {R, d1_, d2_, d3_}, [noise, {x_, y_, z_, z_}]; }
#define OCTAVE(TO, K, W) { .reg .f32 a_, b_, c_, r_;  mul.f32 a_, qx_, K;  mul.f32 b_, qy_, K;  mul.f32 c_, qz_, K;  NOISE(r_, a_, b_, c_)  fma.rn.f32 TO, r_, W, TO; }
// density 0 to 1 at (X, Y, Z): flat below, round above. FINE: with its fringes. All frequencies are eighths, so the place may repeat after 256 clouds
#define DENSITY(D, X, Y, Z, FINE) { .reg .f32 h_, s_, qx_, qy_, qz_, v_, e_, u_;  .reg .pred o_; \
    mov.f32 D, 0.0;  sub.f32 h_, Y, low;  mul.f32 h_, h_, thick;  setp.le.f32 o_, h_, 0.0;  setp.ge.or.f32 o_, h_, 1.0, o_;  @o_ bra DOUT; \
    mul.f32 s_, h_, 9.0;  min.f32 s_, s_, 1.0;  mul.f32 v_, h_, h_;  fma.rn.f32 v_, v_, -0.9, 1.0;  mul.f32 s_, s_, v_; \
    fma.rn.f32 qx_, X, unit, 3.7;  fma.rn.f32 qy_, Y, unit, change;  fma.rn.f32 qz_, Z, unit, 9.1; \
    { .reg .f32 a_, b_, c_;  fma.rn.f32 a_, qx_, 0.375, 5.0;  mov.f32 b_, 7.0;  fma.rn.f32 c_, qz_, 0.375, 2.0;  NOISE(e_, a_, b_, c_) } \
    mov.f32 v_, 0.0;  OCTAVE(v_, 1.0, 0.55)  OCTAVE(v_, 2.125, 0.27)  OCTAVE(v_, 4.625, 0.13) \
    mul.f32 v_, v_, 1.05;  fma.rn.f32 v_, e_, 0.47, v_;  fma.rn.f32 v_, s_, 0.20, v_;  fma.rn.f32 v_, cover, 0.34, v_;  add.f32 v_, v_, -0.92;  setp.le.f32 o_, v_, 0.0;  @o_ bra DOUT; \
    mov.u32 fine_, FINE;  setp.eq.u32 o_, fine_, 0;  @o_ bra DPLAIN; \
    mov.f32 u_, 0.0;  OCTAVE(u_, 9.75, 0.10)  OCTAVE(u_, 21.25, 0.055)  OCTAVE(u_, 43.0, 0.025) \
    mul.f32 e_, v_, 3.0;  min.f32 e_, e_, 1.0;  sub.f32 e_, 1.0, e_;  mul.f32 u_, u_, e_;  sub.f32 v_, v_, u_; \
  DPLAIN: mul.f32 v_, v_, 7.0;  max.f32 v_, v_, 0.0;  min.f32 v_, v_, 1.0;  mul.f32 D, v_, s_; \
  DOUT: }
#define SLAB .reg .f32 low, thick, unit, change, cover;  .reg .u64 noise;  .reg .u32 fine_; \
    ld.param.f32 low, [c+96];  ld.param.f32 thick, [c+100];  sub.f32 thick, thick, low;  rcp.approx.f32 thick, thick;  ld.param.f32 unit, [c+104];  ld.param.f32 cover, [c+108];  ld.param.f32 change, [c+168];  ld.param.u64 noise, [c];
// direction of texel (px, py)
#define SKYWARD(X, Y, Z, px, py) { .reg .f32 n_, a_, b_;  .reg .u32 i_;  .reg .pred q_;  ld.param.u32 i_, [c+64];  cvt.rn.f32.u32 n_, i_;  rcp.approx.f32 n_, n_;  add.f32 n_, n_, n_; \
    cvt.rn.f32.u32 X, px;  add.f32 X, X, 0.5;  fma.rn.f32 X, X, n_, -1.0;  cvt.rn.f32.u32 Z, py;  add.f32 Z, Z, 0.5;  fma.rn.f32 Z, Z, n_, -1.0; \
    abs.f32 a_, X;  abs.f32 b_, Z;  sub.f32 Y, 1.0, a_;  sub.f32 Y, Y, b_; }

SKYENTRY(cloud)
{
    .reg .u32 px, py, i, j, n, w0, w1;  .reg .u64 a;  .reg .pred p;
    .reg .f32 x, y, z, near, far, step, co, phase, t, lr, lg, lb, at, qx, qy, qz, q, s, reach, u, v, w, sx, sy, sz, sr, sg, sb, zr, zg, zb, ex, ez, high, first, haze;
    SKYINDEX(px, py)  SLAB
    ld.param.u32 i, [c+68];  add.u32 py, py, i;
    SKYWARD(x, y, z, px, py)
    mov.f32 lr, 0.0;  mov.f32 lg, 0.0;  mov.f32 lb, 0.0;  mov.f32 t, 1.0;  mov.f32 haze, 0.0;
    NORMALIZE(x, y, z)
    setp.lt.f32 p, y, 0.01;  @p bra CLEAR;
    ld.param.f32 high, [c+100];  div.approx.f32 near, low, y;  div.approx.f32 far, high, y;  fma.rn.f32 u, low, 7.0, near;  min.f32 far, far, u;  sub.f32 step, far, near;  mul.f32 step, step, 0.017857143;
    ld.param.v4.f32 {sx, sy, sz, u}, [c+112];  ld.param.v4.f32 {sr, sg, sb, u}, [c+128];  ld.param.v4.f32 {zr, zg, zb, u}, [c+144];  ld.param.v2.f32 {ex, ez}, [c+160];
    DOT(co, x, y, z, sx, sy, sz)
    // scattered mostly forwards, a little back
    fma.rn.f32 u, co, -1.4, 1.49;  max.f32 u, u, 1e-4;  rsqrt.approx.f32 v, u;  mul.f32 u, v, v;  mul.f32 u, u, v;  mul.f32 phase, u, 0.306;
    fma.rn.f32 u, co, 0.4, 1.04;  rsqrt.approx.f32 v, u;  mul.f32 u, v, v;  mul.f32 u, u, v;  fma.rn.f32 phase, u, 0.384, phase;  mul.f32 phase, phase, 0.62;
    // starts a little apart from texel to texel, against stripes
    mul.lo.u32 i, px, 7919;  mad.lo.u32 i, py, 104729, i;  mul.lo.u32 j, px, py;  xor.b32 i, i, j;  and.b32 i, i, 63;  cvt.rn.f32.u32 first, i;  mul.f32 first, first, 0.015625;
    mov.u32 i, 0;
MARCH:
    cvt.rn.f32.u32 at, i;  add.f32 at, at, first;  fma.rn.f32 at, at, step, near;
    fma.rn.f32 qx, x, at, ex;  mul.f32 qy, y, at;  fma.rn.f32 qz, z, at, ez;
    DENSITY(q, qx, qy, qz, 1)
    setp.le.f32 p, q, 0.0;  @p bra ONWARD;
    sub.f32 w, qy, low;  mul.f32 w, w, thick;  fma.rn.f32 w, w, 0.9, 0.75;
    mov.f32 s, 0.0;  mul.f32 reach, low, 0.046;  mov.u32 j, 0;
TOLIGHT:
    { .reg .f32 d;  fma.rn.f32 qx, sx, reach, qx;  fma.rn.f32 qy, sy, reach, qy;  fma.rn.f32 qz, sz, reach, qz;  DENSITY(d, qx, qy, qz, 0)  fma.rn.f32 s, d, reach, s; }
    mul.f32 reach, reach, 1.7;  add.u32 j, j, 1;  setp.lt.u32 p, j, 5;  @p bra TOLIGHT;
    // a cloud 14 / size thick is dark; what is bounced around inside reaches further
    mul.f32 s, s, unit;  mul.f32 u, s, -18.25;  ex2.approx.f32 u, u;  mul.f32 v, s, -4.0;  ex2.approx.f32 v, v;  mul.f32 u, u, 0.75;  fma.rn.f32 u, v, 0.35, u;
    mul.f32 v, q, -7.2;  ex2.approx.f32 v, v;  fma.rn.f32 v, v, -0.55, 1.0;  mul.f32 u, u, v;  mul.f32 u, u, phase;
    mul.f32 v, q, step;  mul.f32 v, v, unit;  mul.f32 v, v, -18.25;  ex2.approx.f32 v, v;  sub.f32 v, 1.0, v;  mul.f32 v, v, t;
    { .reg .f32 k;  mul.f32 k, sr, u;  fma.rn.f32 k, zr, w, k;  fma.rn.f32 lr, k, v, lr;  mul.f32 k, sg, u;  fma.rn.f32 k, zg, w, k;  fma.rn.f32 lg, k, v, lg;  mul.f32 k, sb, u;  fma.rn.f32 k, zb, w, k;  fma.rn.f32 lb, k, v, lb; }
    sub.f32 t, t, v;  setp.lt.f32 p, t, 0.01;  @p bra MARCHED;
ONWARD:
    add.u32 i, i, 1;  setp.lt.u32 p, i, 56;  @p bra MARCH;
MARCHED:
    ld.param.f32 haze, [c+172];  mul.f32 haze, haze, near;  mul.f32 haze, haze, -1.442695;  ex2.approx.f32 haze, haze;
CLEAR:
    mul.f32 lr, lr, haze;  mul.f32 lg, lg, haze;  mul.f32 lb, lb, haze;  sub.f32 t, 1.0, t;  mul.f32 t, t, haze;  sub.f32 t, 1.0, t;
    HALF2(w0, lr, lg)  HALF2(w1, lb, t)
    ld.param.u32 n, [c+64];  mad.lo.u32 i, py, n, px;  ld.param.u64 a, [c+8];  mul.wide.u32 noise, i, 8;  add.u64 a, a, noise;  st.global.v2.u32 [a], {w0, w1};
    ret;
}

// one of the maps, seen from where it was painted: direction of its place on the height where most of a cloud is
#define PAINTED(R, G, B, A, MAP, SHIFT) { .reg .f32 u_, v_, s_, k_, m_, w0_, w1_, c0, c1, c2, c3, d1, d2;  .reg .u64 m0_, e_;  .reg .s32 i_, j_, x_, y_, l_;  .reg .u32 q0, q1, n_, o_;  .reg .pred q_; \
    ld.param.v2.f32 {d1, d2}, [c+SHIFT];  add.f32 u_, gx, d1;  add.f32 v_, gz, d2;  abs.f32 s_, u_;  add.f32 s_, s_, base;  abs.f32 k_, v_;  add.f32 s_, s_, k_;  rcp.approx.f32 s_, s_;  mul.f32 u_, u_, s_;  mul.f32 v_, v_, s_; \
    ld.param.u32 o_, [c+64];  mov.b32 l_, o_;  cvt.rn.f32.s32 m_, l_;  mul.f32 m_, m_, 0.5;  fma.rn.f32 u_, u_, m_, m_;  add.f32 u_, u_, -0.5;  fma.rn.f32 v_, v_, m_, m_;  add.f32 v_, v_, -0.5; \
    cvt.rmi.s32.f32 i_, u_;  cvt.rn.f32.s32 k_, i_;  sub.f32 u_, u_, k_;  cvt.rmi.s32.f32 j_, v_;  cvt.rn.f32.s32 k_, j_;  sub.f32 v_, v_, k_; \
    ld.param.u64 m0_, [c+MAP];  mov.f32 R, 0.0;  mov.f32 G, 0.0;  mov.f32 B, 0.0;  mov.f32 A, 0.0;  mov.u32 n_, 0; \
  PTAP: and.b32 q0, n_, 1;  shr.u32 q1, n_, 1;  setp.eq.u32 q_, q0, 0;  sub.f32 w0_, 1.0, u_;  selp.f32 w0_, w0_, u_, q_;  setp.eq.u32 q_, q1, 0;  sub.f32 w1_, 1.0, v_;  selp.f32 w1_, w1_, v_, q_;  mul.f32 w0_, w0_, w1_; \
    mov.b32 x_, q0;  add.s32 x_, x_, i_;  mov.b32 y_, q1;  add.s32 y_, y_, j_;  max.s32 x_, x_, 0;  max.s32 y_, y_, 0;  .reg .s32 t_;  sub.s32 t_, l_, 1;  min.s32 x_, x_, t_;  min.s32 y_, y_, t_; \
    mad.lo.s32 x_, y_, l_, x_;  mov.b32 q0, x_;  mad.wide.u32 e_, q0, 8, m0_;  ld.global.v2.u32 {q0, q1}, [e_];  UNHALF2(c0, c1, q0)  UNHALF2(c2, c3, q1) \
    fma.rn.f32 R, c0, w0_, R;  fma.rn.f32 G, c1, w0_, G;  fma.rn.f32 B, c2, w0_, B;  fma.rn.f32 A, c3, w0_, A;  add.u32 n_, n_, 1;  setp.lt.u32 q_, n_, 4;  @q_ bra PTAP; }

SKYENTRY(heaven)
{
    .reg .u32 px, py, i, n, w0, w1;  .reg .u64 a, o, noise;  .reg .pred p;
    .reg .f32 x, y, z, r, g, b, w, sun, r0, g0, b0, a0, r1, g1, b1, a1, k, gx, gz, base, u, v, s, m0, m1, m2, m3;
    SKYINDEX(px, py)  ld.param.u32 i, [c+68];  add.u32 py, py, i;
    ld.param.u32 n, [c+64];  mad.lo.u32 i, py, n, px;  mul.wide.u32 o, i, 8;  ld.param.u64 a, [c+32];  add.u64 a, a, o;  ld.global.v2.u32 {w0, w1}, [a];
    SKYWARD(x, y, z, px, py)
    setp.lt.f32 p, y, 0.008;  @p bra BELOW;
    UNHALF2(r, g, w0)  UNHALF2(b, w, w1)
    NORMALIZE(x, y, z)
    ld.param.f32 base, [c+100];  ld.param.f32 u, [c+96];  sub.f32 base, base, u;  fma.rn.f32 base, base, 0.35, u;  div.approx.f32 k, base, y;  mul.f32 gx, x, k;  mul.f32 gz, z, k;
    // northern lights: curtains hanging where a slow noise passes its middle, green below and violet above. Behind the clouds
    ld.param.f32 s, [c+180];  setp.le.f32 p, s, 0.0;  @p bra NOAURORA;
    { .reg .f32 t, h, qx, qz, e, f, cr, cg, cb, q;
      ld.param.f32 t, [c+76];  ld.param.u64 noise, [c];  mov.u32 i, 0;  mov.f32 cr, 0.0;  mov.f32 cg, 0.0;  mov.f32 cb, 0.0;  rcp.approx.f32 k, y;
    CURTAIN:
      cvt.rn.f32.u32 q, i;  fma.rn.f32 h, q, 0.05, 5.0;  mul.f32 h, h, k;  mul.f32 qx, x, h;  mul.f32 qz, z, h;
      { .reg .f32 a_, b_, c_;  mul.f32 a_, qx, 0.16;  fma.rn.f32 a_, t, 0.011, a_;  mul.f32 b_, t, 0.023;  mul.f32 c_, qz, 0.16;  NOISE(e, a_, b_, c_)
        mul.f32 a_, qx, 0.61;  mul.f32 c_, qz, 0.61;  fma.rn.f32 c_, t, 0.03, c_;  NOISE(f, a_, b_, c_)  add.f32 f, f, -0.5;  fma.rn.f32 e, f, 0.22, e;
        mul.f32 a_, qx, 3.1;  fma.rn.f32 a_, t, 0.21, a_;  mul.f32 b_, t, 0.17;  mul.f32 c_, qz, 3.1;  NOISE(f, a_, b_, c_) }
      add.f32 e, e, -0.5;  abs.f32 e, e;  fma.rn.f32 e, e, -13.0, 1.0;  max.f32 e, e, 0.0;  mul.f32 e, e, e;  mul.f32 f, f, f;  fma.rn.f32 f, f, 1.5, 0.12;  mul.f32 e, e, f;
      mul.f32 q, q, 0.015625;  mul.f32 f, q, -4.2;  ex2.approx.f32 f, f;  mul.f32 e, e, f;                    // fades upwards
      fma.rn.f32 cr, e, 0.06, cr;  mul.f32 f, e, q;  fma.rn.f32 cr, f, 1.25, cr;  fma.rn.f32 cg, e, 1.0, cg;  fma.rn.f32 cg, f, -0.95, cg;  fma.rn.f32 cb, e, 0.36, cb;  fma.rn.f32 cb, f, 1.1, cb;
      add.u32 i, i, 1;  setp.lt.u32 p, i, 64;  @p bra CURTAIN;
      add.f32 e, y, -0.06;  mul.f32 e, e, 4.0;  max.f32 e, e, 0.0;  min.f32 e, e, 1.0;  mul.f32 e, e, s;  mul.f32 e, e, 0.05;
      fma.rn.f32 r, cr, e, r;  fma.rn.f32 g, cg, e, g;  fma.rn.f32 b, cb, e, b; }
NOAURORA:
    ld.param.f32 k, [c+72];  setp.lt.f32 p, k, 0.0;  @p bra NOCLOUDS;
    PAINTED(r0, g0, b0, a0, 16, 80)  PAINTED(r1, g1, b1, a1, 24, 88)
    sub.f32 u, r1, r0;  fma.rn.f32 r0, u, k, r0;  sub.f32 u, g1, g0;  fma.rn.f32 g0, u, k, g0;  sub.f32 u, b1, b0;  fma.rn.f32 b0, u, k, b0;  sub.f32 u, a1, a0;  fma.rn.f32 a0, u, k, a0;
    fma.rn.f32 r, r, a0, r0;  fma.rn.f32 g, g, a0, g0;  fma.rn.f32 b, b, a0, b0;  mul.f32 w, w, a0;
NOCLOUDS:
    // lightning glows in the clouds around it
    ld.param.f32 s, [c+184];  setp.le.f32 p, s, 0.0;  @p bra NOFLASH;
    ld.param.v4.f32 {m0, m1, m2, m3}, [c+192];  DOT(k, x, y, z, m0, m1, m2)  add.f32 k, k, -1.0;  mul.f32 u, k, 9.0;  ex2.approx.f32 u, u;  mul.f32 v, k, 70.0;  ex2.approx.f32 v, v;  mul.f32 v, v, 2.0;  fma.rn.f32 u, u, 0.5, v;  add.f32 u, u, 0.10;
    fma.rn.f32 v, w, -0.7, 1.0;  mul.f32 u, u, v;  mul.f32 u, u, s;  add.f32 v, y, -0.01;  mul.f32 v, v, 4.0;  min.f32 v, v, 1.0;  mul.f32 u, u, v;  mul.f32 u, u, 0.25;
    ld.param.v4.f32 {m0, m1, m2, m3}, [c+208];  fma.rn.f32 r, u, m0, r;  fma.rn.f32 g, u, m1, g;  fma.rn.f32 b, u, m2, b;
NOFLASH:
    // the rainbow: 40.2 to 42.5 degrees around the point opposite the sun, a fainter one the other way round outside of it
    ld.param.f32 s, [c+176];  setp.le.f32 p, s, 0.0;  @p bra NOBOW;
    { .reg .f32 cr, cg, cb, t, e, bent;
      ld.param.v4.f32 {m0, m1, m2, m3}, [c+112];  DOT(k, x, y, z, m0, m1, m2)  neg.f32 k, k;
#define BOW(FROM, WIDE, MUCH) sub.f32 t, FROM, k;  mul.f32 t, t, WIDE; \
      BAND(cr, 0.80, MUCH)  BAND(cg, 0.50, MUCH)  BAND(cb, 0.22, MUCH)
#define BAND(C, AT, MUCH) add.f32 e, t, -AT;  mul.f32 e, e, e;  mul.f32 e, e, -22.0;  ex2.approx.f32 e, e;  fma.rn.f32 C, e, MUCH, C;
      mov.f32 cr, 0.0;  mov.f32 cg, 0.0;  mov.f32 cb, 0.0;  BOW(0.7638, 37.7, 1.0)
      sub.f32 t, k, 0.5948;  mul.f32 t, t, 23.5;  BAND(cr, 0.80, 0.3)  BAND(cg, 0.50, 0.3)  BAND(cb, 0.22, 0.3)
      sub.f32 e, k, 0.7638;  mul.f32 e, e, 40.0;  max.f32 e, e, 0.0;  min.f32 e, e, 1.0;  mul.f32 e, e, 0.07;  add.f32 cr, cr, e;  add.f32 cg, cg, e;  add.f32 cb, cb, e;     // brighter inside
      mul.f32 e, y, 12.0;  min.f32 e, e, 1.0;  mul.f32 s, s, e;
      ld.param.v4.f32 {m0, m1, m2, m3}, [c+224];  mul.f32 cr, cr, m0;  mul.f32 cg, cg, m1;  mul.f32 cb, cb, m2;
      fma.rn.f32 r, cr, s, r;  fma.rn.f32 g, cg, s, g;  fma.rn.f32 b, cb, s, b; }
NOBOW:
    HALF2(w0, r, g)  HALF2(w1, b, w)
BELOW:
    ld.param.u64 a, [c+40];  add.u64 a, a, o;  st.global.v2.u32 [a], {w0, w1};
    ret;
}

SKYENTRY(lower)
{
    .reg .u32 px, py, i, j, n, k, x, y, w0, w1;  .reg .u64 a, from;  .reg .pred p;  .reg .f32 r, g, b, w, c0, c1, c2, c3, m;
    SKYINDEX(px, py)
    ld.param.u32 n, [c+64];  shr.u32 k, n, 6;  mul.lo.u32 x, px, k;  mul.lo.u32 y, py, k;  ld.param.u64 from, [c+40];
    mov.f32 r, 0.0;  mov.f32 g, 0.0;  mov.f32 b, 0.0;  mov.f32 w, 0.0;  mov.u32 j, 0;
LROW: mov.u32 i, 0;
LONE: add.u32 w0, y, j;  mul.lo.u32 w0, w0, n;  add.u32 w0, w0, x;  add.u32 w0, w0, i;  mad.wide.u32 a, w0, 8, from;  ld.global.v2.u32 {w0, w1}, [a];  UNHALF2(c0, c1, w0)  UNHALF2(c2, c3, w1)
    add.f32 r, r, c0;  add.f32 g, g, c1;  add.f32 b, b, c2;  add.f32 w, w, c3;
    add.u32 i, i, 1;  setp.lt.u32 p, i, k;  @p bra LONE;  add.u32 j, j, 1;  setp.lt.u32 p, j, k;  @p bra LROW;
    mul.lo.u32 i, k, k;  cvt.rn.f32.u32 m, i;  rcp.approx.f32 m, m;  mul.f32 r, r, m;  mul.f32 g, g, m;  mul.f32 b, b, m;  mul.f32 w, w, m;
    HALF2(w0, r, g)  HALF2(w1, b, w)  mad.lo.u32 i, py, 64, px;  ld.param.u64 a, [c+48];  mul.wide.u32 from, i, 8;  add.u64 a, a, from;  st.global.v2.u32 [a], {w0, w1};
    ret;
}

SKYENTRY(shade)
{
    .reg .u32 px, py, i;  .reg .u64 a, o;  .reg .pred p;  .reg .f32 x, z, y, qx, qz, d, sum, step, sx, sy, sz, u, high;
    SKYINDEX(px, py)  SLAB
    ld.param.f32 step, [c+188];  ld.param.v2.f32 {x, z}, [c+240];  { .reg .u32 r_;  ld.param.u32 r_, [c+68];  add.u32 py, py, r_; }
    cvt.rn.f32.u32 u, px;  add.f32 u, u, -255.5;  fma.rn.f32 x, u, step, x;  cvt.rn.f32.u32 u, py;  add.f32 u, u, -255.5;  fma.rn.f32 z, u, step, z;
    ld.param.v4.f32 {sx, sy, sz, u}, [c+112];  mul.f32 u, sx, sx;  fma.rn.f32 u, sz, sz, u;  add.f32 u, u, 1.0;  sqrt.approx.f32 u, u;      // slope of the rays, their way per unit of height
    ld.param.f32 high, [c+100];  sub.f32 step, high, low;  mul.f32 step, step, 0.0625;  mov.f32 sum, 0.0;  mov.u32 i, 0;
THICK:
    cvt.rn.f32.u32 y, i;  add.f32 y, y, 0.5;  fma.rn.f32 y, y, step, low;  fma.rn.f32 qx, sx, y, x;  fma.rn.f32 qz, sz, y, z;
    DENSITY(d, qx, y, qz, 1)  add.f32 sum, sum, d;
    add.u32 i, i, 1;  setp.lt.u32 p, i, 16;  @p bra THICK;
    // light bounced through the cloud comes down as well: never quite dark
    min.f32 u, u, 3.0;  mul.f32 sum, sum, step;  mul.f32 sum, sum, u;  mul.f32 sum, sum, unit;  mul.f32 u, sum, -9.0;  ex2.approx.f32 u, u;  fma.rn.f32 u, u, 0.9, 0.1;
    mad.lo.u32 i, py, 512, px;  ld.param.u64 a, [c+56];  mul.wide.u32 o, i, 4;  add.u64 a, a, o;  st.global.f32 [a], u;
    ret;
}
#endif
