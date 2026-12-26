import re,subprocess
import os
FIELD=os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../src/field.ptx.S')
def feld():
    f=open(FIELD).read()
    mac=[];lines=f.split('\n');i=0
    while i<len(lines):
        if lines[i].startswith('#define'):
            b=[lines[i]]
            while b[-1].endswith('\\'): i+=1; b.append(lines[i])
            if not re.match(r'#define (RAY|FROM_EYE)\(',b[0]): mac.append('\n'.join(b))
        i+=1
    k=f[f.index('    and.b32 i, pos, 127;'):f.rindex('NOTHING:')]
    k=k.replace('HIT:\n    { .reg .u32 one','HIT:\n    { .reg .u32 one')
    for a in 'xyz': k=k.replace('-8.0, o%sA'%a,'-8.0, q%s'%a)
    k=k.replace('call (t), _optix_get_ray_tmin, ();  max.f32 t, t, v;','max.f32 t, v, 0.0;')
    k=k.replace('call (tmax), _optix_get_ray_tmax, ();','mov.f32 tmax, best;')
    k=k.replace('@p ret;','@p bra WALKED;').replace('NOTHING','WALKED')
    k=re.sub(r'\{ \.reg \.u32 one, r_;.*?\}\n    ret;','bra FOUND;',k,flags=re.S)
    m='\n'.join(mac).replace('@q_ ret;','@q_ bra WALKED;').replace('NOTHING','WALKED')
    assert '_optix' not in k+m,re.findall('.*_optix.*',k+m)
    return m,k
def funktion():
    m,k=feld()
    if 'define LEVEL' not in m: m+='\n#define LEVEL(L) .reg .f32 ox##L, oy##L, oz##L;\n'
    return m+'''
#define MARK 0x5a0000
ZAEHLDEF
#define TST(o, a, b, c, d) st.volatile.shared.v4.b32 [mk+MARK+o], {a, b, c, d};
#define TLD(o, a, b, c, d) ld.volatile.shared.v4.b32 {a, b, c, d}, [mk+MARK+o];
#define TBEGIN st.volatile.shared.u32 [mk+MARK+0x7000], c3;  st.volatile.shared.u32 [mk+MARK+0x7010], c3;  st.volatile.shared.u32 [mk+MARK+0x7030], c3;  st.volatile.shared.u32 [mk+MARK+0x7040], c3;  st.volatile.shared.u32 [mk+MARK+0x7050], c3;  st.volatile.shared.u32 [mk+MARK+0x7060], c3;  st.volatile.shared.u32 [mk+MARK+0x7070], c3;  st.volatile.shared.u32 [mk+MARK+0x7080], c3;  st.volatile.shared.u32 [mk+MARK+0x7090], c3;  st.volatile.shared.u32 [mk+MARK+0x70a0], c3;  st.volatile.shared.u32 [mk+MARK+0x70b0], c3; 
#define TASK TST(0x000, c0, c1, c2, c3) TST(0x040, Ox, Oy, Oz, zero) TST(0x050, Dx, Dy, Dz, best) TST(0x080, k0, k1, c2, c3)
#define TREPLY st.volatile.shared.u32 [mk+MARK+0x7020], c3; \\
    TLD(0x380, s0, s1, s2, s3) TLD(0x3c0, s4, s5, s6, s7) TLD(0x3d0, s8, s9, s10, s11) TLD(0x320, g0, g1, g2, g3) TLD(0x300, h0, h1, h2, h3)
#define RAYN(a) { .reg .f32 f_, n_;  .reg .pred q_;  abs.f32 f_, D##a;  setp.lt.f32 q_, f_, 1e-7;  mov.f32 n_, 1e-7;  copysign.f32 n_, D##a, n_;  selp.f32 d##a, n_, D##a, q_; \\
      rcp.approx.f32 r##a, d##a;  abs.f32 w##a, r##a;  setp.gt.f32 q_, d##a, 0.0;  selp.b32 up##a, 1, 0, q_;  selp.b32 s##a, 1, -1, q_; }
#define FROM_EYE(a, off, sum) { .reg .f32 f_, g_;  ld.const.f32 g_, [params+P_EYE+off];  sub.f32 f_, O##a, g_;  fma.rn.f32 f_, d##a, t, f_;  fma.rn.f32 sum, f_, f_, sum; }
.func (.param .align 16 .b8 r0[24]) trace(.param .b32 a0, .param .b32 a1, .param .b32 a2, .param .b32 a3, .param .b32 a4, .param .b32 a5, .param .b32 a6, .param .b32 a7, .param .b32 a8) NOINLINE
{
    .reg .f32 Ox, Oy, Oz, Dx, Dy, Dz, best, zero, qx, qy, qz;
    .reg .u32 c0, c1, c2, c3, k0, k1, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, h0, h1, h2, h3, g0, g1, g2, g3, mask, flags, cnt, word, here, hinst, hprim, h_a, h_b, hkind, ii, turns;
    .reg .u32 mk;  .reg .u64 as, leaf, insts, recs;
    .reg .pred many;
    .reg .u32 prim, inst, side, pos, first, list, i, k, n, ref, kind, axis, shape;
    .reg .u64 a, b, ma, mb, mc, md, masks;
    .reg .f32 dx, dy, dz, rx, ry, rz, wx, wy, wz, t, tmax, u, v, n0, n1, n2, f0, f1, f2;
    .reg .s32 upx, upy, upz, sx, sy, sz;
    .reg .pred p, sub, found, inside;
    .reg .f32 gx, gy, gz, ex, ey, ez;  .reg .s32 tox, toy, toz, atx, aty, atz, lox, loy, loz, size, mask_, moved;  .reg .u32 level, faceted;  .reg .u64 cur;  .reg .pred gox, goy, goz;
    .reg .u32 place, u0, seen;
    .reg .f32 pixel, limit, start;
    .reg .u64 exact;  .reg .u32 kinds;
    LEVEL(A) LEVEL(B) LEVEL(C) LEVEL(D)
    ld.param.f32 Ox, [a0];  ld.param.f32 Oy, [a1];  ld.param.f32 Oz, [a2];  ld.param.f32 Dx, [a3];  ld.param.f32 Dy, [a4];  ld.param.f32 Dz, [a5];
    ld.param.f32 best, [a6];  ld.param.b32 mask, [a7];  ld.param.b32 flags, [a8];
    mov.u32 hinst, 0xffffffff;  mov.u32 hprim, 0;  mov.u32 h_a, 0;  mov.u32 h_b, 0;  mov.u32 hkind, 0;  mov.f32 zero, 0.0;  mov.u32 c3, 0;  mov.u32 turns, 0;
    ld.const.u64 as, [params+0];  and.b64 as, as, -16;  { .reg .u32 w_;  mov.b32 w_, Dx;  and.b32 mk, w_, 0xffff0; }
    shl.b32 c0, mask, 24;  shl.b32 word, flags, 5;  and.b32 word, word, 0x80;  or.b32 c0, c0, word;  or.b32 k0, c0, 0x00030407;  or.b32 c0, c0, 0x00030207;
    mov.u32 c1, 0x5a455420;  mov.u32 k1, 0x5a400420;  shl.b32 c2, mask, 16;
    ld.global.u64 a, [as+0x20];  add.u64 a, a, as;  cvt.u32.u64 s0, a;  shr.u64 a, a, 32;  cvt.u32.u64 s1, a;  or.b32 s1, s1, 0x10000000;  mov.u32 s2, 0;  mov.u32 s3, 0;
    RAYN(x) RAYN(y) RAYN(z)
    TBEGIN TASK TST(0x200, s0, s1, s2, s3) TREPLY
ANSWER:
    ZAEHL(20)
    setp.ge.s32 p, h3, 0;  @p bra TRIANGLE;
    and.b32 word, h3, 0xfe000000;  and.b32 cnt, h3, 63;
    setp.eq.u32 p, word, 0xe0000000;  @p bra DONE;
    setp.ne.u32 p, word, 0xa0000000;  @p bra MORE;  setp.eq.u32 p, cnt, 0;  @p bra MORE;
    // a leaf: boxes of one tile of the field
    and.b32 h1, h1, 0x7fff;  cvt.u64.u32 leaf, h1;  shl.b64 leaf, leaf, 32;  cvt.u64.u32 a, h0;  or.b64 leaf, leaf, a;  shl.b64 leaf, leaf, 3;
    sub.u32 here, g0, 1;  ld.const.u64 insts, [params+336];  mad.wide.u32 a, here, 80, insts;
    ld.global.f32 qx, [a+12];  ld.global.f32 qy, [a+28];  ld.global.f32 qz, [a+44];  ld.global.u32 inst, [a+48];
    sub.f32 qx, Ox, qx;  sub.f32 qy, Oy, qy;  sub.f32 qz, Oz, qz;
    and.b32 seen, mask, 2;  shr.u32 side, inst, 27;  shl.b32 side, side, 3;  setp.eq.u32 p, side, 0;  selp.b32 seen, 2, seen, p;  and.b32 inst, inst, 0x7ffffff;
BOX:
    ZAEHL(22)
    ld.global.u32 ii, [leaf];  add.u64 leaf, leaf, 8;  sub.u32 cnt, cnt, 1;  add.u32 prim, ii, inst;
    ld.const.u64 recs, [params+P_RECORDS];  mad.wide.u32 a, prim, 12, recs;  ld.global.u32 pos, [a];  ld.global.u32 first, [a+4];  ld.global.u32 list, [a+8];  ld.const.u64 masks, [params+P_MASKS];
'''+k+'''
    bra WALKED;
FOUND:
    ZAEHL(24)
    mov.f32 best, t;  mov.u32 hinst, here;  mov.u32 hprim, ii;  mov.u32 h_a, axis;  mov.u32 h_b, kind;  mov.u32 hkind, 1;
    and.b32 word, flags, 4;  setp.ne.u32 p, word, 0;  @p bra DONE;
WALKED:
    setp.ne.u32 p, cnt, 0;  @p bra BOX;
    bra MORE;
TRIANGLE:
    ZAEHL(26)
    and.b32 word, h1, 0x7fffffff;  mov.b32 best, word;  sub.u32 hinst, g0, 1;  and.b32 h_a, h2, 0x7fffffff;  mov.b32 h_b, h3;  mov.u32 hkind, 254;
    shr.u32 word, h0, 29;  shl.b32 word, word, 2;  mov.u32 i, 0x10000000;  shr.u32 i, i, word;  sub.u32 i, i, 1;  and.b32 hprim, h0, i;
    setp.lt.u32 p, h0, 0xa0000000;  @p bra NUMBERED;  and.b32 hprim, h0, 255;  setp.lt.u32 p, h0, 0xc0000000;  @p bra NUMBERED;  mov.u32 hprim, 0xffffffff;
NUMBERED:
    and.b32 word, flags, 4;  setp.ne.u32 p, word, 0;  @p bra DONE;
MORE:
    add.u32 turns, turns, 1;  setp.gt.u32 p, turns, 4000;  @p bra DONE;
    setp.eq.u32 p, s1, 0;  @p bra DONE;
    TBEGIN TASK TST(0x100, s0, s1, s2, s3) TST(0x180, s4, s5, s6, s7) TST(0x190, s8, s9, s10, s11) TREPLY
    bra ANSWER;
DONE:
    st.param.f32 [r0], best;  st.param.b32 [r0+4], hinst;  st.param.b32 [r0+8], hprim;  st.param.b32 [r0+12], h_a;  st.param.b32 [r0+16], h_b;  st.param.b32 [r0+20], hkind;
    ret;
}
'''

import os
_f=funktion
def funktion():
    d='#define ZAEHL(i)'
    if os.environ.get('ZAHL')=='2': d='#define ZAEHL(i) { .reg .u32 am_, l_, o_; .reg .u64 z_, y_, e_; .reg .pred f_; mov.u64 z_, zahl; mov.u64 e_, 1; atom.global.add.u64 y_, [z_+i*16], e_; activemask.b32 am_; bfind.u32 l_, am_; mov.u32 o_, %laneid; setp.eq.u32 f_, l_, o_; @f_ atom.global.add.u64 y_, [z_+i*16+8], e_; }'
    return _f().replace('ZAEHLDEF',d)
_g=funktion
def funktion():
    s=_g();k=os.environ.get('KNOCK','')
    def r(a,b):
        nonlocal s
        assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b)
    if k=='1': r('    // which cell: one for the whole brick, or a list','    mov.u32 kind, 5; bra FOUND;')
    if k=='2': r('KNOWN:','KNOWN: mov.u32 kind, ref; bra FOUND;')
    if k=='3': r('VISIBLE:','VISIBLE: bra FOUND;')
    if k=='6': r('VISIBLE:','VISIBLE: { .reg .pred n_; setp.neu.f32 n_, Ox, 77.125; @n_ bra FOUND; }')
    if k=='7': r('setp.ne.u64 p, exact, 0;  setp.lt.and.f32 p, pixel, 1.0, p;  @p bra TRIANGLES;','setp.ne.u64 p, exact, 7; @p bra FOUND; setp.ne.u64 p, exact, 0;  setp.lt.and.f32 p, pixel, 1.0, p;  @p bra TRIANGLES;')
    if k=='4': r('setp.lt.and.f32 p, pixel, 1.0, p;  @p bra TRIANGLES;','setp.lt.and.f32 p, pixel, 1.0, p;  @p bra FOUND;')
    if k=='5': r('EXACT:','EXACT: bra FOUND;')
    return s

_h=funktion
def funktion():
    s=_h()
    if os.environ.get('ZAHL')=='2':
        d='{ .reg .u32 am_, l_, o_; .reg .u64 z_, y_, e_; .reg .pred f_; mov.u64 z_, zahl; mov.u64 e_, 1; atom.global.add.u64 y_, [z_+%d], e_; activemask.b32 am_; bfind.u32 l_, am_; mov.u32 o_, %%laneid; setp.eq.u32 f_, l_, o_; @f_ atom.global.add.u64 y_, [z_+%d], e_; }'
        for i,l in ((1,'BRICK'),(2,'CELL'),(3,'KNOWN'),(4,'EXACT'),(5,'PART'),(6,'WALK'),(7,'VOXEL'),(8,'TRIANGLES'),(9,'FACETS'),(10,'FACET'),(11,'PARTS'),(12,'SOUGHT')):
            if not re.search(r'\n *'+l+':',s): continue
            s=re.sub(r'(\n *)'+l+':',lambda m:m[0]+' '+d%(i*16,i*16+8),s,count=1)
    return s

_i=funktion
def funktion():
    s=_i()
    if not os.environ.get('HALT'): return s
    def r(a,b,n=1):
        nonlocal s
        assert s.count(a)==n,(a,s.count(a));s=s.replace(a,b)
    # der Zustand des RT-Kerns und der beste Treffer warten im Gruppenspeicher, nicht in Registern
    r('.func (','.shared .align 16 .b8 halt[4608];\n.func (')
    r('    RAYN(x) RAYN(y) RAYN(z)','    .reg .u32 hs;  { .reg .u32 a_, b_;  mov.u32 a_, %tid.x;  mov.u32 b_, %tid.y;  mad.lo.u32 a_, b_, 8, a_;  mov.u32 b_, halt;  mad.lo.u32 hs, a_, 72, b_; }\n    st.shared.u32 [hs+48], hinst;  st.shared.u32 [hs+52], hprim;  st.shared.u32 [hs+56], h_a;  st.shared.u32 [hs+60], h_b;  st.shared.u32 [hs+64], hkind;\n    RAYN(x) RAYN(y) RAYN(z)')
    r('ANSWER:\n','ANSWER:\n'+'  '.join('st.shared.u32 [hs+%d], s%d;'%(4*i,i) for i in range(12))+'\n')
    r('    setp.eq.u32 p, s1, 0;  @p bra DONE;','    ld.shared.u32 s1, [hs+4];  setp.eq.u32 p, s1, 0;  @p bra DONE;\n    '+'  '.join('ld.shared.u32 s%d, [hs+%d];'%(i,4*i) for i in range(12) if i!=1))
    merk='  st.shared.u32 [hs+48], hinst;  st.shared.u32 [hs+52], hprim;  st.shared.u32 [hs+56], h_a;  st.shared.u32 [hs+60], h_b;  st.shared.u32 [hs+64], hkind;'
    r('mov.u32 h_b, kind;  mov.u32 hkind, 1;','mov.u32 h_b, kind;  mov.u32 hkind, 1;'+merk)
    r('NUMBERED:\n','NUMBERED:\n  '+merk+'\n')
    r('DONE:\n','DONE:\n    ld.shared.u32 hinst, [hs+48];  ld.shared.u32 hprim, [hs+52];  ld.shared.u32 h_a, [hs+56];  ld.shared.u32 h_b, [hs+60];  ld.shared.u32 hkind, [hs+64];\n')
    return s

_j=funktion
def funktion():
    s=_j()
    if not os.environ.get('PARK'): return s
    def r(a,b,n=1):
        nonlocal s
        assert s.count(a)==n,(a,s.count(a));s=s.replace(a,b)
    # eigener Schritt fuer die feinen Stufen: endet am Kastenrand ueber PARKED_OUT
    i=s.index('#define STEP(L');e=i
    while True:
        e=s.index('\n',e)
        if s[e-1]!='\\': break
        e+=1
    m=s[i:e+1];s=s[:e+1]+m.replace('#define STEP(','#define STEPIN(').replace('bra WALKED','bra OUT_S')+s[e+1:]
    a='setp.eq.u32 p, shape, 0xffffffff;  @p bra HIT;'
    if a not in s: a='setp.eq.u32 p, shape, 0xffffffff;  @p bra FOUND;'
    i=s.index(a)+len(a); j=s.index('CELL_NEXT:')
    b=s[i:j]
    f=[x+l for l in 'AB' for x in('ox','oy','oz','tx','ty','tz','ix','iy','iz')]+['first','list','cnt','here','inst','side','seen','n']
    d=['ma','mb','leaf','masks']
    if os.environ['PARK']=='2': f+=['s%d'%q for q in range(12)]+['hinst','hprim','h_a','h_b','hkind']
    ab='';zu='';o=0
    for x in d: ab+=' st.local.b64 [halt+%d], %s;'%(o,x);zu+=' ld.local.b64 %s, [halt+%d];'%(x,o);o+=8
    for x in f: ab+=' st.local.b32 [halt+%d], %s;'%(o,x);zu+=' ld.local.b32 %s, [halt+%d];'%(x,o);o+=4
    b=b.replace('bra CELL_NEXT','bra NEXT_S').replace(', CELL_NEXT)',', NEXT_S)').replace('bra HIT;','bra HIT_S;').replace('bra FOUND;','bra HIT_S;').replace('bra WALKED','bra OUT_S').replace('STEP(C','STEPIN(C').replace('STEP(D','STEPIN(D')
    b=b.replace('\nHIT:\n','\nHIT:\n',1)
    # VOXEL faellt in HIT hinein: den gemeinsamen Ausgang ans Ende legen
    k=b.index('HIT:\n') if 'HIT:\n' in b else -1
    if k>=0: z=b.index('\n',k+5); rest=b[k+5:z]; b=b[:k]+'    bra HIT_S;'+b[z:]
    else: rest='    bra FOUND;'
    rest='    bra FOUND;'
    b+='HIT_S:\n'+zu+'\nHIT:\n'+rest+'\nOUT_S:\n'+zu+'\n    bra WALKED;\nNEXT_S:\n'+zu+'\n'
    s=s[:i]+'\n'+ab+'\n'+b+s[j:]
    r('    .reg .pred p, sub, found, inside;','    .local .align 16 .b8 halt[256];  .reg .pred p, sub, found, inside;')
    return s
