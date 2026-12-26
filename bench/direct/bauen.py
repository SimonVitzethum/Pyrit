# bauen.py RAYS.ptx ZIEL.ptx: `__raygen__bounce` als CUDA-Kernel, dessen Warps sich ihre Bahnen selbst holen
import sys,re,subprocess,os
from trace import funktion
q,ziel=sys.argv[1:3];WER=sys.argv[3] if len(sys.argv)>3 else 'bounce'
s=open(q).read();a=s.index('.visible .entry __raygen__%s()'%WER);e=s.index('.visible .entry',a+20);k=s[a:e]
k=k.replace('.visible .entry __raygen__%s()\n{'%WER,'.visible .entry render()\n{\n    .reg .u32 H_inst, H_prim, H_a, H_b, H_kind;  .reg .f32 H_t;\n    mov.u32 H_inst, 0xffffffff; mov.u32 H_prim, 0; mov.u32 H_a, 0; mov.u32 H_b, 0; mov.u32 H_kind, 0; mov.f32 H_t, 0.0;'+(' .reg .u32 H_n; mov.u32 H_n, 0; { .reg .u32 l_, a_; mov.u32 l_, %warpid; shl.b32 l_, l_, 2; mov.u32 a_, wsh; add.u32 l_, l_, a_; st.shared.u32 [l_], H_n; }' if os.environ.get('ZAHL') else ''),1)
n=[0]
F=funktion().replace('NOINLINE','')
F=subprocess.run('zig cc -E -P -undef -nostdinc -x c -'.split(),input=F,capture_output=True,text=True,check=True).stdout
B=F[F.index('.func'):];B=B[B.index('{')+1:B.rindex('}')]
def spur(m):
    v=[x.strip() for x in m[1].split(',')][2:13];X=v[0:6];tmx,msk,flg=v[7],v[9],v[10]
    t='{ '+' '.join('mov.f32 T_%d, %s;'%(i,x) for i,x in enumerate(X+[tmx]))+' mov.b32 T_7, %s; mov.b32 T_8, %s; mov.u32 T_res, %d; bra TRACE_; } RES_%d:'%(msk,flg,n[0],n[0])
    n[0]+=1;return t
k=re.sub(r'call \(g0[^)]*\), _optix_hitobject_traverse, \(([^)]*)\);',spur,k)
k=re.sub(r'call \((\w+)\), _optix_hitobject_is_hit, \(\);',r'{ .reg .pred y_; setp.ne.s32 y_, H_inst, -1; selp.b32 \1, 1, 0, y_; }',k)
k=re.sub(r'call \((\w+)\), _optix_hitobject_get_ray_tmax, \(\);',r'mov.f32 \1, H_t;',k)
k=re.sub(r'call \((\w+)\), _optix_hitobject_get_hitkind, \(\);',r'mov.u32 \1, H_kind;',k)
k=re.sub(r'call \((\w+)\), _optix_hitobject_get_primitive_idx, \(\);',r'mov.u32 \1, H_prim;',k)
k=re.sub(r'call \((\w+)\), _optix_hitobject_get_instance_idx, \(\);',r'mov.u32 \1, H_inst;',k)
k=re.sub(r'call \((\w+)\), _optix_hitobject_get_instance_id, \(\);',r'{ .reg .u64 y_; ld.const.u64 y_, [params+336]; mad.wide.u32 y_, H_inst, 80, y_; ld.global.u32 \1, [y_+48]; }',k)
k=re.sub(r'call \((\w+)\), _optix_hitobject_get_attribute, \(zero_\);',r'mov.u32 \1, H_a;',k)
k=re.sub(r'call \((\w+)\), _optix_hitobject_get_attribute, \(one_\);',r'mov.u32 \1, H_b;',k)
k=re.sub(r'call \(([^)]*)\), _optix_hitobject_get_(?:sphere_data|linear_curve_vertex_data), \(\);',lambda m:' '.join('mov.f32 %s, 0.0;'%x.strip() for x in m[1].split(',')),k)
k=k.replace('call (i), _optix_get_launch_index_x, ();','mov.u32 i, Q_i;',1)
# Bahn Q_i -> Bildpunkt: Kacheln zu 8 x 4, damit ein Warp beisammen beginnt
k=k.replace('call (px), _optix_get_launch_index_x, ();','{ .reg .u32 b_, z_; ld.const.u32 b_, [params+120]; add.u32 b_, b_, 7; shr.u32 b_, b_, 3; shr.u32 z_, Q_i, 5; div.u32 py, z_, b_; mul.lo.u32 px, py, b_; sub.u32 px, z_, px; shl.b32 px, px, 3; and.b32 z_, Q_i, 7; add.u32 px, px, z_; shl.b32 py, py, 2; bfe.u32 z_, Q_i, 3, 2; add.u32 py, py, z_; }',1)
k=k.replace('call (py), _optix_get_launch_index_y, ();','{ .reg .u32 b_; .reg .pred q_; ld.const.u32 b_, [params+120]; setp.ge.u32 q_, px, b_; ld.const.u32 b_, [params+124]; setp.ge.or.u32 q_, py, b_, q_; @q_ ret; }',1)
assert '_optix' not in k,re.findall(r'.{80}_optix.{60}',k)[:3]
from flach import flach

k=k[k.index('{')+1:k.rindex('}')];k=re.sub(r'\bret;','bra FERTIG;',k);k=k.replace('bra TRACE_;','bra RUNDE;')
r1,c1=flach(k,'')
b=B
for i in range(7): b,c=re.subn(r'ld\.param\.f32 (\w+), \[a%d\];'%i,r'mov.f32 \1, T_%d;'%i,b);assert c==1
for i in(7,8): b,c=re.subn(r'ld\.param\.b32 (\w+), \[a%d\];'%i,r'mov.b32 \1, T_%d;'%i,b);assert c==1
for o,h in (('','H_t'),('+4','H_inst'),('+8','H_prim'),('+12','H_a'),('+16','H_b'),('+20','H_kind')):
    b,c=re.subn(r'st\.param\.[bf]32 \[r0%s\], (\w+);'%re.escape(o),r'mov.b32 %s, \1;'%h,b);assert c==1,o
b,c=re.subn(r'\bret;','bra BACK_;',b);assert c==1
# Der Anfang einer Bahn endet bei VOLL, nicht bei RUNDE: sonst warten neue und alte Bahnen an zwei Treffpunkten
j=c1.index('RES_0:');c1=c1[:j].replace('bra RUNDE','bra VOLL').replace('bra FERTIG','bra LEER0')+c1[j:]
r2,c2=flach(b,'t_')
N=n[0]
decl='.reg .f32 '+', '.join('T_%d'%i for i in range(7))+'; .reg .b32 T_7, T_8; .reg .u32 T_res, Q_i, Q_n, Q_m, Q_r, Q_b, Q_l, Q_w; .reg .u64 Q_p, Q_o; .reg .pred live_, leer_, any_, q1_;'
kopf="""
    ld.const.u32 Q_n, [params+120]; ld.const.u32 Q_m, [params+124]; mul.lo.u32 Q_n, Q_n, Q_m; ld.const.u64 Q_p, [params+896]; mad.wide.u32 Q_p, Q_n, 40, Q_p; ld.global.u32 Q_n, [Q_p]; add.u64 Q_p, Q_p, 4;
    mov.u32 T_res, 0; setp.ne.u32 live_, 0, 0; setp.ne.u32 leer_, 0, 0;
RUNDE:
    // alle 32 Bahnen treffen sich hier vor jeder Strahlrunde
    not.pred q1_, live_; vote.sync.ballot.b32 Q_m, q1_, 0xffffffff;
    setp.eq.or.u32 any_, Q_m, 0, leer_; @any_ bra.uni VOLL;
    popc.b32 Q_w, Q_m; mov.u32 Q_l, %lanemask_lt; and.b32 Q_l, Q_l, Q_m; popc.b32 Q_r, Q_l;
    setp.eq.and.u32 any_, Q_r, 0, q1_; mov.u32 Q_b, 0; @any_ atom.global.add.u32 Q_b, [Q_p], Q_w;
    neg.s32 Q_l, Q_m; and.b32 Q_l, Q_l, Q_m; bfind.u32 Q_l, Q_l; shfl.sync.idx.b32 Q_b, Q_b, Q_l, 31, 0xffffffff;
    setp.ge.u32 leer_, Q_b, Q_n;
    @!q1_ bra VOLL;
    add.u32 Q_i, Q_b, Q_r; setp.lt.u32 live_, Q_i, Q_n; @!live_ bra VOLL;
"""
schluss="""
FERTIG:
    setp.ne.u32 live_, 0, 0; bra RUNDE;
LEER0:
    setp.ne.u32 live_, 0, 0;
VOLL:
    vote.sync.any.pred any_, live_, 0xffffffff; @!any_ bra ENDE_; @!live_ bra RUNDE;
"""+c2+"""
BACK_:
    brx.idx T_res, ZIELE_;
ENDE_:
    vote.sync.all.pred any_, leer_, 0xffffffff; @!any_ bra RUNDE;
    ret;
"""
if WER=='render': kopf=kopf.replace('ld.global.u32 Q_n, [Q_p]; add.u64 Q_p, Q_p, 4;','add.u64 Q_p, Q_p, 8; ld.const.u32 Q_n, [params+120]; add.u32 Q_n, Q_n, 7; shr.u32 Q_n, Q_n, 3; add.u32 Q_m, Q_m, 3; shr.u32 Q_m, Q_m, 2; mul.lo.u32 Q_n, Q_n, Q_m; shl.b32 Q_n, Q_n, 5;');assert WER!='render' or 'add.u64 Q_p, Q_p, 8' in kopf
ziele='ZIELE_: .branchtargets '+', '.join('RES_%d'%i for i in range(N))+';\n'
r1=r1.replace('.reg .u32 H_inst','.reg .u32 H_inst')
open(ziel,'w').write('.version 9.0\n.target sm_120\n.address_size 64\n.const .align 16 .b8 params[944];\n.visible .entry render()\n{\n'+r1+r2+decl+'\n'+ziele+kopf+c1+schluss+'}\n')
