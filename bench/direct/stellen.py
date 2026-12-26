# stellen.py EIN AUS [bleibt,..]: was nach einem Strahl noch gebraucht wird, wartet je Strahlstelle im Speicher statt in Registern
import re,sys
from leben import Kern
s=open(sys.argv[1]).read();k=Kern(s,True);bleibt=set(sys.argv[3].split(',')) if len(sys.argv)>3 else set()
defs={}
for i in range(k.N):
    for x in k.may[i]: defs.setdefault(x,[]).append(k.I[i][1])
konst={x:d[0] for x,d in defs.items() if len(d)==1 and re.fullmatch(r'ld\.const\.[ubf]\d+ [\w$]+, \[params\+\d+\];',d[0])}
for x,d in defs.items():
    if len(d)==1 and (m:=re.fullmatch(r'ld\.const\.v4\.f32 \{([^}]*)\}, \[params\+(\d+)\];',d[0])): # konst4
        n=[y.strip() for y in m[1].split(',')].index(x);konst[x]=f'ld.const.f32 {x}, [params+{int(m[2])+4*n}];'
ein=[];gr=0
for l,i in k.lab.items():
    if not re.fullmatch(r'RES_\d+',l): continue
    w=k.live(i);w={x for x in w if not re.match('H_|Q_|T_',x)}-bleibt
    pr=[x for x in k.IN[i]&k.DA[i] if k.typ[x]=='pred' and x not in('live_','leer_')]
    c={x for x in w if x in konst};w-=c
    sv=ld='';o=0
    for x in sorted(x for x in w if k.typ[x].endswith('64')): sv+=f' st.volatile.local.b64 [PARK_+{o}], {x};';ld+=f' ld.volatile.local.b64 {x}, [PARK_+{o}];';o+=8
    while o%16:o+=4
    for ty in sorted({k.typ[x] for x in w if not k.typ[x].endswith('64')}):
        q=sorted(x for x in w if k.typ[x]==ty)
        while q:
            z,q=q[:4],q[4:]
            if len(z)==4: sv+=f' st.volatile.local.v4.{ty} [PARK_+{o}], {{{", ".join(z)}}};';ld+=f' ld.volatile.local.v4.{ty} {{{", ".join(z)}}}, [PARK_+{o}];'
            else:
                for n,x in enumerate(z): sv+=f' st.volatile.local.{ty} [PARK_+{o+4*n}], {x};';ld+=f' ld.volatile.local.{ty} {x}, [PARK_+{o+4*n}];'
            o+=16
    ld+=' '+' '.join(konst[x] for x in sorted(c))
    n=l[4:];print(l,'geparkt',k.worte(w),'neu geladen',k.worte(c),'Praedikate',pr,'|',' '.join(sorted(w)));gr=max(gr,o)
    a=[q for q in range(k.N) if re.match(r'mov\.u32 T_res, %s;'%n,k.I[q][1]) and q>k.lab['RUNDE']]
    assert len(a)==1
    ein+=[(k.I[a[0]][2],sv),(k.I[i][3],ld)]
t=k.t
for p,x in sorted(ein,reverse=True): t=t[:p]+' '+x+'\n'+t[p:]
open(sys.argv[2],'w').write((k.kopf+f'\n.local .align 16 .b8 PARK_[{gr+16}];\n'+t+k.ende).replace('.version 9.0','.version 9.1',1))
