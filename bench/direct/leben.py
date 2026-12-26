# leben.py: Lebendigkeit im flachen PTX (nach flach.py)
import re
name=re.compile(r'(?<![\w.$])%?[A-Za-z_$][\w$]*')
class Kern:
    def __init__(k,s,pfad=False):
        b0=s.index('{',s.index('.visible .entry render'))+1;b1=s.rindex('}')
        k.kopf,t,k.ende=s[:b0],re.sub(r'//[^\n]*','',s[b0:b1]),s[b1:]
        k.typ={}
        for m in re.finditer(r'\.reg \.(\w+) ([^;]*);',t):
            for x in m[2].split(','): k.typ[x.strip()]=m[1]
        k.t=t;k.I=[(m[1],(m[2] or '').strip(),m.start(),m.end()) for m in re.finditer(r'(?:\s*([A-Za-z_$][\w$]*):(?!:))|([^;]*;)',t)]
        k.N=len(k.I);k.lab={x[0]:i for i,x in enumerate(k.I) if x[0]}
        N=k.N;k.use=[set() for _ in range(N)];k.df=[set() for _ in range(N)];k.may=[set() for _ in range(N)];k.succ=[[] for _ in range(N)]
        R=lambda x:[y for y in name.findall(x) if y in k.typ]
        for i,(l,a,_,_) in enumerate(k.I):
            if l or a.startswith('.'): k.succ[i]=[i+1];continue
            g=re.match(r'@!?([\w$]+)\s+',a);c=a[g.end():] if g else a
            op=c.split()[0].rstrip(';')
            if g: k.use[i]|={g[1]}
            if op.startswith('bra'): k.succ[i]=[k.lab[c.split()[1].rstrip(';')]]+([i+1] if g else []);continue
            if op=='brx.idx': k.use[i]|=set(R(c));k.succ[i]=[k.lab[x] for x in k.lab if re.fullmatch(r'RES_\d+',x)];continue
            if op=='ret': k.succ[i]=[i+1] if g else [];continue
            k.succ[i]=[i+1];r=c[len(op):]
            if op.startswith('st'): k.use[i]|=set(R(r));continue
            if r.lstrip().startswith('{'): z=r.index('}');d,q=r[:z],r[z:]
            elif '|' in r.split(',')[0]: d,_,q=r.partition(',')
            else: d,_,q=r.partition(',')
            k.use[i]|=set(R(q));k.may[i]=set(R(d))
            if not g: k.df[i]=set(R(d))
        if pfad: # nur der Pfad selbst: jede Strahlstelle geht unmittelbar in ihrer Fortsetzung weiter
            z=None
            for i,(l,a,_,_) in enumerate(k.I):
                m=re.match(r'mov\.u32 T_res, (\d+);',a)
                if m: z=m[1]
                if re.fullmatch(r'bra (RUNDE|VOLL);',a): k.succ[i]=[k.lab['RES_'+z]] if z and i and k.I[i-1][1].startswith('mov.u32 T_res') else []
        k.IN=[set() for _ in range(N+1)];ch=True
        while ch:
            ch=False
            for i in range(N-1,-1,-1):
                o=set()
                for j in k.succ[i]: o|=k.IN[j]
                n=k.use[i]|(o-k.df[i])
                if n!=k.IN[i]: k.IN[i]=n;ch=True
        k.DA=[set() for _ in range(N+1)];ch=True
        while ch:
            ch=False
            for i in range(N):
                o=k.DA[i]|k.may[i]
                for j in k.succ[i]:
                    if not o<=k.DA[j]: k.DA[j]|=o;ch=True
    def live(k,i): return {x for x in k.IN[i]&k.DA[i] if k.typ[x]!='pred'}
    def worte(k,m): return sum(2 if k.typ[x].endswith('64') else 1 for x in m)
