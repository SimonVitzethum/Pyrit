"""Sucht im fertigen PTX Register, die auf irgendeinem Weg gelesen werden, bevor sie geschrieben sind.

    python3 bench/uninit.py .zig-cache/o/*/rays3.ptx
"""
import re,sys
t=open(sys.argv[1]).read()
t=re.sub(r'//[^\n]*','',t); t=re.sub(r'/\*.*?\*/','',t,flags=re.S)
reg=re.compile(r'%?[A-Za-z_$][\w$]*')
for fm in re.finditer(r'\.(entry|func)\b[^{;]*\{',t):
    i=fm.end(); d=1; j=i
    while d: d+= {'{':1,'}':-1}.get(t[j],0); j+=1
    body=t[i:j-1]; name=re.search(r'([\w$]+)\s*\(\s*(?:\.param[^()]*)?\)\s*\{$',fm.group(0)); name=name.group(1) if name else fm.group(0)[:60]
    # Bereiche auflösen: jedes Register bekommt einen eigenen Namen
    scopes=[{}]; ins=[]; labels={}; uid=0; path=(0,); sid=0; dup=0
    toks=re.findall(r'\{|\}|[^{};]*;|[\w$]+\s*:(?!:)',re.sub(r'\{([^{};]*)\}',r'<\1>',body))
    def res(n):
        for s in reversed(scopes):
            if n in s: return s[n]
    for k in toks:
        k=k.strip()
        while (m:=re.match(r'([\w$]+)\s*:(?!:)\s*',k)): dup+=(path,m.group(1)) in labels; labels[path,m.group(1)]=len(ins); k=k[m.end():]
        if k=='{': scopes.append({}); sid+=1; path=path+(sid,); continue
        if k=='}': scopes.pop(); path=path[:-1]; continue
        k=k.rstrip(';').strip()
        if not k: continue
        if k.startswith('.reg'):
            for n in re.sub(r'\.reg|\.\w+','',k).split(','):
                n=n.strip(); m=re.match(r'(.*)<(\d+)>',n); uid+=1
                if m:
                    for q in range(int(m.group(2))): scopes[-1][m.group(1)+str(q)]=f'{m.group(1)}{q}#{uid}'
                else: scopes[-1][n]=f'{n}#{uid}'
            continue
        if k[0]=='.' : continue
        p=None; m=re.match(r'@(!?)([\w%$]+)\s*',k)
        if m: p=(m.group(1),res(m.group(2))); k=k[m.end():]
        op,_,a=k.partition(' '); tgt=re.search(r'([\w$]+)\s*$',a).group(1) if op.startswith('bra') else None
        defs=[];uses=[p[1]] if p else []
        if tgt is None:
            if op.startswith('call'):
                m=re.match(r'\s*\(([^)]*)\)\s*,(.*)',a,re.S)
                if m: defs=[res(x) for x in reg.findall(m.group(1))]; a=m.group(2)
                uses+=[res(x) for x in reg.findall(a)]
            else:
                store=op.split('.')[0] in('st','sust','trap','ret','exit','prefetch')
                if store: uses+=[res(x) for x in reg.findall(a)]
                else:
                    a=a.strip()
                    if a[:1]=='<' or a[:1]=='(' : e=a.index('>' if a[0]=='<' else ')')+1; f,r=a[:e],a[e:]
                    else: f,_,r=a.partition(',')
                    defs=[res(x) for x in reg.findall(f)]; uses+=[res(x) for x in reg.findall(r)]
        ins.append((op,p,[x for x in defs if x],[x for x in uses if x],tgt and (path,tgt),k))
    n=len(ins)
    def find(t):
        q,l=t
        while q:
            if (q,l) in labels: return labels[q,l]
            q=q[:-1]
        print('Marke außer Sicht',t)
    if n<20: continue
    # sicher geschrieben (Schnitt über alle Wege); bedingtes Schreiben merkt sich das Prädikat nicht -> "vielleicht"
    ALL=None; have=[None]*(n+1); have[0]=frozenset(); work=[0]
    strict=len(sys.argv)>2
    while work:
        x=work.pop()
        if x>=n: continue
        op,p,de,us,tg,k=ins[x]; out=have[x]
        if not(p and strict): out=out|set(de)
        nx=[]
        o=op.split('.')[0]
        if tg is not None:
            g=find(tg); g is not None and nx.append(g)
            if p: nx.append(x+1)
        elif o in('ret','exit','trap') and not p: pass
        else: nx.append(x+1)
        for y in nx:
            z=out if have[y] is None else have[y]&out
            if z!=have[y]: have[y]=frozenset(z); work.append(y)
    seen={}
    for x in range(n):
        if have[x] is None: continue
        for u in ins[x][3]:
            if u not in have[x]: seen.setdefault(u,[x,ins[x][5]])
    print('doppelt',dup); print(name,n,'Befehle,',len(seen),'vielleicht nie geschrieben')
    for u,(x,k) in sorted(seen.items(),key=lambda e:e[1][0])[:40]: print('  ',x,u,'|',k[:100])
