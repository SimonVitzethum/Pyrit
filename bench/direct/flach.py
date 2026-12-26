import re
TOK=re.compile(r'[%.]?[A-Za-z_$][\w$]*|0[xfFdD][0-9a-fA-F]+|\d[\w.]*|[{}:;]|\s+|.',re.S)
def flach(t,vor):
    """Bloecke aufloesen: innere Namen eindeutig machen, Klammern weg. t = Rumpf ohne aeussere Klammern"""
    T=TOK.findall(t);zu={};st=[];last=';'
    art=[None]*len(T)
    for i,x in enumerate(T):
        if x=='{':
            v=last not in ';{}:' ; st.append((i,v)); art[i]='v' if v else 's'
            last='x' if v else '{'
        elif x=='}':
            j,v=st.pop(); art[i]='v' if v else 's'; last='x' if v else '}'
        elif not x.isspace(): last=x
    marken={};sid=0;st=[0];sc=[0]*len(T);n=0
    for i,x in enumerate(T):
        if art[i]=='s' and x=='{': n+=1;st.append(n)
        sc[i]=st[-1]
        if art[i]=='s' and x=='}': st.pop()
        if x==':' and re.match(r'[A-Za-z_]',T[i-1]) and not T[i-1].startswith('RES_'): marken.setdefault(st[-1],set()).add(T[i-1])
    um=[({m:vor+m for m in marken.get(0,())})];out=[];ids=[0];i=0;inreg=False;typ=False;n=0
    for i,x in enumerate(T):
        if art[i]=='s':
            if x=='{': n+=1;ids.append(n);um.append({m:'%s%s_%d'%(vor,m,n) for m in marken.get(n,())})
            else: um.pop();ids.pop()
            out.append(' ');continue
        if x=='.reg': inreg=True
        elif x==';': inreg=False
        elif re.match(r'[A-Za-z_]',x) and not (i+1<len(T) and T[i+1][0]=='.' and not inreg):
            if inreg: um[-1][x]=vor+x if ids[-1]==0 else '%s%s_%d'%(vor,x,ids[-1])
            for u in reversed(um):
                if x in u: x=u[x];break
        out.append(x)
    s=''.join(out);regs=[]
    s=re.sub(r'\.reg [^;]*;',lambda m:regs.append(m[0]) or '',s)
    return '\n'.join(regs),s
