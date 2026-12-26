# setze.py EIN AUS KERNEL: Platzhalterpaare werden RT-Befehle, alles andere bleibt an seinem Platz
import sys,struct,re,subprocess
ein,aus,kern=sys.argv[1:4]
b=bytearray(open(ein,'rb').read())
shoff,=struct.unpack_from('<Q',b,40);n,sn=struct.unpack_from('<HH',b,60)
S=[struct.unpack_from('<IIQQQQIIQQ',b,shoff+64*i) for i in range(n)]
nam=lambda i:bytes(b[S[sn][4]+S[i][0]:]).split(b'\0')[0].decode()
sec=[S[i] for i in range(n) if nam(i)=='.text.'+kern][0];off,size=sec[4],sec[5]
txt=subprocess.run(['/opt/cuda/bin/cuobjdump','-sass',ein],capture_output=True,text=True).stdout
asm={int(m[1],16):m[2] for m in re.finditer(r'/\*([0-9a-f]{4,})\*/\s+(.*?;)',txt)}
C=[list(struct.unpack_from('<QQ',b,off+16*i)) for i in range(size//16)]
MARK=0x5a0000;OPEN,FUSE,GO=0x7000,0x7010,0x7020
def marke(i):
    lo=C[i][0]
    if (lo&0xfff) not in(0x988,0x984,0x388): return None
    o=lo>>40&0xffffff
    return o-MARK if MARK<=o<MARK+0x8000 else None
takt=lambda c:c[1]>>41&15
def ctrl(stall,y=1,wr=7,wait=0): return (stall|y<<4|wr<<5|7<<8|wait<<11)<<41
# 128-Bit-Zugriff: ein Platzhalter traegt beide Paare
def vier(k): return '.128' in asm[k*16]
def warte(c,mehr): t=min(15,takt(c)+mehr);c[1]=c[1]&~(15<<41)|t<<41
def alle(t):
    o=set()
    for m in re.finditer(r'(?<![UA-Z])R(\d+)',t): o|=set(range(int(m[1]),int(m[1])+(4 if '.128' in t else 2 if '.64' in t or 'WIDE' in t or 'CS2R' in t else 1)))
    return o
i=0;g=0;erste=None;um=[]
while i<len(C):
    if marke(i)!=OPEN: i+=1;continue
    j=i;da={}
    while not all(x in da or x+8 in da and x in da for x in(0x380,0x3c0,0x3d0,0x320,0x300)) or any(x+8 not in da for x in da if x in(0x300,) and not vier(da[x])):
        m=marke(j)
        if m is not None: da[m]=j
        j+=1
    # Speicherbefehle laufen der Reihe nach, einer ohne Schranke verlaesst sich auf den naechsten mit einer.
    # Platzhalter fallen aus dieser Reihe, also bekommt, wer sich auf sie verlaesst, die Schranke selbst.
    art=lambda k: asm[k*16].split()[1 if asm[k*16][0]=='@' else 0].split('.')[0]
    lsu=[k for k in range(max(0,i-40),j) if marke(k) is not None or art(k) in('STL','LDL','STS','LDS','LDG','STG')]
    rdb=lambda k:C[k][1]>>49&7
    wrb=lambda k:C[k][1]>>46&7
    decke={}
    for n_,k in enumerate(lsu):
        for x in lsu[n_:]:
            q=rdb(x) if rdb(x)!=7 else wrb(x)
            if q!=7: decke[k]=(x,q);break
    for k in lsu:
        if marke(k) is not None or k not in decke: continue
        x,q=decke[k]
        if x==k or marke(x) is None: continue
        if art(k) in('STL','STS','STG'): C[k][1]=C[k][1]&~(7<<49)|q<<49
        elif wrb(k)==7: C[k][1]=C[k][1]&~(7<<46)|q<<46
    def quellen(k):
        t=asm[k*16];return alle(t) if art(k) in('STL','STS','STG') else alle(t.split(',',1)[1]) if ',' in t else set()
    def schreibt(k):
        t=asm[k*16];t=t.split(None,1)[1] if t[0]=='@' else t
        if art(k) in('STL','STS','STG','ISETP','FSETP','LOP3') and not re.match(r'LOP3\S* R',t): return set()
        kopf,_,r=t.partition(' ');z_=r.split(',')[0].strip(' ;')
        return alle(kopf[kopf.index('.'):]+' '+z_ if '.' in kopf else z_)
    beide=lambda k: alle(asm[k*16])
    # Stelle jedes Befehls: beim zweiten Teil des Paares, sonst beim ersten
    neu={}
    for m,e in da.items():
        if m>=0x7000:
            if m in(OPEN,GO): neu[e]=[0x73d0 if m==OPEN else 0x73d3,(0x100 if m==OPEN else 0)|ctrl(6 if m==OPEN else 1,wait=C[e][1]>>52&63)]
            continue
        if m&8: continue
        f=e if vier(e) else da[m+8];st=C[e][0]&0xfff in(0x988,0x388);r=[C[x][0]>>(32 if st else 16)&255 for x in(e,f)]
        if f==e: r=[r[0],r[0]+2 if r[0]!=255 else 255]
        a,z=sorted((e,f));da_z=[(schreibt if st else beide)(k) for k in range(a+1,z) if marke(k) is None]
        pa,pz=[{q,q+1} if q!=255 else set() for q in((r[0],r[1]) if e<f else (r[1],r[0]))]
        if not any(x&pa for x in da_z): wo=z
        elif not any(x&pz for x in da_z): wo=a
        else: sys.exit('Paar %x getrennt: %s'%(m,[asm[k*16] for k in range(a+1,z)]))
        wait=(C[e][1]|C[f][1])>>52&63;t=max(takt(C[e]),takt(C[f]),2 if m==0x300 else 1)
        if st:
            lies={rdb(x) for x in(e,f)}-{7};q=min(lies) if lies else decke[max(e,f)][1] if max(e,f) in decke else 7
            um+=[(y,q) for y in lies-{q}]
            neu[wo]=[0x73d1|r[1]<<32|m<<40,r[0]|ctrl(1,wait=wait)&~(7<<49)|q<<49]
        else:
            for k in lsu:
                if marke(k) is None and k<wo and quellen(k)&({r[0],r[0]+1}|{r[1],r[1]+1}) and k in decke: wait|=1<<decke[k][1]
            neu[wo]=[0x73d2|r[0]<<16|m<<40,r[1]|0xe0000|(0x400 if m==0x300 else 0)|ctrl(t,wr=min(C[e][1]>>46&7,C[f][1]>>46&7),wait=wait)]
    # Schranken: jede Antwort behaelt die ihrer ersten Haelfte; wer auf die zweite wartet, wartet auch auf sie
    if erste is None: erste=i
    sb={C[e][1]>>46&7 for m,e in da.items() if m<0x7000 and C[e][0]&0xfff==0x984}-{7}
    letzte=C[max(da[0x300],da.get(0x308,0))][1]>>46&7
    z=letzte if letzte!=7 else min(sb)
    for x in neu.values():
        if x[0]&0xfff==0x3d2: x[1]=x[1]&~(7<<46)|z<<46
    um+=[(y,z) for y in sb-{z}]
    # Folge neu schreiben: vor jedes zusammenhaengende Stueck kommt TTUMACROFUSE in einen frei gewordenen Platz
    aus_=[];lauf=[];leer=0;frisch=0;alt={k:takt(C[k]) for k in range(i,j)}
    def raus():
        global leer
        if lauf:
            if leer<1: sys.exit('kein Platz fuer FUSE bei %#x'%(i*16))
            w=0
            for x in lauf: w|=x[1]>>52&63;x[1]&=~(63<<52)
            aus_.append([0x79d4|len(lauf)<<40,ctrl(4,0,wait=w)]);aus_.extend(lauf);lauf.clear()
            leer-=1
    for k in range(i,j):
        if marke(k) is None:
            raus();aus_.append(C[k]);C[k][1]&=~(15<<58)
            # freie Plaetze wandern nach hinten, ihre Takte bleiben beim Vorgaenger
            if frisch: warte(aus_[-2] if len(aus_)>1 else C[i-1],frisch)
            frisch=0
            op=C[k][0]&0xfff;weit=k-(i+len(aus_)-1)      # so viele Plaetze nach vorn gerueckt
            if op==0x945: C[k][0]=C[k][0]&0xffffffff|((C[k][0]>>32)+16*weit&0xffffffff)<<32
            elif op in(0x947,0x943,0x944,0x94d,0x950,0x941,0x942,0x949) and weit: sys.exit('Sprung verschoben '+asm[k*16])
        elif k in neu:
            frisch+=alt[k]
            if neu[k][0]&0xfff==0x3d0: raus();aus_.append(neu[k])
            else: lauf.append(neu[k])
        else: leer+=1;frisch+=alt[k]
    raus()
    if frisch: warte(aus_[-1],frisch)
    while len(aus_)<j-i: aus_.append([0x7918,ctrl(1)])
    assert len(aus_)==j-i,(len(aus_),j-i)
    st=sum(1 for x in aus_ if x[0]&0xfff==0x9d4)
    C[i:j]=aus_;g+=1;print('Gruppe',g,'bei %#x:'%(i*16),len(neu),'Befehle in',st,'Stuecken, Schranken',sb);i=j
for k in range(erste,len(C)):
    if C[k][0]&0xfff in(0x3d0,0x3d1,0x3d2,0x3d3,0x9d4): continue
    w=C[k][1]>>52&63
    for y,z in um:
        if w>>y&1: C[k][1]|=1<<(52+z)
for k,(lo,hi) in enumerate(C): struct.pack_into('<QQ',b,off+16*k,lo,hi)
open(aus,'wb').write(b)
