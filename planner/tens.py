"""tens.py IN_DIR OUT_DIR PROCS : scenes (extract.py) -> fixed tensors in the car's frame, with intent labels. One .pt per log.
Agents A=21 (0 = our car), 11 past steps (5 Hz), 40 future steps (5 Hz, 8 s). Map M=128 tokens of 10 points (80 lanes, 5 crosswalks, 27 road edge pieces, 16 static things). R=8 reference ways of 30 points, 4 m apart.
OUR PATH, label: the reference way we really drove, 0 = stay in lane (turns included), 1 = lane change (also after the next junction); -1 = under 10 m driven or no way fits. Nudge and edge hugging are NOT trained: only 34 separate real nudges in 25,359 scenes; they come from geometry as candidate paths. Side offsets beyond the driven distance hold the last value and are masked: a zero there would tell how far we drive.
OUR SPEED: 0 go, 1 follow or yield (names an object), 2 stop without object. The object: with our present speed kept along the way we really drove, the first box we would hit within 5 s, though we did not. Only where we really became slower than that.
OTHERS (each 0/1, -1 = cannot be judged or already happening): start, brake, cut in, cross, turn left, turn right, passes our way before us."""
import os,sys,glob,math,torch,numpy as np
from concurrent.futures import ProcessPoolExecutor,as_completed
A,M,R,NP,DS=21,128,8,30,4.;EV=("start","brake","cutin","cross","left","right","first")
wrap=lambda a:(a+math.pi)%(2*math.pi)-math.pi
def rot(p,h): c,s=math.cos(h),math.sin(h);return np.stack([c*p[...,0]+s*p[...,1],-s*p[...,0]+c*p[...,1]],-1)
def resample(P,d):
    s=np.r_[0,np.cumsum(np.hypot(*np.diff(P,axis=0).T))];return np.stack([np.interp(d,s,P[:,0]),np.interp(d,s,P[:,1])],-1),s[-1]
def project(P,q):
    """q (n,2) on the line P: distance along, side offset (left positive)"""
    a=P[:-1];v=np.diff(P,axis=0);L=np.maximum(np.hypot(*v.T),1e-6);u=v/L[:,None];w=q[:,None]-a[None];t=np.clip((w*u[None]).sum(-1),0,L[None]);e=w-t[...,None]*u[None];k=(e**2).sum(-1).argmin(1);i=np.arange(len(q));S=np.r_[0,np.cumsum(L)];return S[k]+t[i,k],u[k,0]*w[i,k,1]-u[k,1]*w[i,k,0]
def one(d,labels=True):
    if not labels:                                                                     # driving: 2 s of past only
        q=d["agent"];n=q["num_nodes"];e=lambda x,z:torch.cat([x[:,:21],z],1);d={**d,"agent":{**q,"visible_mask":e(q["visible_mask"],torch.zeros(n,80,dtype=torch.bool)),"position":e(q["position"],q["position"][:,20:21].expand(-1,80,-1)),"heading":e(q["heading"],q["heading"][:,20:21].expand(-1,80)),"velocity":e(q["velocity"],q["velocity"][:,20:21].expand(-1,80,-1))}}
    a={k:(v.numpy() if torch.is_tensor(v) else v) for k,v in d["agent"].items()};g={k:(v.numpy() if torch.is_tensor(v) else v) for k,v in d["polygon"].items()};n=min(a["num_nodes"],A);h0=float(a["heading"][0,20])
    pos=rot(a["position"][:n].astype(np.float64),h0);hd=wrap(a["heading"][:n]-h0);vel=rot(a["velocity"][:n].astype(np.float64),h0);vis=a["visible_mask"][:n];o={}
    H=np.arange(0,21,2);F=np.arange(22,101,2);c,s=np.cos(hd[:,20]),np.sin(hd[:,20]);loc=lambda q:np.stack([c[:,None]*q[...,0]+s[:,None]*q[...,1],-s[:,None]*q[...,0]+c[:,None]*q[...,1]],-1)
    P0=pos[:,20][:,None];hist=np.concatenate([loc(pos[:,H]-P0),np.cos(hd[:,H]-hd[:,20:21])[...,None],np.sin(hd[:,H]-hd[:,20:21])[...,None],loc(vel[:,H]),vis[:,H][...,None]],-1)*vis[:,H][...,None]
    f=lambda x,sh,t=np.float32:(lambda z:(z.__setitem__(slice(0,len(x)),x),z)[1])(np.zeros(sh,t))
    bx=a["box"][:n];size=np.stack([bx[:,0]+bx[:,1],bx[:,2]+bx[:,3]],-1);o["hist"]=f(hist,(A,11,7));o["pose"]=f(np.c_[pos[:,20],hd[:,20]],(A,3));o["vel"]=f(vel[:,20],(A,2));o["size"]=f(size,(A,2));o["type"]=f(a["type"][:n],(A,),np.int64);o["amask"]=f(np.ones(n,bool),(A,),bool);o["fut"]=f(pos[:,F],(A,40,2));o["futh"]=f(hd[:,F],(A,40));o["futm"]=f(vis[:,F],(A,40),bool)
    o["acc"]=np.float32((np.hypot(*vel[0,20])-np.hypot(*vel[0,15]))/.5)
    # map tokens
    T=g["type"];pl=d["polyline"];E=d["polyline","polygon"]["polyline_to_polygon_edge_index"].numpy()[1];pp=rot(pl["position"].numpy().astype(np.float64),h0);ph=wrap(pl["heading"].numpy()-h0);ll=pl["length"].numpy();gp=rot(g["position"].astype(np.float64),h0);gh=wrap(g["heading"]-h0)*g["heading_valid_mask"];st=np.searchsorted(E,np.arange(len(T)+1));dist=np.hypot(*gp.T);pick=[]
    for t,m in((0,80),(1,5),(2,27),(3,16)): i=np.nonzero(T==t)[0];pick+=list(np.sort(i[np.argsort(dist[i],kind="stable")[:m]]))
    m=len(pick);mp=np.zeros((M,10,5),np.float32);ma=np.zeros((M,8),np.float32);mx=np.zeros((M,3),np.float32);L={}
    for j,i in enumerate(pick):
        q=np.arange(st[i],st[i+1]);line=np.r_[pp[q],pp[q[-1:]]+ll[q[-1:],None]*np.c_[np.cos(ph[q[-1:]]),np.sin(ph[q[-1:]])]]
        if T[i]==0: L[i]=line
        q=q if len(q)<=10 else q[np.linspace(0,len(q)-1,10).round().astype(int)];r=rot(pp[q]-gp[i],float(gh[i]));mp[j,:len(q)]=np.c_[r,np.cos(ph[q]-gh[i]),np.sin(ph[q]-gh[i]),np.ones(len(q))]
        ma[j,T[i]]=1;ma[j,4]=g["speed_limit"][i]/15;ma[j,5]=g["on_route_mask"][i];ma[j,6]=g["traffic_light"][i]==2;ma[j,7]=g["traffic_light"][i]==0;mx[j]=[*gp[i],gh[i]]
    o["mpt"],o["mat"],o["mpose"]=mp,ma,mx;o["mmask"]=f(np.ones(m,bool),(M,),bool)
    # reference ways: own lane, left, right, each followed along the route
    pg=d["polygon","polygon"];nb=lambda k:(lambda e:{i:[int(x) for x in e[0][e[1]==i]] for i in set(e[1].tolist())})(pg[k].numpy());out,le,ri=nb("outgoing_edge_index"),nb("left_edge_index"),nb("right_edge_index");C=[];route=g["on_route_mask"]
    if L:
        z=[]
        for i,l in L.items():
            s_,y=project(l,np.zeros((1,2)));k=min(int(np.searchsorted(np.r_[0,np.cumsum(np.hypot(*np.diff(l,axis=0).T))],s_[0],"right"))-1,len(l)-2);v=l[k+1]-l[k];p=l[k]+v*np.clip(-(l[k]@v)/max(v@v,1e-9),0,1);z.append((np.hypot(*p)+(0 if abs(wrap(math.atan2(v[1],v[0])))<.79 else 50)-(.5 if route[i] else 0),i))
        z.sort();own=[i for q,i in z[:3] if q<2.5][:2]
        def follow(i):
            W=[[i]]
            for _ in range(6):
                N=[]
                for w in W:
                    u=[x for x in out.get(w[-1],[]) if x in L and x not in w];r=[x for x in u if route[x]];u=r or u;N+=[w+[x] for x in u] or [w]
                W=N[:4]
            return W
        for i in own:
            for w in follow(i): C.append((0,w))
        for i in own:
            for kind,nbk in((1,le),(2,ri)):
                for j in nbk.get(i,[]):
                    if j in L: C+=[(kind,w) for w in follow(j)]
        for i in own:                                                                 # lane changes after the next junctions
            for w0 in follow(i):
                for n_ in range(1,min(len(w0),4)):
                    for kind,nbk in((1,le),(2,ri)):
                        for j in nbk.get(w0[n_],[]):
                            if j in L and j not in w0: C+=[(kind,w0[:n_]+w) for w in follow(j)[:1]]
    ref=np.zeros((R,NP,2),np.float32);rk=np.full(R,-1);rr=np.zeros(R,np.float32);seen=[];wl=[]
    for kind,w in C:
        if len(wl)==R: break
        l=np.concatenate([L[i] if k==0 else L[i][1:] for k,i in enumerate(w)]);s0=project(l,np.zeros((1,2)))[0][0];p,e=resample(l,s0+np.arange(NP)*DS)
        if e-s0<8 or any(np.abs(p-q).max()<1. for q in seen): continue
        p=np.where((s0+np.arange(NP)*DS<=e)[:,None],p,p[min(int((e-s0)//DS),NP-1)]);seen.append(p);wl.append(l);k=len(wl)-1;ref[k]=p;rk[k]=kind;rr[k]=np.mean([route[i] for i in w])
    o["ref"],o["rkind"],o["rroute"]=ref,rk.astype(np.int64),rr
    if not labels: o["v0"]=np.float32(np.hypot(*vel[0,20]));return o
    # our own labels
    ego=np.r_[np.zeros((1,2)),pos[0,21:101]];drv=np.hypot(*np.diff(ego,axis=0).T).sum();pr,pm=-1,-1;off=np.zeros(NP,np.float32);om=np.zeros(NP,bool)
    if wl and drv>=10:
        q,_=resample(ego,np.arange(0,drv,1.));J=[project(l,q) for l in wl];cost=[np.abs(y[-max(len(q)//3,3):]).mean()+.3*(rk[k]>0) for k,(_,y) in enumerate(J)];pr=int(np.argmin(cost))
        if cost[pr]>1.8: pr=-1
        else:
            s_,y=J[pr];s_=np.maximum.accumulate(s_-s_[0]);gr=np.arange(NP)*DS;om=gr<=s_[-1];off=np.clip(np.interp(gr,s_,y),-4,4).astype(np.float32);pm=int(rk[pr]>0)      # np.interp holds the last value
    o["yref"],o["ymode"],o["yoff"],o["yoffm"]=np.int64(pr),np.int64(pm),off,om
    v0=float(np.hypot(*vel[0,20]));sp=np.hypot(*np.diff(ego,axis=0).T)*10;ob=-1;sm=-1;tt=np.arange(1,51)
    ext=ego if drv>1 else np.r_[ego[:1],[[60.,0]]];u=ext[-1]-ext[-min(len(ext),6)];u=u/max(np.hypot(*u),1e-6) if np.hypot(*u)>.3 else np.array([1.,0]);cs=np.r_[0,np.cumsum(np.hypot(*np.diff(ext,axis=0).T))];keep=np.r_[True,np.diff(cs)>1e-4];ln=np.r_[ext[keep],ext[-1:]+80*u];vk=max(v0,3.);hit=None
    for t in tt:
        c_,_=resample(ln,np.array([vk*t*.1,vk*t*.1+1.]));f_=(c_[1]-c_[0])/max(np.hypot(*(c_[1]-c_[0])),1e-6)
        for i in range(1,n):
            if not vis[i,20+t]: continue
            w=pos[i,20+t]-c_[0];x=w@f_;y=f_[0]*w[1]-f_[1]*w[0];dh=hd[i,20+t]-math.atan2(f_[1],f_[0]);ex=(abs(math.cos(dh))*size[i,0]+abs(math.sin(dh))*size[i,1])/2;ey=(abs(math.sin(dh))*size[i,0]+abs(math.cos(dh))*size[i,1])/2
            if -1.1-ex<x<4.05+ex and abs(y)<1.15+ey: hit=i;break
        if hit: break
    real=cs[min(50,len(cs)-1)];slow=real<vk*5-3
    if hit and slow: sm,ob=1,hit
    elif not hit and slow and sp[45:50].mean()<.5: sm=2
    elif not hit and not (v0>3 and real<v0*5*.7): sm=0
    o["yspeed"],o["yobj"]=np.int64(sm),np.int64(ob);o["v0"]=np.float32(v0)
    # intents of the others
    Y=np.full((A,len(EV)),-1,np.int64);V=np.hypot(vel[...,0],vel[...,1]);w=wl[pr] if pr>=0 else (wl[0] if wl else None);ep=project(w,ego[1:]) if w is not None else None
    for i in range(1,n):
        ok=vis[i,21:101];nv=int(ok.sum())
        if nv<30: continue
        t3=slice(21,51);v=V[i]
        if vis[i,10:21].all() and v[10:21].max()<.3: r=np.convolve((v[t3]>=.8)&vis[i,t3],np.ones(6),"valid");Y[i,0]=int(r.max()>=6)
        if v[20]>=3 and vis[i,20:51].all(): Y[i,1]=int((v[21:41]-v[31:51]).max()>=2)
        if ok[:50].all():
            dh=np.unwrap(hd[i,20:101][vis[i,20:101]]);D=dh[-1]-dh[0]
            if a["type"][i]==0 and np.abs(np.diff(pos[i,20:101][vis[i,20:101]],axis=0)).sum()>5: Y[i,4],Y[i,5]=int(D>.79),int(D<-.79)
        if w is not None:
            s_,y=project(w,pos[i,20:101]);m_=vis[i,20:101];es=np.r_[0.,ep[0]-0];front=s_-size[i,0]/2>es+4.05 if len(es)==len(s_) else s_>es
            if a["type"][i]==0 and 1.8<abs(y[0])<6 and v[20]>.5: r=np.convolve((np.abs(y)<1.)&m_&front,np.ones(10),"valid");Y[i,2]=int(r.max()>=10)
            if a["type"][i]>0 and abs(y[0])>1.5: Y[i,3]=int(((np.sign(y)!=np.sign(y[0]))&m_&(s_>0)).any())
            on=np.nonzero((np.abs(y)<1.15+size[i,1]/2)&m_&(s_>1)&(s_<ep[0][-1]+4))[0]
            if len(on) and on[0]>2:
                te=np.nonzero(ep[0]+4.05>=s_[on[0]])[0]
                if len(te): df=(te[0]+1)-on[0];Y[i,6]=1 if df>7 else 0 if df<-7 else -1
    o["yev"]=Y;H16=("hist","fut","futh","mpt","mat","ref","yoff")
    for k in H16: o[k]=o[k].astype(np.float16)
    return o
def log(f,out):
    g=f"{out}/{os.path.basename(f)}"
    if os.path.exists(g): return 0,0,""
    torch.set_num_threads(1);D=torch.load(f,weights_only=False);r=[];bad=0;err=""
    for d in D:
        try: r.append(one(d))
        except Exception as e:
            bad+=1
            if not err: import traceback;err=traceback.format_exc()[-260:]
    if r: torch.save({k:torch.from_numpy(np.stack([x[k] for x in r])) for k in r[0]}|{"name":[d["scenario_name"] for d in D][:len(r)] if not bad else []},g+".tmp");os.rename(g+".tmp",g)
    else: open(g+".empty","w")
    return len(r),bad,err
if __name__=="__main__":
    I,O,W=sys.argv[1:4];os.makedirs(O,exist_ok=True);L=sorted(glob.glob(I+"/*.pt"));n=b=0
    with ProcessPoolExecutor(int(W)) as p:
        for q in as_completed([p.submit(log,f,O) for f in L]):
            k,x,e=q.result();n+=k;b+=x
            if e: print("ERR",e,flush=True)
    print("TENS END logs",len(L),"scenes",n,"bad",b,flush=True)
