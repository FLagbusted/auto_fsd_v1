"""edge.py FEAT_DIR TENSOR_DIR OUT_DIR PROCS : road edge pieces with a cut that means something, one small file per log, same scenes and order as the tensor file.
Old cut: 10 outline points counted from wherever the outline happens to start (unary_union), pieces of any length. The start alone changes the network's most likely way.
New cut: every outline in equal steps of about 2 m, 10 steps a piece, first piece at the outline's point nearest to our car (+ shift, m: random in training, 0 in driving). The 27 pieces with the nearest point are kept. Pose of a piece = its middle and direction there."""
import sys,os,glob,math,zlib,numpy as np
NE,ST=27,2.
wrap=lambda a:(a+math.pi)%(2*math.pi)-math.pi
def rings(p,l,h):
    """the outlines are stored one behind the other; a new one begins where point + step does not reach the next point"""
    e=p+l[:,None]*np.c_[np.cos(h),np.sin(h)];cut=np.nonzero(np.hypot(*(e[:-1]-p[1:]).T)>.05)[0]+1;return [q for q in np.split(p,cut) if len(q)>2]
def edges(b,h0,shift=0.):
    """b = drivable_area_boundary of a scene -> points (27,10,5), pose (27,3), number"""
    n=lambda x:x.numpy() if hasattr(x,"numpy") else x;P=n(b["position"]).astype(np.float64);X=np.zeros((NE,10,5),np.float32);Q=np.zeros((NE,3),np.float32);c,s=math.cos(h0),math.sin(h0);Z=[]
    if len(P)<3: return X,Q,0
    for r in rings(P,n(b["length"]).astype(np.float64),n(b["heading"]).astype(np.float64)):
        r=np.stack([c*r[:,0]+s*r[:,1],-s*r[:,0]+c*r[:,1]],-1);v=np.roll(r,-1,0)-r;L=np.hypot(*v.T);k=L>1e-6;r,v,L=r[k],v[k],L[k]
        if len(r)<3 or L.sum()<2: continue
        S=np.r_[0,np.cumsum(L)];t=np.clip(-(r*v).sum(1)/L**2,0,1);d=np.hypot(*(r+t[:,None]*v).T);i=int(d.argmin());s0=S[i]+t[i]*L[i]+shift;N=max(int(round(S[-1]/ST)),4);u=(s0+np.arange(N+1)*S[-1]/N)%S[-1];j=np.clip(np.searchsorted(S,u,"right")-1,0,len(L)-1);q=r[j]+((u-S[j])/L[j])[:,None]*v[j]
        dq=np.diff(q,axis=0);a=np.arctan2(dq[:,1],dq[:,0]);q=q[:-1]
        for k in range(0,N,10): Z.append((np.hypot(*q[k:k+10].T).min(),len(Z),q[k:k+10],a[k:k+10]))
    Z.sort(key=lambda z:z[:2])
    for k,(_,_,q,a) in enumerate(Z[:NE]):
        m=len(q)//2;h=a[m];w=q-q[m];X[k,:len(q)]=np.c_[math.cos(h)*w[:,0]+math.sin(h)*w[:,1],-math.sin(h)*w[:,0]+math.cos(h)*w[:,1],np.cos(a-h),np.sin(a-h),np.ones(len(q))];Q[k]=[*q[m],wrap(h)]
    return X,Q,min(len(Z),NE)
def swap(o,X,Q,n):
    """tensors of scenes (B,...) with the old edge rows taken out and the new ones in (torch). n = number of new pieces per scene. No other row changes, only its place. Rows have no order for the network"""
    import torch
    B,M=o["mmask"].shape;keep=o["mmask"].bool()&~(o["mat"][...,2]>0);ix=torch.sort((~keep).to(torch.uint8),dim=1,stable=True)[1];assert int(keep.sum(1).max())<=M-NE;g=lambda x:torch.gather(x,1,ix.view(B,M,*[1]*(x.dim()-2)).expand_as(x)).clone();r=dict(o)
    for k in("mpt","mat","mpose"): r[k]=g(o[k])
    m=torch.gather(keep,1,ix);z=~m
    for k in("mpt","mat","mpose"): r[k][z]=0
    a=slice(M-NE,M);r["mpt"][:,a]=X.to(r["mpt"].dtype);r["mpose"][:,a]=Q.to(r["mpose"].dtype);e=torch.arange(NE,device=n.device)[None]<n[:,None];r["mat"][:,a,2]=e.to(r["mat"].dtype);m[:,a]=e;r["mmask"]=m.to(o["mmask"].dtype);return r
def read(f,need=False):
    """a tensor file with its edge file (~/edge/train or val, same name) as ept, epose, en"""
    import torch
    d=torch.load(f);e=os.path.expanduser(f"~/edge/{os.path.basename(os.path.dirname(f))}/{os.path.basename(f)}")
    if os.path.exists(e): q=torch.load(e);assert q["name"]==d["name"],f;d.update({k:q[k] for k in("ept","epose","en")})
    else: assert not need,"no edge file for "+f
    return d
def log(f,T,O):
    import torch
    torch.set_num_threads(1);b=os.path.basename(f);g=f"{O}/{b}";t=f"{T}/{b}"
    if os.path.exists(g) or not os.path.exists(t): return 0
    N=torch.load(t)["name"] if int(torch.__version__[0])<2 else torch.load(t,weights_only=False)["name"];D=torch.load(f) if int(torch.__version__[0])<2 else torch.load(f,weights_only=False);D={d["scenario_name"]:d for d in D};assert len(N) and all(k in D for k in N),b
    r=[edges(D[k]["drivable_area_boundary"],float(D[k]["agent"]["heading"][0,20]),(zlib.crc32(str(k).encode())%2000)/100.) for k in N]
    torch.save(dict(name=N,ept=torch.from_numpy(np.stack([x[0] for x in r]).astype(np.float16)),epose=torch.from_numpy(np.stack([x[1] for x in r])),en=torch.tensor([x[2] for x in r])),g+".tmp");os.rename(g+".tmp",g);return len(r)
if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    F,T,O,W=sys.argv[1:5];os.makedirs(O,exist_ok=True)
    with ProcessPoolExecutor(int(W)) as p: n=sum(p.map(log,*zip(*[(f,T,O) for f in sorted(glob.glob(F+"/*.pt"))])))
    a={os.path.basename(x) for x in glob.glob(T+"/*.pt")};b={os.path.basename(x) for x in glob.glob(O+"/*.pt")};print("EDGE END scenes",n,"files",len(b),"tensor files without edges",len(a-b),flush=True)
