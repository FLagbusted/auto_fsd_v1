"""Our own planner network, first version (30 Dec 2026). Written from scratch. Ideas taken from: pooled tokens + dense attention (EMP), relative geometry as attention bias (QCNet's quantities), one choice for the whole scene over K joint futures (QCNeXt), reference ways as queries (PLUTO), separate decoders per way of driving (NaviDrive), path before speed (AlignDrive, AutoE2E #211), own state dropped in training (PlanTF, AutoE2E #211).
In: tens.py. Out: K futures per object (Laplace, corrections of constant velocity) with their chances, per object or (joint=True) one choice for the whole scene; 7 events per object; a score for every reference way (decoder 0 = stay in lane, 1 = lane change) with side offsets; for a given path: go / follow / stop, the object it is about, and a speed profile.
The speed part never sees the recorded path or offsets: they tell how far we will drive (leak.py). It gets the network's own path. Present acceleration is not given to it."""
from edge import swap
import math,torch,torch.nn as nn,torch.nn.functional as F
A,M,R,NP,K,TF=21,128,8,30,6,40;NEV=7;NM=2;RT=(9,19,29,39)                                         # second look: around the predicted places after 2, 4, 6 and 8 s
def mlp(i,h,o): return nn.Sequential(nn.Linear(i,h),nn.GELU(),nn.Linear(h,o))
def sdpa(q,k,v,attn_mask=None):
    if hasattr(F,"scaled_dot_product_attention"): return F.scaled_dot_product_attention(q,k,v,attn_mask=attn_mask)
    a=q@k.transpose(-1,-2)/math.sqrt(q.shape[-1]);a=a if attn_mask is None else a+attn_mask;return a.softmax(-1)@v     # torch 1.13 in the driving environment
class Geo(nn.Module):
    """attention bias from the relative place and heading of every pair"""
    def __init__(s,h): super().__init__();s.f=mlp(6,32,h)
    def forward(s,p,q):
        d=q[:,None,:,:2]-p[:,:,None,:2];c,z=p[...,2].cos()[:,:,None],p[...,2].sin()[:,:,None];x=c*d[...,0]+z*d[...,1];y=-z*d[...,0]+c*d[...,1];r=(x*x+y*y+1e-4).sqrt();h=q[:,None,:,2]-p[:,:,None,2]
        return s.f(torch.stack([torch.log1p(r),x/(r+1),y/(r+1),torch.exp(-r/10),h.cos(),h.sin()],-1)).permute(0,3,1,2)
class Geo2(nn.Module):
    """as Geo, but every query has a pose at several times (B,Q,T,3): one small net for all of them, not one each (that cost two thirds of the speed)"""
    def __init__(s,h,T): super().__init__();s.f=mlp(4*T,24,h)
    def forward(s,p,q):
        d=q[:,None,:,None,:2]-p[:,:,None,:,:2];c,z=p[...,2].cos()[:,:,None],p[...,2].sin()[:,:,None];x=c*d[...,0]+z*d[...,1];y=-z*d[...,0]+c*d[...,1];r=(x*x+y*y+1e-4).sqrt();return s.f(torch.stack([torch.log1p(r),x/(r+1),y/(r+1),torch.exp(-r/10)],-1).flatten(-2)).permute(0,3,1,2)
class Block(nn.Module):
    def __init__(s,d,h,cross=False,drop=.1):
        super().__init__();s.h=h;s.n1=nn.LayerNorm(d);s.nc=nn.LayerNorm(d) if cross else None;s.q=nn.Linear(d,d);s.kv=nn.Linear(d,2*d);s.o=nn.Linear(d,d);s.n2=nn.LayerNorm(d);s.ff=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Dropout(drop),nn.Linear(2*d,d));s.drop=nn.Dropout(drop)
    def forward(s,x,bias=None,c=None,mask=None):
        """mask: True = may be looked at, (B, keys)"""
        q=s.n1(x);k=q if c is None else s.nc(c);B,N,D=q.shape;f=lambda z:z.view(B,-1,s.h,D//s.h).transpose(1,2);kk,v=s.kv(k).chunk(2,-1);m=bias
        if mask is not None: z=torch.zeros(mask.shape,device=x.device,dtype=q.dtype).masked_fill(~mask,-1e4)[:,None,None];m=z if m is None else m.to(q.dtype)+z
        a=sdpa(f(s.q(q)),f(kk),f(v),attn_mask=m);x=x+s.drop(s.o(a.transpose(1,2).reshape(B,N,D)));return x+s.drop(s.ff(s.n2(x)))
def speedinfo(b):
    """what future speed hangs on, said openly instead of hoping that attention finds it. Per object: the car or cyclist in front in its own direction (there?, gap, closeness, closing speed, time gap) and its own speed and acceleration over the last 0.6 and 2 s. From the present and past only. (B,A,9). Our own row is thrown away by the caller"""
    p=b["pose"];d=p[:,None,:,:2]-p[:,:,None,:2];c,z=p[...,2].cos()[:,:,None],p[...,2].sin()[:,:,None];x=c*d[...,0]+z*d[...,1];y=-z*d[...,0]+c*d[...,1];h=(p[:,None,:,2]-p[:,:,None,2]).cos();le=b["size"][...,0];gap=x-(le[:,:,None]+le[:,None])/2
    ok=(x>0)&(y.abs()<1.8)&(h>.7)&b["amask"][:,None]&(b["type"][:,None]!=1);ok&=~torch.eye(A,dtype=torch.bool,device=p.device)[None];g=gap.masked_fill(~ok,1e3);k=g.argmin(-1,keepdim=True);there=ok.any(-1);g=g.gather(-1,k)[...,0].clamp(0,80);v=b["vel"];al=c*v[:,None,:,0]+z*v[:,None,:,1];me=al.diagonal(dim1=1,dim2=2);cl=me-al.gather(-1,k)[...,0]
    H=b["hist"];t=torch.arange(11,device=p.device)*.2
    def slope(n): w=(H[:,:,-n:,6]>0).to(H.dtype);u=H[:,:,-n:,4];q=t[-n:];N=w.sum(-1).clamp(min=1);mt=(w*q).sum(-1)/N;mu=(w*u).sum(-1)/N;return ((w*(q-mt[...,None])*(u-mu[...,None])).sum(-1)/(w*(q-mt[...,None])**2).sum(-1).clamp(min=.02)).clamp(-8,8)
    f=there.to(H.dtype);return torch.stack([f,f*g/40,f*torch.exp(-g/10),f*cl.clamp(-20,20)/10,f*(g/me.clamp(min=.5)).clamp(0,8)/4,me/10,slope(4)/3,slope(11)/3,(H[...,6]>0).to(H.dtype).mean(-1)],-1)
class Net(nn.Module):
    def __init__(s,d=192,h=6,layers=4,intent=True,experts=True,joint=False,drop=.5,ref=False,acc=True,spd=False):
        super().__init__();s.useacc=acc;s.spd=None;s.refine=ref;s.d=d;s.intent=intent;s.experts=experts;s.joint=joint;s.pdrop=drop
        s.hist=mlp(7+1,64,d);s.astat=mlp(2+3,64,d);s.ego=mlp(3,64,d);s.pt=mlp(5,64,d);s.mat=mlp(8,64,d);s.gb=Geo(h);s.enc=nn.ModuleList(Block(d,h) for _ in range(layers));s.norm=nn.LayerNorm(d)
        s.sq=nn.Parameter(torch.randn(K,d)*.02);s.sb=Block(d,h,True);s.sc=nn.Linear(d,1);s.fut=nn.Sequential(mlp(2*d,2*d,d),nn.GELU(),nn.Linear(d,TF*4));s.am=mlp(2*d,d,1);s.ev=mlp(d,d,NEV);s.evin=nn.Linear(NEV,d)
        s.rpt=mlp(5,64,d);s.rk=nn.Embedding(4,d);s.gr=Geo(h);s.mq=nn.Parameter(torch.randn(NM,d)*.02);n=NM if experts else 1;s.pb=nn.ModuleList(Block(d,h,True) for _ in range(n));s.psc=nn.ModuleList(nn.Linear(d,1) for _ in range(n));s.poff=nn.ModuleList(mlp(d,d,NP) for _ in range(n))
        s.vq=nn.Parameter(torch.randn(3,d)*.02);s.pe=mlp(2*NP+1,d,d);s.rel=mlp(6+NEV*intent,64,d);s.vb=Block(d,h,True);s.vm=Block(d,h,True);s.ptr=nn.Linear(d,d);s.none=nn.Parameter(torch.randn(1,d)*.02);s.vsc=nn.Linear(d,1);s.acc=mlp(2*d,d,TF)
        if ref: s.rin=nn.Linear(2*d,d);s.rp=mlp(4*len(RT),64,d);s.rm=Block(d,h);s.rg=Geo2(h,len(RT));s.rx=Block(d,h,True);s.rfut=mlp(d,d,TF*4);s.rsc=nn.Linear(d,1);nn.init.zeros_(s.rfut[-1].weight);nn.init.zeros_(s.rfut[-1].bias);nn.init.zeros_(s.rsc.weight);nn.init.zeros_(s.rsc.bias)
        if spd: s.spd=mlp(9,64,d);nn.init.zeros_(s.spd[-1].weight);nn.init.zeros_(s.spd[-1].bias)
        for z in(s.fut[-1],s.poff[0][-1],s.acc[-1]): nn.init.zeros_(z.weight);nn.init.zeros_(z.bias)
    edge=0                                                                               # road edge: 0 = old cut (all networks until 30 Dec), 1 = new cut of edge.py, 2 = no road edge at all
    def road(s,b):
        if s.edge==0: return b
        if s.edge==2: return {**b,"mmask":b["mmask"]&~(b["mat"][...,2]>0)}
        return swap(b,b["ept"],b["epose"],b["en"])
    def encode(s,b):
        b=s.road(b)
        t=torch.linspace(-1,0,11,device=b["hist"].device)[None,None,:,None].expand(*b["hist"].shape[:3],1);hv=b["hist"][...,6:]>0;x=s.hist(torch.cat([b["hist"],t],-1)).masked_fill(~hv,-1e4).amax(2);x=torch.where(b["amask"][...,None],x,torch.zeros_like(x))+s.astat(torch.cat([b["size"],F.one_hot(b["type"].clamp(0,2),3).to(x.dtype)],-1))
        e=torch.stack([b["v0"]/10,b["acc"]/3*s.useacc,torch.ones_like(b["v0"])],-1)                         # our own past is never shown, the present state is hidden half of the time in training
        if s.training: e=e*(torch.rand(len(e),1,device=e.device)<1-s.pdrop)
        if s.spd is not None: x=x+s.spd(speedinfo(b).to(x.dtype))*b["amask"][...,None]
        x=torch.cat([s.ego(e.to(x.dtype))[:,None],x[:,1:]],1);pv=b["mpt"][...,4:]>0;m=s.pt(b["mpt"]).masked_fill(~pv,-1e4).amax(2);m=torch.where(b["mmask"][...,None],m,torch.zeros_like(m))+s.mat(b["mat"])
        x=torch.cat([x,m],1);pose=torch.cat([b["pose"],b["mpose"]],1);mask=torch.cat([b["amask"],b["mmask"]],1);g=s.gb(pose,pose)
        for l in s.enc: x=l(x,g,mask=mask)
        return s.norm(x),pose,mask
    def others(s,b,x,mask):
        b=s.road(b)
        B=len(x);q=s.sb(s.sq[None].expand(B,-1,-1),c=x,mask=mask);a=x[:,:A];y=torch.cat([q[:,:,None].expand(-1,-1,A,-1),a[:,None].expand(-1,K,-1,-1)],-1);z=s.fut(y).view(B,K,A,TF,4).float();t=torch.arange(1,TF+1,device=x.device)*.2
        cv=b["pose"][:,:,None,:2]+b["vel"][:,:,None]*t[None,None,:,None];c,n=b["pose"][...,2].cos()[:,None,:,None],b["pose"][...,2].sin()[:,None,:,None]                                      # the correction grows with time
        sc=s.sc(q)[...,0].float()[:,:,None].expand(-1,-1,A) if s.joint else s.am(y)[...,0].float()
        put=lambda z:(cv[:,None]+torch.stack([c*z[...,0]*t-n*z[...,1]*t,n*z[...,0]*t+c*z[...,1]*t],-1),b["pose"][:,None,:,None,2]+z[...,2],z[...,3].clamp(-4,4));p,hd,lb=put(z);s.first=None
        if s.refine:                                                                       # every future of every object looks again: at the other futures of the same object, then at all objects and map pieces from the places where it would be
            s.first=(p,lb);pd,hh=p.detach(),hd.detach();f=torch.cat([z.detach()[...,list(RT),:].flatten(-2)],-1);u=s.rin(y)+s.rp(f.to(y.dtype));u=s.rm(u.permute(0,2,1,3).reshape(B*A,K,-1)).view(B,A,K,-1).permute(0,2,1,3).reshape(B,K*A,-1)
            po=torch.cat([b["pose"],b["mpose"]],1);g=s.rg(torch.cat([pd,hh[...,None]],-1)[...,list(RT),:].reshape(B,K*A,len(RT),3),po);u=s.rx(u,g,c=x,mask=mask).view(B,K,A,-1);p,hd,lb=put(z+s.rfut(u).view(B,K,A,TF,4).float());w=s.rsc(u)[...,0].float();m_=b["amask"][:,None].float();m_=torch.cat([m_[...,:1]*0,m_[...,1:]],-1);sc=sc+(((w*m_).sum(-1)/m_.sum(-1).clamp(min=1))[:,:,None].expand(-1,-1,A) if s.joint else w)
        return p,hd,lb,sc,s.ev(a).float()
    def path(s,b,x,pose,mask):
        ref=b["ref"];B=len(ref);d=torch.diff(ref,dim=2,append=ref[:,:,-1:]);l=torch.linspace(0,1,NP,device=ref.device)[None,None,:,None].expand(B,R,-1,1);q=s.rpt(torch.cat([ref/50,d/4,l],-1)).amax(2)+s.rk((b["rkind"]+1).clamp(max=3));v0=ref[:,:,1]-ref[:,:,0];rp=torch.cat([ref[:,:,1],torch.atan2(v0[...,1],v0[...,0])[...,None]],-1);g=s.gr(rp,pose);S,O=[],[]
        for m in range(NM):
            i=m if s.experts else 0;z=s.pb[i](q+s.mq[m],g,c=x,mask=mask);S.append(s.psc[i](z)[...,0]);O.append(s.poff[i](z))
        S=torch.stack(S,2).float();ok=(b["rkind"]>=0)[...,None].expand(-1,-1,NM).clone();ok[...,1]&=b["rkind"]>0;ok[...,0]&=b["rkind"]==0;return S.masked_fill(~ok,-1e4),torch.stack(O,2).float()*2      # (B,R,modes), offsets in m
    def speed(s,b,x,mask,P,ev):
        """P (B,NP,2): the path in our frame. Every object is described by its place relative to THIS path."""
        B=len(P);a=x[:,:A];o=b["pose"][...,:2];d=(o[:,:,None]-P[:,None]).norm(dim=-1);k=d.argmin(-1);T=torch.diff(P,dim=1);T=torch.cat([T,T[:,-1:]],1);T=T/T.norm(dim=-1,keepdim=True).clamp(min=.1);ix=torch.arange(B,device=x.device)[:,None];p,u=P[ix,k],T[ix,k];w=o-p;side=u[...,0]*w[...,1]-u[...,1]*w[...,0];al=(u*b["vel"]).sum(-1);ac=u[...,0]*b["vel"][...,1]-u[...,1]*b["vel"][...,0];lon=k*4.+(w*u).sum(-1)
        f=[lon/40,side/5,al/10,ac/3,torch.exp(-side.abs()/2),(k<NP-1).to(x.dtype)]+([ev.sigmoid().unbind(-1)[i] for i in range(NEV)] if s.intent else []);c=a+s.rel(torch.stack(f,-1).to(x.dtype));c=torch.cat([s.none[None].expand(B,-1,-1),c[:,1:]],1);cm=b["amask"].clone();cm[:,0]=True
        e=b["v0"][:,None]/10;q=s.vq[None]+s.pe(torch.cat([(P/50).flatten(1),e],-1).to(x.dtype))[:,None];q=s.vm(s.vb(q,c=c,mask=cm),c=x,mask=mask)
        pt=(s.ptr(q)@c.transpose(1,2)/math.sqrt(s.d)).float().masked_fill(~cm[:,None],-1e4);z=pt.softmax(-1).to(x.dtype)@c;return s.vsc(q)[...,0].float(),pt,s.acc(torch.cat([q,z],-1)).float()*2     # scores of go/follow/stop, pointer, accelerations
def roll(v0,a):
    """speed after each step of 0.2 s, never below 0 at any step: v = max(0, v + 0.2 a), in closed form. Until 30 Dec the negative part was carried on, so after a stop the car started again too late"""
    S=v0[:,None]+torch.cumsum(a*.2,-1);return S-torch.cummin(S.clamp(max=0),-1).values
def bend(ref,off):
    d=torch.diff(ref,dim=-2,append=2*ref[...,-1:,:]-ref[...,-2:-1,:]);n=torch.stack([-d[...,1],d[...,0]],-1);n=n/n.norm(dim=-1,keepdim=True).clamp(min=.1);return ref+n*off[...,None]
def chosen(b,S,O,r=None):
    """the path of the best way (or of way r) with the network's own offsets"""
    B=torch.arange(len(S),device=S.device);k=S.flatten(1).argmax(-1) if r is None else r;r_,q=k//NM,k%NM;any_=(b["rkind"]>=0).any(1);P=bend(b["ref"][B,r_],O[B,r_,q].clamp(-4,4));st=torch.zeros_like(P);h=torch.arange(NP,device=P.device)*4.;st[...,0]=h;return torch.where(any_[:,None,None],P,st),k     # no way known: straight on
def side(ref,q):
    """signed side distance and place along of points q (N,T,2) on ways ref (N,R,P,2) -> (N,R,T)"""
    a=ref[:,:,:-1];v=torch.diff(ref,dim=2);l=v.norm(dim=-1);u=v/l.clamp(min=.1)[...,None];w=q[:,None,:,None]-a[:,:,None];t=(w*u[:,:,None]).sum(-1);t=torch.minimum(t.clamp(min=0),l[:,:,None]);e=w-t[...,None]*u[:,:,None];d=(e**2).sum(-1)+1e6*(l<.1)[:,:,None];k=d.argmin(-1,keepdim=True);g=lambda z:z.gather(-1,k)[...,0];s_=torch.cumsum(l,-1)-l
    y=u[:,:,None,:,0]*w[...,1]-u[:,:,None,:,1]*w[...,0];return g(y),g(t+s_[:,:,None])
def fitting(ref,kind,fut,yref):
    """every way that fits the driven path as well as the labelled one (0.2 m, same kind): before a fork several do. (33% of the labels were ties)"""
    p=torch.cat([torch.zeros_like(fut[:,:1]),fut],1);s=torch.cumsum(torch.diff(p,dim=1).norm(dim=-1),1);last=(s>=s[:,-1:]*2/3).float();y,_=side(ref,fut);c=(y.abs()*last[:,None]).sum(-1)/last.sum(-1,keepdim=True).clamp(min=1);B=torch.arange(len(ref),device=ref.device);r=yref.clamp(min=0);f=(c<=c[B,r][:,None]+.2)&(kind==kind[B,r][:,None])&(kind>=0);f[B,r]=True;return f&(yref>=0)[:,None]
def make(o,**k):
    """network from the options of a run; runs from before round 2 have no ref and acc"""
    m=Net(o["d"],o["h"],o["layers"],bool(o["intent"]),bool(o["experts"]),bool(o["joint"]),o["drop"],bool(o.get("ref",0)),bool(o.get("acc",1)),bool(o.get("spd",0)));m.edge=int(o.get("edge",0));return m
FLIP=dict(hist=(1,3,5),pose=(1,2),vel=(1,),mpt=(1,3),mpose=(1,2),ept=(1,3),epose=(1,2),ref=(1,),fut=(1,),futh=None,yoff=None)
def mirror(b,m):
    """scenes m (B,) seen in a mirror: left becomes right (driving side, turns, lane change side, side offsets). Futures and labels too"""
    o=dict(b)
    for k,ix in FLIP.items():
        if k not in b: continue
        x=b[k];f=torch.ones(x.shape[-1] if ix else 1,device=x.device,dtype=x.dtype)
        if ix: f[list(ix)]=-1
        else: f=-f
        o[k]=torch.where(m.view(-1,*[1]*(x.dim()-1)),x*f,x)
    r=b["rkind"];o["rkind"]=torch.where(m[:,None]&((r==1)|(r==2)),3-r,r);y=b["yev"];o["yev"]=torch.where(m[:,None,None],y[...,[0,1,2,3,5,4,6]],y);return o
def loss(net,b,w):
    b={k:(v.float() if v.dtype==torch.float16 else v) for k,v in b.items()};x,pose,mask=net.encode(b);p,h,lb,sc,ev=net.others(b,x,mask);L={};B=torch.arange(len(x),device=x.device);m=b["futm"]&b["amask"][...,None];m=m.clone();m[:,0]=False;mf=m.float();n=mf.sum(-1).clamp(min=1);has=m.any(-1)
    d=(p-b["fut"][:,None]).norm(dim=-1);D=(d*mf[:,None]).sum(-1)/n[:,None]                                    # (B,K,A) mean distance
    k=D.detach().sum(-1).argmin(1)[:,None].expand(-1,A) if net.joint else D.detach().argmin(1);I=torch.arange(A,device=x.device)[None].expand_as(k);g=lambda z:z[B[:,None],k,I]
    e=F.smooth_l1_loss(g(p),b["fut"],reduction="none").sum(-1);s_=g(lb);nll=g(d)*torch.exp(-s_)+2*s_;nm=mf.sum().clamp(min=1);L["fut"]=(e*mf).sum()/nm;L["nll"]=(nll*mf).sum()/nm;L["yaw"]=((1-torch.cos(g(h)-b["futh"]))*mf).sum()/nm;to=w.get("soft",0);c=F.cross_entropy(sc.transpose(1,2).flatten(0,1),k.flatten(),reduction="none").view_as(k) if not to else -((-(D.detach()*has[:,None]).sum(-1,keepdim=True).expand_as(D)/has.sum(-1)[:,None,None].clamp(min=1) if net.joint else -D.detach())/to).softmax(1).mul(sc.log_softmax(1)).sum(1);L["mode"]=(c*has).sum()/has.sum().clamp(min=1) if not (net.joint and w.get("perscene",0)) else ((c*has).sum(-1)/has.sum(-1).clamp(min=1))[has.any(-1)].sum()/has.any(-1).sum().clamp(min=1)
    if w.get("top",0) or w.get("each",0):                                              # round 2. top: the LIKELIEST future is pulled to the truth too, not only the nearest one. each: joint choice, but every object's own nearest future is pulled a little as well
        for t,k2 in(("top",sc.detach().argmax(1)),("each",D.detach().argmin(1))):
            if w.get(t,0): e2=F.smooth_l1_loss(p[B[:,None],k2,I],b["fut"],reduction="none").sum(-1);L[t]=(e2*mf).sum()/nm
    if net.first is not None: p1,l1=net.first;d1=(p1-b["fut"][:,None]).norm(dim=-1);D1=(d1*mf[:,None]).sum(-1)/n[:,None];k1=D1.detach().sum(-1).argmin(1)[:,None].expand(-1,A) if net.joint else D1.detach().argmin(1);L["first"]=(F.smooth_l1_loss(p1[B[:,None],k1,I],b["fut"],reduction="none").sum(-1)*mf).sum()/nm
    y=b["yev"];j=y>=0;L["event"]=(F.binary_cross_entropy_with_logits(ev,y.clamp(min=0).float(),reduction="none")*(1+3*(y==1)))[j].mean() if j.any() else ev.sum()*0
    S,O=net.path(b,x,pose,mask);r,q=b["yref"].clamp(min=0),b["ymode"].clamp(min=0);u=b["yref"]>=0;yk=r*NM+q;lp=S.flatten(1).log_softmax(-1).view_as(S)[B,:,q];L["path"]=-torch.logsumexp(lp.masked_fill(~b["yfit"],-1e4),1)[u].mean() if u.any() else S.sum()*0;o=O[B,r,q];om=(b["yoffm"]&u[:,None]).float();L["off"]=(F.smooth_l1_loss(o,b["yoff"],reduction="none")*om).sum()/om.sum().clamp(min=1)
    P,own=chosen(b,S.detach(),O.detach());P=torch.where(u[:,None,None],chosen(b,S,O.detach(),yk)[0],P);vs,pt,ac=net.speed(b,x,mask,P,ev.detach());sm=b["yspeed"];v=sm>=0;z=torch.where(v,sm,vs.detach().argmax(-1));L["speed"]=F.cross_entropy(vs[v],sm[v]) if v.any() else vs.sum()*0;f=(sm==1)&(b["yobj"]>0);L["object"]=F.cross_entropy(pt[f,1],b["yobj"][f]) if f.any() else pt.sum()*0
    fe=torch.cat([torch.zeros_like(b["fut"][:,0,:1]),b["fut"][:,0]],1);V=torch.diff(fe,dim=1).norm(dim=-1)/.2;L["prof"]=F.smooth_l1_loss(roll(b["v0"],ac[B,z]),V);return sum(w.get(k,0)*v for k,v in L.items()),L,dict(p=p,lb=lb,sc=sc,ev=ev,S=S,O=O,vs=vs,pt=pt,ac=ac,own=own)
W=dict(fut=1.,nll=.2,yaw=.1,mode=.5,event=1.,path=1.,off=1.,speed=1.,object=.1,prof=.5,first=.3)
