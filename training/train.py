"""train.py DATA OUT HOURS [key=value ...] : DATA has train/ val/ pitt/ (tens.py files). Stops after HOURS; learning rate falls to 0 by then (cosine over time). Best checkpoint is NOT chosen on test data: the last one is kept. options: d h layers intent experts joint drop seed lr bs maxlogs"""
import sys,glob,time,json,os,torch,math
from net import *
from edge import read
DATA,OUT,HR=sys.argv[1],sys.argv[2],float(sys.argv[3]);o=dict(d=192,h=6,layers=5,intent=1,experts=1,joint=0,drop=.5,seed=0,lr=5e-4,bs=128,maxlogs=10**9,pitt=0,top=0.,each=0.,ref=0,acc=1,soft=0.,mir=0.,spd=0,perscene=0,edge=0);o.update({k:type(o[k])(float(v)) for k,v in(a.split("=") for a in sys.argv[4:])});W.update(top=o["top"],each=o["each"],soft=o["soft"],perscene=o["perscene"]);EDGE=o["edge"]==1 or bool(o["pitt"]);os.makedirs(OUT,exist_ok=True);torch.manual_seed(o["seed"])
def load(p,n=10**9):
    F_=sorted(glob.glob(f"{DATA}/{p}/*.pt")+glob.glob(f"{DATA}/*/{p}/*.pt"),key=os.path.basename);assert len({os.path.basename(f) for f in F_})==len(F_),"a log twice"
    import random;random.Random(5).shuffle(F_);F_=F_[:n];D=[read(f,o["edge"]==1) if o["edge"]!=2 and EDGE else torch.load(f) for f in F_];lg=torch.cat([torch.full((len(d["v0"]),),i) for i,d in enumerate(D)]);D={k:torch.cat([d[k] for d in D]) for k in D[0] if torch.is_tensor(D[0][k])};D["log"]=lg;D["yfit"]=torch.cat([fitting(*[D[k][i:i+2048].cuda().float() if k!="rkind" else D[k][i:i+2048].cuda() for k in("ref","rkind")],D["fut"][i:i+2048,0].cuda().float(),D["yref"][i:i+2048].cuda()).cpu() for i in range(0,len(lg),2048)]);return D,len(F_)
def rule(b):
    """the simplest rule from the present motion alone, for every event but start: (B,A,7) yes/no. Slowing now -> brake; turning now -> left/right; constant velocity against our way -> cut in, cross, first"""
    v=b["vel"].norm(dim=-1);g=torch.zeros(*v.shape,NEV,device=v.device,dtype=torch.bool);h=b["hist"].float();ok=h[:,:,5,6]>0;v0=h[:,:,5,4:6].norm(dim=-1);g[...,0]=v>.2;g[...,1]=(v0-v>.75)&ok;w=-torch.atan2(h[:,:,5,3],h[:,:,5,2])*ok;g[...,4]=w>.09;g[...,5]=w<-.09
    B=torch.arange(len(v),device=v.device);R_=b["ref"].float()[B,b["yref"].clamp(min=0)][:,None];t=torch.arange(0,41,device=v.device)*.2;q=(b["pose"][:,:,None,:2]+b["vel"][:,:,None]*t[None,None,:,None]).flatten(1,2);y,s=side(R_,q);y=y[:,0].view(*v.shape,41);s=s[:,0].view(*v.shape,41);e=(b["v0"][:,None]*t)[:,None]
    g[...,2]=((y.abs()<1.)&(s-2>e+4)).any(-1);g[...,3]=((y.sign()!=y[...,:1].sign())&(s>0)).any(-1);on=(y.abs()<1.15+b["size"][...,1:]/2)&(s>1);ta=torch.where(on.any(-1),on.float().argmax(-1),99)*.2;sa=s.gather(-1,on.float().argmax(-1,keepdim=True))[...,0];te=(sa-4)/b["v0"][:,None].clamp(min=.1);g[...,6]=on.any(-1)&(ta<te);return g
def ap(s,y):
    if y.sum()<5 or len(y)<20: return float("nan")
    i=s.argsort(descending=True);y=y[i].float();return float((y.cumsum(0)/torch.arange(1,len(y)+1,device=y.device)*y).sum()/y.sum())
@torch.no_grad()
def test(m,D):
    m.eval();n=len(D["v0"]);E={k:[] for k in("mv","cv","best","top","ev","y","cp","path","yk","ego","sp","ys","pt","yo","prob","hit")}
    for i in range(0,n,256):
        b={k:v[i:i+256].cuda() for k,v in D.items()}
        with torch.autocast("cuda",torch.bfloat16): _,_,q=loss(m,b,W)
        fu=b["fut"].float();T=[14,24,31,39];cv=b["pose"][:,:,None,:2]+b["vel"][:,:,None]*(torch.arange(1,41,device="cuda")*.2)[None,None,:,None];ok=(b["futm"]&b["amask"][...,None])[:,:,T];ok[:,0]=False;d=(q["p"]-fu[:,None]).norm(dim=-1)[...,T];B=torch.arange(len(fu),device="cuda")[:,None];I=torch.arange(A,device="cuda")[None];k=q["sc"].argmax(1);nan=float("nan");v=b["vel"].norm(dim=-1);kind=torch.where(b["type"]==0,torch.where(v>1,0,1),torch.where(b["type"]==1,2,3))
        E["mv"].append(torch.where(ok.any(-1),kind,-1).flatten());E["cv"].append((cv-fu).norm(dim=-1)[...,T].masked_fill(~ok,nan).flatten(0,1));E["best"].append(d.amin(1).masked_fill(~ok,nan).flatten(0,1));E["top"].append(d[B,k,I].masked_fill(~ok,nan).flatten(0,1));pr=q["sc"].softmax(1);w=(q["p"]-fu[:,None]).norm(dim=-1).masked_fill(~b["futm"][:,None],0).sum(-1).argmin(1);E["prob"].append(pr.permute(0,2,1)[ok.any(-1)].flatten());E["hit"].append(F.one_hot(w,K)[ok.any(-1)].flatten())
        E["ev"].append(q["ev"].flatten(0,1));E["y"].append(b["yev"].flatten(0,1));E["cp"].append(rule(b).flatten(0,1));u=b["yref"]>=0;E["path"].append(q["own"][u]);E["yk"].append(torch.stack([b["yfit"][torch.arange(len(fu),device="cuda"),q["own"]//NM]&(q["own"]%NM==b["ymode"]),b["ymode"]==1,q["own"]%NM==1],1)[u])
        P,_=chosen({**b,"ref":b["ref"].float()},q["S"],q["O"]);vs,pt,ac=m.speed({k:(v.float() if v.dtype==torch.float16 else v) for k,v in b.items()},*[(lambda x,_,mk:(x,mk))(*m.encode({k:(v.float() if v.dtype==torch.float16 else v) for k,v in b.items()}))][0],P,q["ev"]);V=roll(b["v0"],ac[torch.arange(len(fu)),vs.argmax(-1)]);s=(V*.2).cumsum(-1);j=(s/4).clamp(max=NP-1.001);a=j.long();f=(j-a)[...,None];X=P[B,a]*(1-f)+P[B,a+1]*f;base=P[:,:1]*0;first=P[:,0];X=X+(base-first[:,None])*torch.exp(-s/8)[...,None];E["ego"].append((X-fu[:,0]).norm(dim=-1).masked_fill(~b["futm"][:,0],nan));E["sp"].append(vs.argmax(-1));E["ys"].append(b["yspeed"]);g=b["yobj"]>0;E["pt"].append(pt[g,1].argmax(-1));E["yo"].append(b["yobj"][g])
    E={k:torch.cat(v) for k,v in E.items()};r={};nm=lambda x:[round(float(z),2) for z in x.nanmean(0)]
    for i,t in enumerate(("car_moving","car_still","person","cyclist")):
        q=E["mv"]==i
        if q.sum()>20: r[t]=dict(n=int(q.sum()),const_vel=nm(E["cv"][q]),likeliest=nm(E["top"][q]),best6=nm(E["best"][q]))
    for i,t in enumerate(("start","brake","cutin","cross","left","right","first")):
        j=E["y"][:,i]>=0;y=E["y"][j,i]==1;s=E["ev"][j,i];h=E["cp"][j,i];z=~h;yf=y.float();ba=float(yf.mean()) if len(y) else 0;rc=float((h&y).sum()/y.sum().clamp(min=1));pc=float((h&y).sum()/h.sum().clamp(min=1));r["ev_"+t]=dict(n=int(j.sum()),yes=int(y.sum()),share=round(ba,3),ap=round(ap(s,y),3),rule_ap=round(pc*rc+(1-rc)*ba,3),unannounced=dict(yes=int((y&z).sum()),share=round(float(yf[z].mean()),3) if z.any() else None,ap=round(ap(s[z],y[z]),3)))
    Q=E["yk"];lc=Q[:,1];r["path_right"]=round(float(Q[:,0].float().mean()),3);r["lane_change"]=dict(n=int(lc.sum()),found=round(float(Q[lc,2].float().mean()),3),false=round(float(Q[~lc,2].float().mean()),4));e=E["ego"];r["our_ADE_FDE_6.4s"]=[round(float(e[:,:32].nanmean()),2),round(float(e[:,31].nanmean()),2)];v=E["ys"]>=0;r["speed_right"]=round(float((E["sp"]==E["ys"])[v].float().mean()),3);r["object_right"]=round(float((E["pt"]==E["yo"]).float().mean()),3) if len(E["yo"]) else None;bn=(E["prob"]*5).long().clamp(max=4);r["chance_said_happened"]=[(round(float(E["prob"][bn==i].mean()),2),round(float(E["hit"][bn==i].float().mean()),2)) for i in range(5) if (bn==i).sum()>50];m.train();return r
if HR==0:                                                                               # only score a saved network: train.py DATA OUT 0 [pitt=1]; Pittsburgh only on purpose
    z=torch.load(OUT+"/last.pt");q=z["options"];m=make(q).cuda();m.load_state_dict(z["model"]);k="pitt" if o["pitt"] else "val";print(json.dumps(dict(SCORED=k,step=z["step"],options=q,**{k:test(m,load(k)[0])})),flush=True);sys.exit()
D,nl=load("train",o["maxlogs"]);Vv={k:load(k)[0] for k in("val",) if glob.glob(f"{DATA}/{k}/*.pt")+glob.glob(f"{DATA}/*/{k}/*.pt")};assert Vv,"no validation data";n=len(D["v0"]);m=make(o).cuda();ema=make(o).cuda();ema.load_state_dict(m.state_dict());opt=torch.optim.AdamW(m.parameters(),o["lr"],weight_decay=.01)
print(json.dumps(dict(options=o,logs=nl,scenes=n,val={k:len(v["v0"]) for k,v in Vv.items()},parameters=sum(p.numel() for p in m.parameters()))),flush=True);t0=time.time();st=0;ep=0;bs=o["bs"];av={};nxt=t0+min(HR*3600/8,1500);done=False
while not done:
    g=torch.randperm(n)
    for i in range(0,n-bs+1,bs):
        f=(time.time()-t0)/(HR*3600)
        if f>=1: done=True;break
        for z in opt.param_groups: z["lr"]=o["lr"]*min(1,(st+1)/1000)*(.5+.5*math.cos(math.pi*f))
        ix=g[i:i+bs].sort()[0];b={k:v[ix].pin_memory().cuda(non_blocking=True) for k,v in D.items()}
        if o["mir"]: b=mirror(b,torch.rand(len(ix),device="cuda")<o["mir"])
        with torch.autocast("cuda",torch.bfloat16): l,L,_=loss(m,b,W)
        if not torch.isfinite(l): print("NOT FINITE at",st,{k:float(v) for k,v in L.items()},flush=True);opt.zero_grad();st+=1;continue
        opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();st+=1;c=min(.999,st/(st+10))
        with torch.no_grad():
            for a,q in zip(ema.parameters(),m.parameters()): a.lerp_(q,1-c)
        if st%100==0:
            for k,v in L.items(): av.setdefault(k,[]).append(float(v))
        if time.time()>nxt: nxt+=min(HR*3600/8,1500);r=test(ema,Vv["val"]) if "val" in Vv else {};print(json.dumps(dict(step=st,round=round(ep+i/n,2),minutes=round((time.time()-t0)/60),per_s=round(st*bs/(time.time()-t0)),train={k:round(sum(v)/len(v),3) for k,v in av.items()},val=r)),flush=True);av={};torch.save(dict(model=ema.state_dict(),options=o,step=st),OUT+"/last.pt")
    ep+=1
torch.save(dict(model=ema.state_dict(),options=o,step=st),OUT+"/last.pt");print(json.dumps(dict(FINAL=True,step=st,rounds=round(ep,1),**{k:test(ema,v) for k,v in Vv.items()})),flush=True)
