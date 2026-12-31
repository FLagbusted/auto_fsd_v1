"""Our whole planner in nuPlan closed loop, first version (30 Dec 2026). On top of rule r's brake and the slowing near people (RollPDM), which stay last and untouched.
 network (net.py, CPU)  -> ways to drive with chances (stay / change lane) and side offsets; K futures with chances and spread for every object; intents
 paths                  -> each way as the network bends it, and geometry: the most likely way shifted by -1.2, -0.6, +0.6, +1.2 m (nudge, edge hugging); the route's lane middle as fallback
 speeds                 -> PDM's five following speeds per path (IDM), reacting to the expected futures
 motion                 -> PDM's tracker and car model, so that every candidate is what the car would really do
 collision chance       -> every candidate against all K futures of every object, from geometry
 choice, strict order   -> people, other objects, road and direction, then progress, time gap, comfort; a candidate only has to be within a small tolerance of the best in the levels above. Changing the path costs a little (PDM's jumps caused needless brakes).
Switches (environment OWN): s = strong pull-away (2 m/s2 asked) as a further speed below 3 m/s only; l = every speed with its own car in front (repair of PDM's shared array); o = road and collision rule before the chance of touching objects; n = narrow o: before the chance of touching objects only ways are refused that leave the road by nuPlan's own measure (a corner 0.3 m or more from lanes, connectors, car parks and the drivable area) or go the wrong way; no collision rule there; p = also PDM's own side offsets; b = also wait before the places where others may cross our path, and go first there; g = the go-first speed everywhere, no waiting (control: is it only the stronger pull-away?); f = network futures (else constant velocity), w = network ways (else the route's lane middle), c = our strict choice (else PDM's score). OWN="" with the lane middle and PDM's offsets is close to PDM-Closed."""
import json,math,os,sys,time
import numpy as np,torch
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from shapely.geometry import Point
from fore import *
import tens,net as N
from tuplan_garage.planning.simulation.planner.pdm_planner.proposal.pdm_proposal import PDMProposalManager,PDMProposal
from tuplan_garage.planning.simulation.planner.pdm_planner.proposal.pdm_generator import PDMGenerator
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_path import PDMPath
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import state_array_to_ego_states
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_enums import MultiMetricIndex as MM,WeightedMetricIndex as WM,EgoAreaIndex as EA
OWN=os.environ.get("OWN","fwc");CK=os.path.expanduser(os.environ.get("NETCK","weights/f_none.pt"));SHOW=os.environ.get("SHOW");TP=float(os.environ.get("TOLP",".01"));TO=float(os.environ.get("TOLO",".03"));SW=float(os.environ.get("SWITCH",".05"));CAL=[float(x) for x in os.environ.get("CALIB",".3,-.7,.67").split(",")];CALCV=[float(x) for x in os.environ["CALCV"].split(",")] if os.environ.get("CALCV") else None;torch.set_num_threads(1)
def model():
    """NETCK = one file or several with commas between: then their futures stand side by side, each network with the same share (contact chances 5 to 8% better than one network, contact_mix.py)"""
    M=[]
    for f in CK.split(","): z=torch.load(os.path.expanduser(f),map_location="cpu");m=N.make(z["options"]);m.load_state_dict(z["model"]);assert int(z["options"].get("edge",0))==getattr(m,"edge",0),"this net.py does not know the road edge of "+f+": take net.py and edge.py of net/v3";M.append(m.eval())
    return M
def gap(E,B):
    """smallest distance between boxes, separating axes (0 = overlap; a little too small between corners). E,B (...,5): x y heading length width"""
    d=B[...,:2]-E[...,:2];r=[]
    for h in(E[...,2],B[...,2]):
        for c,s in((np.cos(h),np.sin(h)),(-np.sin(h),np.cos(h))):
            f=lambda Q:(np.abs(np.cos(Q[...,2])*c+np.sin(Q[...,2])*s)*Q[...,3]+np.abs(-np.sin(Q[...,2])*c+np.cos(Q[...,2])*s)*Q[...,4])/2
            r.append(np.abs(d[...,0]*c+d[...,1]*s)-f(E)-f(B))
    return np.maximum(np.max(r,0),0)
NB=5;WAITS=3                                                                              # speeds of PDM; after them: wait at place 1, 2, 3, then go first
class OwnGen(PDMGenerator):
    """PDM's generator with further speeds that belong to a place. Wait: car following behind an imagined standing car whose tail is at the place (together with the real car in front, the nearer one counts). Go first: 2 m/s2 up to the limit, looking at nobody; the chance of contact decides whether that is allowed"""
    alone=False                                                                           # True: every speed gets its own car in front. PDM makes one array for all speeds of a path, so behind a red light the speed of a moving car found for the speed before can stay in it
    off=None                                                                              # letter e: grid and sideways moves of the plans
    def generate_trajectory(s,k):
        t=super().generate_trajectory(k)
        if s.off is None or k not in s.off[1]: return t
        return InterpolatedTrajectory(state_array_to_ego_states(shifted(s._state_array[k],s.off[0],s.off[1][k]),s._time_point_list,s._vehicle_parameters))
    def _update_leading_agents(s,ix,t):
        if not s.alone: return super()._update_leading_agents(ix,t)
        for i in ix: super()._update_leading_agents([i],t)
    places={}                                                                             # path number -> progress (m, along the path) where our front should stand
    def _update_idm_states(s,ix,t):
        M=s._proposal_manager;j=np.array([M[i].longitudinal_idx for i in ix]);base=[i for i,q in zip(ix,j) if q<NB]
        if base: super()._update_idm_states(base,t)
        for i,q in zip(ix,j):
            if q<NB: continue
            p=s._state_idm_array[[i],t-1]
            if q==NB+WAITS: v=float(p[0,1]);T=float(M.longitudinal_policies._target_velocities[NB-1]);s._state_idm_array[i,t]=(p[0,0]+v*s._sample_interval,max(v,min(v+2*s._sample_interval,T))) ;continue
            L=s._leading_agent_array[[i],t].copy();w=s.places[M[i].lateral_idx][q-NB]+1.;front=s._vehicle_parameters.front_length      # +1: PDM's rule stands 1 m behind the tail
            if w-front<L[0,0]-L[0,2]: L[0]=(w,0.,front)
            s._state_idm_array[i,t]=M.longitudinal_policies.propagate(p,L,[NB-1],s._sample_interval)[0]
def shifted(A,g,off):
    """states A (T,11) of one plan, moved sideways by off (m, on the grid g of distance along the plan)"""
    d=np.hypot(*np.diff(A[:,:2],axis=0).T);u=np.r_[0,np.cumsum(d)];o=np.interp(u,g,off);k=np.interp(u,g,np.gradient(off,g));B=A.copy();B[:,0]-=np.sin(A[:,2])*o;B[:,1]+=np.cos(A[:,2])*o;B[:,2]+=np.arctan(k);return B
def drift(A,z,v,g):
    """how far the simulated car z leaves the plan A to the left (m), on the grid g; an offset it starts with may fade over 10 m or 3 s, that is not drift"""
    d=np.hypot(*np.diff(A[:,:2],axis=0).T);u=np.r_[0,np.cumsum(d)]
    if u[-1]<2: return None
    q=np.arange(0,u[-1],.25);x,y=np.interp(q,u,A[:,0]),np.interp(q,u,A[:,1]);h=np.interp(q,u,np.unwrap(A[:,2]));j=np.hypot(z[:,0,None]-x,z[:,1,None]-y).argmin(1);e=-np.sin(h[j])*(z[:,0]-x[j])+np.cos(h[j])*(z[:,1]-y[j]);w=np.clip(q[j]/max(3*v,10.),0,1);e=e-e[0]*(1-w*w*(3-2*w));t,i=np.unique(q[j],return_index=True);last=t[-1];o=np.interp(g,t,e[i]);return np.where(g>last,o*np.exp(-(g-last)/3),o)
class OwnPDM(RollPDM):
    def __init__(s,**kw): super().__init__(**kw);s._observation=ForeObs(s._trajectory_sampling,s._proposal_sampling,s._map_radius);s._generator=OwnGen(s._trajectory_sampling,s._proposal_sampling);s.m=None
    def initialize(s,i):
        super().initialize(i);s.init_=i;s.m=model();s.lastway=None;s.areas=None;s.tm=[];s.why=None
        R=os.path.expanduser(os.environ.get("PLANR1","third_party/plan_r1"));sys.path.insert(0,R);sys.path.insert(0,os.path.expanduser("~/farm/train/stub")) if os.path.exists(os.path.expanduser("~/farm/train/stub")) else None;spec=importlib.util.spec_from_file_location("pr1_features",R+"/datasets/nuplan_utils.py");q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q);sys.path.remove(R);s.features=q.get_features
    def __getstate__(s): return {k:v for k,v in s.__dict__.items() if k not in("features","m","areas")}
    def redahead(s,q,ego,reach=60.):
        """is a red light on this path between our rear axle and `reach` metres ahead? Lights that PDM ignores because we already stand in them are ignored too"""
        o=s._observation;m=o[0];g=q.linestring;a=g.project(Point(ego.rear_axle.x,ego.rear_axle.y))
        for k in m.tokens:
            if o.red_light_token in k and k not in o.collided_track_ids and m[k].intersects(g) and a<g.project(m[k].intersection(g).centroid)<a+reach+m[k].length/2: return True
        return False
    def look(s,inp):
        """one pass of the network; everything back in map coordinates"""
        h=inp.history;d,c=s.features(list(h.ego_state_buffer)[-21:],list(h.observation_buffer)[-21:],s.init_.map_api,list(inp.traffic_light_data),s.init_.route_roadblock_ids,max_agents=20,radius=120,is_simulation=True);o=tens.one(d,False);b={k:torch.from_numpy(np.asarray(v)[None]) for k,v in o.items()};b={k:(v.float() if v.dtype==torch.float16 else v) for k,v in b.items()}
        if any(getattr(m,"edge",0)==1 for m in s.m):                                      # networks trained with the new road edge (net/v3/edge.py) get it beside the old one; each network takes its own (net.road)
            import edge;X,Q,n=edge.edges(d["drivable_area_boundary"],float(d["agent"]["heading"][0,20]),0.);b.update(ept=torch.from_numpy(X)[None],epose=torch.from_numpy(Q)[None],en=torch.tensor([n]))
        with torch.no_grad(): 
            q=[]                                                   # 1.386 = ln 4: a rare event counts 4 times in training, so its raw chance is too high (said 54%, happened 24%)
            for m in s.m: x,pose,mask=m.encode(b);p,hd,lb,sc,ev=m.others(b,x,mask);S,O=m.path(b,x,pose,mask);q.append((p,hd,lb,sc.softmax(1)/len(s.m),(ev-1.386).sigmoid()/len(s.m),S.flatten(1).softmax(-1)/len(s.m),O/len(s.m)))
            D=[]
            if "q" in OWN:                                                                # calm distance: how far the speed part expects us to drive in 4 s on the network's own way, mean over go / follow / stop by their chance
                for m in s.m: x,pose,mask=m.encode(b);*_,e_=m.others(b,x,mask);S,O=m.path(b,x,pose,mask);P_,_=N.chosen(b,S,O);vs,_,ac=m.speed(b,x,mask,P_,e_);D.append(float((torch.stack([(N.roll(b["v0"],ac[:,z])[:,:20]*.2).sum(-1) for z in range(3)],-1)*vs.softmax(-1)).sum()))
            s.calm=sum(D)/len(D) if D else None
            p,hd,lb,pr=(torch.cat([a[i] for a in q],1) for i in range(4));ev,ps,O=(sum(a[i] for a in q) for i in(4,5,6))
        r=h.current_state[0].rear_axle;ch,sh=math.cos(r.heading),math.sin(r.heading);G=lambda q:np.stack([r.x+ch*q[...,0]-sh*q[...,1],r.y+sh*q[...,0]+ch*q[...,1]],-1);n=min(d["agent"]["num_nodes"],tens.A)
        W=[];ps=ps[0].numpy().reshape(tens.R,-1)
        for k in range(tens.R):
            if o["rkind"][k]<0: continue
            q=0 if o["rkind"][k]==0 else 1;ref=o["ref"][k].astype(float);W.append(dict(p=float(ps[k,q]),kind=int(o["rkind"][k]),ref=ref,off=O[0,k,q].clamp(-2,2).numpy().astype(float)))
        return dict(ids=d["agent"]["id"][:n],type=o["type"][:n],size=o["size"][:n],P=G(p[0,:,:n].numpy().astype(float)),H=hd[0,:,:n].numpy()+r.heading,now=np.c_[G(o["pose"][:n,:2].astype(float)),o["pose"][:n,2]+r.heading],b=np.exp(lb[0,:,:n].numpy()),pr=pr[0,:,:n].numpy(),ev=ev[0,:n].numpy(),ways=sorted(W,key=lambda w:-w["p"])),G
    def driveway(s,ref,off,v,G,shift=0.):
        """points 4 m apart -> smooth path that leaves from where the car is now"""
        d=np.hypot(*np.diff(ref,axis=0).T);n=int(np.nonzero(d>.5)[0][-1])+2 if (d>.5).any() else 0
        if n<4: return None
        R,o=ref[:n],off[:n]+shift;S=np.r_[0,np.cumsum(d[:n-1])];c=CubicSpline(S,R);t=c(S,1);u=t/np.hypot(*t.T)[:,None];nrm=np.c_[-u[:,1],u[:,0]];e0=float(-(R[0]@nrm[0]));L=max(3*v,10.) if abs(e0)<1.5 else max(4*v,20.);z=np.clip(S/L,0,1);w=1-z*z*(3-2*z);X=R+nrm*(o*(1-w)+e0*w)[:,None];X=G(X);c=CubicSpline(S,X);g=np.arange(0,S[-1],1.);Y=c(g);T=c(g,1);return [StateSE2(*Y[i],math.atan2(T[i,1],T[i,0])) for i in range(len(g))]
    def crossings(s,path,L,ego,v):
        """places on a path where the futures of a car or cyclist, together over 5%, come onto it from the side within 8 s: progress where our front should wait (1.5 m before their box), nearest first, only those we can still stop for with 4 m/s2"""
        from shapely.geometry import Point
        s0=path.linestring.project(Point(*ego.rear_axle.array));f=ego.car_footprint.vehicle_parameters.front_length;g=np.arange(s0,min(s0+f+60,path.length-.1),1.)
        if len(g)<8: return []
        q=path.interpolate(list(g),as_array=True);W=[]
        for i in range(1,len(L["ids"])):
            if L["type"][i]==1: continue
            hw=1.15+L["size"][i][1]/2+.3;now=L["now"][i];d0=np.hypot(*(q[:,:2]-now[:2]).T).min();X=L["P"][:,i];H=L["H"][:,i];D=np.hypot(X[:,:,None,0]-q[:,0],X[:,:,None,1]-q[:,1]);k=D.argmin(-1);d=D.min(-1);cr=np.abs(np.sin(H-q[k,2]))
            if d0<hw: continue                                                            # is on our path already: car following does that
            on=(d<hw)&(k>0)&(k<len(g)-1);c=on.any(1);p=float(L["pr"][c,i].sum())
            if p<.05: continue
            at_=on.argmax(1);kk=np.arange(len(c));S_=g[k[kk,at_]][c]-1.5-(L["size"][i][0]/2*np.maximum(np.abs(np.cos(H[kk,at_]-q[k[kk,at_],2])),.0)+L["size"][i][1]/2*cr[kk,at_])[c];W.append(float(S_.min()))
        out=[]
        for w in sorted(W):
            d=w-(s0+f)
            if d<.3 or v*v/(2*d)>4 or (out and w-out[-1]<3): continue
            out.append(w)
        return out[:WAITS]
    def hold(s,X,Z,ego,v):
        """nuPlan's steering lets the car drift 0.5 to 1 m out of a tight turn (drive/track.py). Where the simulated car drifts over 0.1 m from its plan, the plan given to the steering is moved the other way by that drift, twice; the car then holds the wanted line within about 0.2 m"""
        g=np.arange(0,max(20.,8*20.),.25);F={};X=np.asarray(X)[:,:Z.shape[1]]
        for it in range(2):
            Y=X.copy();new=False
            for i in range(len(X)):
                e=drift(X[i],Z[i],v,g)
                if e is not None and (i in F or np.abs(e).max()>.1): F[i]=np.clip(F.get(i,0.)-.8*gaussian_filter1d(e,3),-1.5,1.5);new=True
                if i in F: Y[i]=shifted(X[i],g,F[i])
            if not new: return Z
            Z=s._simulator.simulate_proposals(Y,ego)
        s._generator.off=(g,F);return Z
    def trail(s,path,ego):
        """way of the rear axle that keeps the CENTRE of the car on the lane middle (the centre is pulled along the line, the rear axle follows at its distance). PDM leads the rear axle along the line, so in a tight turn the front swings out of the road"""
        from nuplan.common.actor_state.state_representation import StateSE2
        from shapely.geometry import Point
        c=ego.car_footprint.rear_axle_to_center_dist;p0=path.project(Point(ego.center.x,ego.center.y));p1=min(path.length,p0+120.)
        if p1-p0<5: return None
        g=np.arange(p0,p1,.5);W=np.asarray(path.interpolate(list(g),as_array=True));N_=np.c_[-np.sin(W[:,2]),np.cos(W[:,2])];e0=float((np.array([ego.center.x,ego.center.y])-W[0,:2])@N_[0]);L=max(3*ego.dynamic_car_state.speed,10.) if abs(e0)<1.5 else max(4*ego.dynamic_car_state.speed,20.);z=np.clip((g-p0)/L,0,1);C=(W[:,:2]+N_*(e0*(1-z*z*(3-2*z)))[:,None])[1:];r=np.array([ego.rear_axle.x,ego.rear_axle.y]);o=[StateSE2(ego.rear_axle.x,ego.rear_axle.y,ego.rear_axle.heading)]
        for q in C:
            d=q-r;l=math.hypot(*d)
            if l<=c: continue
            r=q-c*d/l;o.append(StateSE2(float(r[0]),float(r[1]),math.atan2(d[1],d[0])))
        return o if len(o)>5 else None
    def _get_closed_loop_trajectory(s,inp):
        t0=time.time();ego,obs=inp.history.current_state;v=max(ego.dynamic_car_state.rear_axle_velocity_2d.x,0.);L,G=s.look(inp);t1=time.time();O={o.track_token:o for o in obs.tracked_objects.tracked_objects};s._observation.fc={}
        if "f" in OWN:
            for i,k in enumerate(L["ids"]):
                o=O.get(k)
                if o is not None and o.tracked_object_type in KIND: j=int(L["pr"][:,i].argmax());X=np.c_[L["P"][j,i],L["H"][j,i]];X=np.r_[[[o.center.x,o.center.y,o.center.heading]],X];s._observation.fc[k]=at(np.arange(41)*.2,X,o,(X[-1,:2]-X[-3,:2])/.4)
        s._observation.update(ego,obs,inp.traffic_light_data,s._route_lane_dict);lane=s._get_starting_lane(ego)
        if s._iteration==0: s.base=s._get_proposal_paths(lane)
        paths,info=[],[]
        if "w" in OWN:
            for j,w in enumerate([w for w in L["ways"] if w["p"]>.05][:3]):
                for sh in((0.,-1.2,-.6,.6,1.2) if j==0 else (0.,)):
                    q=s.driveway(w["ref"],w["off"],v,G,sh)
                    if q and len(q)>5: paths.append(PDMPath(q));info.append(dict(kind=("stay","left","right")[w["kind"]],shift=sh,p=w["p"]))
        B=s.base[:1] if paths and "p" not in OWN else s.base;s._centerline=s.base[0];s.farlane=None
        if "h" in OWN and s.base[0].linestring.distance(Point(ego.rear_axle.x,ego.rear_axle.y))>5:      # PDM's lane middle does not come near the car (Las Vegas, it starts 1 km away): it is no candidate, and progress is measured along the network's best way instead
            s.farlane=bool(paths)
            if paths: B=[];s._centerline=paths[0]
        s._generator.alone="l" in OWN
        for q in B: paths.append(q);info.append(dict(kind="lane middle",shift=0.,p=0.))
        if "k" in OWN:
            q=s.trail(s.base[0],ego)
            if q: paths.append(PDMPath(q));info.append(dict(kind="centre on lane middle",shift=0.,p=0.))
        M=PDMProposalManager(paths,s._idm_policies);M.update(lane.speed_limit_mps)
        if "b" in OWN or "g" in OWN or "s" in OWN and v<3:
            s._generator.places={}
            for j,q in enumerate(paths):
                if info[j]["shift"]!=0 and info[j]["kind"]!="lane middle": continue      # not for the shifted ways: too many candidates
                w=s.crossings(q,L,ego,v) if "b" in OWN else []
                if not w and "g" not in OWN and not("s" in OWN and v<3): continue
                if s.redahead(q,ego): continue                                              # the go speed looks at nothing ahead, so it must not be offered before a red light
                s._generator.places[j]=w
                for a in [*range(len(w)),WAITS]: M._proposals.append(PDMProposal(len(M._proposals),j,NB+a,q))
        X=s._generator.generate_proposals(ego,s._observation,M);Z=s._simulator.simulate_proposals(X,ego);s._generator.off=None
        if "e" in OWN: Z=s.hold(X,Z,ego,v)
        sc=s._scorer.score_proposals(Z,ego,s._observation,s._centerline,s._route_lane_dict,s._drivable_area_map,s._map_api)
        if "c" in OWN: k,sc=s.choose(Z,L,O,ego,sc,info,M)
        else: k=int(np.argmax(sc));s.why=dict(k=k)
        one=np.zeros(len(sc));one[k]=1;t=s._emergency_brake.brake_if_emergency(ego,one,s._scorer);s.why["pdm_brake"]=t is not None;t=t or s._generator.generate_trajectory(k);s.lastway=Z[k,:,:2].copy();s.tm.append((t1-t0,time.time()-t0))
        if SHOW: s.show(ego,L,Z,k,info,M)
        return t
    def outside(s):
        """per candidate: largest distance (m) of a corner from the road by nuPlan's measure. 0 where PDM's check finds every corner inside"""
        import shapely
        from nuplan.common.maps.maps_datatypes import SemanticMapLayer as SL
        if s.areas is None: g=[shapely.make_valid(z) for z in s._map_api._get_vector_map_layer(SL.DRIVABLE_AREA).geometry.values];s.areas=(g,shapely.STRtree(g))
        a=s._scorer._ego_areas[...,EA.NON_DRIVABLE_AREA];d=np.zeros(a.shape)
        if a.any():
            p=shapely.points(s._scorer._ego_coords[a][:,:4]);q=p.ravel();x=np.full(len(q),np.inf)
            for tree in(s.areas[1],s._drivable_area_map._str_tree): i,e=tree.query_nearest(q,return_distance=True,all_matches=False);x[i[0]]=np.minimum(x[i[0]],e)
            d[a]=x.reshape(p.shape).max(1)
        return d.max(1)
    def choose(s,Z,L,O,ego,sc,info,M):
        """Z (candidates, steps of 0.1 s, state). Chance of touching each object = sum over its futures of their chance x chance that the gap closes (Laplace, the network's own spread)"""
        T=np.arange(2,min(Z.shape[1],41),2);n=len(Z);c=ego.car_footprint.rear_axle_to_center_dist;q=Z[:,T];E=np.stack([q[...,0]+c*np.cos(q[...,2]),q[...,1]+c*np.sin(q[...,2]),q[...,2],np.full(q.shape[:2],ego.car_footprint.length),np.full(q.shape[:2],ego.car_footprint.width)],-1);people=np.zeros(n);rest=np.zeros(n);cause=[None]*n;worst=np.zeros(n);seen=set();e0=ego.rear_axle;v=Z[...,3:5];sp=np.hypot(v[...,0],v[...,1])[:,T]
        def add(P,r,name,person):
            nonlocal people,rest
            if person: people=1-(1-people)*(1-r)
            else: rest=1-(1-rest)*(1-r)
            for i in np.nonzero(r>worst)[0]: worst[i]=r[i];cause[i]=name
        stay=np.array([info[M[i].lateral_idx]["kind"] not in("left","right") and info[M[i].lateral_idx]["shift"]==0 for i in range(n)]);v0=ego.dynamic_car_state.speed;ce=ego.center
        def risk(B,b,pr,o,cal=None):
            """B (K,steps,5) futures. Not ours: (1) a car now wholly behind our rear bumper: in our own lane always, in another lane only for candidates that stay in lane; (2) contacts while we stand, only if we already stand now (stopping in front of a crossing car does count)."""
            g=gap(E[:,None],B[None]);dx,dy=o.center.x-ce.x,o.center.y-ce.y;ch,sh=math.cos(ce.heading),math.sin(ce.heading);x=ch*dx+sh*dy;y=-sh*dx+ch*dy;dh=o.center.heading-ce.heading;hl=(abs(math.cos(dh))*o.box.length+abs(math.sin(dh))*o.box.width)/2
            if x+hl<-ego.car_footprint.length/2: g=np.where((stay|(abs(y)<1.2))[:,None,None],99,g)
            if v0<.2: g=np.where(sp[:,None]<.2,99,g)
            h=np.where(g<=0,1.,.5*np.exp(-g/np.maximum(b[None],.05)));raw=(h.max(-1)*pr[None]).sum(1)
            if not cal: return raw
            q=np.clip(raw,1e-6,1-1e-4);return np.where(raw<1e-6,0.,1/(1+np.exp(-cal[1]-cal[2]*np.log(q/(1-q)))))      # fitted on half of the validation logs, checked on the other half, first checkpoint of base_s0; CALIB="spread,a,b" of other networks from contact_mix.py
        for i,k in enumerate(L["ids"]):
            if i==0: continue
            seen.add(k);o=O.get(k)
            if o is None: continue
            person=o.tracked_object_type in VRU;net_="f" in OWN and o.tracked_object_type!=TT.PEDESTRIAN;ix=T//2-1
            if net_: B=np.concatenate([L["P"][:,i][:,ix],L["H"][:,i][:,ix,None]],-1);b=CAL[0]*L["b"][:,i][:,ix];pr=L["pr"][:,i]
            else: tt=T*.1;B=np.stack([o.center.x+o.velocity.x*tt,o.center.y+o.velocity.y*tt,np.full(len(T),o.center.heading)],-1)[None];b=(.05+.12*tt)[None];pr=np.ones(1)      # people: constant velocity, as good as any network; spread from its error after 3 s
            cal=CAL if net_ else None
            if not net_ and CALCV and o.tracked_object_type!=TT.PEDESTRIAN: cal=CALCV;b=(CALCV[0]*(.1+.4*T*.1))[None]      # CALCV: cars and cyclists at constant velocity, corrected on the same logs as the networks (arm without the network, contact_mix.py CV=1)
            B=np.concatenate([B,np.broadcast_to([o.box.length,o.box.width],(*B.shape[:2],2))],-1);add(B,risk(B,b,pr,o,cal),f"{o.tracked_object_type.name.lower()} {k}",person)
        for k,o in O.items():
            if k in seen or math.hypot(o.center.x-e0.x,o.center.y-e0.y)>60: continue
            w=o.velocity if isinstance(o,Agent) else StateVector2D(0,0);tt=T*.1;B=np.stack([o.center.x+w.x*tt,o.center.y+w.y*tt,np.full(len(T),o.center.heading),np.full(len(T),o.box.length),np.full(len(T),o.box.width)],-1)[None];add(B,risk(B,(.05+.12*tt*(math.hypot(w.x,w.y)>.3))[None],np.ones(1),o),f"{o.tracked_object_type.name.lower()} {k}",o.tracked_object_type in VRU)
        m,w=s._scorer._multi_metrics,s._scorer._weighted_metrics;road=m[MM.DRIVABLE_AREA]*m[MM.DRIVING_DIRECTION];pg=s._scorer._progress_raw;pr_=pg;pg=pg if s.calm is None else np.minimum(pg,s.calm);pg=pg/max(pg.max(),1.);nice=(5*pg+5*w[WM.TTC]+2*w[WM.COMFORTABLE])/12
        nice=nice+.05*np.array([info[M[i].lateral_idx]["p"] for i in range(n)])-.02*np.array([abs(info[M[i].lateral_idx]["shift"]) for i in range(n)])
        if s.lastway is not None: a=min(15,Z.shape[1]-1);nice=nice-SW*np.clip(np.abs(-np.sin(Z[:,a,2])*(Z[:,a,0]-s.lastway[min(a+1,len(s.lastway)-1),0])+np.cos(Z[:,a,2])*(Z[:,a,1]-s.lastway[min(a+1,len(s.lastway)-1),1])),0,2)
        ok=np.ones(n,bool);out={}
        if "o" in OWN:                                                                    # after people: only candidates without expected contact and on the road, if there are any (else as before)
            z=people<=people.min()+TP;F_=z&(m[MM.NO_COLLISION]==1)&(road==1)
            if F_.any(): out.update({int(i):"road or collision rule" for i in np.nonzero(z&~F_)[0]});out.update({int(i):"people" for i in np.nonzero(~z)[0]});ok=F_
        far=None
        if "n" in OWN:                                                                    # the same place in the order as o, but only for ways that really leave the road or go the wrong way
            far=s.outside();z=people<=people.min()+TP;bad=(far>=.3)|(m[MM.DRIVING_DIRECTION]<1);F_=z&~bad
            if F_.any(): out.update({int(i):"off road or wrong way" for i in np.nonzero(z&bad)[0]});out.update({int(i):"people" for i in np.nonzero(~z)[0]});ok=F_
            elif "m" in OWN:                                                              # every way leaves the road or goes the wrong way within 4 s: after people and objects take one that leaves it least (0.1 m), not the fastest
                q=z&(rest<=rest[z].min()+TO);F_=q&(far<=far[q].min()+.1);out.update({int(i):"further off the road" for i in np.nonzero(q&~F_)[0]});out.update({int(i):"object" for i in np.nonzero(z&~q)[0]});out.update({int(i):"people" for i in np.nonzero(~z)[0]});ok=F_
        for name,x,tol in(("people",people,TP),("object",rest,TO),("collision rule",1-m[MM.NO_COLLISION],1e-6),("road",1-road,1e-6)): z=ok&(x<=x[ok].min()+tol);out.update({int(i):name for i in np.nonzero(ok&~z)[0]});ok=z
        k=int(np.argmax(np.where(ok,nice,-9)));s.why=dict(k=k,path=info[M[k].lateral_idx],speed=int(M[k].longitudinal_idx),farlane=s.farlane,calm=None if s.calm is None else round(s.calm,1),went=round(float(pr_[k]),1),most=round(float(pr_[ok].max()),1),people=round(float(people[k]),3),objects=round(float(rest[k]),3),about=cause[k] if worst[k]>.01 else None,rejected=out);u=max(out.values(),key=list(out.values()).count) if out else None
        if out: j=max(out,key=lambda i:nice[i]);s.why["best_rejected"]=dict(path=info[M[j].lateral_idx],speed=int(M[j].longitudinal_idx),because=out[j],about=cause[j],rules=[q for q,x in(("road",m[MM.DRIVABLE_AREA][j]<1),("wrong way",m[MM.DRIVING_DIRECTION][j]<1),("collision",m[MM.NO_COLLISION][j]<1)) if x],outside=None if far is None else round(float(far[j]),2))
        return k,np.where(ok,nice,0)
    def show(s,ego,L,Z,k,info,M):
        f=lambda x,d=2:np.round(np.asarray(x,float),d).tolist();e=ego.rear_axle
        with open(SHOW,"a") as g: g.write(json.dumps(dict(t=ego.time_us,ego=f([e.x,e.y,e.heading,ego.dynamic_car_state.speed]),why={a:b for a,b in s.why.items() if a!="rejected"},chosen=f(Z[k,::4,:2]),cands=[f(Z[i,::8,:2]) for i in range(0,len(Z),5)],ways=[dict(p=round(w["p"],3),kind=w["kind"]) for w in L["ways"]],objs=[dict(id=t,size=f(L["size"][i]),type=int(L["type"][i]),fut=[f(L["P"][j,i,::4]) for j in np.argsort(-L["pr"][:,i])[:3]],pr=f(np.sort(L["pr"][:,i])[::-1][:3]),ev=f(L["ev"][i])) for i,t in enumerate(L["ids"]) if i],tm=f(s.tm[-1],3)))+"\n")
