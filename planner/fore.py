"""Rule r with another forecast of the other cars and cyclists inside PDM. FORE = cv (PDM's own, untouched) | cvx (constant velocity through this code, a check) | net (Plan-R1's first stage, from fserv.py) | rec (the recording).
Changed: the boxes PDM expects at each future step (speed along each path, collision and time-to-collision scores) and the speed and direction of such a car at that step. People, static things and the brake: as before."""
import importlib.util,json,math,os,pickle,socket,struct,sys
import numpy as np, shapely.creation
from layer_roll import *
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType as TT
from tuplan_garage.planning.simulation.planner.pdm_planner.observation.pdm_observation import PDMObservation
from tuplan_garage.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map import PDMOccupancyMap
FORE=os.environ.get("FORE","cv");KIND=(TT.VEHICLE,TT.BICYCLE);SOCK=os.environ.get("FSOCK","/tmp/fserv29.sock");G5=np.arange(0,8.51,.1);assert FORE in("cv","cvx","net","rec"),FORE
def wrap(a): return (a+np.pi)%(2*np.pi)-np.pi
def boxes(X,l,w):
    """(n,3) poses -> (n,4,2) corners"""
    c,s=np.cos(X[:,2]),np.sin(X[:,2]);f=np.c_[c,s]*l/2;n=np.c_[-s,c]*w/2;p=X[:,:2];return np.stack([p+f+n,p-f+n,p-f-n,p+f-n],1)
class View:
    def __init__(s,o): s.o=o
    def __getitem__(s,k):
        b=s.o._object_manager.unique_objects[k];F=s.o.fc.get(k)
        if F is None: return b
        i=min(s.o.last,len(F)-2);q=(k,i)
        if q not in s.o.memo:
            v=(F[i+1,:2]-F[i,:2])/.1;s.o.memo[q]=Agent(b.tracked_object_type,OrientedBox(StateSE2(*F[i]),b.box.length,b.box.width,b.box.height),StateVector2D(*v),b.metadata)
        return s.o.memo[q]
class ForeObs(PDMObservation):
    """fc: token -> poses (x,y,heading) at 0, 0.1 .. 8.5 s, global"""
    fc={};last=0;memo={}
    def __getitem__(s,i): s.last=i;return super().__getitem__(i)
    @property
    def unique_objects(s): return View(s) if s.fc else super().unique_objects
    def update(s,ego,obs,tl,route):
        super().update(ego,obs,tl,route);s.memo={}
        if not s.fc: return
        U=s._object_manager.unique_objects;first=s._occupancy_maps[0];use=[t for t in first.tokens if t in s.fc];s.used=len(use);P={}
        for t in use: b=U[t].box;P[t]=shapely.creation.polygons(boxes(s.fc[t][::s._observation_sample_res],b.length,b.width))
        for k in range(1,len(s._occupancy_maps)):
            m=s._occupancy_maps[k];g=np.array(m._geometries,dtype=np.object_)
            for t in use: g[m.token_to_idx[t]]=P[t][min(k,len(P[t])-1)]
            s._occupancy_maps[k]=PDMOccupancyMap(m.tokens,g)
def cv(o):
    v=o.velocity.magnitude();a=math.atan2(o.velocity.y,o.velocity.x);h=o.center.heading;h=h if abs(wrap(h-a))<math.pi/2 else h+math.pi
    return np.c_[o.center.x+math.cos(h)*v*G5,o.center.y+math.sin(h)*v*G5,np.full(len(G5),o.center.heading)]
def at(T,X,o,last):
    """poses X at times T (from now), moved so that the first one is where the car is now; after the last one: goes on with its last speed"""
    X=np.asarray(X,float);h=np.unwrap(X[:,2]);t=np.minimum(G5,T[-1]);Y=np.c_[np.interp(t,T,X[:,0]),np.interp(t,T,X[:,1]),np.interp(t,T,h)];over=np.maximum(G5-T[-1],0)[:,None];Y[:,:2]+=over*np.asarray(last)
    Y[:,:2]+=np.array([o.center.x,o.center.y])-X[0,:2];Y[:,2]+=wrap(o.center.heading-X[0,2]);return Y
class ForePDM(RollPDM):
    requires_scenario=True
    def __init__(s,scenario,**kw): super().__init__(**kw);s.sc=scenario;q=s._observation;s._observation=ForeObs(s._trajectory_sampling,s._proposal_sampling,s._map_radius);s.err=[];s.n=[0,0,0]
    def initialize(s,i):
        super().initialize(i);s.init_=i;s.rec=None;s.sock=None
        if FORE!="cv": s.rec=s.recording()
        if FORE=="net":
            R=os.path.expanduser(os.environ.get("PLANR1","~/nuplan/Plan-R1"));sys.path.insert(0,R);spec=importlib.util.spec_from_file_location("pr1_features",R+"/datasets/nuplan_utils.py");m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);sys.path.remove(R);s.features=m.get_features;s.sock=socket.socket(socket.AF_UNIX);s.sock.connect(SOCK)
    def __getstate__(s): return {k:v for k,v in s.__dict__.items() if k not in('sock','features','rec','sc')}      # nuPlan saves the planner with the drive
    def recording(s):
        """token -> {step: (x,y,h)} at 0.1 s, from the start to 8.5 s after the end"""
        c=s.sc;n=c.get_number_of_iterations();D={};dt=c.database_interval;assert abs(dt-.1)<.01,dt
        def put(k,q):
            for o in q.tracked_objects.tracked_objects:
                if o.tracked_object_type in KIND: D.setdefault(o.track_token,{})[k]=(o.center.x,o.center.y,o.center.heading)
        for k in range(n): put(k,c.get_tracked_objects_at_iteration(k))
        for j,q in enumerate(c.get_future_tracked_objects(n-1,8.5,85)): put(n+j,q)
        return D
    def from_rec(s,o,k):
        z=s.rec.get(o.track_token)
        if not z or k not in z: return None
        K=[k]
        while K[-1]+1 in z and K[-1]-k<85: K.append(K[-1]+1)
        if len(K)<3: return None
        X=np.array([z[i] for i in K]);T=(np.array(K)-k)*.1;m=min(5,len(K)-1);return at(T,X,o,(X[-1,:2]-X[-1-m,:2])/(.1*m))
    def from_net(s,inp,O):
        h=inp.history;d,c=s.features(list(h.ego_state_buffer)[-21:],list(h.observation_buffer)[-21:],s.init_.map_api,list(inp.traffic_light_data),s.init_.route_roadblock_ids,radius=120,is_simulation=True)
        import torch
        num=lambda x: {k:num(v) for k,v in x.items()} if isinstance(x,dict) else x.numpy() if torch.is_tensor(x) else x
        b=pickle.dumps(num(d));s.sock.sendall(struct.pack("<I",len(b))+b);r=rd(s.sock);P,H,p0,h0=[np.frombuffer(b,t).reshape(n).copy() if isinstance(n,tuple) else x for x in pickle.loads(r) for n,t,b in [x if isinstance(x,tuple) else (None,None,None)]];c=c.numpy();A={t:i for i,t in enumerate(d["agent"]["id"])};out={}
        for o in O:
            i=A.get(o.track_token)
            if i is None: continue
            X=np.c_[np.vstack([p0[i],P[i]])+c,np.r_[h0[i],H[i]]];out[o.track_token]=at(np.arange(17)*.5,X,o,(X[-1,:2]-X[-2,:2])/.5)
        return out
    def compute_planner_trajectory(s,inp):
        s._observation.fc={}
        if FORE!="cv":
            k=inp.iteration.index;O=[o for o in inp.history.current_state[1].tracked_objects.tracked_objects if o.tracked_object_type in KIND];C={o.track_token:cv(o) for o in O};Q={o.track_token:s.from_rec(o,k) for o in O};N=s.from_net(inp,O) if FORE=="net" else {};F={"cvx":C,"rec":Q,"net":N}[FORE]
            s._observation.fc={t:F.get(t) if F.get(t) is not None else C[t] for t in C};s.n[0]+=len(C);s.n[1]+=sum(F.get(t) is not None for t in C)
            e=inp.history.current_state[0].rear_axle
            for o in O:                                                                     # where was it really 1, 3, 5 s later (replay: exact)
                z=s.rec.get(o.track_token,{});g=[(z[k+j][0]-s._observation.fc[o.track_token][j,0],z[k+j][1]-s._observation.fc[o.track_token][j,1],z[k+j][0]-C[o.track_token][j,0],z[k+j][1]-C[o.track_token][j,1]) if k+j in z else None for j in(10,30,50)]
                if o.velocity.magnitude()>1 and math.hypot(o.center.x-e.x,o.center.y-e.y)<50 and g[1]: s.err.append([[round(math.hypot(q[0],q[1]),3),round(math.hypot(q[2],q[3]),3)] if q else None for q in g])
        t=super().compute_planner_trajectory(inp)
        if FORE!="cv" and inp.iteration.index>=s.sc.get_number_of_iterations()-2 and not s.n[2]: s.n[2]=1;print("FORE",json.dumps(dict(token=s.sc.token,arm=FORE,cars=s.n[0],forecast=s.n[1],err=s.err[::5])),flush=True)
        return t
def rd(c):
    def k(n):
        b=b""
        while len(b)<n:
            q=c.recv(min(n-len(b),1<<20))
            if not q: raise ConnectionError("forecast server closed")
            b+=q
        return b
    return k(struct.unpack("<I",k(4))[0])
