"""Our layer with a record of every step (29 Dec 2026): how often does the brake fire in ordinary drives, and for which object? Changes nothing in the driving. PRICE_LOG = output file (json lines, gz).
NOSPEED=1: the detector gives no speed, as METEOR2 (use with sn=0)."""
import gzip, json, math, os
from layer_or import *
from layer2 import with_speed, rel_need
F = gzip.open(os.environ["PRICE_LOG"], "at") if os.environ.get("PRICE_LOG") else None; NOS = os.environ.get("NOSPEED") == "1"; R = lambda *a: [round(float(x), 2) for x in a]
class PricePDM(OraclePDM):
    def initialize(self, i): super().initialize(i); self.who = None
    def boxes(self, inp):
        if NOS:                                                                        # true boxes without speed go into the detector; the record below keeps the truth
            e, o = inp.history.current_state; q = [with_speed(a, (0., 0.)) if isinstance(a, Agent) else a for a in o.tracked_objects.tracked_objects]
            inp = dataclasses.replace(inp, history=SimulationHistoryBuffer(deque([e]), deque([DetectionsTracks(TrackedObjects(q))]), inp.history.sample_interval))
        return super().boxes(inp)
    def guard2(self, v, p, objs):
        out = super().guard2(v, p, objs); self.who = None
        if max(out[:2]) > 3:
            n = [guard_need(v, p, [o]) for o in objs]; n = [rel_need(v, p, o, k) if o.tracked_object_type not in VRU else k for o, k in zip(objs, n)]; i = int(np.argmax(n)); o = objs[i]; w = o.velocity if isinstance(o, Agent) else StateVector2D(0, 0)
            self.who = [o.tracked_object_type.name, *R(o.center.x, o.center.y, w.x, w.y, n[i], out[0], out[1]), int(out[2])]
        return out
    def compute_planner_trajectory(self, inp):
        e, o = inp.history.current_state; t = super().compute_planner_trajectory(inp)
        if F:
            r = e.rear_axle; b = min(self.g[1], self.o["bmax"]) if self.step < self.g[0] else 0.; S = t.get_sampled_trajectory()
            near = [[a.tracked_object_type.name, a.track_token, *(round(float(x), 2) for x in (a.center.x, a.center.y, a.center.heading, a.box.length, a.box.width)), *(R(a.velocity.x, a.velocity.y) if isinstance(a, Agent) else [0., 0.])] for a in o.tracked_objects.tracked_objects if math.hypot(a.center.x - r.x, a.center.y - r.y) < 45]
            F.write(json.dumps(dict(k=self.step, t=e.time_us, x=round(r.x, 2), y=round(r.y, 2), h=round(r.heading, 4), v=round(e.dynamic_car_state.rear_axle_velocity_2d.x, 2), a=round(e.dynamic_car_state.rear_axle_acceleration_2d.x, 2), brake=round(float(b), 2), who=self.who, plan=[[round(s.rear_axle.x, 2), round(s.rear_axle.y, 2)] for s in S[::5][:9]], obj=near)) + "\n"); F.flush()
        return t
