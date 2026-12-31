"""Rule k, "keep the way" (29 Dec 2026). PDM offers parallel tracks 1 m apart and chooses again every 0.1 s; many needless brakes start in the frame in which the way jumps.
If the NEW way would make the brake ask for more than 3 m/s2, and the way we are already on would not, for ANY object (people too), the car stays on its present way with the speed the planner wants now, for at most 1.5 s. Then the new way is taken and the brake decides as today.
A danger on the present way is never touched: there the brake works as before. Letters of RULE as in layer_rule.py, plus k."""
import layer2
from layer_rule import *
from layer import Path, InterpolatedTrajectory, EgoState, PDMClosedPlanner as PDM0
class Way:
    """the way driven now, from the place of the car on it"""
    def __init__(s, old, ego):
        r = ego.rear_axle; q = np.array([r.x, r.y]); G = np.arange(0, 12, .1); X, H = old.at(G); i = int(np.hypot(*(X - q).T).argmin()); s.s0 = float(G[i]); s.o = old; X, H = X[i], H[i]; s.side = abs(float(-math.sin(H) * (q - X)[0] + math.cos(H) * (q - X)[1])); s.turn = abs((r.heading - H + math.pi) % (2 * math.pi) - math.pi)
    def at(s, d): return s.o.at(np.asarray(d) + s.s0)
def asks(v, p, objs):
    b = 0.
    for o in objs:
        n = guard_need(v, p, [o]); n = n if o.tracked_object_type in VRU else rel_need(v, _H(p), o, n); b = max(b, n)
        if b > 3: return b
    return b
class _H:
    """rel_need reads the first point of a way as X[0], H[0]"""
    def __init__(s, p): x, h = p.at(np.array([0.])); s.X, s.H = x, h
class Shim:
    @staticmethod
    def compute_planner_trajectory(self, inp):
        t = PDM0.compute_planner_trajectory(self, inp)
        if "k" not in RULE: return t
        ego, obs = inp.history.current_state; v = max(ego.dynamic_car_state.rear_axle_velocity_2d.x, 0.); new = Path(ego, t); objs = obs.tracked_objects.tracked_objects
        if self.way is not None and not new.back and v >= .3 and self.held < 15 and asks(v, new, objs) > 3:
            w = Way(self.way, ego)
            if w.side < .7 and w.turn < .35 and asks(v, w, objs) <= 3:
                if not self.held: print(f"KEEP {ego.time_us} v {v:.1f}", flush=True)
                self.held += 1; st = new.states; tt = np.array([(z.time_us - st[0].time_us) / 1e6 for z in st]); X, h = w.at(new.s); u = np.gradient(new.s, tt); a = np.gradient(u, tt)
                return InterpolatedTrajectory([EgoState.build_from_rear_axle(StateSE2(*X[i], h[i]), StateVector2D(u[i], 0), StateVector2D(a[i], 0), z.tire_steering_angle, z.time_point, z.car_footprint.vehicle_parameters) for i, z in enumerate(st)])
        self.held = 0; self.way = None if new.back or new.s[-1] < 1. else new; return t
layer2.PDMClosedPlanner = Shim
class KeepPDM(RulePDM):
    def initialize(self, i): super().initialize(i); self.way = None; self.held = 0
