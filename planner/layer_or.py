"""Perfect intent (oracle): ORACLE=H seconds before the added person starts, the brake and the slowing (not the planner) are told that this person moves towards our path at walking or running speed. Only if our tracker has the person. On S0, where nobody starts, the same signal is a false alarm: its price."""
import math, os, stepout
from layer2 import *
import layer2
H = float(os.environ.get("ORACLE", "0")); LOG = [0]; SOFT = os.environ.get("SOFT") == "1"; FLOOR = float(os.environ.get("FLOOR", "3"))
class Mix:
    def boxes(s, inp):
        objs, out = super().boxes(inp); p = stepout.LIVE[0]
        if not H or p is None or p.on: return objs, out
        r = inp.history.current_state[0].rear_axle; v = max(inp.history.current_state[0].dynamic_car_state.rear_axle_velocity_2d.x, 0.); ahead = math.cos(p.h) * (p.x - r.x) + math.sin(p.h) * (p.y - r.y) - stepout.FRONT; go = p.trigger if p.time is None else p.time * v
        if not (v > .5 and ahead > -1 and ahead <= go + H * v and math.cos(r.heading - p.h) > .5): return objs, out
        nx, ny = -math.sin(p.h) * p.side, math.cos(p.h) * p.side; x, y = p.x + nx * p.q, p.y + ny * p.q; w = 3. if "run" in p.case else 1.5; near = [(math.hypot(o.center.x - x, o.center.y - y), i) for i, o in enumerate(objs) if o.tracked_object_type in VRU]
        if near and min(near)[0] < 1.5:
            i = min(near)[1]; objs = list(objs); o = objs[i]; objs[i] = with_speed(o, (o.velocity.x, o.velocity.y) if SOFT else (-nx * w, -ny * w)); LOG[0] += 1
            if SOFT: objs[i].soon = FLOOR
            if LOG[0] == 1: print("ORACLE first told at", round(ahead, 1), "m,", round(v, 1), "m/s", flush=True)
        return objs, out
class OraclePDM(Mix, layer2.Layered2): pass
