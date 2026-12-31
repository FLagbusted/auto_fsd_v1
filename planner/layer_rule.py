"""Brake rule variants for vehicles and static things (29 Dec 2026). People and cyclists keep today's rule. RULE = letters:
 w  moving vehicles (over 1 m/s) whose heading is more than 60 degrees from our way at their place are left to the planner
 l  fires only if more than 5 m/s2 is needed instead of 3
 c  the need of the SAME object must have lasted 3 frames before it counts; with the two frames of today: 4 frames = 0.4 s
 n  no vehicles and static things at all (lower end of the price, not a candidate);  0  no brake at all (planner and slowing only)
empty = today's rule, must reproduce the old drives exactly."""
import os, math, numpy as np
from layer_price import *
RULE = os.environ.get("RULE", "")
class RulePDM(PricePDM):
    def initialize(self, i): super().initialize(i); self.run = {}
    def guard2(self, v, p, objs):
        if not RULE: return super().guard2(v, p, objs)
        if "0" in RULE: return super().guard2(v, p, [])
        keep, run = [], {}
        for o in objs:
            if o.tracked_object_type in VRU: keep.append(o); continue
            if "n" in RULE: continue
            n = rel_need(v, p, o, guard_need(v, p, [o]))
            if n <= (5 if "l" in RULE else 3): continue
            if "w" in RULE and isinstance(o, Agent) and math.hypot(o.velocity.x, o.velocity.y) > 1:
                X, H = p.at(np.arange(0, 60, .5)); h = H[int(np.hypot(X[:, 0] - o.center.x, X[:, 1] - o.center.y).argmin())]
                if math.cos(o.center.heading - h) < .5: continue
            run[o.track_token] = self.run.get(o.track_token, 0) + 1
            if "c" in RULE and run[o.track_token] < 3: continue
            keep.append(o)
        self.run = run; return super().guard2(v, p, keep)
