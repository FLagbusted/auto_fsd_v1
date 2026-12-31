"""Guard version 2 on top of layer.py (imported, not changed). Every part has its own switch, all off = the layer as it is.
fix    the harder brake wins also when PDM's own emergency brake (about 4 m/s2, below 5 m/s) is on; layer.py returns PDM's trajectory then and drops the guard's brake
g2     start: a person tracked 5 times or more whose newest speed reading towards our path is above 1.25 m/s, or the mean of the last two above 0.85, counts as walking at 2.2 m/s or more at once: full brake on the first frame
       young: a person's box seen fewer than 4 times may brake with at most 3.5 m/s2, but on its first frame; rel: a moving car ahead needs only the speed difference
cap    approach speed by the person's distance to our line: the speed from which full braking 0.5 s after a start at 2.22 m/s still stops, 3.5 to 12 m/s, instead of 6 m/s for everybody
sn     speed noise of the detector on standing people, m/s;  vlag  the detector's speed is the mean over this many steps (0 = now);  blate  extra age of the boxes, steps, only with perfect boxes;  bmax  hardest brake the road allows"""
import math, os, random, zlib
from collections import deque
import numpy as np
import layer
from layer import *
FULL = 2.22
def need_m(v, delay=5, brake=8.):
    s = a = 0.; n = 0
    while v > .05: a += ((0. if n < delay else -min(brake, v / .4)) - a) / 3; w = max(v + a * .1, 0.); s += (v + w) * .05; v = w; n += 1
    return s
CAPV = np.arange(3.5, 16, .1); CAPT = np.maximum.accumulate(np.array([need_m(v) / v for v in CAPV]))
def cap_speed(lat): return float(np.interp(lat / FULL, CAPT, CAPV))
def with_speed(o, w): return Agent(o.tracked_object_type, o.box, StateVector2D(*w), o.metadata)


class Tracker2(Tracker):
    """same tracks as layer.Tracker; also remembers how often each was seen and its last two speed readings"""
    def __init__(self, mem): super().__init__(mem); self.info = {}
    def __call__(self, dets, age):
        out = super().__call__(dets, age); new = {}
        for a in self.t:
            seen, r0, r1 = self.info.get(a["id"], (0, (0., 0.), (0., 0.)))
            if a["lost"] == 0:
                z = min(dets, key=lambda q: abs(q[3] - a["h"]) + 9 * (tuple(q[6:]) != tuple(a["size"])) + math.hypot(q[1] - a["x"], q[2] - a["y"])); seen, r0, r1 = seen + 1, (z[4], z[5]), r0
            new[a["id"]] = seen, r0, r1
        self.info = new; return out


def rel_need(v, path, o, n):
    """moving car ahead in our direction: get down to its speed before the gap is used up"""
    if n <= 0 or o.tracked_object_type != T.VEHICLE or not isinstance(o, Agent): return n
    q, h = path.X[0], path.H[0]; c, s = math.cos(h), math.sin(h); u = c * o.velocity.x + s * o.velocity.y; lon = c * (o.center.x - q[0]) + s * (o.center.y - q[1]) - o.box.length / 2 - FRONT; dh = abs((o.center.heading - h + math.pi) % (2 * math.pi) - math.pi)
    return min(n, max(v - u, 0.) ** 2 / (2 * max(lon - .5 - .2 * max(v - u, 0.), .05))) if u > 1. and dh < .5 and lon > 0 else n


class Layered2(LayeredPDM):
    def __init__(self, mode='', fix=0, g2=0, cap=0, sn=0., vlag=0, blate=0, bmax=8., **kw): super().__init__(**kw); assert mode in ('', 'soft', 'aw'), mode; self.o = dict(mode=mode, fix=fix, g2=g2, cap=cap, sn=sn, vlag=vlag, blate=blate, bmax=bmax)
    def initialize(self, i): super().initialize(i); self.vh = {}; self.bh = deque(maxlen=self.o["blate"] + 1); self.trk2 = None
    def slow_speed(self, objs):
        """the detector needs several frames to see a speed: mean over the last vlag true ones"""
        out = []; seen = {}
        for o in objs:
            if o.tracked_object_type in VRU:
                h = self.vh.get(o.track_token) or deque([(o.velocity.x, o.velocity.y)], maxlen=self.o["vlag"]); h.append((o.velocity.x, o.velocity.y)); seen[o.track_token] = h; o = with_speed(o, (sum(q[0] for q in h) / len(h), sum(q[1] for q in h) / len(h)))
            out.append(o)
        self.vh = seen; return out
    def boxes(self, inp):
        ego, obs = inp.history.current_state; objs = obs.tracked_objects.tracked_objects; o = self.o
        if o["vlag"]: objs = self.slow_speed(objs)
        if not self.q[0]:
            self.bh.append(objs); return (self.bh[0], inp) if o["blate"] or o["vlag"] else (objs, inp)
        if self.det is None:
            fault, rate, length, noise, seed, mem = self.q[:6]; self.det = Detector(f"{seed} {ego.time_us}", rate, length, noise, *self.p); self.trk = Tracker2(mem); self.gn = random.Random(zlib.crc32(f"{seed} {ego.time_us} standing".encode()))
        new = self.det(objs, ego)
        if o["sn"]: new = [(*b[:4], b[4] + self.gn.gauss(0, o["sn"]), b[5] + self.gn.gauss(0, o["sn"]), *b[6:]) if b[0] in VRU and math.hypot(b[4], b[5]) <= .3 else b for b in new]
        use, self.old = (new if self.old is None else self.old), new; objs = self.trk(use, 0. if self.step == 0 else DT)
        return objs, dataclasses.replace(inp, history=SimulationHistoryBuffer(deque([ego]), deque([DetectionsTracks(TrackedObjects(objs))]), inp.history.sample_interval))
    def guard2(self, v, p, objs):
        """-> (need that may brake fully, need of young boxes, fire at once)"""
        full = soft = 0.; quick = False; info = self.trk.info if self.q[0] else {}
        for o in objs:
            n = guard_need(v, p, [o])
            if o.tracked_object_type not in VRU: full = max(full, rel_need(v, p, o, n)); continue
            seen, r0, r1 = info.get(o.track_token, (99, (o.velocity.x, o.velocity.y), (o.velocity.x, o.velocity.y)))
            if seen < 4: soft = max(soft, n); continue
            full = max(full, n)
            if seen >= 5:
                X = p.at(np.arange(0, 4 * max(v, 2.) + FRONT, .5))[0]; q = X - np.array([o.center.x, o.center.y]); e = q[int(np.hypot(*q.T).argmin())]; e = e / max(float(np.hypot(*e)), 1e-6); a, b = r0[0] * e[0] + r0[1] * e[1], r1[0] * e[0] + r1[1] * e[1]
                if a > 1.25 or (a + b) / 2 > .85:
                    k = max(math.hypot(*r0), FULL) / max(math.hypot(*r0), 1e-6); m = guard_need(v, p, [with_speed(o, (r0[0] * k, r0[1] * k))])
                    if m > 3: full = max(full, m); quick = True
        return full, soft, quick
    def compute_planner_trajectory(self, current_input):
        o = self.o; guard, ease = self.q[6:]; ego = current_input.history.current_state[0]; objs, inp = self.boxes(current_input); t = PDMClosedPlanner.compute_planner_trajectory(self, inp); self.step += 1
        p = Path(ego, t); v = max(ego.dynamic_car_state.rear_axle_velocity_2d.x, 0.); brake = None; vs = 99.; acc = 0.; need = 0.
        if guard and o['mode']:                                                       # soft: 4 m/s2 on the first alarm, full once it has lasted 0.3 s. aw: Autoware run-out times, 4 m/s2 after 0.1 s, 5 after 0.3 s, held 1 s
            need = guard_need(v, p, objs); self.streak = self.streak + 1 if need > 3 else 0; soft = o['mode'] == 'soft'
            if self.streak >= 4: self.g = (self.step + (3 if soft else 10), min(max(1.2 * need, 3.), 8.) if soft else 5.)
            elif self.streak >= (1 if soft else 2) and not (self.step < self.g[0] and self.g[1] > 4.): self.g = (self.step + 3, 4.)
        elif guard and not o["g2"]:
            need = guard_need(v, p, objs); self.streak = self.streak + 1 if need > 3 else 0
            if self.streak >= 2: self.g = (self.step + 3, min(max(1.2 * need, 3.), 8.))
        elif guard:
            need, soft, quick = self.guard2(v, p, objs); self.streak = self.streak + 1 if need > 3 else 0
            if quick: self.g = (self.step + 3, 8.)
            elif self.streak >= 2: self.g = (self.step + 3, min(max(1.2 * need, 3.), 8.))
            elif soft > 3 and not (self.step < self.g[0] and self.g[1] > 3.5): self.g = (self.step + 3, 3.5)
        if guard and self.step < self.g[0]: brake = min(self.g[1], o["bmax"])
        if ease:
            for x in objs:
                if x.tracked_object_type not in VRU: continue
                fl = getattr(x, 'soon', ease)
                if o["cap"]:
                    S = p.at(np.arange(0, 60, .5))[0]; fl = cap_speed(float(np.hypot(S[:, 0] - x.center.x, S[:, 1] - x.center.y).min()))
                    if fl > 12: continue
                u, a = ease_speed(v, p, [x], fl, 1); vs = min(vs, u); acc = max(acc, a)
        if os.environ.get('LAYER_LOG'): open(os.environ['LAYER_LOG'], 'a').write(f"{ego.time_us} {v:.3f} {ego.dynamic_car_state.rear_axle_acceleration_2d.x:.3f} {need:.2f} {brake or 0.:.2f} {vs:.2f} {int(p.back)}\n")
        if p.back:
            pdm = 4.05 - .09 * v; b = min(brake or 0., v / .4)
            if not (o["fix"] and b > pdm and v > .5): return t
            st = p.states; tt = np.array([(s.time_us - st[0].time_us) / 1e6 for s in st]); s = (v - b / LQR) * tt; h = ego.rear_axle.heading; f = np.array([math.cos(h), math.sin(h)]); X = np.array([ego.rear_axle.x, ego.rear_axle.y]) + s[:, None] * f
            return InterpolatedTrajectory([EgoState.build_from_rear_axle(StateSE2(*X[i], h), StateVector2D(v - b / LQR, 0), StateVector2D(0, 0), z.tire_steering_angle, z.time_point, z.car_footprint.vehicle_parameters) for i, z in enumerate(st)])
        return retime(ego, p, brake, vs, acc) or t
