"""PDM-Closed behind a realistic detector, with our layer switched on part by part. The planner itself is not changed. Helpers from degrade.py.

detector  (fault=1) misses in gaps of 0.5 s on average, share by class, distance and how much of the object is hidden behind nearer ones (p_miss below); false person-sized boxes;
          position noise; boxes are one step (0.1 s) old; no identities.
tracker   the same in every arm: nearest match within a gate, smoothed speed, moved on by the age of the box. mem = steps an object seen in 2 frames in a row is carried on after it is lost.
guard     life_evade.need_stop with the real car outline: brake needed to stop before the first conflict on the path being driven in 3 s; a person may stop anywhere on the way.
          Above 3 m/s2 in 2 frames in a row: brake 1.2 x that, up to 8, for at least 0.3 s. Uses the boxes only, never the planner's opinion. 0.3 m to the side of our car counts as contact for people and cyclists only.
early     ease-off that starts earlier: allowed speed sqrt(floor^2 + 4 x (metres to the person - 9)), so the floor is reached 9 m before the person at 2 m/s2; looks 4 s ahead.
          Above it: brake as needed to be at the floor 9 m before the person, plus 1 per m/s too fast, at most 3 m/s2 (with the 2 m/s2 cap the car was still at 10.5 instead of 7.0 m/s)
ease      floor speed near people and cyclists less than 3 s ahead and 4.3 m to the side of the path (life_intent.ease). Not near cars: in nuPlan parked cars are everywhere, so that would mean 6 m/s always.
Guard and ease change only WHEN the car reaches the points of the planned path, never the path, and only to later.
"""
import dataclasses, math, os, random, zlib
from collections import deque
import numpy as np
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.static_object import StaticObject
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType as T
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from tuplan_garage.planning.simulation.planner.pdm_planner.pdm_closed_planner import PDMClosedPlanner

OFF = os.environ.get('OFF', '')
LQR = 10 / 11.               # nuPlan's tracker brakes by about 0.91 x (speed - wanted speed): weights 10 and 1, 1 s ahead (lqr_tracker.yaml)
DT = .1; VRU = (T.PEDESTRIAN, T.BICYCLE); FRONT, REAR, HALF = 4.05, 1.13, 1.15      # car outline from the rear axle (Pacifica), m
# share of objects found = peak x distance factor x visibility factor. Shape: arXiv 2302.11919 Fig. 6 (camera, nuScenes, all classes together); level for people: recall 0.52-0.57 over all distances,
# arXiv 2411.08482 Table I, so 0.70 near and in full view is a guess (good 0.90, weak 0.50). Cars: guess.
FAR = {"person": ([0, 30, 35, 45, 55], [1, 1, .80, .62, .41]), "car": ([0, 30, 40, 60], [1, 1, .9, .55])}; VIEW = ([0, .2, .5, .7, .9], [0, .45, .70, .90, 1]); CAR_PEAK = .90
def p_miss(person, d, hid, peak): k = "person" if person else "car"; return 1 - (peak if person else CAR_PEAK) * np.interp(d, *FAR[k]) * np.interp(1 - hid, *VIEW)


def hidden(objs, x, y):
    """share of each object's viewing angle covered by nearer objects (vehicles and static things, seen from the car)"""
    C = np.array([[(c.x - x, c.y - y) for c in o.box.all_corners()] for o in objs]).reshape(len(objs), 4, 2); d = np.hypot(*np.array([(o.center.x - x, o.center.y - y) for o in objs]).T)
    mid = np.arctan2(C[..., 1].mean(1), C[..., 0].mean(1)); a = (np.arctan2(C[..., 1], C[..., 0]) - mid[:, None] + np.pi) % (2 * np.pi) - np.pi; lo, hi = a.min(1), a.max(1); out = np.zeros(len(objs)); block = np.array([o.tracked_object_type == T.VEHICLE for o in objs])
    for i in range(len(objs)):
        g = np.linspace(lo[i], hi[i], 15); cov = np.zeros(15, bool)
        for j in np.nonzero(block & (d < d[i] - 1.) & (d < 60))[0]: s = (mid[j] - mid[i] + np.pi) % (2 * np.pi) - np.pi; cov |= (g >= s + lo[j]) & (g <= s + hi[j])
        out[i] = cov.mean()
    return out, d


class Detector:
    def __init__(self, seed, rate, length, noise, gap=5, peak=.7): self.seed, self.rate, self.length, self.noise, self.gap, self.peak = seed, rate, length, noise, gap, peak; self.chain = {}; self.g = random.Random(zlib.crc32(f"{seed} ghosts".encode())); self.ghost = None; self.stat = [0, 0, 0]
    def __call__(self, objs, ego):
        r = ego.rear_axle; out = []
        if objs:
            hid, d = hidden(objs, r.x + 1.5 * math.cos(r.heading), r.y + 1.5 * math.sin(r.heading))
            for o, h, q in zip(objs, hid, d):
                p = 0. if 'miss' in OFF else float(p_miss(o.tracked_object_type in VRU, q, h, self.peak)); t = o.track_token
                if t not in self.chain: g = random.Random(zlib.crc32(f"{self.seed} {t}".encode())); self.chain[t] = [g, g.random()]
                else:                                                             # one slowly redrawn number per object: share p at all times, also at the moment it comes out from behind something
                    c = self.chain[t]; new = c[0].random() < min(1., 1 / (self.gap * max(1 - p, 1e-9))); u = c[0].random(); c[1] = u if new else c[1]
                g, u = self.chain[t]; m = u < p; n = [g.gauss(0, self.noise) for _ in range(2)]; w = [g.gauss(0, .3) * ('speed' not in OFF) for _ in range(2)]; self.stat[1] += 1
                if m: self.stat[0] += 1; continue
                v = o.velocity if isinstance(o, Agent) else StateVector2D(0, 0); out.append((o.tracked_object_type, o.center.x + n[0], o.center.y + n[1], o.center.heading, v.x + w[0] * (v.magnitude() > .3), v.y + w[1] * (v.magnitude() > .3), o.box.length, o.box.width, o.box.height))
        if self.rate:
            g = self.g; on = g.random() >= 1 / self.length if self.ghost else g.random() < self.rate / (1 - self.rate) / self.length
            if on and not self.ghost: f, s = g.uniform(3, 40), g.uniform(-4, 4); w = g.uniform(-1, 1) * (g.random() < .5); c, k = math.cos(r.heading), math.sin(r.heading); self.ghost = [r.x + c * (FRONT + f) - k * s, r.y + k * (FRONT + f) + c * s, r.heading, -k * w, c * w]
            if not on: self.ghost = None
            if self.ghost: self.stat[2] += 1; q = self.ghost; out.append((T.PEDESTRIAN, *q, .7, .7, 1.7)); q[0] += q[3] * DT; q[1] += q[4] * DT
        return out


class Tracker:
    """greedy nearest match; position and speed smoothed; lost objects kept 10 steps for matching, given out for `mem` steps only"""
    def __init__(self, mem): self.mem = mem; self.t = []; self.n = 0
    def __call__(self, dets, age):
        for a in self.t: a["x"] += a["vx"] * DT; a["y"] += a["vy"] * DT; a["lost"] += 1
        pairs = sorted((math.hypot(a["x"] - z[1], a["y"] - z[2]), i, j) for i, a in enumerate(self.t) for j, z in enumerate(dets) if (a["type"] in VRU) == (z[0] in VRU) and (a["type"] == T.VEHICLE) == (z[0] == T.VEHICLE)); ti, dj = set(), set()
        for q, i, j in pairs:
            if q > 2.: break
            if i in ti or j in dj: continue
            ti.add(i); dj.add(j); a, z = self.t[i], dets[j]; run = a["run"] + 1 if a["lost"] == 1 else 1
            a.update(x=a["x"] + .5 * (z[1] - a["x"]), y=a["y"] + .5 * (z[2] - a["y"]), h=z[3], vx=a["vx"] + .4 * (z[4] - a["vx"]), vy=a["vy"] + .4 * (z[5] - a["vy"]), size=z[6:], run=run, ok=a["ok"] or run >= 2, lost=0)
        for j, z in enumerate(dets):
            if j not in dj: self.n += 1; self.t.append(dict(type=z[0], id=f"trk{self.n}", x=z[1], y=z[2], h=z[3], vx=z[4], vy=z[5], size=z[6:], run=1, ok=False, lost=0))
        self.t = [a for a in self.t if a["lost"] <= 10]; out = []
        for a in self.t:
            if a["lost"] and not (a["ok"] and a["lost"] <= self.mem): continue
            m = SceneObjectMetadata(0, a["id"], None, a["id"]); v = (a["vx"], a["vy"]) if math.hypot(a["vx"], a["vy"]) > .3 else (0., 0.); b = OrientedBox(StateSE2(a["x"] + v[0] * age, a["y"] + v[1] * age, a["h"]), *a["size"])
            out.append(Agent(a["type"], b, StateVector2D(*v), m) if a["type"] in (T.VEHICLE, *VRU) else StaticObject(a["type"], b, m))
        return out


class Path:
    """planned rear-axle points by distance; goes on straight after the end"""
    def __init__(self, ego, traj):
        self.states = traj._trajectory; P = np.array([(s.rear_axle.x, s.rear_axle.y) for s in self.states]); r = ego.rear_axle; f = np.array([math.cos(r.heading), math.sin(r.heading)]); self.back = float((P[min(5, len(P) - 1)] - P[0]) @ f) < -1e-3
        self.s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; k = np.r_[True, np.diff(self.s) > 1e-3]
        if self.back or self.s[-1] < 1.: self.S = np.array([0., 80.]); self.X = np.stack([np.array([r.x, r.y]), np.array([r.x, r.y]) + 80 * f]); self.H = np.array([r.heading] * 2)
        else:
            X, S = P[k], self.s[k]; n = max(int(np.searchsorted(S, S[-1] - 2.)), 0); n = min(n, len(X) - 2); e = X[-1] - X[n]; e = e / np.hypot(*e); self.S = np.r_[S, S[-1] + 80]; self.X = np.r_[X, [X[-1] + 80 * e]]
            h = np.unwrap([s.rear_axle.heading for s in self.states])[k]; self.H = np.r_[h, h[-1]]
    def at(self, s): return np.stack([np.interp(s, self.S, self.X[:, i]) for i in (0, 1)], -1), np.interp(s, self.S, self.H)


def outline(o):
    """points around the box, relative to its centre, at most 1 m apart"""
    c = np.array([(q.x - o.center.x, q.y - o.center.y) for q in o.box.all_corners()]); return np.concatenate([a + (b - a) * np.linspace(0, 1, max(int(np.hypot(*(b - a))) + 1, 2), endpoint=False)[:, None] for a, b in zip(c, np.roll(c, -1, 0))])


def guard_need(v, path, objs, react=.2, margin=.3):
    """brake (m/s2) needed to stop before the first conflict in the next 3 s at the present speed; 0 = none"""
    if v < .3: return 0.
    t = np.arange(0, 3.01, DT); X, h = path.at(v * t); c, s = np.cos(h)[:, None], np.sin(h)[:, None]; best = 0.
    for o in objs:
        p = np.array([o.center.x, o.center.y])
        if np.hypot(*(p - X[0])) > 3 * v + 25: continue
        w = np.array([o.velocity.x, o.velocity.y]) if isinstance(o, Agent) else np.zeros(2); B = outline(o); person = o.tracked_object_type == T.PEDESTRIAN
        if person: Q = (p + B)[None] + (w * t[:, None])[:, None]; Q = Q.reshape(-1, 2)[None] - X[:, None]; late = np.repeat(t, len(B))[None] > t[:, None] + 1e-9      # everywhere between now and then
        else: Q = (p + B)[None] + (w * t[:, None])[:, None] - X[:, None]; late = np.zeros(Q.shape[:2], bool)
        lon, lat = c * Q[..., 0] + s * Q[..., 1], -s * Q[..., 0] + c * Q[..., 1]; m = (np.abs(lat) < HALF + (margin if o.tracked_object_type in VRU else 0.)) & (lon > -REAR) & (lon < FRONT + margin) & ~late
        if not m.any(): continue
        k = int(m.any(1).argmax()); first = np.where(m[k], lon[k], 99.).min()
        if first < FRONT - v * DT - .5: continue                                    # already beside us, or runs into our side or tail: braking does not help (0.1 s steps, so a frontal hit is seen up to v x 0.1 s deep)
        room = v * t[k] + first - FRONT - margin - v * react; best = max(best, v * v / (2 * max(room, .05)))
    return min(best, 50.)


ZONE = float(os.environ.get("ZONE", "4.3")); SOONZ = float(os.environ.get("SOONZ", "4.3"))
ZIN = float(os.environ.get("ZIN", "99")); OUTF = float(os.environ.get("OUTF", "6"))
def ease_speed(v, path, objs, floor, early=0):
    """allowed speed; with early also the brake to get there (0 = not too fast)"""
    vs = 99.; acc = 0.
    for o in objs:
        if o.tracked_object_type not in VRU: continue
        S = np.arange(0, (4 if early else 3) * max(v, 2.) + FRONT + .1, .5); X, h = path.at(S); q = np.array([o.center.x, o.center.y]) - X; i = int(np.hypot(*q.T).argmin()); lat = abs(-math.sin(h[i]) * q[i, 0] + math.cos(h[i]) * q[i, 1]); lon = math.cos(h[i]) * q[i, 0] + math.sin(h[i]) * q[i, 1]
        if lat < (SOONZ if hasattr(o, 'soon') else ZONE) and abs(lon) < .6 and S[i] > FRONT:
            fl = floor if lat < ZIN or hasattr(o, 'soon') else max(floor, OUTF)
            g = S[i] - FRONT - .4; u = math.sqrt(fl ** 2 + 4 * max(g - 9, 0)) if early else max(-3 + math.sqrt(9 + 12 * max(g, 0)), fl); vs = min(vs, u)
            if early and v > u: acc = max(acc, min((v * v - fl * fl) / (2 * max(g - 9, .1)) + v - u, 3.))
    return (vs, acc) if early else vs


def retime(ego, path, brake, vs, acc=0.):
    """same path, reached later: distance driven = the smallest of plan, brake (m/s2 or None) and easing off at most 2 m/s2 to vs"""
    st = path.states; t = np.array([(s.time_us - st[0].time_us) / 1e6 for s in st]); v = max(ego.dynamic_car_state.rear_axle_velocity_2d.x, 0.); s = path.s.copy()
    if vs < 98: a = min(max((vs - v) / .5, -2.), 0.) if v > vs else 1.5; te = np.clip((vs - v) / a, 0, None) if a else 0.; q = np.minimum(t, te); s = np.minimum(s, v * q + a * q * q / 2 + vs * np.maximum(t - te, 0))
    if acc: s = np.minimum(s, np.maximum(v - acc / LQR, 0.) * t)                      # early ease-off: the speed the tracker needs to see for this brake
    if brake: s = np.minimum(s, (v - min(brake, v / .4) / LQR) * t)                 # speed the tracker needs to see for this brake, may be below 0 as in PDM's own emergency brake; fades out below brake x 0.4 s so that the car does not roll back
    if np.allclose(s, path.s): return None
    X, h = path.at(np.maximum(s, 0)); X = X + np.minimum(s, 0)[:, None] * np.array([math.cos(ego.rear_axle.heading), math.sin(ego.rear_axle.heading)]); u = np.gradient(s, t); acc = np.gradient(u, t)
    return InterpolatedTrajectory([EgoState.build_from_rear_axle(StateSE2(*X[i], h[i]), StateVector2D(u[i], 0), StateVector2D(acc[i], 0), z.tire_steering_angle, z.time_point, z.car_footprint.vehicle_parameters) for i, z in enumerate(st)])


class LayeredPDM(PDMClosedPlanner):
    def __init__(self, fault=0, rate=.01, length=3, noise=.3, seed=0, mem=0, guard=0, ease=0., early=0, force=0, gap=5, peak=.7, **kw): super().__init__(**kw); self.q = fault, rate, length, noise, seed, mem, guard, ease; self.p = gap, peak; self.early, self.force = early, force
    def initialize(self, i): super().initialize(i); self.det = None; self.old = None; self.streak = 0; self.g = (-1, 0.); self.step = 0; self.since = 0
    def boxes(self, inp):
        ego, obs = inp.history.current_state; objs = obs.tracked_objects.tracked_objects; fault, rate, length, noise, seed, mem = self.q[:6]
        if not fault: return objs, inp
        if self.det is None: self.det = Detector(f"{seed} {ego.time_us}", rate, length, noise, *self.p); self.trk = Tracker(mem)
        new = self.det(objs, ego); use, self.old = (new if self.old is None else self.old), new; first = self.step == 0
        objs = self.trk(use, 0. if first else DT)
        return objs, dataclasses.replace(inp, history=SimulationHistoryBuffer(deque([ego]), deque([DetectionsTracks(TrackedObjects(objs))]), inp.history.sample_interval))
    def compute_planner_trajectory(self, current_input):
        guard, ease = self.q[6:]; ego = current_input.history.current_state[0]; objs, inp = self.boxes(current_input); t = super().compute_planner_trajectory(inp); self.step += 1
        if not (guard or ease or self.force): return t
        p = Path(ego, t); v = max(ego.dynamic_car_state.rear_axle_velocity_2d.x, 0.); brake = None; vs = 99.; acc = 0.
        if guard:
            need = guard_need(v, p, objs); self.streak = self.streak + 1 if need > 3 else 0
            if self.streak >= 2: self.g = (self.step + 3, min(max(1.2 * need, 3.), 8.))
            if self.step < self.g[0]: brake = self.g[1]
        if self.force:                                                                # label check only: full brake 0.4 s after the added person starts to move, whatever the boxes say
            self.since += any(o.track_token == "stepout" and o.velocity.magnitude() > 0 for o in current_input.history.current_state[1].tracked_objects.tracked_objects) or self.since > 0; brake = 8. if self.since > 4 else brake
        if os.environ.get('FORCE_BRAKE') and self.step > 40: brake = float(os.environ['FORCE_BRAKE'])
        if ease:
            vs = ease_speed(v, p, objs, ease, self.early)
            if self.early: vs, acc = vs
        if os.environ.get('LAYER_LOG'): open(os.environ['LAYER_LOG'], 'a').write(f"{ego.time_us} {v:.3f} {ego.dynamic_car_state.rear_axle_acceleration_2d.x:.3f} {need if guard else 0.:.2f} {brake or 0.:.2f} {vs:.2f} {int(p.back)}\n")
        if p.back: return t                                                           # PDM's own emergency brake is already on
        return retime(ego, p, brake, vs, acc) or t
