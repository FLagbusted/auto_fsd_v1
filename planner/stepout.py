"""nuPlan's reactive traffic plus one artificial person who steps out from the road edge. Used as simulation observation instead of IDMAgents, so the planner, the other cars and nuPlan's scoring all see the person.
people: json {scenario token: {x, y, h, side, edge, s, x0, y0, trigger, walk, stop}}
  x, y, h   where the person's line crosses the gate path, and the path heading there; side -1 = from the right; edge = start distance from the path, m
  trigger   the person starts when our front is this far (m, along the path heading) before the line. A place on the road, the same in every arm: a slower car gets its real benefit, and nothing else changes
  time      control run: if given, the person starts when our front is time x our present speed before the line (seconds to arrival, the same in every arm) instead of trigger
  clock     if given, the person starts this many seconds after the scenario begins, whatever our car does (replaces trigger and time)
  walk      walking speed, m/s; 0 = only stands at the edge
  stop      distance from the path (m, positive = before it) where the person stops for good; null = walks on to 8 m past the path
  hidden    true = nobody in the world until the step-out (stands behind something that is not simulated)
The person stands at the edge from the start and does not react to us."""
import json, math
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType as T
from nuplan.planning.simulation.observation.idm_agents import IDMAgents
LIVE = [None]; FRONT, SIZE = 4.05, (.5, .5, 1.75)


class Person:
    def __init__(self, x, y, h, side, edge, trigger, walk, stop=None, hidden=False, time=None, start=None, clock=None, **_): self.start = start; self.clock = clock; self.T = 0.; self.t = 0.; self.edge = edge; self.hidden = hidden; self.time = time; self.x, self.y, self.h, self.side, self.trigger, self.walk = x, y, h, side, trigger, walk; self.q = edge; self.end = -8. if stop is None else stop; self.on = False
    def step(self, rear_axle, dt, v=0.):
        """move on by dt; q = distance from the path, positive on the start side"""
        ahead = math.cos(self.h) * (self.x - rear_axle.x) + math.sin(self.h) * (self.y - rear_axle.y) - FRONT
        self.T += dt
        if self.clock is not None: self.on = self.on or (self.walk > 0 and self.T >= self.clock)
        else: self.on = self.on or (self.walk > 0 and ahead <= (self.trigger if self.time is None else self.time * v) and math.cos(rear_axle.heading - self.h) > .5)
        if self.on and self.start: self.t += dt; self.q = max(self.edge - self.moved(self.t), self.end)      # real start, see moved()
        elif self.on: self.q = max(self.q - self.walk * dt, self.end)
    def moved(self, t):
        """start = [V, tau, t0]: speed V (1 - exp(-(t - t0) / tau)) after t0 (fit to Ciepka 2012)"""
        V, tau, t0 = self.start; s = t - t0; return 0. if s <= 0 else V * (s - tau * (1 - math.exp(-s / tau)))
    def pace(self):
        if not self.start: return self.walk
        V, tau, t0 = self.start; s = self.t - t0; return 0. if s <= 0 else V * (1 - math.exp(-s / tau))
    def agent(self, time_us):
        nx, ny = -math.sin(self.h) * self.side, math.cos(self.h) * self.side; v = self.pace() if self.on and self.q > self.end else 0.; m = SceneObjectMetadata(time_us, "stepout", None, "stepout")
        return Agent(T.PEDESTRIAN, OrientedBox(StateSE2(self.x + nx * self.q, self.y + ny * self.q, self.h - self.side * math.pi / 2), *SIZE), StateVector2D(-nx * v, -ny * v), m)


class StepOut(IDMAgents):
    def __init__(self, people, **kw): super().__init__(**kw); self._p = json.load(open(people))[self._scenario.token]; self._person = LIVE[0] = Person(**self._p); LIVE[0].case = self._p['case']; self._at = 0
    def reset(self): super().reset(); self._person = LIVE[0] = Person(**self._p); LIVE[0].case = self._p['case']; self._at = 0
    def update_observation(self, iteration, next_iteration, history): self._person.step(history.current_state[0].rear_axle, next_iteration.time_s - iteration.time_s, max(history.current_state[0].dynamic_car_state.rear_axle_velocity_2d.x, 0.)); self._at = next_iteration.time_us; super().update_observation(iteration, next_iteration, history)
    def _get_open_loop_track_objects(self, iteration): return list(super()._get_open_loop_track_objects(iteration)) + ([] if self._person.hidden and not self._person.on else [self._person.agent(self._at or self._scenario.start_time.time_us)])
