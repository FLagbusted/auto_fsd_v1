"""Rule r: the brake checks the way the tracker will really drive (roll.py) instead of the planned way. Slowing near people and the driving itself use the planned way as before."""
from layer_keep import *
from roll import Roll
class RollPDM(KeepPDM):
    def compute_planner_trajectory(self,inp): self.car=inp.history.current_state[0];return super().compute_planner_trajectory(inp)
    def guard2(self,v,p,objs):
        r=self.car.rear_axle
        if v>=.3 and not p.back and p.s[-1]>=1.: p=Roll(p,v,r.x,r.y,r.heading,self.car.tire_steering_angle)
        return super().guard2(v,p,objs)
