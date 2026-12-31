# auto_fsd v1

A planner for self-driving that works on perception boxes. It gets the tracked objects, the HD map lanes, the route and the traffic lights, and decides where to drive and how fast. No cameras.

![Our car waits at a turn while people cross](media/turn_waits_for_people.gif)

Black is our car, green is its plan. Red is the person who ruled out going faster.

## How it works

1. A small network (4.5 M parameters, three trainings used together) predicts where the others may go and which lane we should take.
2. The planner builds a few paths with five speeds each and simulates every one for 4 s.
3. It picks one in a fixed order: people first, then other objects, then the road, then progress and comfort.
4. A separate brake for people stays on top of everything.

The path and simulation part is built on [PDM-Closed](https://github.com/autonomousvision/tuplan_garage).

## Results

nuPlan closed loop, 3,409 scenes from Boston, Singapore and Las Vegas. The version was frozen before these scenes were used. Each scene runs twice: with recorded traffic and with traffic that reacts.

![Closed-loop score differences](media/scores.png)

| 6,818 drives | v1 | PDM-Closed | Plan-R1 (refined) |
|---|---|---|---|
| Score | **93.4** | 91.4 | 93.0 |
| Drives with a contact by our fault | **93** | 143 | 137 |
| of these with a person or cyclist | **17** | 29 | 33 |
| Off the road | **39** | 94 | 86 |
| Progress | 92.3 % | 91.9 % | **94.1 %** |
| Uncomfortable drives | 504 | 391 | **112** |

v1 is better than PDM-Closed. The lead over [Plan-R1](https://github.com/XiaolongTang23/Plan-R1) is too small to call.

## What does not work yet

- Comfort is worse than both.
- It rarely changes lanes and cannot nudge around things.
- It needs HD map lanes.
- Simulation with perfect boxes only. Not tested with real detections or on a car, so do not use it on one.

One of the drives that fail. A car comes in from the side and they touch:

![A drive that fails](media/turn_fails.gif)

## Run a scene

You need the [nuPlan devkit](https://github.com/motional/nuplan-devkit) with its maps and data, and [tuplan_garage](https://github.com/autonomousvision/tuplan_garage), in one Python 3.9 environment. Tested with torch 1.13 on the CPU.

```bash
export NUPLAN_DEVKIT_ROOT=/path/to/nuplan-devkit
export NUPLAN_MAPS_ROOT=/path/to/nuplan-maps-v1.0
export DB=/path/to/the/log.db
./run_scene.sh SCENE_TOKEN reactive      # or nonreactive
```

## What is where

| folder | content |
|---|---|
| `planner/` | the planner: `own.py` is the main file, `net.py` the network, `layer*.py` the brake |
| `weights/` | the three trained networks |
| `training/` | the training script. The scripts that prepare the data are not here yet |
| `third_party/plan_r1/` | feature code from Plan-R1, unchanged (only `torch_geometric/` in it is a small stand-in of mine) |

## Credits and licence

The code is Apache 2.0, see `LICENSE`. It uses nuPlan devkit, tuplan_garage and Plan-R1, all Apache 2.0. The networks were trained on the [nuPlan dataset](https://www.nuscenes.org/nuplan). Following nuPlan, the files in `weights/` are CC BY-NC-SA 4.0: no commercial use.

This repo started as a fork of Autoware's [auto_e2e](https://github.com/autowarefoundation/auto_e2e). That older content is in the branch `before-v1`.
