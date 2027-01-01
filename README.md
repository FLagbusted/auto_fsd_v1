# auto_fsd v1

A planner for self-driving that works on perception boxes. It gets the tracked objects, the HD map lanes, the route and the traffic lights, and decides where to drive and how fast. No cameras.

<img src="media/turn_waits_for_people.gif" width="340" alt="Our car waits at a turn while people cross">

Black is our car, green is its plan. Red is the person it waits for.

## Architecture

![Architecture of the planner](media/architecture.png)

- **Scene Encoder:** agents, our car and the map become tokens, and a Transformer lets them look at each other.
- **Prediction Decoder:** six possible futures for every agent, plus its intent, such as braking or cutting in.
- **Path Decoder:** scores the lanes on our route. Staying in the lane and changing it each have their own expert, an idea from [NaviDrive](https://arxiv.org/abs/2612.07032).
- **Speed Decoder:** gets the best path and the agent intents, and says how far we should drive along it.
- **Planner:** tries every path with five speeds in a short simulation and picks one in a fixed order: people, then road and direction, then other objects, then progress and comfort. A separate safety brake runs on top.

The simulation and the speed proposals come from [PDM-Closed](https://github.com/autonomousvision/tuplan_garage).

## Results

First values, still being updated. They are on our own choice of scenes, so they can't be compared with the ones in papers. Values on the public test sets (Val14, Test14-hard) are not there yet.

nuPlan closed loop, 3,409 scenes from Boston, Singapore and Las Vegas. The version was frozen before these scenes were used. Each scene runs twice: with recorded traffic and with traffic that reacts.

<img src="media/scores.png" width="640" alt="Closed-loop score differences">

| 6,818 drives | v1 | PDM-Closed | Plan-R1 (refined) |
|---|---|---|---|
| Score | 93.4 | 91.4 | 93.0 |
| Drives with a contact by our fault | 93 | 143 | 137 |
| of these with a person or cyclist | 17 | 29 | 33 |
| Off the road | 39 | 94 | 86 |
| Progress | 92.3 % | 91.9 % | 94.1 % |
| Uncomfortable drives | 504 | 391 | 112 |

The difference to PDM-Closed is clear. The difference to [Plan-R1](https://github.com/XiaolongTang23/Plan-R1) is within the uncertainty.

Both were run as released, without changes. "Refined" is the Plan-R1 version with a rule-based step after the network.

## What does not work yet

- Comfort is worse than both.
- It rarely changes lanes and cannot nudge around things.
- It needs HD map lanes.
- Simulation with perfect boxes only. Not tested with real detections or on a car, so do not use it on one.

One of the drives that fail. A car comes in from the side and they touch:

<img src="media/turn_fails.gif" width="340" alt="A drive that fails">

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
| `third_party/plan_r1/` | feature code from Plan-R1, unchanged (only `torch_geometric/` in it is a small stand-in of ours) |

## Credits and licence

The code is Apache 2.0, see `LICENSE`. It uses nuPlan devkit, tuplan_garage and Plan-R1, all Apache 2.0. The networks were trained on the [nuPlan dataset](https://www.nuscenes.org/nuplan). Following nuPlan, the files in `weights/` are CC BY-NC-SA 4.0: no commercial use.

This repo started as a fork of Autoware's [auto_e2e](https://github.com/autowarefoundation/auto_e2e). That older content is in the branch `before-v1`.
