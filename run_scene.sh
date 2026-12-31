#!/bin/bash
# run_scene.sh SCENE_TOKEN [nonreactive|reactive] : drives one nuPlan scene with planner v1 and prints the score.
# Needs: NUPLAN_DEVKIT_ROOT, NUPLAN_MAPS_ROOT, DB (the .db file or folder with the scene), and a Python with nuplan-devkit and tuplan_garage installed (PY).
set -e
T=${1:?scene token}; M=${2:-nonreactive}; H=$(cd "$(dirname "$0")" && pwd); DB=$(realpath "${DB:?folder or .db file}"); PY=${PY:-python}; O=${OUT:-$H/out}/${T}_$M; C=closed_loop_${M}_agents
export NETCK=${NETCK:-$H/weights/f_none.pt,$H/weights/f_none1.pt,$H/weights/f_none2.pt} PLANR1=$H/third_party/plan_r1 OWN=fwcnqhem CALIB=0.35,-0.528,0.870 ORACLE=0 ZONE=4.3 RULE= FORE=cv OMP_NUM_THREADS=1 HYDRA_FULL_ERROR=1
export NUPLAN_DATA_ROOT=${NUPLAN_DATA_ROOT:-$(dirname "$NUPLAN_MAPS_ROOT")} NUPLAN_EXP_ROOT=$O PYTHONPATH=$H/planner:$PYTHONPATH
mkdir -p "$O"; P=(); for x in seed=0 mem=5 ease=6.0 early=1 guard=1 fix=1 g2=1 sn=0 vlag=0 fault=0; do P+=("++planner.pdm_closed_planner.$x"); done
cd "$NUPLAN_DEVKIT_ROOT"
$PY -W ignore nuplan/planning/script/run_simulation.py +simulation=$C planner=layered_pdm planner.pdm_closed_planner._target_=own.OwnPDM "${P[@]}" \
  scenario_builder=nuplan scenario_builder.data_root="$DB" scenario_builder.db_files="$DB" scenario_filter=val14_split "scenario_filter.scenario_tokens=['$T']" scenario_filter.log_names=null scenario_filter.scenario_types=null scenario_filter.num_scenarios_per_type=null scenario_filter.timestamp_threshold_s=null scenario_filter.remove_invalid_goals=false \
  worker=sequential enable_simulation_progress_bar=false experiment_name=$C experiment_uid=x output_dir="$O/$C" "main_callback=[time_callback,metric_file_callback,metric_aggregator_callback]" \
  "hydra.searchpath=[file://$H/planner/conf, pkg://tuplan_garage.planning.script.config.common, pkg://tuplan_garage.planning.script.config.simulation, pkg://nuplan.planning.script.config.common, pkg://nuplan.planning.script.experiments]" > "$O/log.txt" 2>&1 || { tail -5 "$O/log.txt"; exit 1; }
$PY - "$O" <<'P'
import glob,sys,pandas as pd
d=pd.read_parquet(glob.glob(sys.argv[1]+"/**/*aggregator*/*.parquet",recursive=True)[0]);print("score",round(100*float(d[d.scenario!="final_score"].score.iloc[0]),2))
P
