#!/usr/bin/env bash
# Ablations promised in our proposal / literature survey, run on the final PPO config
# with the same fresh seeds as run_all.sh:
#   noma  : no moving-average feature in the state
#   g099  : discount factor 0.99 instead of 0.9
# Usage: bash ablate.sh   (~10 min on an Apple M4)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
SEEDS=${SEEDS:-"100 101 102 103 104"}
PPO_HP=action_temp=1.0,features=compact,lr=0.0001
OUT=runs_ablation
mkdir -p logs/ablation
cmds=()
for s in $SEEDS; do
  cmds+=("$PY train.py --algo ppo --reward log --seed $s --steps 300000 --eval_freq 5000 --no_ma --tag noma --out $OUT --hp=$PPO_HP > logs/ablation/noma_s$s.log 2>&1")
  cmds+=("$PY train.py --algo ppo --reward log --seed $s --steps 300000 --eval_freq 5000 --tag g099 --out $OUT --hp=$PPO_HP,gamma=0.99 > logs/ablation/g099_s$s.log 2>&1")
done
printf '%s\n' "${cmds[@]}" | xargs -P ${JOBS:-10} -I{} bash -c "{}"
$PY evaluate.py --runs $OUT --split test --out results/ablation
$PY evaluate.py --runs $OUT --split val --out results/ablation/val
echo ABLATION_DONE
