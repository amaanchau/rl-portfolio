#!/usr/bin/env bash
# Multi-asset experiment: the final PPO config on the original 8 stocks and on the
# 12-asset universe (+ TLT, GLD, EFA, VNQ), same seeds and the same shorter budget
# for both so they compare fairly. Then the fee sweep and the regime breakdown.
# Usage: bash universe.sh   (~15 min on 16 CPU cores)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
SEEDS=${SEEDS:-"100 101 102"}
STEPS=${STEPS:-100000}
PPO_HP=action_temp=1.0,features=compact,lr=0.0001
OUT=runs_universe
mkdir -p logs
cmds=()
for u in stocks multi; do
  for s in $SEEDS; do
    cmds+=("$PY train.py --algo ppo --reward log --seed $s --steps $STEPS --eval_freq 5000 --tag $u --out $OUT --hp=$PPO_HP,universe=$u > logs/ppo_log_${u}_s$s.log 2>&1")
  done
done
printf '%s\n' "${cmds[@]}" | xargs -P ${JOBS:-6} -I{} bash -c "{}"
$PY evaluate.py --runs $OUT --split test --universe multi --out results/universe
$PY fee_sweep.py --runs $OUT --split test
$PY regimes.py --runs $OUT
echo UNIVERSE_DONE
