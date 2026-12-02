#!/usr/bin/env bash
# Train every configuration for 5 seeds (in parallel, one CPU thread each), then evaluate.
# Usage: bash run_all.sh            (~1-2 h on an Apple M4, 10 cores)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
# Fresh seeds, disjoint from the seeds (0, 1) used during tuning
SEEDS=${SEEDS:-"100 101 102 103 104"}
JOBS=${JOBS:-8}
PPO_STEPS=${PPO_STEPS:-300000}
SAC_STEPS=${SAC_STEPS:-100000}
# Final configs chosen on validation Sharpe (see tune.sh / tune_summary.py)
PPO_HP=${PPO_HP:-action_temp=1.0,features=compact,lr=0.0001}
SAC_HP=${SAC_HP:-action_temp=1.0,features=compact}
mkdir -p logs

cmds=()
for s in $SEEDS; do
  cmds+=("$PY train.py --algo ppo --reward log --seed $s --steps $PPO_STEPS --eval_freq 5000 --hp=$PPO_HP > logs/ppo_log_s$s.log 2>&1")
  cmds+=("$PY train.py --algo sac --reward log --seed $s --steps $SAC_STEPS --eval_freq 5000 --hp=$SAC_HP > logs/sac_log_s$s.log 2>&1")
  cmds+=("$PY train.py --algo ppo --reward dsr --seed $s --steps $PPO_STEPS --eval_freq 5000 --hp=$PPO_HP > logs/ppo_dsr_s$s.log 2>&1")
done
printf '%s\n' "${cmds[@]}" | xargs -P "$JOBS" -I{} bash -c "{}"

$PY evaluate.py --runs runs --split test --out results
$PY evaluate.py --runs runs --split val --out results/val
echo ALL_DONE
