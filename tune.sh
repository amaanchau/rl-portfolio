#!/usr/bin/env bash
# Hyperparameter search, round 1. Selection uses ONLY the 2018-2019 validation Sharpe.
# Each config: 2 seeds. Results summarised by tune_summary.py.
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
OUT=runs_tune
mkdir -p logs/tune

declare -a CFG=(
  "ppo base -"
  "ppo t1 action_temp=1.0"
  "ppo tf5 train_fee=0.005"
  "ppo t2tf5 action_temp=2.0,train_fee=0.005"
  "ppo n05 obs_noise=0.5"
  "ppo t2tf5n05 action_temp=2.0,train_fee=0.005,obs_noise=0.5"
  "sac base -"
  "sac t2tf5 action_temp=2.0,train_fee=0.005"
  # round 2 (after round 1 showed the best checkpoint is almost always the earliest one)
  "ppo t1c action_temp=1.0,features=compact"
  "ppo t1lr action_temp=1.0,lr=0.0001"
  "ppo t1clr action_temp=1.0,features=compact,lr=0.0001"
  "sac t1 action_temp=1.0"
  "sac t1c action_temp=1.0,features=compact"
)
cmds=()
for c in "${CFG[@]}"; do
  read -r algo tag hp <<<"$c"
  [ "$hp" = - ] && hp=""
  [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" ${algo}_${tag} "* ]] && continue
  steps=300000; ef=${EVAL_FREQ:-10000}
  [ "$algo" = sac ] && steps=100000 && ef=5000
  for s in 0 1; do
    cmds+=("$PY train.py --algo $algo --seed $s --steps $steps --eval_freq $ef --tag $tag --out $OUT --hp=$hp > logs/tune/${algo}_${tag}_s$s.log 2>&1")
  done
done
printf '%s\n' "${cmds[@]}" | xargs -P ${JOBS:-9} -I{} bash -c "{}"
echo TUNE_DONE
