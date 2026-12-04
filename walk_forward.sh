#!/usr/bin/env bash
# Walk-forward retraining: a fresh PPO agent for each test year 2020-2024, trained on the
# 8 years before it and checkpointed on the 2 years before that, then stitched and compared
# with the agents trained once in universe.sh (run that first).
# Usage: bash walk_forward.sh   (~5 min on 16 CPU cores)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
SEEDS=${SEEDS:-"100 101 102"}
mkdir -p logs/wf
cmds=()
for y in 2020 2021 2022 2023 2024; do
  for s in $SEEDS; do
    cmds+=("$PY walk_forward.py train --year $y --seed $s > logs/wf/wf${y}_s$s.log 2>&1")
  done
done
printf '%s\n' "${cmds[@]}" | xargs -P ${JOBS:-15} -I{} bash -c "{}"
$PY walk_forward.py evaluate --seeds "$(echo $SEEDS | tr ' ' ',')"
echo WALK_FORWARD_DONE
