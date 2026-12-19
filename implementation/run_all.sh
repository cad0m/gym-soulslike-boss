#!/usr/bin/env bash
# The full experiment: 4 methods x N seeds, same budget, 4 runs at a time. Then the chart.
#   bash run_all.sh                # 1,000,000 steps, seeds 0-2
#   bash run_all.sh 3000000 5      # 3M steps, seeds 0-4
set -e
cd "$(dirname "$0")"
STEPS=${1:-1000000}
SEEDS=${2:-3}
PY=../.venv/bin/python

$PY baselines.py

# slowest methods first, so no slow run is left alone at the end
jobs=()
for method in "dqn.py" "dqn.py --double" "ppo.py" "a2c.py"; do
    for seed in $(seq 0 $((SEEDS - 1))); do
        jobs+=("$method --seed $seed --steps $STEPS")
    done
done

mkdir -p logs
printf '%s\n' "${jobs[@]}" | xargs -P 4 -I {} sh -c "$PY {} > \"logs/\$(echo {} | tr ' ' '_' | tr -d '-').log\" 2>&1"

$PY plot.py
