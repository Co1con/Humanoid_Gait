#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT/src/training/humanoid_gait_rl"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
NUM_ENVS="${NUM_ENVS:-8192}"
SEED="${SEED:-42}"
MAX_ITERS="${MAX_ITERS:-5000}"

LOG_DIR="logs/overnight_$(date +%Y-%m-%d_%H-%M-%S)"
mkdir -p "$LOG_DIR"

run_task() {
    local task="$1" run_name="$2" start=$SECONDS
    echo "[$(date '+%F %T')] Starting $task ($run_name)"
    uv run isaaclab train --rl_library rsl_rl --task "$task" \
        --num_envs "$NUM_ENVS" --seed "$SEED" --max_iterations "$MAX_ITERS" \
        --run_name "$run_name" 2>&1 | tee "$LOG_DIR/${run_name}.log"
    echo "[$(date '+%F %T')] Finished $task in $((SECONDS - start))s"
}

run_task HumanoidGaitRl-Locomotion-G1-Heuristic g1_heuristic_9kph
run_task HumanoidGaitRl-Locomotion-G1-DWL g1_dwl_9kph
run_task HumanoidGaitRl-Locomotion-G1-SDEPHS g1_sdephs_9kph

echo "===== All 3 overnight runs completed in ${SECONDS}s ====="
echo "Logs: $PWD/$LOG_DIR"
