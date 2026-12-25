#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORK_DIR="/home/nathalia/vmax_workspace/synth_state/qmk_guardian_soc_v1"
mkdir -p "${WORK_DIR}/build" "${WORK_DIR}/logs"
export VMAX_CHIP_WORK_DIR="${WORK_DIR}"
export VMAX_CHIP_LOG_PATH="${WORK_DIR}/logs/guardian_chip_ctl.log"
export VMAX_CHIP_PIPELINE_SCRIPT="${REPO_ROOT}/qmk_guardian/guardian_sg13g2_pipeline.py"
export VMAX_CHIP_WRITE_LOCK="${WORK_DIR}/qmk_guardian_write.lock"
exec /home/nathalia/chip_ctl.sh "$@"
