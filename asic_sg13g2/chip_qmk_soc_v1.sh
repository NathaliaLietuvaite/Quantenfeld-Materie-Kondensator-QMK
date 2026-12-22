#!/usr/bin/env bash
export VMAX_CHIP_WORK_DIR=/home/nathalia/vmax_workspace/synth_state/qmk_sovereign_soc_v1
export VMAX_CHIP_LOG_PATH=/home/nathalia/vmax_workspace/synth_state/qmk_sovereign_soc_v1/qmk_sovereign_soc_v1_chip_ctl.log
export VMAX_CHIP_PIPELINE_SCRIPT=/home/nathalia/vmax_workspace/repos/Quantenfeld-Materie-Kondensator-QMK/qmk_soc/qmk_soc_sg13g2_pipeline.py
export VMAX_CHIP_WRITE_LOCK=/home/nathalia/vmax_workspace/synth_state/qmk_sovereign_soc_v1/qmk_soc_v1_write.lock
exec /home/nathalia/chip_ctl.sh "$@"
