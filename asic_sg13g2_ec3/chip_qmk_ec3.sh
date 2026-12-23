#!/usr/bin/env bash
mkdir -p /home/nathalia/vmax_workspace/synth_state/qmk_citybrain_soc_ec3/build
ln -sfn /home/nathalia/vmax_workspace/synth_state/qmk_citybrain_soc_ec3/build /tmp/ec3_build
export VMAX_CHIP_WORK_DIR=/home/nathalia/vmax_workspace/synth_state/qmk_citybrain_soc_ec3
export VMAX_CHIP_LOG_PATH=/tmp/ec3_chip_ctl.log
export VMAX_CHIP_PIPELINE_SCRIPT=/home/nathalia/vmax_workspace/repos/Quantenfeld-Materie-Kondensator-QMK/qmk_ec3/ec3_sg13g2_pipeline.py
export VMAX_CHIP_WRITE_LOCK=/home/nathalia/vmax_workspace/synth_state/qmk_citybrain_soc_ec3/qmk_ec3_write.lock
exec /home/nathalia/chip_ctl.sh "$@"
