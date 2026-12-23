#!/usr/bin/env bash
mkdir -p /home/nathalia/vmax_workspace/synth_state/qmk_evol_soc_v2/build
ln -sfn /home/nathalia/vmax_workspace/synth_state/qmk_evol_soc_v2/build /tmp/ec2_build
export VMAX_CHIP_WORK_DIR=/home/nathalia/vmax_workspace/synth_state/qmk_evol_soc_v2
export VMAX_CHIP_LOG_PATH=/tmp/ec2_chip_ctl.log
export VMAX_CHIP_PIPELINE_SCRIPT=/home/nathalia/vmax_workspace/repos/Quantenfeld-Materie-Kondensator-QMK/qmk_ec2/ec2_sg13g2_pipeline.py
export VMAX_CHIP_WRITE_LOCK=/home/nathalia/vmax_workspace/synth_state/qmk_evol_soc_v2/qmk_ec2_write.lock
exec /home/nathalia/chip_ctl.sh "$@"
