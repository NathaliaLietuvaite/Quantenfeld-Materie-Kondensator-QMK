#!/usr/bin/env bash
# =============================================================================
# soc_linux_ec2/build_and_boot_ec2_linux.sh
#
# QMK-EVOL-SOC-V2 (Chip EC2, WP-B3) — Deterministic Build & Verilator 5.055
# Cold-Boot Verification of Mainline Linux 6.6.68 LTS (`RV32IMA + Sv32 MMU`)
# with All `9/9` Ring-3 Userland Suites (`EC1 1..5` + `EVOL-GATE-01` +
# `EC2-TV-RL01..RL03`) and Selective `+/- 2,000`-Cycle Waveform Window Trigger.
#
# License: 100 % MIT Open Source License (Universal Heritage Commons)
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CACHE_DIR="/home/nathalia/.cache/qmk_linux_build"
BOOTLIN_DIR="${CACHE_DIR}/bootlin-riscv32-linux"
XPACK_BIN="${CACHE_DIR}/xpack-riscv-none-elf-gcc-14.2.0-3/bin"
BUILD_ENV="/home/nathalia/.local/riscv_build_env/bin"
OSS_CAD="/home/nathalia/.local/oss-cad-suite/bin"

export PATH="${BOOTLIN_DIR}/bin:${XPACK_BIN}:${BUILD_ENV}:${OSS_CAD}:/usr/bin:/bin:${PATH:-}"

STATE_BUILD="/home/nathalia/vmax_workspace/synth_state/qmk_evol_soc_v2/build"
mkdir -p "${STATE_BUILD}"
ln -sfn "${STATE_BUILD}" /tmp/ec2_build

WORK_OUT="${CACHE_DIR}/out_qmk_ec2_rv32"
INITRAMFS_DIR="${WORK_OUT}/initramfs_root"
INITRAMFS_LIST="${WORK_OUT}/initramfs.list"
DTB_OUT="${WORK_OUT}/qmk_evol_soc_v2.dtb"
KBUILD_EC1="${CACHE_DIR}/out_qmk_rv32/kbuild_linux_6_6_rv32"
KBUILD_OUT="${WORK_OUT}/kbuild_linux_6_6_ec2_rv32"
VERILATOR_OUT="/tmp/ec2_build/verilator_soc_ec2"

mkdir -p "${INITRAMFS_DIR}" "${KBUILD_OUT}" "${VERILATOR_OUT}"

echo "[1/5] Compiling EC2 DeviceTree (${DTB_OUT})..."
dtc -I dts -O dtb -o "${DTB_OUT}" "${SCRIPT_DIR}/qmk_evol_soc_v2.dts" 2>/dev/null

echo "[2/5] Compiling Ring-3 Userland /init 9/9 RL Suite (RV32IMA_Zicsr_Zifencei)..."
riscv-none-elf-gcc \
  -march=rv32ima_zicsr_zifencei \
  -mabi=ilp32 \
  -O2 \
  -static \
  -nostdlib \
  -fno-builtin \
  -Wl,-e,_start \
  -o "${INITRAMFS_DIR}/init" \
  "${SCRIPT_DIR}/init_ec2_rl_suite.c"
chmod +x "${INITRAMFS_DIR}/init"

cat > "${INITRAMFS_LIST}" <<EOF
dir /dev 0755 0 0
nod /dev/console 0600 0 0 c 5 1
nod /dev/ttyS0 0600 0 0 c 4 64
nod /dev/mem 0600 0 0 c 1 1
file /init ${INITRAMFS_DIR}/init 0755 0 0
EOF

LINUX_SRC="${CACHE_DIR}/linux-6.6.68"
KERNEL_IMG="${KBUILD_OUT}/arch/riscv/boot/Image"

echo "[3/5] Packaging Mainline Linux 6.6.68 LTS (RV32IMA + Sv32 MMU) with EC2 /init..."
if [ ! -f "${KBUILD_OUT}/vmlinux.o" ] && [ -d "${KBUILD_EC1}" ]; then
  rsync -a --delete "${KBUILD_EC1}/" "${KBUILD_OUT}/"
fi

if [ ! -f "${KBUILD_OUT}/.config" ]; then
  make -C "${LINUX_SRC}" O="${KBUILD_OUT}" ARCH=riscv CROSS_COMPILE=riscv32-linux- tinyconfig >/dev/null
  cp "${CACHE_DIR}/out_qmk_rv32/qmk_rv32_fragment.config" "${WORK_OUT}/qmk_ec2_rv32_fragment.config"
  KCONFIG_CONFIG="${KBUILD_OUT}/.config" \
    "${LINUX_SRC}/scripts/kconfig/merge_config.sh" -m -O "${KBUILD_OUT}" \
    "${KBUILD_OUT}/.config" "${WORK_OUT}/qmk_ec2_rv32_fragment.config" >/dev/null
  make -C "${LINUX_SRC}" O="${KBUILD_OUT}" ARCH=riscv CROSS_COMPILE=riscv32-linux- olddefconfig >/dev/null
fi

sed -i "s|CONFIG_INITRAMFS_SOURCE=.*|CONFIG_INITRAMFS_SOURCE=\"${INITRAMFS_LIST}\"|" "${KBUILD_OUT}/.config"
rm -f "${KBUILD_OUT}/usr/initramfs_data.cpio"* "${KERNEL_IMG}"

make -C "${LINUX_SRC}" O="${KBUILD_OUT}" ARCH=riscv CROSS_COMPILE=riscv32-linux- -j"$(nproc)" Image >/tmp/ec2_linux_kbuild.log 2>&1
echo "      Linux 6.6.68 EC2 Image ready ($(wc -c < "${KERNEL_IMG}") bytes)"

echo "[4/5] Compiling High-Speed Verilator 5.055 C++ EC2 SoC Simulator (Selective VCD Trigger)..."
verilator \
  --cc --exe --build --trace \
  -O3 --x-assign fast --x-initial fast \
  -CFLAGS "-O3 -std=c++17" \
  --Mdir "${VERILATOR_OUT}" \
  --top-module qmk_evol_soc_v2_top \
  -GRAM_BANK_WORD_W=22 \
  -GCLINT_PRESCALER=32 \
  -o "${VERILATOR_OUT}/sim_qmk_ec2_linux_soc" \
  "${REPO_ROOT}/rtl/acpa_physics_oracle_gate.sv" \
  "${REPO_ROOT}/rtl/robot_odos_supervisor.sv" \
  "${REPO_ROOT}/rtl/soc/qmk_rad_bank_guard.sv" \
  "${REPO_ROOT}/rtl/soc/qmk_rv32ima_core.sv" \
  "${REPO_ROOT}/rtl/soc/qmk_boot_rom.sv" \
  "${REPO_ROOT}/rtl/soc/qmk_soc_peripherals.sv" \
  "${REPO_ROOT}/rtl/soc_ec2/stage6_ethical_bootstrap_gate_ec2.sv" \
  "${REPO_ROOT}/rtl/soc_ec2/evol_commit_gate.sv" \
  "${REPO_ROOT}/rtl/soc_ec2/qmk_system_minus1_ec2_mmio.sv" \
  "${REPO_ROOT}/rtl/soc_ec2/qmk_evol_soc_v2_top.sv" \
  "${SCRIPT_DIR}/sim_qmk_ec2_linux_soc.cpp" >/tmp/ec2_verilator_build.log 2>&1

echo "[5/5] Cold-Booting Mainline Linux 6.6.68 LTS on QMK-EVOL-SOC-V2 RTL (9/9 Suites)..."
"${VERILATOR_OUT}/sim_qmk_ec2_linux_soc" \
  --dtb "${DTB_OUT}" \
  --kernel "${KERNEL_IMG}" \
  --vcd-window "/tmp/ec2_build/ec2_mmio_window.vcd" \
  --json-out "${REPO_ROOT}/telemetry/QMK_EC2_LINUX_RL_SUITE_RECEIPT.json" \
  | tee /tmp/ec2_linux_boot_9suites.log
