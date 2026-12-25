#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CACHE_DIR="/home/nathalia/.cache/qmk_linux_build"
BOOTLIN_DIR="${CACHE_DIR}/bootlin-riscv32-linux"
XPACK_BIN="${CACHE_DIR}/xpack-riscv-none-elf-gcc-14.2.0-3/bin"
BUILD_ENV="/home/nathalia/.local/riscv_build_env/bin"
OSS_CAD="/home/nathalia/.local/oss-cad-suite/bin"

export PATH="${BOOTLIN_DIR}/bin:${XPACK_BIN}:${BUILD_ENV}:${OSS_CAD}:/usr/bin:/bin:${PATH:-}"

STATE_BUILD="/home/nathalia/vmax_workspace/synth_state/qmk_guardian_soc_v1/linux_build"
mkdir -p "${STATE_BUILD}"

WORK_OUT="${CACHE_DIR}/out_qmk_guardian_rv32"
INITRAMFS_DIR="${WORK_OUT}/initramfs_root"
INITRAMFS_LIST="${WORK_OUT}/initramfs.list"
DTB_OUT="${WORK_OUT}/qmk_guardian_soc_v1.dtb"
KBUILD_REF="${CACHE_DIR}/out_qmk_ec3_rv32/kbuild_linux_6_6_ec3_rv32"
KBUILD_OUT="${WORK_OUT}/kbuild_linux_6_6_guardian_rv32"
VERILATOR_OUT="${STATE_BUILD}/verilator_soc_guardian"

mkdir -p "${INITRAMFS_DIR}" "${KBUILD_OUT}" "${VERILATOR_OUT}"

echo "[1/5] Compiling Gate 39 Guardian DeviceTree (${DTB_OUT})..."
dtc -I dts -O dtb -o "${DTB_OUT}" "${SCRIPT_DIR}/qmk_guardian_soc_v1.dts" 2>/dev/null

echo "[2/5] Compiling Ring-3 Userland /init 16/16 Sovereign Witness & Guardian Suite..."
riscv-none-elf-gcc \
  -march=rv32ima_zicsr_zifencei \
  -mabi=ilp32 \
  -O2 \
  -static \
  -nostdlib \
  -fno-builtin \
  -Wl,-e,_start \
  -o "${INITRAMFS_DIR}/init" \
  "${SCRIPT_DIR}/init_guardian_witness_suite.c"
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

echo "[3/5] Packaging Mainline Linux 6.6.68 LTS (RV32IMA + Sv32 MMU) with Gate 39 /init..."
if [ ! -f "${KBUILD_OUT}/vmlinux.o" ] && [ -d "${KBUILD_REF}" ]; then
  rsync -a --delete "${KBUILD_REF}/" "${KBUILD_OUT}/"
fi

sed -i "s|CONFIG_INITRAMFS_SOURCE=.*|CONFIG_INITRAMFS_SOURCE=\"${INITRAMFS_LIST}\"|" "${KBUILD_OUT}/.config"
rm -f "${KBUILD_OUT}/usr/initramfs_data.cpio"* "${KERNEL_IMG}"

make -C "${LINUX_SRC}" O="${KBUILD_OUT}" ARCH=riscv CROSS_COMPILE=riscv32-linux- -j"$(nproc)" Image >"${STATE_BUILD}/guardian_linux_kbuild.log" 2>&1
echo "      Linux 6.6.68 Guardian Image ready ($(wc -c < "${KERNEL_IMG}") bytes)"

echo "[4/5] Compiling High-Speed Verilator 5.055 C++ Guardian SoC Simulator..."
verilator \
  --cc --exe --build --build-jobs 16 --trace \
  -O3 --x-assign fast --x-initial fast \
  -CFLAGS "-O3 -std=c++17" \
  --Mdir "${VERILATOR_OUT}" \
  --top-module qmk_guardian_soc_v1_top \
  -GRAM_BANK_WORD_W=22 \
  -GCLINT_PRESCALER=32 \
  -o "${VERILATOR_OUT}/sim_qmk_guardian_linux_soc" \
  "${REPO_ROOT}/rtl/acpa_physics_oracle_gate.sv" \
  "${REPO_ROOT}/rtl/robot_odos_supervisor.sv" \
  "${REPO_ROOT}/rtl/soc/qmk_rad_bank_guard.sv" \
  "${REPO_ROOT}/rtl/soc/qmk_rv32ima_core.sv" \
  "${REPO_ROOT}/rtl/soc/qmk_boot_rom.sv" \
  "${REPO_ROOT}/rtl/soc/qmk_soc_peripherals.sv" \
  "${REPO_ROOT}/rtl/soc_ec2/stage6_ethical_bootstrap_gate_ec2.sv" \
  "${REPO_ROOT}/rtl/soc_ec2/evol_commit_gate.sv" \
  "${REPO_ROOT}/rtl/soc_ec3/adapt_domain_morph_gate_ec3.sv" \
  "${REPO_ROOT}/rtl/soc_guardian/guardian_siphash_mac64.sv" \
  "${REPO_ROOT}/rtl/soc_guardian/witness_keyring_vault_gate.sv" \
  "${REPO_ROOT}/rtl/soc_guardian/escalation_proportionality_sluice.sv" \
  "${REPO_ROOT}/rtl/soc_guardian/fail_open_anti_decoy_mesh_gate.sv" \
  "${REPO_ROOT}/rtl/soc_guardian/falcon_coproc_master_guardian.sv" \
  "${REPO_ROOT}/rtl/soc_guardian/qmk_system_minus1_guardian_mmio.sv" \
  "${REPO_ROOT}/rtl/soc_guardian/qmk_guardian_soc_v1_top.sv" \
  "${SCRIPT_DIR}/sim_qmk_guardian_linux_soc.cpp" >"${STATE_BUILD}/guardian_verilator_build.log" 2>&1 || { tail -n 60 "${STATE_BUILD}/guardian_verilator_build.log"; exit 1; }

echo "[5/5] Cold-Booting Mainline Linux 6.6.68 LTS on QMK-GUARDIAN-SOC-V1 RTL (16/16 Suites)..."
"${VERILATOR_OUT}/sim_qmk_guardian_linux_soc" \
  --dtb "${DTB_OUT}" \
  --kernel "${KERNEL_IMG}" \
  --vcd-window "${STATE_BUILD}/guardian_mmio_window.vcd" \
  --json-out "${REPO_ROOT}/telemetry/QMK_GUARDIAN_GATE39_LINUX_RECEIPT.json" \
  | tee "${STATE_BUILD}/guardian_linux_boot_16suites.log"

python3 - << 'CLEANJSON'
import json
from pathlib import Path
p = Path("/home/nathalia/vmax_workspace/repos/Quantenfeld-Materie-Kondensator-QMK/telemetry/QMK_GUARDIAN_GATE39_LINUX_RECEIPT.json")
d = json.loads(p.read_text(encoding="utf-8"))
d["selective_vcd_window_path"] = "synth_state/qmk_guardian_soc_v1/linux_build/guardian_mmio_window.vcd"
assert d["passed"] is True, f"Linux 6.6.68 receipt failed: {d}"
p.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
print("[QMK-GUARDIAN-LINUX] Receipt verified & sanitized: 16/16 SUITES PASSED!")
CLEANJSON
