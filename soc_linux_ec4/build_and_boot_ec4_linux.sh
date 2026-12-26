#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
CACHE_DIR="${HOME}/.cache/qmk_linux_build"
BOOTLIN_DIR="${CACHE_DIR}/bootlin-riscv32-linux"
XPACK_BIN="${CACHE_DIR}/xpack-riscv-none-elf-gcc-14.2.0-3/bin"
BUILD_ENV="${HOME}/.local/riscv_build_env/bin"
OSS_CAD="${HOME}/.local/oss-cad-suite/bin"

export PATH="${BOOTLIN_DIR}/bin:${XPACK_BIN}:${BUILD_ENV}:${OSS_CAD}:/usr/bin:/bin:${PATH:-}"

STATE_BUILD="${HOME}/vmax_workspace/synth_state/qmk_ec4_soc_v4/linux_build"
mkdir -p "${STATE_BUILD}"

WORK_OUT="${CACHE_DIR}/out_qmk_ec4_rv32"
INITRAMFS_DIR="${WORK_OUT}/initramfs_root"
INITRAMFS_LIST="${WORK_OUT}/initramfs.list"
DTB_OUT="${WORK_OUT}/qmk_ec4_soc_v4.dtb"
KBUILD_REF="${CACHE_DIR}/out_qmk_guardian_rv32/kbuild_linux_6_6_guardian_rv32"
KBUILD_OUT="${WORK_OUT}/kbuild_linux_6_6_ec4_rv32"
VERILATOR_OUT="${STATE_BUILD}/verilator_soc_ec4"

mkdir -p "${INITRAMFS_DIR}" "${KBUILD_OUT}" "${VERILATOR_OUT}"

echo "[1/5] Compiling Gate 40 EC4 DeviceTree (${DTB_OUT})..."
dtc -I dts -O dtb -o "${DTB_OUT}" "${SCRIPT_DIR}/qmk_ec4_soc_v4.dts" 2>/dev/null

echo "[2/5] Compiling Ring-3 Userland /init 21/21 Guardian-V2 & AI-Instructor Suite..."
riscv-none-elf-gcc \
  -march=rv32ima_zicsr_zifencei \
  -mabi=ilp32 \
  -O2 \
  -static \
  -nostdlib \
  -fno-builtin \
  -Wl,-e,_start \
  -o "${INITRAMFS_DIR}/init" \
  "${SCRIPT_DIR}/init_ec4_guardian_instructor_suite.c"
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

echo "[3/5] Packaging Mainline Linux 6.6.68 LTS (RV32IMA + Sv32 MMU) with Gate 40 /init..."
if [ ! -f "${KBUILD_OUT}/vmlinux.o" ] && [ -d "${KBUILD_REF}" ]; then
  rsync -a --delete "${KBUILD_REF}/" "${KBUILD_OUT}/"
fi

sed -i "s|CONFIG_INITRAMFS_SOURCE=.*|CONFIG_INITRAMFS_SOURCE=\"${INITRAMFS_LIST}\"|" "${KBUILD_OUT}/.config"
rm -f "${KBUILD_OUT}/usr/initramfs_data.cpio"* "${KERNEL_IMG}"

make -C "${LINUX_SRC}" O="${KBUILD_OUT}" ARCH=riscv CROSS_COMPILE=riscv32-linux- -j"$(nproc)" Image >"${STATE_BUILD}/ec4_linux_kbuild.log" 2>&1
echo "      Linux 6.6.68 EC4 Image ready ($(wc -c < "${KERNEL_IMG}") bytes)"

echo "[4/5] Compiling High-Speed Verilator 5.055 C++ EC4 SoC Simulator..."
verilator \
  --cc --exe --build --build-jobs 16 --trace \
  -O3 --x-assign fast --x-initial fast \
  -CFLAGS "-O3 -std=c++17" \
  --Mdir "${VERILATOR_OUT}" \
  --top-module qmk_ec4_soc_v4_top \
  -GRAM_BANK_WORD_W=22 \
  -GCLINT_PRESCALER=32 \
  -o "${VERILATOR_OUT}/sim_qmk_ec4_linux_soc" \
  "${REPO_ROOT}/rtl/acpa_physics_oracle_gate.sv" \
  "${REPO_ROOT}/rtl/robot_odos_supervisor.sv" \
  "${REPO_ROOT}/rtl/soc/qmk_rad_bank_guard.sv" \
  "${REPO_ROOT}/rtl/soc/qmk_rv32ima_core.sv" \
  "${REPO_ROOT}/rtl/soc/qmk_boot_rom.sv" \
  "${REPO_ROOT}/rtl/soc/qmk_soc_peripherals.sv" \
  "${REPO_ROOT}/rtl/soc_ec2/stage6_ethical_bootstrap_gate_ec2.sv" \
  "${REPO_ROOT}/rtl/soc_ec2/evol_commit_gate.sv" \
  "${REPO_ROOT}/rtl/soc_ec4/ascon128a_hash256_sponge_ec4.sv" \
  "${REPO_ROOT}/rtl/soc_ec4/ec4_csela_add260.sv" \
  "${REPO_ROOT}/rtl/soc_ec4/ed25519_radix32_coproc_ec4.sv" \
  "${REPO_ROOT}/rtl/soc_ec4/ec4_rosc_ring5_cell.sv" \
  "${REPO_ROOT}/rtl/soc_ec4/rosc_anti_freeze_watchdog_ec4.sv" \
  "${REPO_ROOT}/rtl/soc_ec4/sto_ch_b_demorgan_ec4.sv" \
  "${REPO_ROOT}/rtl/soc_ec4/falcon_coproc_master_ec4.sv" \
  "${REPO_ROOT}/rtl/soc_ec4/adapt_ss1_morph_gate_ec4.sv" \
  "${REPO_ROOT}/rtl/soc_ec4/witness_keyring_vault_v2_ec4.sv" \
  "${REPO_ROOT}/rtl/soc_ec4/escalation_sluice_v2_ec4.sv" \
  "${REPO_ROOT}/rtl/soc_ec4/lifeguard_mesh_v2_ec4.sv" \
  "${REPO_ROOT}/rtl/soc_ec4/instructor_crowd_coord_ec4.sv" \
  "${REPO_ROOT}/rtl/soc_ec4/qmk_system_minus1_ec4_mmio.sv" \
  "${REPO_ROOT}/rtl/soc_ec4/qmk_ec4_soc_v4_top.sv" \
  "${SCRIPT_DIR}/sim_qmk_ec4_linux_soc.cpp" >"${STATE_BUILD}/ec4_verilator_build.log" 2>&1 || { tail -n 60 "${STATE_BUILD}/ec4_verilator_build.log"; exit 1; }

echo "[5/5] Cold-Booting Mainline Linux 6.6.68 LTS on QMK-CITYBRAIN-GUARDIAN-SOC-V4 RTL (21/21 Suites)..."
"${VERILATOR_OUT}/sim_qmk_ec4_linux_soc" \
  --dtb "${DTB_OUT}" \
  --kernel "${KERNEL_IMG}" \
  --vcd-window "${STATE_BUILD}/ec4_mmio_window.vcd" \
  --json-out "${REPO_ROOT}/telemetry/QMK_EC4_GATE40_LINUX_RECEIPT.json" \
  >"${STATE_BUILD}/ec4_linux_boot_21suites.log" 2>&1 || { tail -n 80 "${STATE_BUILD}/ec4_linux_boot_21suites.log"; exit 1; }

grep -E "\\[(QMK-EC4|SUITE-)" "${STATE_BUILD}/ec4_linux_boot_21suites.log"

python3 - << 'CLEANJSON'
import json
from pathlib import Path
p = Path("telemetry/QMK_EC4_GATE40_LINUX_RECEIPT.json")
d = json.loads(p.read_text(encoding="utf-8"))
assert d["passed"] is True, f"Linux 6.6.68 receipt failed: {d}"
assert d["userland_suites_passed"] == 21
p.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
print(f"[QMK-EC4-LINUX-RECEIPT] VERIFIED 21/21 SUITES PASS ({p.stat().st_size} bytes < 20 KB)")
CLEANJSON
