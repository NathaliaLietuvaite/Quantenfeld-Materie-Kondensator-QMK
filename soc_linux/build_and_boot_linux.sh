#!/usr/bin/env bash
# =============================================================================
# soc_linux/build_and_boot_linux.sh
#
# QMK-SOVEREIGN-SOC-V1 — Deterministic Build & Verilator 5.055 EDA Simulation
# Script for Mainline Linux 6.6.68 LTS (`RV32IMA + Sv32 MMU`) + Integrated
# Ring-3 Userland Memory-Test / Sanctuary / Atomknopf Red-Team / CME Suite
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

if [ ! -x "${BOOTLIN_DIR}/bin/riscv32-linux-gcc" ]; then
  echo "[0/5] Provisioning Bootlin riscv32-linux toolchain (with -shared VDSO ld)..."
  mkdir -p "${BOOTLIN_DIR}"
  BL_TAR="$(curl -sS https://toolchains.bootlin.com/downloads/releases/toolchains/riscv32-ilp32d/tarballs/ \
    | grep -oE 'riscv32-ilp32d--musl--stable-[0-9.]+-[0-9]+\.tar\.(xz|bz2)' | tail -n 1)"
  case "${BL_TAR}" in
    *.xz)  curl -L -sS "https://toolchains.bootlin.com/downloads/releases/toolchains/riscv32-ilp32d/tarballs/${BL_TAR}" \
             | tar -xJ -C "${BOOTLIN_DIR}" --strip-components=1 ;;
    *.bz2) curl -L -sS "https://toolchains.bootlin.com/downloads/releases/toolchains/riscv32-ilp32d/tarballs/${BL_TAR}" \
             | tar -xj -C "${BOOTLIN_DIR}" --strip-components=1 ;;
  esac
fi

export PATH="${BOOTLIN_DIR}/bin:${XPACK_BIN}:${BUILD_ENV}:${OSS_CAD}:/usr/bin:/bin:${PATH}"

WORK_OUT="${CACHE_DIR}/out_qmk_rv32"
INITRAMFS_DIR="${WORK_OUT}/initramfs_root"
INITRAMFS_LIST="${WORK_OUT}/initramfs.list"
DTB_OUT="${WORK_OUT}/qmk_sovereign_soc.dtb"
KBUILD_OUT="${WORK_OUT}/kbuild_linux_6_6_rv32"
VERILATOR_OUT="${WORK_OUT}/verilator_soc"

mkdir -p "${INITRAMFS_DIR}" "${KBUILD_OUT}" "${VERILATOR_OUT}"

echo "[1/5] Compiling DeviceTree (${DTB_OUT})..."
dtc -I dts -O dtb -o "${DTB_OUT}" "${SCRIPT_DIR}/qmk_sovereign_soc.dts" 2>/dev/null

echo "[2/5] Compiling Ring-3 Userland /init ELF (RV32IMA_Zicsr_Zifencei)..."
riscv-none-elf-gcc \
  -march=rv32ima_zicsr_zifencei \
  -mabi=ilp32 \
  -O2 \
  -static \
  -nostdlib \
  -fno-builtin \
  -Wl,-e,_start \
  -o "${INITRAMFS_DIR}/init" \
  "${SCRIPT_DIR}/init_sovereign_redteam.c"
chmod +x "${INITRAMFS_DIR}/init"

cat > "${INITRAMFS_LIST}" <<EOF
dir /dev 0755 0 0
nod /dev/console 0600 0 0 c 5 1
nod /dev/ttyS0 0600 0 0 c 4 64
nod /dev/mem 0600 0 0 c 1 1
file /init ${INITRAMFS_DIR}/init 0755 0 0
EOF
echo "      initramfs.list manifest ready (/dev/console, /dev/mem, /init)"

LINUX_SRC="${CACHE_DIR}/linux-6.6.68"
KERNEL_IMG="${KBUILD_OUT}/arch/riscv/boot/Image"

echo "[3/5] Configuring & Building Mainline Linux 6.6.68 LTS (RV32IMA + Sv32 MMU)..."
if [ ! -f "${KBUILD_OUT}/.config" ]; then
  make -C "${LINUX_SRC}" O="${KBUILD_OUT}" ARCH=riscv CROSS_COMPILE=riscv32-linux- tinyconfig >/dev/null
fi

cat > "${WORK_OUT}/qmk_rv32_fragment.config" <<EOF
CONFIG_NONPORTABLE=y
CONFIG_ARCH_RV32I=y
CONFIG_32BIT=y
CONFIG_CMODEL_MEDLOW=y
CONFIG_MMU=y
# CONFIG_EFI is not set
# CONFIG_RISCV_ISA_C is not set
# CONFIG_RISCV_ISA_ZBB is not set
# CONFIG_RISCV_ISA_ZICBOM is not set
# CONFIG_RISCV_ISA_ZICBOZ is not set
# CONFIG_FPU is not set
# CONFIG_SMP is not set
# CONFIG_MODULES is not set
CONFIG_RISCV_SBI=y
CONFIG_RISCV_SBI_V01=y
CONFIG_RISCV_TIMER=y
CONFIG_SIFIVE_PLIC=y
CONFIG_SOC_VIRT=y
CONFIG_PRINTK=y
CONFIG_EARLY_PRINTK=y
CONFIG_BUG=y
CONFIG_PANIC_TIMEOUT=-1
CONFIG_TTY=y
# CONFIG_VT is not set
# CONFIG_VGA_CONSOLE is not set
# CONFIG_UNIX98_PTYS is not set
# CONFIG_LEGACY_PTYS is not set
CONFIG_SERIAL_EARLYCON=y
CONFIG_SERIAL_8250=y
CONFIG_SERIAL_8250_CONSOLE=y
CONFIG_SERIAL_OF_PLATFORM=y
CONFIG_OF=y
CONFIG_OF_EARLY_FLATTREE=y
CONFIG_BINFMT_ELF=y
CONFIG_BLK_DEV_INITRD=y
CONFIG_INITRAMFS_SOURCE="${INITRAMFS_LIST}"
CONFIG_RD_GZIP=y
CONFIG_DEVMEM=y
# CONFIG_STRICT_DEVMEM is not set
# CONFIG_IO_STRICT_DEVMEM is not set
CONFIG_DEVTMPFS=y
CONFIG_DEVTMPFS_MOUNT=y
CONFIG_PROC_FS=y
CONFIG_SYSFS=y
CONFIG_FUTEX=y
CONFIG_HIGH_RES_TIMERS=y
CONFIG_MULTIUSER=y
CONFIG_RANDOM_TRUST_BOOTLOADER=y
CONFIG_INIT_STACK_NONE=y
CONFIG_CRYPTO=y
CONFIG_CRYPTO_MANAGER=y
CONFIG_CRYPTO_MANAGER_DISABLE_TESTS=y
# CONFIG_INPUT is not set
# CONFIG_SERIO is not set
# CONFIG_HID_SUPPORT is not set
EOF

KCONFIG_CONFIG="${KBUILD_OUT}/.config" \
  "${LINUX_SRC}/scripts/kconfig/merge_config.sh" -m -O "${KBUILD_OUT}" \
  "${KBUILD_OUT}/.config" "${WORK_OUT}/qmk_rv32_fragment.config" >/dev/null
make -C "${LINUX_SRC}" O="${KBUILD_OUT}" ARCH=riscv CROSS_COMPILE=riscv32-linux- olddefconfig >/dev/null

sed -i "s|CONFIG_INITRAMFS_SOURCE=.*|CONFIG_INITRAMFS_SOURCE=\"${INITRAMFS_LIST}\"|" "${KBUILD_OUT}/.config"
rm -f "${KBUILD_OUT}/usr/initramfs_data.cpio"* "${KERNEL_IMG}"

make -C "${LINUX_SRC}" O="${KBUILD_OUT}" ARCH=riscv CROSS_COMPILE=riscv32-linux- -j"$(nproc)" Image >/dev/null
echo "      Linux 6.6.68 RV32IMA+Sv32 Image built ($(wc -c < "${KERNEL_IMG}") bytes)"

echo "[4/5] Compiling High-Speed Verilator 5.055 C++ SoC Simulator (64 MB 4-Bank RAM)..."
verilator \
  --cc --exe --build \
  -O3 --x-assign fast --x-initial fast \
  -CFLAGS "-O3 -std=c++17" \
  --Mdir "${VERILATOR_OUT}" \
  --top-module qmk_sovereign_soc_top \
  -GRAM_BANK_WORD_W=22 \
  -GCLINT_PRESCALER=32 \
  -o "${VERILATOR_OUT}/sim_qmk_linux_soc" \
  "${REPO_ROOT}/rtl/stage6_ethical_bootstrap_gate.sv" \
  "${REPO_ROOT}/rtl/acpa_physics_oracle_gate.sv" \
  "${REPO_ROOT}/rtl/robot_odos_supervisor.sv" \
  "${REPO_ROOT}/rtl/soc/qmk_rad_bank_guard.sv" \
  "${REPO_ROOT}/rtl/soc/qmk_system_minus1_mmio.sv" \
  "${REPO_ROOT}/rtl/soc/qmk_rv32ima_core.sv" \
  "${REPO_ROOT}/rtl/soc/qmk_boot_rom.sv" \
  "${REPO_ROOT}/rtl/soc/qmk_soc_peripherals.sv" \
  "${REPO_ROOT}/rtl/soc/qmk_sovereign_soc_top.sv" \
  "${SCRIPT_DIR}/sim_qmk_linux_soc.cpp" >/dev/null

echo "[5/5] Booting Mainline Linux 6.6.68 LTS on QMK-SOVEREIGN-SOC-V1 RTL..."
"${VERILATOR_OUT}/sim_qmk_linux_soc" \
  --dtb "${DTB_OUT}" \
  --kernel "${KERNEL_IMG}" \
  --json-out "${REPO_ROOT}/telemetry/QMK_SOVEREIGN_SOC_LINUX_BOOT_RECEIPT.json"
