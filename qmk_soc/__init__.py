"""
qmk_soc/__init__.py

QMK-SOVEREIGN-SOC-V1 — 0-LSB Python Digital Twin & Verification Package for:
- `rtl/soc/qmk_rad_bank_guard.sv` (Orbital CME Fault-Tolerant 4-Bank RAM Isolation & Remapper)
- `rtl/soc/qmk_system_minus1_mmio.sv` (Unified 32-Bit RISC-V Causal Firewall & System -1 Spine)

OP02-AST-clean: 0 tabs, 0 semicolons, max McCabe CC <= 6.
"""

from qmk_soc.rad_bank_guard_sil import (
    HardwareRadBankGuardModel,
    run_orbital_cme_bank_survival_benchmark,
)
from qmk_soc.riscv_bist_firmware import (
    build_sovereign_boot_rom_words,
    render_boot_rom_sv,
)

__all__ = [
    "HardwareRadBankGuardModel",
    "build_sovereign_boot_rom_words",
    "render_boot_rom_sv",
    "run_orbital_cme_bank_survival_benchmark",
]
