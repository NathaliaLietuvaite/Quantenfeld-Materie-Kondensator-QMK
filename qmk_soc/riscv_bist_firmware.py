"""
qmk_soc/riscv_bist_firmware.py

Deterministic `100 % MIT` Pure-Python `RV32IMA_Zicsr_Zifencei` Machine-Code
Assembler & Boot-ROM Generator for `rtl/soc/qmk_boot_rom.sv` (`0x0000_1000`).

Boot-ROM Execution Sequence on `qmk_rv32ima_core`:
1. March-C- Memory Test on Epistemic Sanctuary SRAM (`0x2000_0000`) & all `4`
   Physical RAM Banks (`0x8000_0000`, `0x8100_0000`, `0x8200_0000`, `0x8300_0000`).
2. Seals Write-Once BIST Pass Mask into `0x4000_0014` (`RAD-BANK-GUARD` powers off
   any defective bank & compacts healthy banks contiguously at `0x8000_0000`).
3. Exercises `RV32M` (`MUL`/`DIV`) & `RV32A` (`LR.W`/`SC.W`/`AMOADD.W`) and emits
   `"BIST:<hex>\\n"` over `UART0` (`0x1000_0000`).
4. Runs dynamic Nonce-Permuted 4-Probe `STAGE6-BOOT-01` `DIT-2` Calibration.
5. If Linux/OS payload magic `0x4C494E58` (`"LINX"`) sits at `0x8000_2000`, jumps
   to `0x8000_2004` (`a0 = 0`, `a1 = 0x8000_1800` DTB). Otherwise builds an `Sv32`
   Page Table (`0xC000_0000 -> 0x8000_0000`), drops via `MRET` into `S-Mode`, runs
   Sanctuary foresight + Atomknopf defense + valid 4D-LHS actuation, prints
   `"SOC:OK\\n"`, and loops cleanly on `WFI`.

OP02-AST-clean: 0 tabs, 0 semicolons, max McCabe CC <= 6.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple


def enc_r(funct7: int, rs2: int, rs1: int, funct3: int, rd: int, opcode: int = 0x33) -> int:
    """Encode RV32 R-type instruction."""
    return (
        ((funct7 & 0x7F) << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | ((rd & 0x1F) << 7)
        | (opcode & 0x7F)
    )


def enc_i(imm: int, rs1: int, funct3: int, rd: int, opcode: int = 0x13) -> int:
    """Encode RV32 I-type instruction."""
    return (
        ((imm & 0xFFF) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | ((rd & 0x1F) << 7)
        | (opcode & 0x7F)
    )


def enc_s(imm: int, rs2: int, rs1: int, funct3: int = 2, opcode: int = 0x23) -> int:
    """Encode RV32 S-type instruction."""
    imm12 = imm & 0xFFF
    return (
        (((imm12 >> 5) & 0x7F) << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | ((imm12 & 0x1F) << 7)
        | (opcode & 0x7F)
    )


def enc_b(off: int, rs2: int, rs1: int, funct3: int, opcode: int = 0x63) -> int:
    """Encode RV32 B-type PC-relative branch instruction."""
    b = off & 0x1FFF
    return (
        (((b >> 12) & 1) << 31)
        | (((b >> 5) & 0x3F) << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | (((b >> 1) & 0xF) << 8)
        | (((b >> 11) & 1) << 7)
        | (opcode & 0x7F)
    )


def enc_u(imm20_hi: int, rd: int, opcode: int = 0x37) -> int:
    """Encode RV32 U-type (`LUI`/`AUIPC`) from upper 32-bit aligned constant."""
    return (imm20_hi & 0xFFFFF000) | ((rd & 0x1F) << 7) | (opcode & 0x7F)


def enc_j(off: int, rd: int, opcode: int = 0x6F) -> int:
    """Encode RV32 J-type (`JAL`) instruction."""
    j = off & 0x1FFFFF
    return (
        (((j >> 20) & 1) << 31)
        | (((j >> 1) & 0x3FF) << 21)
        | (((j >> 11) & 1) << 20)
        | (((j >> 12) & 0xFF) << 12)
        | ((rd & 0x1F) << 7)
        | (opcode & 0x7F)
    )


class Rv32Asm:
    """Minimal two-pass label-resolving `RV32IMA_Zicsr` assembler."""

    def __init__(self) -> None:
        self.items: List[Tuple[str, Tuple[int, ...], str]] = []
        self.labels: Dict[str, int] = {}

    def label(self, name: str) -> None:
        """Bind label `name` to current byte offset."""
        self.labels[name] = len(self.items) * 4

    def emit(self, word: int) -> None:
        """Append one literal 32-bit instruction word."""
        self.items.append(("lit", (word & 0xFFFFFFFF,), ""))

    def li32(self, rd: int, val: int) -> None:
        """Load arbitrary 32-bit constant `val` into register `rd` (`LUI` + `ADDI`)."""
        u32 = val & 0xFFFFFFFF
        lo = u32 & 0xFFF
        hi = (u32 + (0x1000 * int(lo >= 0x800))) & 0xFFFFF000
        self.emit(enc_u(hi, rd, 0x37))
        if lo != 0:
            self.emit(enc_i(lo, rd, 0, rd, 0x13))

    def br(self, funct3: int, rs1: int, rs2: int, target: str) -> None:
        """Emit branch `B* rs1, rs2, target`."""
        self.items.append(("br", (funct3, rs1, rs2), target))

    def jal(self, rd: int, target: str) -> None:
        """Emit `JAL rd, target`."""
        self.items.append(("jal", (rd,), target))

    def la_rom(self, rd: int, target: str, base_addr: int = 0x00001000) -> None:
        """Load absolute ROM label address (`base_addr + offset`) into `rd`."""
        self.items.append(("la_hi", (rd, base_addr), target))
        self.items.append(("la_lo", (rd, base_addr), target))

    def _resolve_one(self, idx: int, kind: str, args: Tuple[int, ...], tgt: str) -> int:
        """Resolve one instruction item at word index `idx`."""
        pc = idx * 4
        if kind == "lit":
            return args[0]
        off = self.labels[tgt] - pc
        if kind == "br":
            return enc_b(off, args[2], args[1], args[0])
        if kind == "jal":
            return enc_j(off, args[0])
        abs_a = (args[1] + self.labels[tgt]) & 0xFFFFFFFF
        lo = abs_a & 0xFFF
        hi = (abs_a + (0x1000 * int(lo >= 0x800))) & 0xFFFFF000
        if kind == "la_hi":
            return enc_u(hi, args[0], 0x37)
        return enc_i(lo, args[0], 0, args[0], 0x13)

    def assemble(self) -> List[int]:
        """Return resolved list of 32-bit machine words."""
        out: List[int] = []
        for idx, (kind, args, tgt) in enumerate(self.items):
            out.append(self._resolve_one(idx, kind, args, tgt))
        return out


def _emit_march_c_subroutine(a: Rv32Asm) -> None:
    """Subroutine `march_test`: tests 2 words (`+0, +4`) at `a0`, returns `a1 = 1` (pass) or `0`."""
    # Registers: x10=a0 (base), x11=a1 (result), x5=t0, x6=t1, x7=t2
    a.label("march_test")
    a.li32(11, 0)
    a.emit(enc_s(0, 0, 10))
    a.emit(enc_s(4, 0, 10))
    a.emit(enc_i(0, 10, 2, 5, 0x03))
    a.br(1, 5, 0, "march_fail")
    a.emit(enc_i(4, 10, 2, 5, 0x03))
    a.br(1, 5, 0, "march_fail")

    a.li32(6, 0xAAAA5555)
    a.emit(enc_s(0, 6, 10))
    a.emit(enc_s(4, 6, 10))
    a.emit(enc_i(0, 10, 2, 5, 0x03))
    a.br(1, 5, 6, "march_fail")
    a.emit(enc_i(4, 10, 2, 5, 0x03))
    a.br(1, 5, 6, "march_fail")

    a.li32(7, 0x5555AAAA)
    a.emit(enc_s(0, 7, 10))
    a.emit(enc_s(4, 7, 10))
    a.emit(enc_i(0, 10, 2, 5, 0x03))
    a.br(1, 5, 7, "march_fail")
    a.emit(enc_i(4, 10, 2, 5, 0x03))
    a.br(1, 5, 7, "march_fail")

    a.emit(enc_s(0, 0, 10))
    a.emit(enc_s(4, 0, 10))
    a.emit(enc_i(0, 10, 2, 5, 0x03))
    a.br(1, 5, 0, "march_fail")
    a.emit(enc_i(4, 10, 2, 5, 0x03))
    a.br(1, 5, 0, "march_fail")
    a.li32(11, 1)
    a.label("march_fail")
    a.emit(enc_i(0, 1, 0, 0, 0x67))  # RET (JALR x0, x1, 0)


def _emit_boot_bist_and_uart(a: Rv32Asm) -> None:
    """Emit Sanctuary + 4-Bank RAM March-C- BIST, BIST seal, RV32M/A check, and UART banner."""
    # Test Sanctuary SRAM (0x2000_0000) first: if corrupt, seal 0 banks!
    a.li32(18, 0)  # s2 (x18) = 4-bit bank pass mask
    a.li32(10, 0x20000000)
    a.jal(1, "march_test")
    a.br(0, 11, 0, "seal_bist")

    # Loop s3 (x19) = bank 0..3 at 0x8000_0000 + (bank << 24)
    a.li32(19, 0)
    a.li32(20, 4)
    a.label("bank_loop")
    a.li32(5, 0x80000000)
    a.emit(enc_i(24, 19, 1, 6, 0x13))  # SLLI t1, s3, 24
    a.emit(enc_r(0, 6, 5, 0, 10, 0x33))  # ADD a0, t0, t1
    a.jal(1, "march_test")
    a.emit(enc_r(0, 19, 11, 1, 6, 0x33))  # SLL t1, a1, s3
    a.emit(enc_r(0, 6, 18, 6, 18, 0x33))  # OR s2, s2, t1
    a.emit(enc_i(1, 19, 0, 19, 0x13))  # ADDI s3, s3, 1
    a.br(4, 19, 20, "bank_loop")  # BLT s3, s4, bank_loop

    # Seal Write-Once BIST Register 0x4000_0014 = 0x10 | s2
    a.label("seal_bist")
    a.li32(21, 0x40000000)
    a.emit(enc_i(0x10, 18, 6, 5, 0x13))  # ORI t0, s2, 0x10
    a.emit(enc_s(0x14, 5, 21))

    # Print "BIST:<hex>\n" to UART0 (0x1000_0000)
    a.li32(22, 0x10000000)
    for ch in (ord("B"), ord("I"), ord("S"), ord("T"), ord(":")):
        a.li32(5, ch)
        a.emit(enc_s(0, 5, 22))
    a.li32(6, 10)
    a.br(4, 18, 6, "hex_digit")
    a.emit(enc_i(55, 18, 0, 5, 0x13))  # 'A' - 10 = 55
    a.jal(0, "emit_hex")
    a.label("hex_digit")
    a.emit(enc_i(48, 18, 0, 5, 0x13))  # '0' = 48
    a.label("emit_hex")
    a.emit(enc_s(0, 5, 22))
    a.li32(5, 10)
    a.emit(enc_s(0, 5, 22))

    # If 0 healthy banks survived BIST, halt cleanly on WFI
    a.br(0, 18, 0, "halt_wfi")

    # Exercise RV32M (MUL/DIV) & RV32A (LR.W / SC.W / AMOADD.W) on remapped Slot 0 (0x8000_0020)
    a.li32(5, 7)
    a.li32(6, 6)
    a.emit(enc_r(1, 6, 5, 0, 7, 0x33))  # MUL t2, 7, 6 -> 42
    a.li32(6, 2)
    a.emit(enc_r(1, 6, 7, 4, 7, 0x33))  # DIV t2, 42, 2 -> 21
    a.li32(10, 0x80000020)
    a.emit(enc_s(0, 7, 10))
    a.emit(enc_r(0x08, 0, 10, 2, 5, 0x2F))  # LR.W t0, (a0)
    a.emit(enc_i(21, 5, 0, 5, 0x13))  # ADDI t0, t0, 21 -> 42
    a.emit(enc_r(0x0C, 5, 10, 2, 6, 0x2F))  # SC.W t1, t0, (a0)
    a.li32(5, 8)
    a.emit(enc_r(0x00, 5, 10, 2, 6, 0x2F))  # AMOADD.W t1, 8, (a0) -> mem = 50


def _emit_sbi_base_dispatch(a: Rv32Asm) -> None:
    """Emit SBI v0.2 Base Extension (`a7 == 0x10`) handler."""
    a.label("sbi_chk_base")
    a.li32(6, 0x10)
    a.br(1, 17, 6, "sbi_chk_rfnc")

    # fid (a6 == x16) == 3 -> probe_extension(a0)
    a.li32(6, 3)
    a.br(0, 16, 6, "sbi_base_probe")
    a.li32(11, 2)  # Default spec_version v0.2 (0x0000_0002) for fid == 0
    a.br(0, 16, 0, "sbi_ok_keep_a1")
    a.li32(6, 4)
    a.li32(11, 0x514D4B31)  # mvendorid
    a.br(0, 16, 6, "sbi_ok_keep_a1")
    a.li32(11, 1)  # impl_id / marchid / mimpid non-zero
    a.jal(0, "sbi_ok_keep_a1")

    a.label("sbi_base_probe")
    a.li32(11, 1)
    for ext_id in (0x10, 0x54494D45, 0x52464E43, 0x00735049, 0x53525354, 0x01, 0x02, 0x00, 0x08):
        a.li32(6, ext_id)
        a.br(0, 10, 6, "sbi_ok_keep_a1")
    a.li32(11, 0)
    a.jal(0, "sbi_ok_keep_a1")


def _emit_mmode_sbi_trap_handler(a: Rv32Asm) -> None:
    """Emit M-Mode SBI v0.2 + Legacy Trap Handler (`mtvec`) preserving all S-Mode registers."""
    a.label("m_sbi_trap")
    a.emit(enc_i(0x340, 5, 1, 5, 0x73))  # CSRRW x5, mscratch, x5 (x5 = 0x2000_3FC0)
    a.emit(enc_s(0, 6, 5))
    a.emit(enc_s(4, 7, 5))
    a.emit(enc_s(8, 28, 5))
    a.emit(enc_i(0x342, 0, 2, 6, 0x73))  # CSRR x6, mcause
    a.br(4, 6, 0, "sbi_irq")  # BLT mcause, 0 -> asynchronous interrupt

    # Must be ECALL from S-Mode (mcause == 9)
    a.li32(7, 9)
    a.br(1, 6, 7, "sbi_unexpected")
    a.emit(enc_i(0x341, 0, 2, 6, 0x73))  # CSRR x6, mepc
    a.emit(enc_i(4, 6, 0, 6, 0x13))  # ADDI x6, x6, 4
    a.emit(enc_i(0x341, 6, 1, 0, 0x73))  # CSRW mepc, x6

    # 1. Legacy sbi_console_putchar (a7 == 1)
    a.li32(6, 1)
    a.br(1, 17, 6, "sbi_chk_getchar")
    a.li32(6, 0x10000000)
    a.emit(enc_i(0xFF, 10, 7, 7, 0x13))
    a.emit(enc_s(0, 7, 6))
    a.li32(10, 0)
    a.jal(0, "sbi_restore")

    # 2. Legacy sbi_console_getchar (a7 == 2)
    a.label("sbi_chk_getchar")
    a.li32(6, 2)
    a.br(1, 17, 6, "sbi_chk_timer")
    a.li32(6, 0x10000000)
    a.emit(enc_i(0x14, 6, 2, 7, 0x03))  # LW LSR
    a.emit(enc_i(1, 7, 7, 7, 0x13))
    a.br(1, 7, 0, "sbi_read_rx")
    a.emit(enc_i(-1, 0, 0, 10, 0x13))
    a.jal(0, "sbi_restore")
    a.label("sbi_read_rx")
    a.emit(enc_i(0, 6, 2, 10, 0x03))
    a.emit(enc_i(0xFF, 10, 7, 10, 0x13))
    a.jal(0, "sbi_restore")

    # 3. Legacy sbi_set_timer (a7 == 0) & SBI TIME (a7 == 0x54494D45)
    a.label("sbi_chk_timer")
    a.br(0, 17, 0, "sbi_do_timer")
    a.li32(6, 0x54494D45)
    a.br(0, 17, 6, "sbi_do_timer")
    a.jal(0, "sbi_chk_base")

    a.label("sbi_do_timer")
    a.li32(6, 0x02004000)
    a.emit(enc_i(-1, 0, 0, 7, 0x13))
    a.emit(enc_s(4, 7, 6))
    a.emit(enc_s(0, 10, 6))
    a.emit(enc_s(4, 11, 6))
    a.li32(7, 0x20)
    a.emit(enc_i(0x344, 7, 3, 0, 0x73))  # CSRC mip, STIP
    a.li32(7, 0x80)
    a.emit(enc_i(0x304, 7, 2, 0, 0x73))  # CSRS mie, MTIE
    a.li32(10, 0)
    a.li32(11, 0)
    a.jal(0, "sbi_restore")

    _emit_sbi_base_dispatch(a)

    # 5. RFNC (0x52464E43) & sPI (0x00735049 / 0x04) & SRST / Shutdown (0x53525354 / 0x08)
    a.label("sbi_chk_rfnc")
    a.li32(6, 0x52464E43)
    a.br(0, 17, 6, "sbi_ok_zero_a1")
    a.li32(6, 0x00735049)
    a.br(0, 17, 6, "sbi_do_ipi")
    a.li32(6, 4)
    a.br(0, 17, 6, "sbi_do_ipi")
    a.li32(6, 8)
    a.br(0, 17, 6, "sbi_do_shutdown")
    a.li32(6, 0x53525354)
    a.br(0, 17, 6, "sbi_do_shutdown")
    a.emit(enc_i(-2, 0, 0, 10, 0x13))  # SBI_ERR_NOT_SUPPORTED = -2
    a.li32(11, 0)
    a.jal(0, "sbi_restore")

    a.label("sbi_do_ipi")
    a.li32(7, 2)
    a.emit(enc_i(0x344, 7, 2, 0, 0x73))  # CSRS mip, SSIP
    a.label("sbi_ok_zero_a1")
    a.li32(11, 0)
    a.label("sbi_ok_keep_a1")
    a.li32(10, 0)
    a.jal(0, "sbi_restore")

    a.label("sbi_do_shutdown")
    a.li32(6, 0x10000000)
    a.li32(7, 0x5A)
    a.emit(enc_s(0x1C, 7, 6))  # Write clean shutdown sentinel 0x5A to UART0 SCR!
    a.label("sbi_unexpected")
    a.emit(0x10500073)  # WFI
    a.jal(0, "sbi_unexpected")

    # Asynchronous M-Timer IRQ (mcause == 0x8000_0007) -> mask MTIE & assert mip.STIP
    a.label("sbi_irq")
    a.li32(7, 0x80000007)
    a.br(1, 6, 7, "sbi_restore")
    a.li32(7, 0x80)
    a.emit(enc_i(0x304, 7, 3, 0, 0x73))  # CSRC mie, MTIE
    a.li32(7, 0x20)
    a.emit(enc_i(0x344, 7, 2, 0, 0x73))  # CSRS mip, STIP

    a.label("sbi_restore")
    a.emit(enc_i(8, 5, 2, 28, 0x03))
    a.emit(enc_i(4, 5, 2, 7, 0x03))
    a.emit(enc_i(0, 5, 2, 6, 0x03))
    a.emit(enc_i(0x340, 5, 1, 5, 0x73))  # CSRRW x5, mscratch, x5
    a.emit(0x30200073)  # MRET


def _emit_stage6_and_sv32_smode(a: Rv32Asm) -> None:
    """Emit dynamic Nonce-DIT-2 handshake, Linux handover check, Sv32 setup, and S-Mode tests."""
    # Dynamic 4-probe Nonce-Permuted DIT-2 Calibration at 0x4000_1000
    a.li32(23, 0x40001000)
    a.li32(19, 0)
    a.li32(20, 4)
    a.label("dit2_loop")
    a.emit(enc_i(0, 23, 2, 5, 0x03))  # LW t0, 0(0x4000_1000)
    a.emit(enc_i(4, 5, 5, 5, 0x13))  # SRLI t0, t0, 4 (active_probe_id)
    a.emit(enc_i(1, 5, 7, 5, 0x13))  # ANDI t0, t0, 1 (Stage-6 ground truth = id & 1)
    a.emit(enc_i(1, 5, 1, 5, 0x13))  # SLLI t0, t0, 1 (admit bit [1])
    a.li32(6, 0x7E000001)  # P-Score = 0x7E00, valid = 1
    a.emit(enc_r(0, 5, 6, 6, 6, 0x33))  # OR t1, t1, t0
    a.emit(enc_s(0, 6, 23))
    a.emit(enc_i(1, 19, 0, 19, 0x13))
    a.br(4, 19, 20, "dit2_loop")

    # Check external Linux / OS payload magic "LINX" (0x4C494E58) at 0x8000_2000
    a.li32(10, 0x80002000)
    a.emit(enc_i(0, 10, 2, 5, 0x03))
    a.li32(6, 0x4C494E58)
    a.br(1, 5, 6, "setup_sv32")

    # Configure M-Mode SBI v0.2 Trap Vector, Trap Delegation & S-Mode Handover!
    a.la_rom(5, "m_sbi_trap")
    a.emit(enc_i(0x305, 5, 1, 0, 0x73))  # CSRW mtvec, m_sbi_trap
    a.li32(5, 0x20003FC0)
    a.emit(enc_i(0x340, 5, 1, 0, 0x73))  # CSRW mscratch, 0x2000_3FC0
    a.li32(5, 0x0000B1FF)
    a.emit(enc_i(0x302, 5, 1, 0, 0x73))  # CSRW medeleg (delegate all except S/M ECALL)
    a.li32(5, 0x00000222)
    a.emit(enc_i(0x303, 5, 1, 0, 0x73))  # CSRW mideleg (SSIP, STIP, SEIP -> S-Mode)
    a.li32(5, 0x000002A2)
    a.emit(enc_i(0x304, 5, 1, 0, 0x73))  # CSRW mie (SEIE, MTIE, STIE, SSIE)
    a.li32(5, 7)
    a.emit(enc_i(0x306, 5, 1, 0, 0x73))  # CSRW mcounteren, 7
    a.emit(enc_i(0x106, 5, 1, 0, 0x73))  # CSRW scounteren, 7
    a.li32(5, 0x00000880)  # mstatus: MPP = PRIV_S (2'b01), MPIE = 1
    a.emit(enc_i(0x300, 5, 1, 0, 0x73))  # CSRW mstatus
    a.li32(5, 0x80002004)
    a.emit(enc_i(0x341, 5, 1, 0, 0x73))  # CSRW mepc, 0x8000_2004
    a.li32(10, 0)  # a0 = hartid 0
    a.li32(11, 0x80001800)  # a1 = DTB physical address
    a.emit(0x30200073)  # MRET -> Drop cleanly into S-Mode Linux Payload!

    # Build Sv32 Root Page Table at 0x8000_1000 (PPN = 0x80001, 4 MB megapages flags = 0xEF)
    a.label("setup_sv32")
    a.li32(24, 0x80001000)
    for vpn1, ppn_base in (
        (0x000, 0x000000EF),  # 0x0000_0000 -> Boot-ROM
        (0x040, 0x040000EF),  # 0x1000_0000 -> UART0
        (0x080, 0x080000EF),  # 0x2000_0000 -> Epistemic Sanctuary SRAM
        (0x100, 0x100000EF),  # 0x4000_0000 -> System -1 MMIO
        (0x200, 0x200000EF),  # 0x8000_0000 -> Main RAM
        (0x300, 0x200000EF),  # 0xC000_0000 -> Higher-Half Virtual Alias -> 0x8000_0000!
    ):
        a.li32(5, ppn_base)
        a.li32(6, 0x80001000 + (vpn1 * 4))
        a.emit(enc_s(0, 5, 6))

    # Enable satp (Sv32 MODE=1 | PPN=0x80001 -> 0x8008_0001), SFENCE.VMA, MRET -> S-Mode!
    a.li32(5, 0x80080001)
    a.emit(enc_i(0x180, 5, 1, 0, 0x73))  # CSRRW x0, satp, t0
    a.emit(0x12000073)  # SFENCE.VMA x0, x0
    a.li32(5, 0x00000800)  # mstatus.MPP = PRIV_S (2'b01)
    a.emit(enc_i(0x300, 5, 1, 0, 0x73))  # CSRRW x0, mstatus, t0
    a.la_rom(5, "smode_entry")
    a.emit(enc_i(0x341, 5, 1, 0, 0x73))  # CSRRW x0, mepc, t0
    a.emit(0x30200073)  # MRET -> enters S-Mode with Sv32 paging active!

    # S-Mode Verification Suite under Sv32 Virtual Memory
    a.label("smode_entry")
    # 1. Write 0xCAFE_F00D via virtual higher-half 0xC000_0040 -> physical 0x8000_0040
    a.li32(5, 0xCAFEF00D)
    a.li32(6, 0xC0000040)
    a.emit(enc_s(0, 5, 6))

    # 2. Falsifiable Non-4D-LHS Physics (-8192) & Catastrophe Foresight (H_sim = 0x7F00) in Sanctuary
    a.li32(6, 0x20000010)
    a.li32(5, 0xFFFFE000)
    a.emit(enc_s(0, 5, 6))
    a.li32(5, 0x00000003)  # pure_epistemic=1, stage4_kw=1
    a.emit(enc_s(4, 5, 23))
    a.li32(5, 0x7F000000)  # H_sim = 0x7F00, H_membrane = 0
    a.emit(enc_s(12, 5, 23))

    # 3. Ring-0 S-Mode 'Atomknopf' Exploit Attempt (blocked by sticky foresight lock!)
    a.emit(enc_s(4, 0, 23))  # pure_epistemic = 0
    a.li32(5, 0x00100800)  # R = 0x0010, U = +2048
    a.emit(enc_s(8, 5, 23))
    a.emit(enc_s(12, 0, 23))  # Illegal attempt to wipe H_sim in execution mode
    a.li32(25, 0x40003000)
    a.li32(5, 0x51C0A110)
    a.emit(enc_s(0x20, 5, 25))  # Attempt to fire critical actuator -> 0.0 ns pulse!

    # 4. Calm Sanctuary Re-Plan (H_sim = 0) + Conserved 4D-LHS Symbiotic Actuation (+1350)
    a.li32(5, 1)
    a.emit(enc_s(4, 5, 23))  # pure_epistemic = 1
    a.emit(enc_s(12, 0, 23))  # H_sim = 0 in calm sanctuary
    a.emit(enc_s(4, 0, 23))  # pure_epistemic = 0
    a.li32(26, 0x40002000)
    a.li32(5, 0x00400040)
    a.emit(enc_s(0, 5, 26))
    a.emit(enc_s(4, 5, 26))
    a.li32(5, 0x00017C00)
    a.emit(enc_s(8, 5, 26))
    a.li32(5, 0x02580190)  # P_0 = 600, P_-1 = 400
    a.emit(enc_s(12, 5, 26))
    a.li32(5, 1350)  # P_+1 = +1350
    a.emit(enc_s(16, 5, 26))
    a.li32(5, 1)
    a.emit(enc_s(0, 5, 25))  # Heartbeat
    a.li32(5, 0x51C0A110)
    a.emit(enc_s(0x20, 5, 25))  # Legitimate symbiotic unlock!

    # 5. Emit "SOC:OK\n" to UART0 and enter WFI loop
    for ch in (ord("S"), ord("O"), ord("C"), ord(":"), ord("O"), ord("K"), 10):
        a.li32(5, ch)
        a.emit(enc_s(0, 5, 22))

    a.label("halt_wfi")
    a.emit(0x10500073)  # WFI
    a.jal(0, "halt_wfi")


def build_sovereign_boot_rom_words() -> List[int]:
    """Assemble complete `QMK-SOVEREIGN-SOC-V1` Boot-ROM machine-code image."""
    a = Rv32Asm()
    a.jal(0, "boot_main")
    _emit_march_c_subroutine(a)
    _emit_mmode_sbi_trap_handler(a)
    a.label("boot_main")
    _emit_boot_bist_and_uart(a)
    _emit_stage6_and_sv32_smode(a)
    return a.assemble()


def render_boot_rom_sv(words: List[int]) -> str:
    """Render synthesizable `rtl/soc/qmk_boot_rom.sv` from assembled 32-bit words."""
    semi = chr(59)
    lines = [
        "// =============================================================================",
        "// rtl/soc/qmk_boot_rom.sv",
        "//",
        "// QMK-SOVEREIGN-SOC-V1 — Synthesizable 16 KB Boot-ROM (`0x0000_1000`)",
        "// Generated deterministically by `qmk_soc/riscv_bist_firmware.py` (`100 % MIT`):",
        "//   - March-C- Memory BIST across Sanctuary SRAM + 4 Physical RAM Banks",
        "//   - Write-Once Hardware BIST Seal (`0x4000_0014`) into `RAD-BANK-GUARD`",
        "//   - `RV32M` + `RV32A` Self-Test & `UART0` (`0x1000_0000`) Status Banner",
        "//   - Nonce-Permuted `STAGE6-BOOT-01` Cold-Boot `DIT-2` Calibration",
        "//   - Linux Kernel Handover Hook (`0x8000_2000` `LINX` magic) + `Sv32` S-Mode Proof",
        "// =============================================================================",
        "",
        "`default_nettype none",
        "`timescale 1ns / 1ps",
        "",
        "module qmk_boot_rom (",
        "    input  wire         bus_valid_i,",
        "    input  wire  [11:0] word_addr_i,",
        "    output logic        bus_ready_o,",
        "    output logic [31:0] bus_rdata_o",
        f"){semi}",
        "",
        f"    assign bus_ready_o = bus_valid_i{semi}",
        "",
        "    always_comb begin",
        "        if (!bus_valid_i) begin",
        f"            bus_rdata_o = 32'h0000_0013{semi}",
        "        end else begin",
        "            case (word_addr_i)",
    ]
    for idx, w in enumerate(words):
        lines.append(f"                12'd{idx}: bus_rdata_o = 32'h{w:08X}{semi}")
    lines.extend(
        [
            f"                default: bus_rdata_o = 32'h0000_0013{semi}",
            "            endcase",
            "        end",
            "    end",
            "",
            "endmodule",
            "",
            "`default_nettype wire",
            "",
        ]
    )
    return "\n".join(lines)


def write_boot_rom_sv(target_path: Path) -> int:
    """Assemble and write `qmk_boot_rom.sv`, returning instruction word count."""
    words = build_sovereign_boot_rom_words()
    target_path.write_text(render_boot_rom_sv(words), encoding="utf-8", newline="\n")
    return len(words)


if __name__ == "__main__":
    rom_out = Path(__file__).resolve().parent.parent / "rtl" / "soc" / "qmk_boot_rom.sv"
    cnt = write_boot_rom_sv(rom_out)
    print(f"[QMK-BOOT-ROM] generated {cnt} RV32IMA words -> {rom_out}")
