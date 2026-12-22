"""
qmk_soc/rad_bank_guard_sil.py

Bit-exact (`0-LSB`) Python Digital Twin of `rtl/soc/qmk_rad_bank_guard.sv`:
Orbital / CME Fault-Tolerant 4-Bank RAM Isolation, Latchup Power Quench, and
Zero-Hole Logical-to-Physical Address Remapper (`64 MB = 4 x 16 MB`).

OP02-AST-clean: 0 tabs, 0 semicolons, max McCabe CC <= 6.
"""

from __future__ import annotations

from typing import Dict, List, Tuple


def _popcount_4b(mask_4b: int) -> int:
    """Count set bits in a 4-bit mask."""
    m = mask_4b & 0xF
    return (m & 1) + ((m >> 1) & 1) + ((m >> 2) & 1) + ((m >> 3) & 1)


def _compact_healthy_banks(healthy_4b: int) -> List[int]:
    """Return ordered list of healthy physical bank indices `0..3`."""
    slots: List[int] = []
    for phys_idx in range(4):
        if (healthy_4b >> phys_idx) & 1:
            slots.append(phys_idx)
    return slots


def _resolve_logical_slot(slots: List[int], log_bank: int) -> Tuple[bool, int]:
    """Map logical bank `0..3` onto compacted physical bank list."""
    if log_bank < len(slots):
        return True, slots[log_bank]
    return False, 0


class HardwareRadBankGuardModel:
    """Cycle-accurate (`0-LSB`) reference twin of `rtl/soc/qmk_rad_bank_guard.sv`."""

    def __init__(self) -> None:
        self.bist_sealed_q = False
        self.bank_alive_q = 0
        self.seu_scrub_cnt_q = 0
        self.cme_transient_q = False

    def hard_reset(self) -> None:
        """Asynchronous active-low reset matching `rst_n == 0`."""
        self.bist_sealed_q = False
        self.bank_alive_q = 0
        self.seu_scrub_cnt_q = 0
        self.cme_transient_q = False

    def _update_seu_counter(self, seu_mask: int) -> None:
        """Accumulate corrected single-bit SEU pulses with 16-bit saturation."""
        inc = _popcount_4b(seu_mask)
        if inc > 0:
            self.seu_scrub_cnt_q = min(0xFFFF, self.seu_scrub_cnt_q + inc)

    def _apply_anneal_recovery(
        self,
        anneal_valid: bool,
        anneal_id: int,
        anneal_pass: bool,
        hard_fault: int,
    ) -> None:
        """Restore an annealed bank only if isolated March-C- re-BIST passed."""
        bank_fault = (hard_fault >> anneal_id) & 1
        if anneal_valid & anneal_pass & (bank_fault == 0):
            self.bank_alive_q = self.bank_alive_q | (1 << anneal_id)

    def _advance_seq(self, inputs: Dict[str, int]) -> None:
        """Advance 100 MHz sequential state on rising clock edge."""
        if not bool(inputs.get("rst_n", 1)):
            self.hard_reset()
            return

        ded = int(inputs.get("cme_uncorr_ecc_err_i", 0)) & 0xF
        sel = int(inputs.get("cme_sel_overcurrent_i", 0)) & 0xF
        hard_fault = ded | sel
        live_hit = (self.bank_alive_q & hard_fault) * int(self.bist_sealed_q)

        self.cme_transient_q = live_hit != 0
        self._update_seu_counter(int(inputs.get("cme_seu_corr_pulse_i", 0)) & 0xF)

        if not self.bist_sealed_q:
            if bool(inputs.get("bist_done_i", 0)):
                bist_pass = int(inputs.get("bist_bank_pass_i", 0)) & 0xF
                self.bist_sealed_q = True
                self.bank_alive_q = bist_pass & (~hard_fault & 0xF)
            return

        self.bank_alive_q = self.bank_alive_q & (~hard_fault & 0xF)
        self._apply_anneal_recovery(
            anneal_valid=bool(inputs.get("anneal_rebist_valid_i", 0)),
            anneal_id=int(inputs.get("anneal_bank_id_i", 0)) & 0x3,
            anneal_pass=bool(inputs.get("anneal_bist_pass_i", 0)),
            hard_fault=hard_fault,
        )

    def _compute_pwr_and_health(
        self,
        rst_n: bool,
        hard_fault: int,
    ) -> Tuple[int, int, int]:
        """Compute `(bank_pwr_en_o, bank_healthy_o, live_fault_hit)`."""
        if not rst_n:
            return 0, 0, 0
        no_fault = (~hard_fault) & 0xF
        if not self.bist_sealed_q:
            return 0xF & no_fault, 0, 0
        healthy = self.bank_alive_q & no_fault
        live_hit = self.bank_alive_q & hard_fault
        return healthy, healthy, live_hit

    def step(self, inputs: Dict[str, int]) -> Dict[str, int]:
        """Execute optional clock edge followed by 0-cycle combinational evaluation."""
        if bool(inputs.get("clock_edge", 1)):
            self._advance_seq(inputs)

        rst_n = bool(inputs.get("rst_n", 1))
        ded = int(inputs.get("cme_uncorr_ecc_err_i", 0)) & 0xF
        sel = int(inputs.get("cme_sel_overcurrent_i", 0)) & 0xF
        hard_fault = ded | sel

        pwr_en, healthy, live_hit = self._compute_pwr_and_health(rst_n, hard_fault)
        healthy_cnt = _popcount_4b(healthy)
        slots = _compact_healthy_banks(healthy)

        mem_req = bool(inputs.get("cpu_mem_req_i", 0))
        log_bank = int(inputs.get("cpu_log_bank_i", 0)) & 0x3
        offset = int(inputs.get("cpu_bank_offset_i", 0)) & 0xFFFFFF
        if not self.bist_sealed_q:
            sel_phys = log_bank
            sel_valid = bool((pwr_en >> log_bank) & 1)
        else:
            sel_valid, sel_phys = _resolve_logical_slot(slots, log_bank)

        cs_mask = (1 << sel_phys) * int(mem_req & sel_valid)
        fault = int(mem_req & (not sel_valid))
        cme_evt = int((live_hit != 0) | self.cme_transient_q)

        return {
            "bank_pwr_en_o": pwr_en,
            "bank_healthy_o": healthy,
            "healthy_bank_cnt_o": healthy_cnt,
            "phys_bank_cs_o": cs_mask,
            "mapped_phys_bank_o": sel_phys,
            "phys_ram_addr_o": (sel_phys << 24) | offset,
            "mem_access_fault_o": fault,
            "bist_sealed_o": int(self.bist_sealed_q),
            "linux_full_quorum_o": int(healthy_cnt >= 2),
            "safe_core_quorum_o": int(healthy_cnt >= 1),
            "cme_isolation_event_o": cme_evt,
            "seu_scrub_cnt_o": self.seu_scrub_cnt_q,
        }


def run_orbital_cme_bank_survival_benchmark() -> Dict[str, object]:
    """Run deterministic LEO/GEO CME multi-bank strike & graceful degradation trajectory."""
    guard = HardwareRadBankGuardModel()
    guard.step({"rst_n": 0})
    pre_bist = guard.step({"rst_n": 1, "clock_edge": 0})
    boot_ok = guard.step({"bist_done_i": 1, "bist_bank_pass_i": 0b1111})
    seu_ok = guard.step({"cme_seu_corr_pulse_i": 0b1010})

    cme_hit = guard.step(
        {
            "clock_edge": 0,
            "cme_sel_overcurrent_i": 0b0010,
            "cme_uncorr_ecc_err_i": 0b0100,
        }
    )
    guard.step({"cme_sel_overcurrent_i": 0b0010, "cme_uncorr_ecc_err_i": 0b0100})
    remapped = guard.step({"cpu_mem_req_i": 1, "cpu_log_bank_i": 1, "cpu_bank_offset_i": 0x1000})

    return {
        "pre_bist_locked": pre_bist["safe_core_quorum_o"] == 0,
        "boot_healthy_banks": boot_ok["healthy_bank_cnt_o"],
        "seu_scrubbed_without_drop": (seu_ok["seu_scrub_cnt_o"] == 2) & (seu_ok["healthy_bank_cnt_o"] == 4),
        "zero_cycle_cme_power_mask": cme_hit["bank_pwr_en_o"],
        "post_cme_linux_quorum_preserved": remapped["linux_full_quorum_o"] == 1,
        "post_cme_slot1_mapped_phys_bank": remapped["mapped_phys_bank_o"],
    }
