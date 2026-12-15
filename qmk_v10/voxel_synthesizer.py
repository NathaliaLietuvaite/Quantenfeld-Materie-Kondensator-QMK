"""
qmk_v10/voxel_synthesizer.py

Executable Python reference matching `rtl/qmk_v10_voxel_synthesizer.sv` (0-LSB DAC parity)
and replacing the former ghost `qmk_v10_voxel_synthesizer` import in `README.md`.
Couples `Q2.30` ODOS interlock verification, `2.00 MiB` `P0`-gated L2 manifold commits,
vacuum-polarization screening (`PHI_CEILING_Q16 = 0x8000`), and 512-pair antipodal phase
conjugation (`north_q16 + south_q16 == 0xFFFF`).

OP02-AST-clean: 0 semicolons, 0 tabs, flat functions (max McCabe CC <= 5).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Sequence, Tuple

from qmk_v10.q2_30_interlock import ONE_Q2_30, Q230Verdict, evaluate_q230_interlock
from qmk_v10.voxel_l2_manifold import QMKVoxelManifold, VOXEL_COUNT

HALF_ARRAY: int = VOXEL_COUNT // 2
RCF_GAMMA_LOCK_Q15: int = 0xFFFE
PHI_CEILING_Q16: int = 0x8000
EPSILON_SQ: float = 2.0 ** -14


@dataclass(frozen=True)
class VoxelDriveFrame:
    """Bit-exact cycle verdict matching `rtl/qmk_v10_voxel_synthesizer.sv` outputs."""

    focal_voxel_idx: int
    l2_rcf_core_q15: int
    clamped_amplitude_q16: int
    dac_north_q16: int
    dac_south_q16: int
    scn_lattice_active: bool
    gan_fet_odos_veto_n: bool
    epoch: int
    state_sha256: str


def compute_screened_potential_q16(rcf_float: float) -> int:
    """Compute vacuum-screened potential in Q8.8 / Q16 units capped at 0x8000 (128.0)."""
    residual = max(0.0, 1.0 - rcf_float)
    phi_val = 1.0 / math.sqrt(residual + EPSILON_SQ)
    scaled = int(round((phi_val / 128.0) * PHI_CEILING_Q16))
    return min(PHI_CEILING_Q16, max(0, scaled))


def phase_rad_to_q16(phase_rad: float) -> int:
    """Map phase angle in radians onto 16-bit unsigned DAC full scale [0, 0xFFFF]."""
    wrapped = phase_rad % (2.0 * math.pi)
    norm = wrapped / (2.0 * math.pi)
    return min(0xFFFF, max(0, int(round(norm * 0xFFFF))))


class VolumetricArrayOrchestrator:
    """Deterministic 1,024-voxel (512 antipodal pair) controller coupled to Q2.30 & L2 manifold."""

    def __init__(self, dim: int = VOXEL_COUNT) -> None:
        if dim != VOXEL_COUNT:
            raise ValueError(f"Expected dim={VOXEL_COUNT}, got {dim}")
        self.dim = dim
        self.manifold = QMKVoxelManifold()
        self.phase_bank_north: List[int] = [0] * HALF_ARRAY
        self.phase_bank_south: List[int] = [0] * HALF_ARRAY
        self.link_active: bool = False
        self._l_anchor: List[float] = [1.0 / math.sqrt(64.0)] * 64
        self._g3_axis: List[float] = [
            1.0 / math.sqrt(64.0) if idx % 2 == 0 else -1.0 / math.sqrt(64.0)
            for idx in range(64)
        ]

    def start_qmk_link(self) -> bool:
        """Arm deterministic L2-to-voxel control link."""
        self.link_active = True
        return self.link_active

    def _veto_frame(self, pair_idx: int) -> VoxelDriveFrame:
        """Return fail-closed ODOS cutoff frame (`gan_fet_odos_veto_n = False`)."""
        return VoxelDriveFrame(
            focal_voxel_idx=pair_idx,
            l2_rcf_core_q15=0,
            clamped_amplitude_q16=0,
            dac_north_q16=0,
            dac_south_q16=0,
            scn_lattice_active=False,
            gan_fet_odos_veto_n=False,
            epoch=self.manifold.epoch,
            state_sha256=self.manifold.state_sha256,
        )

    def drive_antipodal_pair(
        self,
        state_vec64: Sequence[float],
        focal_voxel_idx: int,
        target_phase_rad: float,
        cmb_160ghz_lock: bool = True,
    ) -> Tuple[Q230Verdict, VoxelDriveFrame]:
        """Evaluate Q2.30 Tier-2 Core-Lock gate and drive antipodal DAC pair if coherent."""
        pair_idx = focal_voxel_idx % HALF_ARRAY
        verdict = evaluate_q230_interlock(
            state_vec64, self._l_anchor, self._g3_axis, tier_mode=2
        )
        rcf_float = verdict.rcf_raw_q / float(ONE_Q2_30)
        rcf_q15 = min(0xFFFF, max(0, int(round(rcf_float * 0xFFFF))))
        coherent = (
            self.link_active
            and cmb_160ghz_lock
            and verdict.gate_pass
            and (rcf_q15 >= RCF_GAMMA_LOCK_Q15)
        )
        if not coherent:
            return verdict, self._veto_frame(pair_idx)

        amp_q16 = compute_screened_potential_q16(rcf_float)
        north_q16 = phase_rad_to_q16(target_phase_rad)
        south_q16 = 0xFFFF - north_q16
        self.phase_bank_north[pair_idx] = north_q16
        self.phase_bank_south[pair_idx] = south_q16

        payload: Dict[str, int] = {
            "pair": pair_idx,
            "north_q16": north_q16,
            "south_q16": south_q16,
            "amp_q16": amp_q16,
        }
        ok, _ = self.manifold.commit_p0("P0", f"pair_{pair_idx}", payload)
        if not ok:
            return verdict, self._veto_frame(pair_idx)

        frame = VoxelDriveFrame(
            focal_voxel_idx=pair_idx,
            l2_rcf_core_q15=rcf_q15,
            clamped_amplitude_q16=amp_q16,
            dac_north_q16=north_q16,
            dac_south_q16=south_q16,
            scn_lattice_active=True,
            gan_fet_odos_veto_n=True,
            epoch=self.manifold.epoch,
            state_sha256=self.manifold.state_sha256,
        )
        return verdict, frame
