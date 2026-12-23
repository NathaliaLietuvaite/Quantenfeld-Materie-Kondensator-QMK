"""
qmk_v10/tests/test_qmk_v10_coreware.py

Executable verification suite for QMK-RVC-V10 Coreware Bridge anchored to
frozen Class-1 `FALCON V7.0.2` (`2796ab48...`), `WORM-V3` (`aef8f7e0...`),
and `Node Alpha V2 Rev. V2.3.1` (`a16c08fb...`).

OP02-AST-clean: 0 semicolons, 0 tabs, flat functions (max McCabe CC <= 5).
"""

from __future__ import annotations

import math
import unittest

from qmk_v10.check_qmk_receipts import (
    audit_all_qmk_python,
    verify_bridge_ledger,
    verify_rtl_toolchain,
)
from qmk_v10.q2_30_interlock import evaluate_q230_interlock
from qmk_v10.substrate_anchors import (
    EPISTEMIC_REGISTER_CONTRACT,
    FALCON_V702_CLASS1_SHA256,
    constitution_anchors,
    qmk_repo_root,
    verify_colocated_main_stack,
)
from qmk_v10.voxel_l2_manifold import (
    MAX_L2_ENCLAVE_BYTES,
    QMKVoxelManifold,
    VOXEL_COUNT,
    VoxelMirrorNode,
)
from qmk_v10.voxel_synthesizer import PHI_CEILING_Q16, VolumetricArrayOrchestrator


class TestQmkV10Coreware(unittest.TestCase):
    """Comprehensive REGISTER_M verification suite for QMK Coreware & SystemVerilog RTL."""

    def _basis_vectors(self):
        """Return canonical orthonormal |L> and G3 test vectors on S^63."""
        inv_s = 1.0 / math.sqrt(64.0)
        l_vec = [inv_s] * 64
        g3_vec = [inv_s if idx % 2 == 0 else -inv_s for idx in range(64)]
        return l_vec, g3_vec

    def test_01_q230_interlock_canonical_pass_and_g3_veto(self) -> None:
        l_vec, g3_vec = self._basis_vectors()
        v_pass = evaluate_q230_interlock(l_vec, l_vec, g3_vec, tier_mode=0)
        self.assertTrue(v_pass.gate_pass)
        self.assertFalse(v_pass.veto_pin)
        v_veto = evaluate_q230_interlock(g3_vec, l_vec, g3_vec, tier_mode=0)
        self.assertFalse(v_veto.gate_pass)
        self.assertTrue(v_veto.veto_pin)

    def test_02_antipodal_recoil_cancellation_1024_voxels(self) -> None:
        manifold = QMKVoxelManifold()
        self.assertEqual(len(manifold.k_vectors), VOXEL_COUNT)
        self.assertLess(manifold.recoil_norm, 1e-12)

    def test_03_p0_single_writer_and_2mib_ceiling(self) -> None:
        manifold = QMKVoxelManifold()
        ok_p2, msg = manifold.commit_p0("P2", "phase_shift", 0.1)
        self.assertFalse(ok_p2)
        self.assertEqual(msg, "P0_WRITE_PRIVILEGE_REQUIRED")
        ok_big, msg_big = manifold.commit_p0("P0", "oversized", "X" * (MAX_L2_ENCLAVE_BYTES + 16))
        self.assertFalse(ok_big)
        self.assertEqual(msg_big, "L2_ENCLAVE_2MIB_EXCEEDED")
        ok_p0, sha = manifold.commit_p0("P0", "phase_shift", 0.0)
        self.assertTrue(ok_p0)
        self.assertEqual(len(sha), 64)

    def test_04_stale_epoch_veto_and_autonomous_resync(self) -> None:
        manifold = QMKVoxelManifold()
        node = VoxelMirrorNode("QMK-VOXEL-NODE-07")
        node.sync_from(manifold.epoch, manifold.state_sha256)
        self.assertTrue(node.check_coherence(manifold.epoch, manifold.state_sha256).coherent)

        manifold.commit_p0("P0", "gstar_epoch_update", 1)
        stale = node.check_coherence(manifold.epoch, manifold.state_sha256)
        self.assertFalse(stale.coherent)
        self.assertEqual(stale.status, "STALE_EPOCH_VETO")

        node.sync_from(manifold.epoch, manifold.state_sha256)
        self.assertTrue(node.check_coherence(manifold.epoch, manifold.state_sha256).coherent)

    def test_05_hybrid_pq_or_ecdsa_provenance_verified(self) -> None:
        manifold = QMKVoxelManifold()
        valid_modes = ("HYBRID_ECDSA_P256_ML-DSA-65", "CLASSICAL_ECDSA_P256_ONLY")
        self.assertIn(manifold.signer.signature_mode, valid_modes)
        self.assertTrue(manifold.signer.sign_and_verify(b"QMK-V10-EPOCH"))

    def test_06_tier3_glitch_trap_fail_closed(self) -> None:
        l_vec, g3_vec = self._basis_vectors()
        v_t3 = evaluate_q230_interlock(l_vec, l_vec, g3_vec, tier_mode=3)
        self.assertTrue(v_t3.mode_fault)
        self.assertFalse(v_t3.gate_pass)
        self.assertTrue(v_t3.veto_pin)

    def test_07_volumetric_orchestrator_pass_and_odos_cutoff(self) -> None:
        l_vec, g3_vec = self._basis_vectors()
        orch = VolumetricArrayOrchestrator(dim=1024)
        self.assertTrue(orch.start_qmk_link())

        verdict_ok, frame_ok = orch.drive_antipodal_pair(l_vec, 137, math.pi / 3.0, True)
        self.assertTrue(verdict_ok.gate_pass)
        self.assertTrue(frame_ok.scn_lattice_active)
        self.assertTrue(frame_ok.gan_fet_odos_veto_n)
        self.assertEqual(frame_ok.clamped_amplitude_q16, PHI_CEILING_Q16)
        self.assertEqual(frame_ok.dac_north_q16 + frame_ok.dac_south_q16, 0xFFFF)

        verdict_bad, frame_bad = orch.drive_antipodal_pair(g3_vec, 137, math.pi / 3.0, True)
        self.assertFalse(verdict_bad.gate_pass)
        self.assertFalse(frame_bad.scn_lattice_active)
        self.assertFalse(frame_bad.gan_fet_odos_veto_n)
        self.assertEqual(frame_bad.clamped_amplitude_q16, 0)

    def test_08_falcon_v702_constitutional_anchors_and_colocation(self) -> None:
        anchors = constitution_anchors()
        self.assertEqual(anchors["falcon_v702_class1_sha256"], FALCON_V702_CLASS1_SHA256)
        self.assertEqual(set(EPISTEMIC_REGISTER_CONTRACT.keys()), {"REGISTER_M", "REGISTER_D", "REGISTER_T", "REGISTER_I"})
        ledger_audit = verify_bridge_ledger(qmk_repo_root())
        self.assertTrue(ledger_audit["falcon_v702_ledger_match"])
        coloc = verify_colocated_main_stack()
        self.assertTrue(coloc["all_matched"])

    def test_09_systemverilog_rtl_lint_and_cosim(self) -> None:
        rtl_res = verify_rtl_toolchain(qmk_repo_root())
        self.assertTrue(rtl_res["passed"])
        self.assertEqual(len(str(rtl_res["rtl_sha256"])), 64)

    def test_10_strict_op02_ast_hygiene(self) -> None:
        op02_res = audit_all_qmk_python(qmk_repo_root())
        self.assertTrue(op02_res["all_op02_clean"], msg=str(op02_res))


if __name__ == "__main__":
    unittest.main()
