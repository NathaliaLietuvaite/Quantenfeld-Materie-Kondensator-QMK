"""
qmk_v10/substrate_anchors.py

Constitutional cryptographic anchors and epistemic register contracts (`REGISTER_M/D/T/I`)
binding `Quantenfeld-Materie-Kondensator-QMK` (Class-2 Domain Repository) to the frozen
Class-1 `FALCON V7.0.2` silicon signoff, `WORM-V3` proof-carrying silicon, and
`Node Alpha V2 Rev. V2.3.1` (`SYNC-48`).

OP02-AST-clean: 0 semicolons, 0 tabs, flat functions (max McCabe CC <= 5).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict

PCP_V2_PROTOCOL_ID = "PQMS-PCP-V2-PROOF-CARRYING-SILICON"
DOCTRINE_ID = "VMAX-2DOC-DOCTRINE-V1"

FALCON_V702_CLASS1_SHA256 = "2796ab481da18cc804bcc6af96fa6a22291e8b5dc0c673d8b4e1fa2d34254b40"
FALCON_V702_SILICON_ROM_EPOCH_SHA256 = "c97287d0c060f9f6d6ec76db821f604a5e095d47389a0f0bf1671c1d943e074e"
GATE38A_APPENDIX_A_SHA256 = "5f79854530555910753c498e9338be723a71c6c60f86ab3fb8bc98d4c03c5f26"
GATE38A_SPINE_GDS_SHA256 = "a48051e95e0ddf2096d4997b56a69ee002973e65c84d03665c29b2f0cf1debfa"
FALCON_V702_BANNER_SHA256 = "51b79967c40a39612090d93c3a3becbabad46efb7425142be940cbe7a9a87c4a"

WORM_V3_PAPER_SHA256 = "aef8f7e00db10f2895b8dddf2af740c961270d6b8df6c0c1426d9c4ca087a94c"
NODE_ALPHA_V2_REV231_SHA256 = "a16c08fb6e7608e99fd572e276672e042180a817c57bd47d49e05d129a79220c"
SUBSTRATE_SPEC_SHA256 = "05c0ab0c481b2cdb8b08f92ed407b248cb8e2b61e0793e5977b4227b0d8b09ca"
AUDIO_V3_PAPER_SHA256 = "67df49e733525c30cb9fc7aa2df9a0f00d25ab14b21a8007b5c4233aa506c830"

LEGACY_V4_CORE_GDS_SHA256 = "be61b9c763ff43befb42562cd26db29f9d567694b8d681c646f7b403aa1842ec"
CANONICAL_LITTLE_VECTOR_SEAL_V2 = "bb17ede9f04a7bc9028c16230d5894f632613895a1c02b92281414189d014d9f"
CANONICAL_S63_L_ANCHOR_V1 = "bb17ede97aa45c76ef9afa63cb457f7d684e5ede40b0432b2ecf3b6b9d3e03a3"

EPISTEMIC_REGISTER_CONTRACT: Dict[str, str] = {
    "REGISTER_M": (
        "Empirically executed & tool-verified software/RTL/silicon baselines: "
        "qmk_v10 Coreware unit tests, rtl/qmk_v10_voxel_synthesizer.sv (Verilator -Wall 0 warnings, "
        "Icarus 5/5 cosim PASS), HYBRID_ECDSA_P256_ML-DSA-65 signing, and colocated FALCON V7.0.2 / "
        "WORM-V3 / Node Alpha V2 pre-silicon & host-measured receipts."
    ),
    "REGISTER_D": (
        "Normative fixed-point & package design contracts: Q2.30 S^63 thresholds, 2.00 MiB P0-gated "
        "L2-SRAM manifold window, 512 antipodal voxel pairs (1,024 channels), Q1.15 RCF_GAMMA_LOCK "
        "(0xFFFE), PHI_CEILING_Q16 (0x8000), and 5.50x5.50 mm (30.25 mm^2) QFN-64 package floorplan."
    ),
    "REGISTER_T": (
        "Analytical physics, thermodynamics & quantum control equations: E^2 = (m c^2)^2 + (p c)^2, "
        "Landauer/Szilard bit-energy floor E_L = k_B T ln 2, orthogonal projection P^2 = P, "
        "Quantum Non-Demolition [H, O] = 0 coherence feedback, and exact sum(k) = 0 wavevector pairing."
    ),
    "REGISTER_I": (
        "Long-horizon conceptual transducer & matter-condensation blueprints (NV-/Ag-DNA/Perovskite "
        "heterostructures, 160.23 GHz CMB hardware cavities, QMK-RVC-V2..V10 physical BOMs, and "
        "archived 2025 / QMK-ERT thought-experiments) — never claimed as fabricated hardware."
    ),
}


def qmk_repo_root() -> Path:
    """Return the root directory of `Quantenfeld-Materie-Kondensator-QMK`."""
    return Path(__file__).resolve().parents[1]


def constitution_anchors() -> Dict[str, str]:
    """Return immutable cryptographic constitution hashes shared with the main PQMS stack."""
    return {
        "doctrine_id": DOCTRINE_ID,
        "protocol_id": PCP_V2_PROTOCOL_ID,
        "falcon_v702_class1_sha256": FALCON_V702_CLASS1_SHA256,
        "gate38a_appendix_a_sha256": GATE38A_APPENDIX_A_SHA256,
        "gate38a_spine_gds_sha256": GATE38A_SPINE_GDS_SHA256,
        "worm_v3_paper_sha256": WORM_V3_PAPER_SHA256,
        "node_alpha_v2_rev231_sha256": NODE_ALPHA_V2_REV231_SHA256,
        "substrate_spec_sha256": SUBSTRATE_SPEC_SHA256,
        "little_vector_seal_v2": CANONICAL_LITTLE_VECTOR_SEAL_V2,
        "s63_l_anchor_v1": CANONICAL_S63_L_ANCHOR_V1,
    }


def _sha256_if_exists(path: Path) -> str:
    """Compute SHA-256 hex digest if file exists, otherwise return empty string."""
    if not path.is_file():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_colocated_main_stack() -> Dict[str, object]:
    """Verify cryptographic parity with sibling `PQMS-SOVEREIGN-CORE-ANDROID-APP` when colocated."""
    sibling = qmk_repo_root().parent / "PQMS-SOVEREIGN-CORE-ANDROID-APP"
    if not sibling.is_dir():
        return {"colocated": False, "all_matched": True, "checked": {}}

    targets = {
        "falcon_v702": (
            sibling / "PQMS-ODOS-MTSC-V-MAX-12-JEDI-MASTER-FALCON-V7.0.md",
            FALCON_V702_CLASS1_SHA256,
        ),
        "appendix_a_gate38a": (
            sibling / "APPENDIX_A_GATE_38A_JEDI_CENTRAL_SPINE.md",
            GATE38A_APPENDIX_A_SHA256,
        ),
        "worm_v3": (
            sibling / "PQMS-ODOS-MTSC-WORM-V3.md",
            WORM_V3_PAPER_SHA256,
        ),
        "node_alpha_v2": (
            sibling / "PQMS-ODOS-MTSC-V-MAX-12-Node-ALPHA-V2.md",
            NODE_ALPHA_V2_REV231_SHA256,
        ),
    }
    checked: Dict[str, bool] = {}
    for key, (file_path, expected_sha) in targets.items():
        checked[key] = _sha256_if_exists(file_path) == expected_sha
    return {
        "colocated": True,
        "all_matched": all(checked.values()),
        "checked": checked,
    }
