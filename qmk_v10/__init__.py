"""
qmk_v10/__init__.py

QMK-RVC-V10 Executable Coreware Bridge anchored to frozen Class-1 `FALCON V7.0.2`
(`2796ab48...`), `WORM-V3` (`aef8f7e0...`), and `Node Alpha V2 Rev. V2.3.1` (`a16c08fb...`).

OP02-AST-clean: 0 semicolons, 0 tabs.
"""

from qmk_v10.q2_30_interlock import Q230Verdict, evaluate_q230_interlock
from qmk_v10.substrate_anchors import (
    EPISTEMIC_REGISTER_CONTRACT,
    FALCON_V702_CLASS1_SHA256,
    NODE_ALPHA_V2_REV231_SHA256,
    WORM_V3_PAPER_SHA256,
    constitution_anchors,
    verify_colocated_main_stack,
)
from qmk_v10.voxel_l2_manifold import (
    MAX_L2_ENCLAVE_BYTES,
    QMKHybridSigner,
    QMKVoxelManifold,
    VOXEL_COUNT,
    VoxelMirrorNode,
    build_antipodal_voxel_k_vectors,
    compute_net_recoil_norm,
)
from qmk_v10.voxel_synthesizer import (
    VoxelDriveFrame,
    VolumetricArrayOrchestrator,
)

__version__ = "10.2.0"

__all__ = [
    "EPISTEMIC_REGISTER_CONTRACT",
    "FALCON_V702_CLASS1_SHA256",
    "MAX_L2_ENCLAVE_BYTES",
    "NODE_ALPHA_V2_REV231_SHA256",
    "Q230Verdict",
    "QMKHybridSigner",
    "QMKVoxelManifold",
    "VOXEL_COUNT",
    "VolumetricArrayOrchestrator",
    "VoxelDriveFrame",
    "VoxelMirrorNode",
    "WORM_V3_PAPER_SHA256",
    "build_antipodal_voxel_k_vectors",
    "compute_net_recoil_norm",
    "constitution_anchors",
    "evaluate_q230_interlock",
    "verify_colocated_main_stack",
]
