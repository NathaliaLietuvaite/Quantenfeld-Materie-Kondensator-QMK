"""
qmk_v10/voxel_l2_manifold.py

QMK-RVC-V10 1,024-Voxel Antipodal Array & Epoch-Versioned 2.00 MiB L2-SRAM Manifold.
Supports live ECDSA P-256 + optional FIPS 204 ML-DSA-65 (liboqs) hybrid signing.

OP02-AST-clean: 0 semicolons, 0 tabs, flat functions (max McCabe CC <= 5).
"""

from __future__ import annotations

import ctypes.util
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, utils

from qmk_v10.substrate_anchors import (
    CANONICAL_LITTLE_VECTOR_SEAL_V2,
    CANONICAL_S63_L_ANCHOR_V1,
    FALCON_V702_CLASS1_SHA256,
)


def _ensure_local_oqs_env() -> bool:
    """Configure OQS_INSTALL_PATH if ~/.local/liboqs is present and return availability."""
    local_prefix = Path.home() / ".local" / "liboqs"
    local_so = local_prefix / "lib" / "liboqs.so"
    if "OQS_INSTALL_PATH" not in os.environ and local_so.is_file():
        os.environ["OQS_INSTALL_PATH"] = str(local_prefix)
    install_dir = os.environ.get("OQS_INSTALL_PATH", "")
    if install_dir and (Path(install_dir) / "lib" / "liboqs.so").is_file():
        return True
    return ctypes.util.find_library("oqs") is not None


def _probe_oqs_runtime() -> Any:
    """Safely load liboqs without triggering auto-clone or SystemExit when absent."""
    if not _ensure_local_oqs_env():
        return None
    try:
        import oqs as oqs_mod
        return oqs_mod
    except (ImportError, RuntimeError, SystemExit):
        return None


_oqs_lib = _probe_oqs_runtime()

MAX_L2_ENCLAVE_BYTES: int = 2 * 1024 * 1024
VOXEL_COUNT: int = 1024


@dataclass(frozen=True)
class VoxelReadStatus:
    """Coherence audit verdict of a local L2 voxel mirror against the authoritative epoch."""

    coherent: bool
    status: str
    local_epoch: int
    authoritative_epoch: int


def build_antipodal_voxel_k_vectors(
    n_voxels: int = VOXEL_COUNT,
) -> List[Tuple[float, float, float]]:
    """Construct n_voxels paired antipodally (+k, -k) so net recoil sum(k) == (0, 0, 0)."""
    half = n_voxels // 2
    vecs: List[Tuple[float, float, float]] = []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    denom = float(max(1, half - 1))
    for idx in range(half):
        y_coord = 1.0 - (idx / denom) * 2.0
        radius = math.sqrt(max(0.0, 1.0 - y_coord * y_coord))
        theta = golden * idx
        kx, ky, kz = math.cos(theta) * radius, y_coord, math.sin(theta) * radius
        vecs.append((kx, ky, kz))
        vecs.append((-kx, -ky, -kz))
    return vecs


def compute_net_recoil_norm(k_vectors: List[Tuple[float, float, float]]) -> float:
    """Return Euclidean norm ||sum(k)|| across all voxel wavevectors."""
    sx, sy, sz = 0.0, 0.0, 0.0
    for vx, vy, vz in k_vectors:
        sx += vx
        sy += vy
        sz += vz
    return math.sqrt(sx * sx + sy * sy + sz * sz)


class QMKHybridSigner:
    """ECDSA P-256 signer with automatic FIPS 204 ML-DSA-65 hybrid upgrade when liboqs is present."""

    def __init__(self) -> None:
        self._sk = ec.generate_private_key(ec.SECP256R1(), default_backend())
        self._pk = self._sk.public_key()
        self.pq_active: bool = False
        self._oqs: Any = None
        self._pq_pk: Optional[bytes] = None
        self._try_init_pq()

    def _try_init_pq(self) -> None:
        """Initialize ML-DSA-65 keypair when liboqs runtime is installed."""
        if _oqs_lib is None:
            return
        try:
            sig = _oqs_lib.Signature("ML-DSA-65")
            self._pq_pk = sig.generate_keypair()
            self._oqs = sig
            self.pq_active = True
        except Exception:
            self.pq_active = False

    @property
    def signature_mode(self) -> str:
        """Return active cryptographic provenance mode string."""
        if self.pq_active:
            return "HYBRID_ECDSA_P256_ML-DSA-65"
        return "CLASSICAL_ECDSA_P256_ONLY"

    def _verify_pq_layer(self, payload: bytes) -> bool:
        """Sign and verify payload under FIPS 204 ML-DSA-65 when active."""
        if not self.pq_active:
            return True
        pq_sig = self._oqs.sign(payload)
        verifier = _oqs_lib.Signature("ML-DSA-65")
        return bool(verifier.verify(payload, pq_sig, self._pq_pk))

    def sign_and_verify(self, payload: bytes) -> bool:
        """Sign and verify state commit under ECDSA P-256 plus optional ML-DSA-65."""
        digest = hashlib.sha256(payload).digest()
        ec_sig = self._sk.sign(digest, ec.ECDSA(utils.Prehashed(hashes.SHA256())))
        self._pk.verify(ec_sig, digest, ec.ECDSA(utils.Prehashed(hashes.SHA256())))
        return self._verify_pq_layer(payload)


class VoxelMirrorNode:
    """Read-only edge/tile mirror guarding against stale L2-SRAM epoch reads."""

    def __init__(self, node_id: str) -> None:
        self.node_id = node_id
        self.local_epoch: int = 0
        self.local_sha256: str = ""

    def sync_from(self, epoch: int, state_sha256: str) -> None:
        """Synchronize mirror to authoritative manifold epoch and SHA-256."""
        self.local_epoch = epoch
        self.local_sha256 = state_sha256

    def check_coherence(self, auth_epoch: int, auth_sha256: str) -> VoxelReadStatus:
        """Enforce fail-closed STALE_EPOCH_VETO if epoch or digest diverges."""
        epoch_match = self.local_epoch == auth_epoch
        sha_match = self.local_sha256 == auth_sha256
        if not (epoch_match and sha_match):
            return VoxelReadStatus(False, "STALE_EPOCH_VETO", self.local_epoch, auth_epoch)
        return VoxelReadStatus(True, "LOCAL_L2_COHERENT_PASS", self.local_epoch, auth_epoch)


class QMKVoxelManifold:
    """Authoritative P0-gated 2.00 MiB L2-SRAM manifold for 1,024 QMK-V10 voxels."""

    def __init__(
        self,
        genesis_anchor: str = CANONICAL_S63_L_ANCHOR_V1,
        falcon_class1_anchor: str = FALCON_V702_CLASS1_SHA256,
    ) -> None:
        self.epoch: int = 1
        self.k_vectors = build_antipodal_voxel_k_vectors(VOXEL_COUNT)
        self.recoil_norm = compute_net_recoil_norm(self.k_vectors)
        self._state: Dict[str, Any] = {
            "genesis_anchor": genesis_anchor,
            "little_vector_seal_v2": CANONICAL_LITTLE_VECTOR_SEAL_V2,
            "falcon_v702_class1_sha256": falcon_class1_anchor,
            "voxel_count": len(self.k_vectors),
            "recoil_norm": self.recoil_norm,
        }
        self.signer = QMKHybridSigner()
        self.state_sha256 = self._recompute_sha()

    def _serialize(self, epoch_val: int, state_obj: Dict[str, Any]) -> bytes:
        """Deterministic canonical JSON serialization without whitespace."""
        payload = {"epoch": epoch_val, "state": state_obj}
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def _recompute_sha(self) -> str:
        """Compute SHA-256 digest of current epoch and state dictionary."""
        return hashlib.sha256(self._serialize(self.epoch, self._state)).hexdigest()

    def commit_p0(self, caller_tier: str, key: str, value: Any) -> Tuple[bool, str]:
        """Commit P0-authorized update within the 2.00 MiB L2 enclave ceiling."""
        if caller_tier != "P0":
            return False, "P0_WRITE_PRIVILEGE_REQUIRED"
        cand = dict(self._state)
        cand[key] = value
        raw = self._serialize(self.epoch + 1, cand)
        if len(raw) > MAX_L2_ENCLAVE_BYTES:
            return False, "L2_ENCLAVE_2MIB_EXCEEDED"
        if not self.signer.sign_and_verify(raw):
            return False, "SIGNATURE_VERIFICATION_FAILED"
        self._state = cand
        self.epoch += 1
        self.state_sha256 = hashlib.sha256(raw).hexdigest()
        return True, self.state_sha256
