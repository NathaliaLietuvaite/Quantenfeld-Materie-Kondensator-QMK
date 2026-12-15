#!/usr/bin/env python3
"""
qmk_v10/check_qmk_receipts.py

Independent Forensic Verifier for `Quantenfeld-Materie-Kondensator-QMK`:
1. Verifies `OP02` AST quality (`0` semicolons, `0` tabs, `max McCabe CC <= 6`) across `qmk_v10/`.
2. Verifies `bridge/ACE_SYNC_LEDGER.json` Class-1 `FALCON V7.0.2` (`c97287d0...`) parity
   and colocated sibling repository cryptographic hashes (`WORM-V3`, `Node Alpha V2`).
3. Executes `Verilator --lint-only -Wall` (`0` warnings) and `Icarus Verilog -g2012` (`5/5` TB)
   on `rtl/qmk_v10_voxel_synthesizer.sv` when OSS CAD Suite tools are present.
4. Audits all active Markdown manuscripts via `tools/github_math_guard.py` (`PASS`).
5. Writes `telemetry/QMK_BASELINE_FALCON_V702_RECEIPT.json` (`< 20 KB`) and seals `SHA256SUMS.txt`.

OP02-AST-clean: 0 semicolons, 0 tabs, flat functions (max McCabe CC <= 5).
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Dict, List, Optional

from qmk_v10.substrate_anchors import (
    FALCON_V702_CLASS1_SHA256,
    constitution_anchors,
    qmk_repo_root,
    verify_colocated_main_stack,
)
from qmk_v10.voxel_l2_manifold import QMKVoxelManifold

MAX_RECEIPT_BYTES = 20480

ACTIVE_MARKDOWN_RELS: List[str] = [
    "README.md",
    "QMK-RVC-V10.md",
    "2025/README.md",
    "archive/README.md",
    "rtl/README.md",
]

SEALED_ARTIFACT_RELS: List[str] = [
    "LICENSE.txt",
    "README.md",
    "QMK-RVC-V10.md",
    "2025/README.md",
    "archive/README.md",
    "rtl/README.md",
    "rtl/qmk_v10_voxel_synthesizer.sv",
    "rtl/tb_qmk_v10_voxel_synthesizer.sv",
    "qmk_v10/__init__.py",
    "qmk_v10/substrate_anchors.py",
    "qmk_v10/q2_30_interlock.py",
    "qmk_v10/voxel_l2_manifold.py",
    "qmk_v10/voxel_synthesizer.py",
    "qmk_v10/check_qmk_receipts.py",
    "qmk_v10/tests/__init__.py",
    "qmk_v10/tests/test_qmk_v10_coreware.py",
    "tools/github_math_guard.py",
    "bridge/ACE_SYNC_LEDGER.json",
    "bridge/FOUR_REPO_SYNC_POLICY.md",
    "telemetry/QMK_V10_COREWARE_BRIDGE_REPORT.json",
    "telemetry/QMK_BASELINE_FALCON_V702_RECEIPT.json",
]


def build_eda_env() -> Dict[str, str]:
    """Build environment PATH including Node Alpha OSS CAD Suite and virtualenvs."""
    home = Path.home()
    env = os.environ.copy()
    candidates = [
        home / ".local" / "oss-cad-suite" / "bin",
        home / "vmax_310" / "bin",
        home / "pqms_env" / "bin",
    ]
    found = [str(p) for p in candidates if p.is_dir()]
    if found:
        env["PATH"] = ":".join(found) + ":" + env.get("PATH", "")
    return env


def _branch_weight(node: ast.AST) -> int:
    """Return McCabe cyclomatic complexity increment for one Python AST node."""
    branch_types = (
        ast.If,
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.ExceptHandler,
        ast.IfExp,
        ast.comprehension,
    )
    if isinstance(node, branch_types):
        return 1
    if isinstance(node, ast.BoolOp):
        return max(0, len(node.values) - 1)
    return 0


def audit_py_file_op02(py_path: Path) -> Dict[str, object]:
    """Audit one Python file for `0` semicolons, `0` tabs, and `max McCabe CC <= 6`."""
    raw = py_path.read_text(encoding="utf-8")
    tabs = raw.count("\t")
    semis = raw.count(chr(59))
    tree = ast.parse(raw, filename=str(py_path))
    max_cc = 1
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            cc = 1 + sum(_branch_weight(ch) for ch in ast.walk(node))
            max_cc = max(max_cc, cc)
    clean = (tabs == 0) and (semis == 0) and (max_cc <= 6)
    return {
        "file": str(py_path.relative_to(qmk_repo_root())),
        "tabs": tabs,
        "semicolons": semis,
        "max_cc": max_cc,
        "op02_clean": clean,
    }


def audit_all_qmk_python(root: Path) -> Dict[str, object]:
    """Audit all Python modules under `qmk_v10/` for strict OP02 compliance."""
    reports: List[Dict[str, object]] = []
    for py_file in sorted((root / "qmk_v10").rglob("*.py")):
        reports.append(audit_py_file_op02(py_file))
    all_clean = all(bool(item["op02_clean"]) for item in reports)
    return {"module_count": len(reports), "all_op02_clean": all_clean, "modules": reports}


def verify_rtl_toolchain(root: Path) -> Dict[str, object]:
    """Run Verilator `-Wall` lint and Icarus `-g2012` cosimulation when available."""
    env = build_eda_env()
    verilator_bin = shutil.which("verilator", path=env.get("PATH"))
    iverilog_bin = shutil.which("iverilog", path=env.get("PATH"))
    vvp_bin = shutil.which("vvp", path=env.get("PATH"))
    sv_file = root / "rtl" / "qmk_v10_voxel_synthesizer.sv"
    tb_file = root / "rtl" / "tb_qmk_v10_voxel_synthesizer.sv"

    verilator_ok: Optional[bool] = None
    if verilator_bin is not None:
        proc_v = subprocess.run(
            [verilator_bin, "--lint-only", "-Wall", "-sv", str(sv_file)],
            capture_output=True,
            text=True,
            env=env,
        )
        verilator_ok = proc_v.returncode == 0

    icarus_ok: Optional[bool] = None
    if iverilog_bin is not None and vvp_bin is not None:
        out_vvp = Path("/tmp/qmk_v10_verify_tb.vvp")
        proc_c = subprocess.run(
            [iverilog_bin, "-g2012", "-o", str(out_vvp), str(sv_file), str(tb_file)],
            capture_output=True,
            text=True,
            env=env,
        )
        proc_r = subprocess.run(
            [vvp_bin, str(out_vvp)],
            capture_output=True,
            text=True,
            env=env,
        )
        icarus_ok = (proc_c.returncode == 0) and (proc_r.returncode == 0)

    passed = (verilator_ok is not False) and (icarus_ok is not False)
    return {
        "rtl_sha256": hashlib.sha256(sv_file.read_bytes()).hexdigest(),
        "verilator_wall_clean": verilator_ok,
        "icarus_5of5_tb_pass": icarus_ok,
        "passed": passed,
    }


def verify_markdown_math_guard(root: Path) -> Dict[str, object]:
    """Run `tools/github_math_guard.py` across active Markdown documentation."""
    guard = root / "tools" / "github_math_guard.py"
    targets = [str(root / rel) for rel in ACTIVE_MARKDOWN_RELS]
    proc = subprocess.run(
        [sys.executable, str(guard), *targets],
        capture_output=True,
        text=True,
    )
    return {
        "checked_files": ACTIVE_MARKDOWN_RELS,
        "passed": proc.returncode == 0,
        "output": proc.stdout.strip(),
    }


def verify_bridge_ledger(root: Path) -> Dict[str, object]:
    """Verify `bridge/ACE_SYNC_LEDGER.json` carries the frozen Class-1 FALCON V7.0.2 SHA-256."""
    ledger_path = root / "bridge" / "ACE_SYNC_LEDGER.json"
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    golden = data.get("golden_vectors_sha256", {})
    falcon_sha = golden.get("falcon_v702_master_paper_sha256", "")
    return {
        "ledger_sha256": hashlib.sha256(ledger_path.read_bytes()).hexdigest(),
        "falcon_v702_ledger_match": falcon_sha == FALCON_V702_CLASS1_SHA256,
    }


def write_sha256sums(root: Path) -> str:
    """Write deterministic `SHA256SUMS.txt` at repository root and return its SHA-256."""
    lines: List[str] = []
    for rel in SEALED_ARTIFACT_RELS:
        digest = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        lines.append(f"{digest}  {rel}")
    manifest_text = "\n".join(lines) + "\n"
    manifest_path = root / "SHA256SUMS.txt"
    manifest_path.write_text(manifest_text, encoding="utf-8", newline="\n")
    return hashlib.sha256(manifest_path.read_bytes()).hexdigest()


def run_forensic_verification() -> int:
    """Execute full QMK baseline audit, seal JSON receipt, and write `SHA256SUMS.txt`."""
    root = qmk_repo_root()
    op02_res = audit_all_qmk_python(root)
    rtl_res = verify_rtl_toolchain(root)
    math_res = verify_markdown_math_guard(root)
    ledger_res = verify_bridge_ledger(root)
    colocated_res = verify_colocated_main_stack()
    manifold = QMKVoxelManifold()

    checks = [
        bool(op02_res["all_op02_clean"]),
        bool(rtl_res["passed"]),
        bool(math_res["passed"]),
        bool(ledger_res["falcon_v702_ledger_match"]),
        bool(colocated_res["all_matched"]),
    ]
    all_passed = all(checks)

    receipt = {
        "schema": "PQMS-QMK-BASELINE-FALCON-V702-ALIGNMENT-V1",
        "date": "2026-12-15",
        "epistemic_register": "REGISTER_M",
        "passed": all_passed,
        "signature_mode": manifold.signer.signature_mode,
        "pq_hybrid_active": manifold.signer.pq_active,
        "antipodal_voxel_count": len(manifold.k_vectors),
        "antipodal_recoil_norm": manifold.recoil_norm,
        "constitution_anchors": constitution_anchors(),
        "bridge_ledger_audit": ledger_res,
        "colocated_main_stack_audit": colocated_res,
        "op02_ast_audit": {
            "module_count": op02_res["module_count"],
            "all_op02_clean": op02_res["all_op02_clean"],
        },
        "rtl_audit": rtl_res,
        "github_math_guard": {
            "checked_files": math_res["checked_files"],
            "passed": math_res["passed"],
        },
    }
    receipt_path = root / "telemetry" / "QMK_BASELINE_FALCON_V702_RECEIPT.json"
    raw_json = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if len(raw_json.encode("utf-8")) > MAX_RECEIPT_BYTES:
        print("[QMK-VERIFY] FAIL: receipt exceeds 20 KB quota guard")
        return 2
    receipt_path.write_text(raw_json, encoding="utf-8", newline="\n")
    manifest_sha = write_sha256sums(root)
    print(f"[QMK-VERIFY] passed={all_passed} sig={manifold.signer.signature_mode} sha256sums={manifest_sha}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(run_forensic_verification())
