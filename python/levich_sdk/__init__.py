# Copyright 2026 Coffenova Research Group (https://coffenova.com)
# SPDX-License-Identifier: Apache-2.0
"""
`levich_sdk` — Public Thin Python Orchestration Client for LEVICH.

Contains ZERO solver physics and ZERO parameter weights. Provides:
  - `builder`: Type-safe, unit-checked `.lev` input generation (compact & expert modes)
               and `.xyz` / ASE-compatible geometry serialization.
  - `runner`:  Thin subprocess wrapper around `levich check` / `levich run` / `--hostid` /
               `--verify-install`, `.out` polarization table parser, and Slurm job generator.
  - `verifier`: Detached `.levsig` RFC 8785 JCS & `.out` `LEVICH-ATTEST-v1` metadata parser
                and offline `levich verify` wrapper.
"""

from .builder import (
    AttestConfig,
    CompactLevSpec,
    EdlConfig,
    ElectronicConfig,
    ExpertLevSpec,
    KineticsConfig,
    LatticeBox,
    LevBuilder,
    PotentialSweepSpec,
    ProtonConfig,
    ReservoirConfig,
    TransferAtoms,
    VALID_BASES,
    VALID_ISOTOPES,
    VALID_TASKS,
    VALID_THEORIES,
    write_xyz,
)
from .runner import (
    CheckResult,
    LevichRunner,
    PhiPointRecord,
    RunSummary,
    SlurmConfig,
    discover_levich_binary,
    generate_slurm_script,
    parse_out_table,
)
from .verifier import (
    LevichVerifier,
    LevsigMetadata,
    OutProvenanceFooter,
    VerifyResult,
    compute_out_body_sha256,
    parse_levsig_file,
    parse_levsig_json,
    parse_out_provenance,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "AttestConfig",
    "CheckResult",
    "CompactLevSpec",
    "EdlConfig",
    "ElectronicConfig",
    "ExpertLevSpec",
    "KineticsConfig",
    "LatticeBox",
    "LevBuilder",
    "LevichRunner",
    "LevichVerifier",
    "LevsigMetadata",
    "OutProvenanceFooter",
    "PhiPointRecord",
    "PotentialSweepSpec",
    "ProtonConfig",
    "ReservoirConfig",
    "RunSummary",
    "SlurmConfig",
    "TransferAtoms",
    "VALID_BASES",
    "VALID_ISOTOPES",
    "VALID_TASKS",
    "VALID_THEORIES",
    "VerifyResult",
    "compute_out_body_sha256",
    "discover_levich_binary",
    "generate_slurm_script",
    "parse_levsig_file",
    "parse_levsig_json",
    "parse_out_provenance",
    "parse_out_table",
    "write_xyz",
]
