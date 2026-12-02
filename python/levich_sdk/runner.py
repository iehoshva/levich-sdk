# Copyright 2026 Coffenova Research Group (https://coffenova.com)
# SPDX-License-Identifier: Apache-2.0
"""
Thin execution orchestrator wrapping the `levich` CLI (`check`, `run`, `--hostid`,
`--verify-install`), `.out` polarization table parsing, and Slurm job script generation.

Contains ZERO solver physics.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Union

EDITION_BINARIES = (
    "levich",
    "levich-enterprise",
    "levich-sovereign",
    "levich-common",
    "levich-academic",
)


def discover_levich_binary(
    preferred_edition: Optional[str] = None,
    search_Hint: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Locate an installed or locally built `levich-*` executable.
    Checks `LEVICH_BIN`, explicit search directory, monorepo `target/release/`, and `PATH`.
    """
    env_bin = os.environ.get("LEVICH_BIN")
    if env_bin:
        p = Path(env_bin)
        if p.is_file() and os.access(p, os.X_OK):
            return p.resolve()

    names: List[str] = []
    if preferred_edition:
        ed = preferred_edition.removeprefix("levich-")
        names.append(f"levich-{ed}")
    for b in EDITION_BINARIES:
        if b not in names:
            names.append(b)

    repo_root = Path(__file__).resolve().parents[3]
    candidate_dirs: List[Path] = []
    if search_Hint is not None:
        candidate_dirs.append(Path(search_Hint))
    candidate_dirs.extend(
        [
            repo_root / "target" / "release",
            repo_root / "target" / "debug",
        ]
    )

    for d in candidate_dirs:
        for name in names:
            cand = d / name
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand.resolve()

    for name in names:
        found = shutil.which(name)
        if found:
            return Path(found).resolve()

    raise FileNotFoundError(
        "Could not find any `levich` binary (`levich-academic`, `levich-common`, "
        "`levich-enterprise`, `levich-sovereign`). Set LEVICH_BIN or pass binary_path."
    )


@dataclass(frozen=True)
class CheckResult:
    """Structured result of `levich check <file.lev>`."""

    passed: bool
    has_warnings: bool
    returncode: int
    stdout: str
    stderr: str
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class PhiPointRecord:
    """Parsed observable row from a converged `.out` polarization sweep."""

    potential_v: float
    omega_ha: float
    sigma_uc_cm2: float
    c_diff_uf_cm2: float
    xi_ad: float
    kappa_tot: float
    k_red_s: float
    j_ma_cm2: float
    tafel_mv_dec: float
    alpha: float
    kie_hd: float
    route: str


@dataclass(frozen=True)
class RunSummary:
    """Result of executing `levich run <file.lev>`."""

    succeeded: bool
    returncode: int
    out_path: Path
    checkpoint_path: Optional[Path]
    sig_path: Optional[Path]
    points: List[PhiPointRecord]
    stdout: str
    stderr: str


@dataclass(frozen=True)
class SlurmConfig:
    """Slurm batch job parameters for HPC / workstation execution."""

    job_name: str
    lev_file: str
    nodes: int = 1
    ntasks_per_node: int = 1
    cpus_per_task: int = 8
    gpus_per_node: int = 0
    partition: str = "compute"
    walltime: str = "02:00:00"
    mem_gb: int = 8
    edition_binary: str = "levich-enterprise"
    out_file: Optional[str] = None
    checkpoint_file: Optional[str] = None
    sig_file: Optional[str] = None
    license_file: Optional[str] = None
    account: Optional[str] = None
    modules: Sequence[str] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.nodes < 1 or self.ntasks_per_node < 1 or self.cpus_per_task < 1:
            raise ValueError("Slurm node/task/cpu counts must be >= 1")
        if self.gpus_per_node < 0 or self.mem_gb < 1:
            raise ValueError("Invalid GPU or memory specification")
        if self.edition_binary == "levich-academic" and self.nodes > 4:
            raise ValueError(
                f"levich-academic is hard-capped at max_nodes <= 4 (requested {self.nodes})"
            )


def parse_out_table(out_text: str) -> List[PhiPointRecord]:
    """Parse polarization sweep rows from a LEVICH `.out` report."""
    records: List[PhiPointRecord] = []
    in_table = False
    for raw_line in out_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if (line.startswith("V_RHE") or line.startswith("V_SHE")) and "Omega(Ha)" in line:
            in_table = True
            continue
        if in_table:
            if line.startswith("---"):
                break
            parts = line.split()
            if len(parts) >= 12:
                try:
                    records.append(
                        PhiPointRecord(
                            potential_v=float(parts[0]),
                            omega_ha=float(parts[1]),
                            sigma_uc_cm2=float(parts[2]),
                            c_diff_uf_cm2=float(parts[3]),
                            xi_ad=float(parts[4]),
                            kappa_tot=float(parts[5]),
                            k_red_s=float(parts[6]),
                            j_ma_cm2=float(parts[7]),
                            tafel_mv_dec=float(parts[8]),
                            alpha=float(parts[9]),
                            kie_hd=float(parts[10]),
                            route=parts[11],
                        )
                    )
                except ValueError:
                    continue
    return records


def generate_slurm_script(cfg: SlurmConfig) -> str:
    """Generate a reproducible Slurm `sbatch` submission script for LEVICH."""
    stem = Path(cfg.lev_file).stem
    out_f = cfg.out_file or f"{stem}.out"
    chk_f = cfg.checkpoint_file or f"{stem}.levchk"
    sig_f = cfg.sig_file or f"{stem}.levsig"

    lines = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name={cfg.job_name}",
        f"#SBATCH --partition={cfg.partition}",
        f"#SBATCH --nodes={cfg.nodes}",
        f"#SBATCH --ntasks-per-node={cfg.ntasks_per_node}",
        f"#SBATCH --cpus-per-task={cfg.cpus_per_task}",
        f"#SBATCH --mem={cfg.mem_gb}G",
        f"#SBATCH --time={cfg.walltime}",
        f"#SBATCH --output={cfg.job_name}.%j.slurm.log",
    ]
    if cfg.gpus_per_node > 0:
        lines.append(f"#SBATCH --gpus-per-node={cfg.gpus_per_node}")
    if cfg.account:
        lines.append(f"#SBATCH --account={cfg.account}")

    lines.extend(
        [
            "",
            "set -euo pipefail",
            f"export OMP_NUM_THREADS={cfg.cpus_per_task}",
        ]
    )
    for mod in cfg.modules:
        lines.append(f"module load {mod}")

    cmd_parts = [
        "srun",
        cfg.edition_binary,
        "run",
        cfg.lev_file,
        "--out",
        out_f,
        "--checkpoint",
        chk_f,
        "--sig",
        sig_f,
        "--nodes",
        str(cfg.nodes),
    ]
    if cfg.license_file:
        cmd_parts.extend(["--license", cfg.license_file])

    lines.append("")
    lines.append(" \\\n  ".join(cmd_parts))
    lines.append("")
    return "\n".join(lines)


class LevichRunner:
    """Thin Python client driving local `levich` CLI subcommands."""

    def __init__(
        self,
        binary_path: Optional[Union[str, Path]] = None,
        preferred_edition: Optional[str] = None,
    ) -> None:
        self._binary_path = Path(binary_path) if binary_path is not None else None
        self._preferred_edition = preferred_edition

    def resolve_binary(self) -> Path:
        if self._binary_path is not None:
            return self._binary_path
        return discover_levich_binary(preferred_edition=self._preferred_edition)

    def hostid(self, timeout_s: float = 10.0) -> str:
        proc = subprocess.run(
            [str(self.resolve_binary()), "--hostid"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=True,
        )
        return proc.stdout.strip()

    def verify_install(
        self, license_path: Optional[Union[str, Path]] = None, timeout_s: float = 15.0
    ) -> subprocess.CompletedProcess[str]:
        cmd = [str(self.resolve_binary()), "--verify-install"]
        if license_path is not None:
            cmd.extend(["--license", str(license_path)])
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)

    def keygen_dev_license(
        self,
        out_path: Union[str, Path],
        edition: Optional[str] = None,
        max_nodes: Optional[int] = None,
        org: str = "coffenova-dev",
        timeout_s: float = 15.0,
    ) -> Path:
        out_p = Path(out_path)
        cmd = [str(self.resolve_binary()), "keygen-dev-license", "--out", str(out_p), "--org", org]
        if edition is not None:
            cmd.extend(["--edition", edition])
        if max_nodes is not None:
            cmd.extend(["--max-nodes", str(max_nodes)])
        subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=True)
        return out_p

    def check(self, lev_path: Union[str, Path], timeout_s: float = 15.0) -> CheckResult:
        proc = subprocess.run(
            [str(self.resolve_binary()), "check", str(lev_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        combined = f"{proc.stdout}\n{proc.stderr}"
        warnings = [
            ln.strip()
            for ln in combined.splitlines()
            if "[WARNING]" in ln or "WARNING:" in ln
        ]
        errors = [
            ln.strip()
            for ln in combined.splitlines()
            if "[ERROR]" in ln or "Syntax/Unit Error" in ln
        ]
        return CheckResult(
            passed=(proc.returncode == 0),
            has_warnings=bool(warnings) or ("PASSED WITH WARNINGS" in proc.stdout),
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            warnings=warnings,
            errors=errors,
        )

    def run(
        self,
        lev_path: Union[str, Path],
        out_path: Optional[Union[str, Path]] = None,
        checkpoint_path: Optional[Union[str, Path]] = None,
        sig_path: Optional[Union[str, Path]] = None,
        license_path: Optional[Union[str, Path]] = None,
        nodes: int = 1,
        timeout_s: float = 300.0,
    ) -> RunSummary:
        lev_p = Path(lev_path)
        resolved_out = Path(out_path) if out_path is not None else lev_p.with_suffix(".out")
        resolved_chk = Path(checkpoint_path) if checkpoint_path is not None else None
        resolved_sig = Path(sig_path) if sig_path is not None else lev_p.with_suffix(".levsig")

        cmd = [str(self.resolve_binary()), "run", str(lev_p), "--out", str(resolved_out)]
        if resolved_chk is not None:
            cmd.extend(["--checkpoint", str(resolved_chk)])
        if sig_path is not None:
            cmd.extend(["--sig", str(resolved_sig)])
        if license_path is not None:
            cmd.extend(["--license", str(license_path)])
        if nodes != 1:
            cmd.extend(["--nodes", str(nodes)])

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )

        points: List[PhiPointRecord] = []
        if proc.returncode == 0 and resolved_out.is_file():
            points = parse_out_table(resolved_out.read_text(encoding="utf-8"))

        return RunSummary(
            succeeded=(proc.returncode == 0),
            returncode=proc.returncode,
            out_path=resolved_out,
            checkpoint_path=resolved_chk,
            sig_path=resolved_sig if resolved_sig.is_file() else None,
            points=points,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
