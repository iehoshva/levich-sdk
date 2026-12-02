# Copyright 2026 Coffenova Research Group (https://coffenova.com)
# SPDX-License-Identifier: Apache-2.0
"""
Programmatic `.lev` (Levich Interface Specification) DSL builder and `.xyz` serializer.

Strictly a thin declarative orchestration layer — contains ZERO solver physics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple, Union

VALID_THEORIES: Tuple[str, ...] = (
    "gc-xtb",
    "gc-dftb3",
    "rpbe-d3",
    "pbe-d3",
    "beef-vdw",
    "optb88-vdw",
    "r2scan-d4",
    "pbe+u",
    "r2scan+u",
    "hse06-d4",
    "pbe0-d4",
    "pbe0-d3",
    "wb97x-d4",
)

VALID_BASES: Tuple[str, ...] = (
    "pw50",
    "pw65",
    "pw80",
    "pw100",
    "sz",
    "dzp",
    "tzp",
    "tzvp+d",
    "qzvp",
)

VALID_TASKS: Tuple[str, ...] = (
    "gc_scf",
    "hybridization",
    "proton_3d",
    "edl_sample",
    "kinetics",
    "anshs_pcet",
)

VALID_ISOTOPES: Tuple[str, ...] = ("H", "D", "T")
VALID_SPIN_MODES: Tuple[str, ...] = ("auto", "restricted", "collinear", "noncollinear")
VALID_SOC_MODES: Tuple[str, ...] = ("sr", "zora2c", "fr_nc")
VALID_REF_ELECTRODES: Tuple[str, ...] = ("RHE", "SHE")


def _escape_lev_str(s: str) -> str:
    if '"' in s or "\n" in s or "\r" in s:
        raise ValueError(f"String literal contains invalid characters: {s!r}")
    return s


@dataclass(frozen=True)
class TransferAtoms:
    """1-based atom indices for `transfer: H(66) from O(65) -> Pt(49)`."""

    proton_element: str
    proton_index: int
    donor_element: str
    donor_index: int
    acceptor_element: str
    acceptor_index: int

    def __post_init__(self) -> None:
        for role, elem, idx in (
            ("proton", self.proton_element, self.proton_index),
            ("donor", self.donor_element, self.donor_index),
            ("acceptor", self.acceptor_element, self.acceptor_index),
        ):
            if not elem or not elem.isalpha():
                raise ValueError(f"Invalid {role} element symbol: {elem!r}")
            if idx < 1:
                raise ValueError(f"1-based {role} index must be >= 1, got {idx}")

    def to_lev(self) -> str:
        return (
            f"{self.proton_element}({self.proton_index}) "
            f"from {self.donor_element}({self.donor_index}) "
            f"-> {self.acceptor_element}({self.acceptor_index})"
        )


@dataclass(frozen=True)
class PotentialSweepSpec:
    """Electrode potential range vs RHE or SHE."""

    start_v: float
    end_v: float
    step_mv: Optional[float] = None
    reference: str = "RHE"

    def __post_init__(self) -> None:
        if self.reference not in VALID_REF_ELECTRODES:
            raise ValueError(
                f"Invalid reference electrode {self.reference!r}; expected one of {VALID_REF_ELECTRODES}"
            )
        if self.step_mv is not None and self.step_mv <= 0.0:
            raise ValueError(f"step_mv must be > 0, got {self.step_mv}")

    def to_lev(self, explicit_sweep: bool = False) -> str:
        if explicit_sweep or self.step_mv is not None:
            step = self.step_mv if self.step_mv is not None else 50.0
            return (
                f"sweep({self.start_v:.2f} V .. {self.end_v:.2f} V, "
                f"step: {step:g} mV) vs {self.reference}"
            )
        return f"{self.start_v:.2f} V .. {self.end_v:.2f} V vs {self.reference}"


@dataclass(frozen=True)
class LatticeBox:
    """Periodic supercell `lattice: [a A, b A, c A] @ [alpha deg, beta deg, gamma deg]`."""

    lengths_a: Tuple[float, float, float]
    angles_deg: Tuple[float, float, float] = (90.0, 90.0, 90.0)

    def __post_init__(self) -> None:
        if len(self.lengths_a) != 3 or any(L <= 0.0 for L in self.lengths_a):
            raise ValueError(f"Invalid lattice lengths (A): {self.lengths_a}")
        if len(self.angles_deg) != 3 or any(a <= 0.0 or a >= 180.0 for a in self.angles_deg):
            raise ValueError(f"Invalid lattice angles (deg): {self.angles_deg}")

    def to_lev(self) -> str:
        a, b, c = self.lengths_a
        al, be, ga = self.angles_deg
        return f"[{a:.3f} A, {b:.3f} A, {c:.3f} A] @ [{al:g} deg, {be:g} deg, {ga:g} deg]"


@dataclass(frozen=True)
class ReservoirConfig:
    """Spatially partitioned continuum `reservoir: { mode: esm_mpb, mpb_onset: z >= 12.0 A, steric: 3.20 A }`."""

    mode: str = "esm_mpb"
    mpb_onset_a: float = 12.0
    steric_a: float = 3.20

    def __post_init__(self) -> None:
        if self.mpb_onset_a <= 0.0:
            raise ValueError(f"mpb_onset_a must be > 0 A, got {self.mpb_onset_a}")
        if self.steric_a <= 0.0:
            raise ValueError(f"steric_a must be > 0 A, got {self.steric_a}")

    def to_lev(self) -> str:
        return (
            f"{{ mode: {self.mode}, mpb_onset: z >= {self.mpb_onset_a:.2f} A, "
            f"steric: {self.steric_a:.2f} A }}"
        )


@dataclass(frozen=True)
class ElectronicConfig:
    """GC-SCF settings `electronic: { kmesh: 4x4x1, smearing: 50 meV, dOmega: 1e-7 Ha, dMu: 0.1 meV }`."""

    kmesh: Tuple[int, int, int] = (4, 4, 1)
    smearing_mev: float = 50.0
    d_omega_ha: float = 1e-7
    d_mu_mev: float = 0.1

    def __post_init__(self) -> None:
        if len(self.kmesh) != 3 or any(k < 1 for k in self.kmesh):
            raise ValueError(f"Invalid kmesh: {self.kmesh}")
        if self.smearing_mev <= 0.0 or self.d_omega_ha <= 0.0 or self.d_mu_mev <= 0.0:
            raise ValueError("Electronic smearing and tolerances must be > 0")

    def to_lev(self) -> str:
        kx, ky, kz = self.kmesh
        return (
            f"{{ kmesh: {kx}x{ky}x{kz}, smearing: {self.smearing_mev:g} meV, "
            f"dOmega: {self.d_omega_ha:g} Ha, dMu: {self.d_mu_mev:g} meV }}"
        )


@dataclass(frozen=True)
class ProtonConfig:
    """3D Sinc-DVR settings `proton: { box: 2.2 A x 1.8 A x 1.8 A, dvr_grid: 24x24x24, states: 25, non_condon: on }`."""

    box_a: Tuple[float, float, float] = (2.2, 1.8, 1.8)
    dvr_grid: Tuple[int, int, int] = (24, 24, 24)
    states: int = 25
    non_condon: bool = True

    def __post_init__(self) -> None:
        if len(self.box_a) != 3 or any(b <= 0.0 for b in self.box_a):
            raise ValueError(f"Invalid proton box_a: {self.box_a}")
        if len(self.dvr_grid) != 3 or any(g < 4 for g in self.dvr_grid):
            raise ValueError(f"Invalid dvr_grid: {self.dvr_grid}")
        if self.states < 1:
            raise ValueError(f"states must be >= 1, got {self.states}")

    def to_lev(self) -> str:
        bx, by, bz = self.box_a
        gx, gy, gz = self.dvr_grid
        nc = "on" if self.non_condon else "off"
        return (
            f"{{ box: {bx:g} A x {by:g} A x {bz:g} A, "
            f"dvr_grid: {gx}x{gy}x{gz}, states: {self.states}, non_condon: {nc} }}"
        )


@dataclass(frozen=True)
class EdlConfig:
    """Potential-dependent EDL sampling block."""

    mlip: Optional[str] = None
    time_ns: float = 3.0
    seam_kbt: float = 5.0
    fep_frames: int = 200

    def __post_init__(self) -> None:
        if self.time_ns <= 0.0 or self.seam_kbt <= 0.0 or self.fep_frames < 0:
            raise ValueError("Invalid EdlConfig parameters")

    def to_lev(self) -> str:
        parts = []
        if self.mlip is not None:
            parts.append(f'mlip: "{_escape_lev_str(self.mlip)}"')
        parts.append(f"time: {self.time_ns:g} ns")
        parts.append(f"seam: {self.seam_kbt:g} kBT")
        parts.append(f"fep: {self.fep_frames}")
        return "{ " + ", ".join(parts) + " }"


@dataclass(frozen=True)
class KineticsConfig:
    """ANSHS spectral quadrature & friction turnover block."""

    quadrature: str = "adaptive_tanh_sinh"
    friction: str = "bcme_grote_hynes"
    regime: str = "steady_state"

    def to_lev(self) -> str:
        return (
            f"{{ quadrature: {self.quadrature}, friction: {self.friction}, "
            f"regime: {self.regime} }}"
        )


@dataclass(frozen=True)
class AttestConfig:
    """Post-quantum provenance signing block (`LEVICH-ATTEST-v1`)."""

    sign: bool = True
    tsa: Optional[str] = None

    def to_lev(self) -> str:
        s_flag = "true" if self.sign else "false"
        if self.tsa:
            return f'{{ sign: {s_flag}, tsa: "{_escape_lev_str(self.tsa)}" }}'
        return f"{{ sign: {s_flag} }}"


def _validate_theory_basis_ph_temp(
    theory: str, basis: Optional[str], ph: float, temperature_k: Optional[float] = None
) -> None:
    if theory not in VALID_THEORIES:
        raise ValueError(f"Unsupported theory {theory!r}; valid theories: {VALID_THEORIES}")
    if basis is not None and basis not in VALID_BASES:
        raise ValueError(f"Unsupported basis {basis!r}; valid bases: {VALID_BASES}")
    if not (0.0 <= ph <= 14.0):
        raise ValueError(f"pH must be within [0.0, 14.0], got {ph}")
    if temperature_k is not None and temperature_k <= 0.0:
        raise ValueError(f"Temperature must be > 0 K, got {temperature_k}")


@dataclass(frozen=True)
class CompactLevSpec:
    """8-line compact `.lev` specification with smart defaults."""

    title: str
    structure: str
    transfer: TransferAtoms
    potential: PotentialSweepSpec
    ph: float = 13.0
    theory: str = "gc-xtb"
    basis: Optional[str] = None
    header_comment: Optional[str] = None

    def __post_init__(self) -> None:
        _validate_theory_basis_ph_temp(self.theory, self.basis, self.ph)


@dataclass(frozen=True)
class ExpertLevSpec:
    """Full expert override `.lev` specification."""

    title: str
    potential: PotentialSweepSpec
    ph: float = 13.0
    theory: str = "gc-xtb"
    basis: Optional[str] = None
    structure: Optional[str] = None
    transfer: Optional[TransferAtoms] = None
    temperature_k: Optional[float] = None
    task: Optional[str] = None
    resume: Optional[str] = None
    spin: Optional[str] = None
    soc: Optional[str] = None
    lattice: Optional[LatticeBox] = None
    electrolyte: Sequence[Tuple[float, str]] = field(default_factory=tuple)
    reservoir: Optional[ReservoirConfig] = None
    isotopes: Sequence[str] = field(default_factory=tuple)
    electronic: Optional[ElectronicConfig] = None
    proton: Optional[ProtonConfig] = None
    edl: Optional[EdlConfig] = None
    kinetics: Optional[KineticsConfig] = None
    attest: Optional[AttestConfig] = None
    schema_version: Optional[str] = None
    header_comment: Optional[str] = None

    def __post_init__(self) -> None:
        _validate_theory_basis_ph_temp(self.theory, self.basis, self.ph, self.temperature_k)
        if self.task is not None and self.task not in VALID_TASKS:
            raise ValueError(f"Invalid task {self.task!r}; expected one of {VALID_TASKS}")
        if self.spin is not None and self.spin not in VALID_SPIN_MODES:
            raise ValueError(f"Invalid spin {self.spin!r}; expected one of {VALID_SPIN_MODES}")
        if self.soc is not None and self.soc not in VALID_SOC_MODES:
            raise ValueError(f"Invalid soc {self.soc!r}; expected one of {VALID_SOC_MODES}")
        for iso in self.isotopes:
            if iso not in VALID_ISOTOPES:
                raise ValueError(f"Invalid isotope {iso!r}; expected one of {VALID_ISOTOPES}")
        for conc_m, sp in self.electrolyte:
            if conc_m < 0.0:
                raise ValueError(f"Electrolyte concentration must be >= 0 M, got {conc_m}")
            _escape_lev_str(sp)


class LevBuilder:
    """Render compact or expert `.lev` files from validated Python specifications."""

    @staticmethod
    def render_compact(spec: CompactLevSpec) -> str:
        lines = []
        if spec.header_comment:
            for c_line in spec.header_comment.splitlines():
                lines.append(f"// {c_line}")
        theory_str = f"{spec.theory} / {spec.basis}" if spec.basis else spec.theory
        lines.append(f'run "{_escape_lev_str(spec.title)}" {{')
        lines.append(f"    theory: {theory_str}")
        lines.append(f'    structure: "{_escape_lev_str(spec.structure)}"')
        lines.append(f"    transfer: {spec.transfer.to_lev()}")
        lines.append(f"    potential: {spec.potential.to_lev(explicit_sweep=False)}")
        lines.append(f"    pH: {spec.ph:.1f}")
        lines.append("}")
        return "\n".join(lines) + "\n"

    @staticmethod
    def render_expert(spec: ExpertLevSpec) -> str:
        lines = []
        if spec.header_comment:
            for c_line in spec.header_comment.splitlines():
                lines.append(f"// {c_line}")
        if spec.schema_version is not None:
            lines.append(f"schema: {spec.schema_version}")
        theory_str = f"{spec.theory} / {spec.basis}" if spec.basis else spec.theory
        lines.append(f'run "{_escape_lev_str(spec.title)}" {{')
        lines.append(f"    theory: {theory_str}")
        if spec.task is not None:
            lines.append(f"    task: {spec.task}")
        if spec.resume is not None:
            lines.append(f'    resume: "{_escape_lev_str(spec.resume)}"')
        if spec.structure is not None:
            lines.append(f'    structure: "{_escape_lev_str(spec.structure)}"')
        if spec.transfer is not None:
            lines.append(f"    transfer: {spec.transfer.to_lev()}")
        lines.append(f"    potential: {spec.potential.to_lev(explicit_sweep=True)}")
        lines.append(f"    pH: {spec.ph:.1f}")
        if spec.temperature_k is not None:
            lines.append(f"    temperature: {spec.temperature_k:g} K")
        if spec.spin is not None:
            lines.append(f"    spin: {spec.spin}")
        if spec.soc is not None:
            lines.append(f"    soc: {spec.soc}")
        if spec.lattice is not None:
            lines.append(f"    lattice:     {spec.lattice.to_lev()}")
        if spec.electrolyte:
            items = ", ".join(
                f'{conc:.2f} M "{_escape_lev_str(sp)}"' for conc, sp in spec.electrolyte
            )
            lines.append(f"    electrolyte: [{items}]")
        if spec.reservoir is not None:
            lines.append(f"    reservoir:   {spec.reservoir.to_lev()}")
        if spec.isotopes:
            lines.append(f"    isotopes:    [{', '.join(spec.isotopes)}]")
        if spec.electronic is not None:
            lines.append(f"    electronic:  {spec.electronic.to_lev()}")
        if spec.proton is not None:
            lines.append(f"    proton:      {spec.proton.to_lev()}")
        if spec.edl is not None:
            lines.append(f"    edl:         {spec.edl.to_lev()}")
        if spec.kinetics is not None:
            lines.append(f"    kinetics:    {spec.kinetics.to_lev()}")
        if spec.attest is not None:
            lines.append(f"    attest:      {spec.attest.to_lev()}")
        lines.append("}")
        return "\n".join(lines) + "\n"

    @classmethod
    def write(
        cls,
        spec: Union[CompactLevSpec, ExpertLevSpec],
        path: Union[str, Path],
    ) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        content = (
            cls.render_compact(spec)
            if isinstance(spec, CompactLevSpec)
            else cls.render_expert(spec)
        )
        out_path.write_text(content, encoding="utf-8")
        return out_path


def write_xyz(
    atoms: Iterable[Tuple[str, float, float, float]],
    path: Union[str, Path],
    comment: str = "Generated by levich-sdk",
    lattice_vectors_a: Optional[Sequence[Sequence[float]]] = None,
) -> Path:
    """
    Write standard or extended `.xyz` coordinates (in Angstrom).
    Also accepts ASE-like `Atoms` objects if passed directly as `atoms` via duck typing.
    """
    if hasattr(atoms, "get_chemical_symbols") and hasattr(atoms, "get_positions"):
        syms = atoms.get_chemical_symbols()  # type: ignore[attr-defined]
        pos = atoms.get_positions()  # type: ignore[attr-defined]
        atom_list = [(str(s), float(r[0]), float(r[1]), float(r[2])) for s, r in zip(syms, pos)]
        if lattice_vectors_a is None and hasattr(atoms, "get_cell"):
            cell = atoms.get_cell()  # type: ignore[attr-defined]
            if cell is not None and len(cell) == 3:
                lattice_vectors_a = [[float(v) for v in row] for row in cell]
    else:
        atom_list = [(str(s), float(x), float(y), float(z)) for s, x, y, z in atoms]

    if not atom_list:
        raise ValueError("Cannot write empty .xyz structure")

    header_comment = comment.replace("\n", " ").strip()
    if lattice_vectors_a is not None:
        flat = [float(x) for row in lattice_vectors_a for x in row]
        if len(flat) != 9:
            raise ValueError("lattice_vectors_a must be a 3x3 matrix (9 floats)")
        lat_str = " ".join(f"{v:.6f}" for v in flat)
        header_comment = f'Lattice="{lat_str}" {header_comment}'.strip()

    lines = [str(len(atom_list)), header_comment]
    for sym, x, y, z in atom_list:
        lines.append(f"{sym:<3s} {x:14.8f} {y:14.8f} {z:14.8f}")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
