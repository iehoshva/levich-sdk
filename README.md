# `levich-sdk`

**Official Thin Python Orchestration SDK for `LEVICH`**
*Coffenova Research Group (`https://coffenova.com` | `https://levich.coffenova.com`)*

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)

`levich-sdk` is the public, Apache-2.0 Python client for **LEVICH** (*Level-broadened Electron–Vibronic Interfacial Continuum Hamiltonian*). It provides:

- **Programmatic `.lev` Builder (`LevBuilder`)**: Type-safe, unit-aware generation of `.lev` (*Levich Interface Specification*) protocols and `.xyz` / extended-XYZ structures (with ASE duck-typing support).
- **Execution & Slurm Wrapper (`LevichRunner`)**: Subprocess wrapper for `levich check` / `levich run` and Slurm HPC batch script generation.
- **Provenance & Output Parser (`LevichVerifier`)**: Parses `.out` polarization/KIE tables and inspects `LEVICH-ATTEST-v1` Post-Quantum (`Hybrid Ed25519 + ML-DSA-87`) `.levsig` provenance manifests.

> **Note:** `levich-sdk` contains **zero solver physics** and **zero proprietary parameter weights**. To execute simulations, install a licensed `LEVICH` binary (`levich-academic`, `levich-common`, `levich-enterprise`, or `levich-sovereign`) from **[https://levich.coffenova.com](https://levich.coffenova.com)**.

## Installation

```bash
pip install levich-sdk
```

## Quickstart

```python
from levich_sdk import (
    CompactLevSpec,
    LevBuilder,
    LevichRunner,
    LevichVerifier,
    PotentialSweepSpec,
    TransferAtoms,
)

spec = CompactLevSpec(
    title="Pt(111) Volmer HER",
    theory="gc-xtb",
    structure="pt111_water.xyz",
    transfer=TransferAtoms("H", 66, "O", 65, "Pt", 49),
    potential=PotentialSweepSpec(-0.30, 0.10, reference="RHE"),
    ph=13.0,
)
LevBuilder.write(spec, "her_compact.lev")

runner = LevichRunner()
chk = runner.check("her_compact.lev")
assert chk.passed

summary = runner.run("her_compact.lev", out_path="her_compact.out", sig_path="her_compact.levsig")
assert summary.succeeded

verifier = LevichVerifier()
res = verifier.verify("her_compact.out", "her_compact.levsig")
assert res.verified
```

## Documentation & Licensing

- **SDK Quickstart**: [`docs/QUICKSTART.md`](docs/QUICKSTART.md)
- **Portal & Binary Licensing**: [https://levich.coffenova.com](https://levich.coffenova.com)
- **SDK License**: Apache-2.0 ([`LICENSE`](LICENSE)). The `LEVICH` solver binaries and `.levparam` packs are separate proprietary software governed by the Coffenova Research Group EULA.
