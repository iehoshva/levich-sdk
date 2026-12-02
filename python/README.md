# `levich-sdk`

**Official Thin Python Orchestration SDK for `LEVICH`**
*Coffenova Research Group (`https://coffenova.com` | `https://levich.coffenova.com`)*

`levich-sdk` is the public, Apache-2.0 Python client for **LEVICH** (*Level-broadened Electron–Vibronic Interfacial Continuum Hamiltonian*). It provides:

- **Programmatic `.lev` Builder (`LevBuilder`)**: Type-safe, unit-aware generation of `.lev` (*Levich Interface Specification*) protocols and `.xyz` / extended-XYZ structures (with ASE duck-typing support).
- **Execution & Slurm Wrapper (`LevichRunner`)**: Subprocess wrapper for `levich check` / `levich run` and Slurm HPC batch script generation.
- **Provenance & Output Parser (`LevichVerifier`)**: Parses `.out` polarization/KIE tables and inspects `LEVICH-ATTEST-v1` Post-Quantum (`Hybrid Ed25519 + ML-DSA-87`) `.levsig` provenance manifests.

> **Note:** `levich-sdk` contains **zero solver physics** and **zero proprietary parameter weights**. To execute simulations, install a licensed `LEVICH` binary from **[https://levich.coffenova.com](https://levich.coffenova.com)**.

## Installation

```bash
pip install levich-sdk
```
