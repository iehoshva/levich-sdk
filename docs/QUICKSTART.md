# `levich-sdk` Quickstart (Apache-2.0)

`levich-sdk` is the official thin Python orchestration client for **LEVICH**. It contains **zero solver physics** and **zero proprietary parameter weights**, providing type-safe `.lev` input generation, `levich` CLI / Slurm execution wrappers, and offline `LEVICH-ATTEST-v1` post-quantum provenance inspection.

## Example Usage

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
    title="Pt(111) Volmer HER cepat",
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
