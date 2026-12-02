# Copyright 2026 Coffenova Research Group (https://coffenova.com)
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the public Apache-2.0 thin `levich-sdk` package."""

from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

SDK_ROOT = Path(__file__).resolve().parents[1]
if str(SDK_ROOT) not in sys.path:
    sys.path.insert(0, str(SDK_ROOT))

from levich_sdk import (  # noqa: E402
    AttestConfig,
    CompactLevSpec,
    EdlConfig,
    ElectronicConfig,
    ExpertLevSpec,
    KineticsConfig,
    LatticeBox,
    LevBuilder,
    LevichRunner,
    LevichVerifier,
    PotentialSweepSpec,
    ProtonConfig,
    ReservoirConfig,
    SlurmConfig,
    TransferAtoms,
    compute_out_body_sha256,
    generate_slurm_script,
    parse_levsig_json,
    parse_out_provenance,
    parse_out_table,
    write_xyz,
)


class _FakeAseAtoms:
    """Minimal duck-typed ASE Atoms stub for testing `write_xyz` without external deps."""

    def get_chemical_symbols(self):
        return ["Pt", "O", "H", "H"]

    def get_positions(self):
        return [
            [0.0, 0.0, 2.265],
            [0.0, 0.0, 5.065],
            [0.0, 0.0, 4.065],
            [0.905, 0.0, 5.382],
        ]

    def get_cell(self):
        return [[11.12, 0.0, 0.0], [0.0, 9.63, 0.0], [0.0, 0.0, 26.0]]


class TestLevBuilder(unittest.TestCase):
    def test_compact_mode_generation(self) -> None:
        spec = CompactLevSpec(
            title="Pt(111) Volmer HER cepat",
            theory="gc-xtb",
            structure="pt111_water.xyz",
            transfer=TransferAtoms("H", 66, "O", 65, "Pt", 49),
            potential=PotentialSweepSpec(-0.30, 0.10, reference="RHE"),
            ph=13.0,
            header_comment="Compact mode test",
        )
        lev = LevBuilder.render_compact(spec)
        self.assertIn('run "Pt(111) Volmer HER cepat" {', lev)
        self.assertIn("theory: gc-xtb", lev)
        self.assertIn('structure: "pt111_water.xyz"', lev)
        self.assertIn("transfer: H(66) from O(65) -> Pt(49)", lev)
        self.assertIn("potential: -0.30 V .. 0.10 V vs RHE", lev)
        self.assertIn("pH: 13.0", lev)
        non_comment_lines = [
            ln for ln in lev.strip().splitlines() if not ln.strip().startswith("//")
        ]
        self.assertEqual(len(non_comment_lines), 7)

    def test_expert_mode_generation_and_file_write(self) -> None:
        spec = ExpertLevSpec(
            title="Pt(111) Volmer HER produksi",
            theory="rpbe-d3",
            basis="pw65",
            task="anshs_pcet",
            structure="pt111_water.xyz",
            transfer=TransferAtoms("H", 66, "O", 65, "Pt", 49),
            potential=PotentialSweepSpec(-0.30, 0.10, step_mv=50.0, reference="RHE"),
            ph=13.0,
            temperature_k=298.15,
            spin="auto",
            soc="sr",
            lattice=LatticeBox((11.120, 11.120, 26.000), (90.0, 90.0, 120.0)),
            electrolyte=[(0.10, "K+"), (0.10, "OH-")],
            reservoir=ReservoirConfig(mode="esm_mpb", mpb_onset_a=12.0, steric_a=3.20),
            isotopes=("H", "D"),
            electronic=ElectronicConfig(
                kmesh=(4, 4, 1), smearing_mev=50.0, d_omega_ha=1e-7, d_mu_mev=0.1
            ),
            proton=ProtonConfig(
                box_a=(2.2, 1.8, 1.8), dvr_grid=(24, 24, 24), states=25, non_condon=True
            ),
            edl=EdlConfig(
                mlip="levich-metal-aq-2026.1.levparam", time_ns=3.0, seam_kbt=5.0, fep_frames=200
            ),
            kinetics=KineticsConfig(),
            attest=AttestConfig(sign=True, tsa="https://tsa.coffenova.com/rfc3161"),
            schema_version="1.0",
        )
        with tempfile.TemporaryDirectory() as tmp:
            lev_path = LevBuilder.write(spec, Path(tmp) / "expert.lev")
            text = lev_path.read_text(encoding="utf-8")

        self.assertIn("schema: 1.0", text)
        self.assertIn("theory: rpbe-d3 / pw65", text)
        self.assertIn("potential: sweep(-0.30 V .. 0.10 V, step: 50 mV) vs RHE", text)
        self.assertIn("reservoir:   { mode: esm_mpb, mpb_onset: z >= 12.00 A, steric: 3.20 A }", text)
        self.assertIn("isotopes:    [H, D]", text)
        self.assertIn("proton:      { box: 2.2 A x 1.8 A x 1.8 A, dvr_grid: 24x24x24, states: 25, non_condon: on }", text)
        self.assertIn('attest:      { sign: true, tsa: "https://tsa.coffenova.com/rfc3161" }', text)

    def test_validation_rejects_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            CompactLevSpec(
                title="Bad theory",
                theory="b3lyp-fake",
                structure="a.xyz",
                transfer=TransferAtoms("H", 1, "O", 2, "Pt", 3),
                potential=PotentialSweepSpec(-0.2, 0.0),
            )
        with self.assertRaises(ValueError):
            CompactLevSpec(
                title="Bad pH",
                theory="gc-xtb",
                structure="a.xyz",
                transfer=TransferAtoms("H", 1, "O", 2, "Pt", 3),
                potential=PotentialSweepSpec(-0.2, 0.0),
                ph=16.0,
            )
        with self.assertRaises(ValueError):
            TransferAtoms("H", 0, "O", 2, "Pt", 3)

    def test_write_xyz_and_ase_duck_typing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            xyz_path = write_xyz(_FakeAseAtoms(), Path(tmp) / "slab.xyz", comment="Test slab")
            lines = xyz_path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines[0], "4")
        self.assertIn('Lattice="11.120000', lines[1])
        self.assertTrue(lines[2].startswith("Pt"))


class TestVerifierAndProvenance(unittest.TestCase):
    def _sample_out_and_sig(self):
        body = (
            "================================================================================\n"
            "LEVICH 1.0.0-core-cpp20 (Edition: levich-enterprise, Tier: COMMERCIAL_VERIFIED)\n"
            "--------------------------------------------------------------------------------\n"
            "   V_RHE    Omega(Ha)  sigma(uC)  Cdiff(uF)    xi_ad  kappa_tot  k_red(1/s)  j(mA/cm2)     Tafel    alpha  KIE_HD Route\n"
            "  -0.200   -184.512300    -12.450     24.310    2.450     0.6120   1.420e+03  -4.850e+00    118.40   0.5012   2.840    AD\n"
        )
        body_sha = compute_out_body_sha256(body)
        full_out = (
            body
            + "--------------------------------------------------------------------------------\n"
            "LEVICH PROVENANCE & REPRODUCIBILITY ATTESTATION (LEVICH-ATTEST-v1)\n"
            "--------------------------------------------------------------------------------\n"
            "Software      : LEVICH 1.0.0\n"
            "License       : LIC-ENT-2026-0419\n"
            "Tier          : COMMERCIAL_VERIFIED\n"
            "-----BEGIN LEVICH PROVENANCE SIGNATURE-----\n"
            "eyJ2IjoxfQ.abcd1234\n"
            "-----END LEVICH PROVENANCE SIGNATURE-----\n"
        )
        sig_doc = {
            "schema": "LEVICH-ATTEST-v1",
            "payload": {
                "attest_version": "LEVICH-ATTEST-v1",
                "jcs_standard": "RFC-8785",
                "software": "LEVICH 1.0.0",
                "edition": "enterprise",
                "tier": "COMMERCIAL_VERIFIED",
                "license_id": "LIC-ENT-2026-0419",
                "user_key_id": "USR-2026-0091",
                "user_salt_hex": "aa" * 32,
                "watermark": None,
                "input_digest": {"sha256": "11" * 32, "blake3": "22" * 32},
                "results_digest": {"sha256": "33" * 32, "blake3": "44" * 32},
                "out_body_sha256": body_sha,
                "completed_utc": "2026-11-28T18:42:11Z",
                "tsa_status": "NONE",
                "audit_metrics": {"detailed_balance_err": 1.2e-14, "gamma_psd_ok": True},
            },
            "signature": {
                "context": "COFFENOVA-LEVICH-ATTEST-V1",
                "ed25519_sig_b64": "ZmFrZS1lZDI1NTE5",
                "mldsa87_sig_b64": "ZmFrZS1tbGRzYTg3",
            },
        }
        return full_out, json.dumps(sig_doc, sort_keys=True)

    def test_parse_levsig_and_detect_1byte_tamper(self) -> None:
        full_out, sig_json = self._sample_out_and_sig()
        meta = parse_levsig_json(sig_json)
        self.assertEqual(meta.tier, "COMMERCIAL_VERIFIED")
        self.assertEqual(meta.user_key_id, "USR-2026-0091")
        self.assertTrue(meta.has_ed25519)
        self.assertTrue(meta.has_mldsa87)

        footer = parse_out_provenance(full_out)
        self.assertEqual(footer.body_sha256, meta.out_body_sha256)
        self.assertEqual(footer.fields.get("Tier"), "COMMERCIAL_VERIFIED")
        self.assertEqual(footer.signature_armor, "eyJ2IjoxfQ.abcd1234")

        with tempfile.TemporaryDirectory() as tmp:
            out_p = Path(tmp) / "job.out"
            sig_p = Path(tmp) / "job.levsig"
            out_p.write_text(full_out, encoding="utf-8")
            sig_p.write_text(sig_json, encoding="utf-8")

            ok, _ = LevichVerifier.quick_check_digest_match(out_p, sig_p)
            self.assertTrue(ok)

            # Flip 1 single character in the .out body -> must fail digest pre-check
            tampered = full_out.replace("-0.200", "-0.201", 1)
            out_p.write_text(tampered, encoding="utf-8")
            ok_tampered, _ = LevichVerifier.quick_check_digest_match(out_p, sig_p)
            self.assertFalse(ok_tampered)

    def test_parse_out_table_rows(self) -> None:
        full_out, _ = self._sample_out_and_sig()
        rows = parse_out_table(full_out)
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0].potential_v, -0.200)
        self.assertAlmostEqual(rows[0].kie_hd, 2.840)
        self.assertEqual(rows[0].route, "AD")


class TestRunnerAndSlurm(unittest.TestCase):
    def test_slurm_script_and_academic_node_guard(self) -> None:
        script = generate_slurm_script(
            SlurmConfig(
                job_name="pt111_her",
                lev_file="pt111_volmer_her_expert.lev",
                nodes=4,
                ntasks_per_node=4,
                cpus_per_task=16,
                gpus_per_node=4,
                mem_gb=128,
                edition_binary="levich-enterprise",
                license_file="/etc/levich/license.levlic",
            )
        )
        self.assertIn("#SBATCH --nodes=4", script)
        self.assertIn("#SBATCH --gpus-per-node=4", script)
        self.assertIn("levich-enterprise", script)
        self.assertIn("--license", script)

        with self.assertRaises(ValueError):
            SlurmConfig(
                job_name="too_many_nodes",
                lev_file="job.lev",
                nodes=8,
                edition_binary="levich-academic",
            )

    def test_runner_and_verifier_subprocess_wrappers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_bin = Path(tmp) / "fake-levich"
            fake_bin.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "args = sys.argv[1:]\n"
                "if '--hostid' in args:\n"
                "    print('LEVICH-HOST-V1:1234-5678-9abc-def0')\n"
                "    sys.exit(0)\n"
                "if args and args[0] == 'check':\n"
                "    print('  [WARNING] THEORY001: pbe0 on metal')\n"
                "    print('Result: PASSED WITH WARNINGS')\n"
                "    sys.exit(0)\n"
                "if args and args[0] == 'verify':\n"
                "    print('VERIFIED OK')\n"
                "    sys.exit(0)\n"
                "sys.exit(1)\n",
                encoding="utf-8",
            )
            os.chmod(fake_bin, os.stat(fake_bin).st_mode | stat.S_IXUSR)

            runner = LevichRunner(binary_path=fake_bin)
            self.assertEqual(runner.hostid(), "LEVICH-HOST-V1:1234-5678-9abc-def0")
            chk = runner.check(Path(tmp) / "dummy.lev")
            self.assertTrue(chk.passed)
            self.assertTrue(chk.has_warnings)
            self.assertEqual(len(chk.warnings), 1)

            verifier = LevichVerifier(binary_path=fake_bin)
            vr = verifier.verify(Path(tmp) / "a.out", Path(tmp) / "a.levsig")
            self.assertTrue(vr.verified)

    def test_sdk_contains_zero_solver_physics(self) -> None:
        pkg_dir = SDK_ROOT / "levich_sdk"
        forbidden_physics_tokens = (
            "sinc_dvr",
            "kerker_pulay",
            "kramers_kronig",
            "grote_hynes_kernel",
            "lanczos",
            "scipy",
            "numpy.linalg.eigh",
        )
        for py_file in pkg_dir.glob("*.py"):
            src = py_file.read_text(encoding="utf-8").lower()
            for tok in forbidden_physics_tokens:
                self.assertNotIn(tok, src, f"Solver physics token {tok!r} leaked into {py_file}")


if __name__ == "__main__":
    unittest.main()
