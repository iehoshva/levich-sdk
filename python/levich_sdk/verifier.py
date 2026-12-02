# Copyright 2026 Coffenova Research Group (https://coffenova.com)
# SPDX-License-Identifier: Apache-2.0
"""
Offline provenance inspection & `levich verify` CLI wrapper for `LEVICH-ATTEST-v1`.

Parses RFC 8785 JCS `.levsig` certificates and `.out` provenance footers, and delegates
cryptographic Hybrid Ed25519 + Hedged-Randomized ML-DSA-87 verification to the `levich` binary.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Union

from .runner import discover_levich_binary

ATTEST_BANNER_LINE = "LEVICH PROVENANCE & REPRODUCIBILITY ATTESTATION (LEVICH-ATTEST-v1)"
SEPARATOR_80 = "-" * 80


@dataclass(frozen=True)
class LevsigMetadata:
    """Structured metadata parsed from a detached `.levsig` RFC 8785 JCS document."""

    schema: str
    attest_version: str
    software: str
    edition: str
    tier: str
    license_id: str
    user_key_id: str
    user_salt_hex: str
    watermark: Optional[str]
    input_sha256: str
    results_sha256: str
    out_body_sha256: str
    completed_utc: str
    tsa_status: str
    signature_context: Optional[str]
    has_ed25519: bool
    has_mldsa87: bool
    audit_metrics: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OutProvenanceFooter:
    """Metadata extracted from the human-readable `LEVICH-ATTEST-v1` footer inside `.out`."""

    body_sha256: str
    fields: Dict[str, str]
    signature_armor: Optional[str]


@dataclass(frozen=True)
class VerifyResult:
    """Outcome of invoking `levich verify <out> --sig <levsig>`."""

    verified: bool
    returncode: int
    stdout: str
    stderr: str
    metadata: Optional[LevsigMetadata] = None


def compute_out_body_sha256(out_text: Union[str, bytes]) -> str:
    """
    Compute lowercase hex SHA-256 over the exact `.out` body strictly preceding the
    `LEVICH-ATTEST-v1` provenance banner (matching `levich-auth` pre-footer splitting).
    """
    text = out_text.decode("utf-8") if isinstance(out_text, bytes) else out_text
    full_banner = f"{SEPARATOR_80}\n{ATTEST_BANNER_LINE}\n{SEPARATOR_80}"
    idx = text.find(full_banner)
    if idx != -1:
        body = text[:idx]
    else:
        idx_line = text.find(ATTEST_BANNER_LINE)
        body = text[:idx_line] if idx_line != -1 else text
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def parse_out_provenance(out_text: str) -> OutProvenanceFooter:
    """Extract key-value fields and ASCII-armored signature block from a `.out` file."""
    body_sha = compute_out_body_sha256(out_text)
    idx = out_text.find(ATTEST_BANNER_LINE)
    fields: Dict[str, str] = {}
    armor_lines = []
    in_sig = False

    if idx != -1:
        footer_part = out_text[idx:]
        for raw_line in footer_part.splitlines():
            line = raw_line.strip()
            if line.startswith("-----BEGIN LEVICH PROVENANCE SIGNATURE-----"):
                in_sig = True
                continue
            if line.startswith("-----END LEVICH PROVENANCE SIGNATURE-----"):
                in_sig = False
                continue
            if in_sig:
                armor_lines.append(line)
            elif ":" in line and not line.startswith("---"):
                k, v = line.split(":", 1)
                fields[k.strip()] = v.strip()

    return OutProvenanceFooter(
        body_sha256=body_sha,
        fields=fields,
        signature_armor="\n".join(armor_lines) if armor_lines else None,
    )


def parse_levsig_json(raw_json: str) -> LevsigMetadata:
    """Parse a `.levsig` canonical JSON string into `LevsigMetadata`."""
    doc = json.loads(raw_json)
    if not isinstance(doc, dict):
        raise ValueError(".levsig root must be a JSON object")

    payload = doc.get("payload", doc)
    if not isinstance(payload, dict):
        raise ValueError(".levsig 'payload' must be a JSON object")

    sig = doc.get("signature", {}) if isinstance(doc.get("signature"), dict) else {}

    in_dig = payload.get("input_digest", {})
    input_sha = (
        in_dig.get("sha256", "")
        if isinstance(in_dig, dict)
        else str(payload.get("input_sha256", in_dig))
    )

    res_dig = payload.get("results_digest", {})
    results_sha = (
        res_dig.get("sha256", "")
        if isinstance(res_dig, dict)
        else str(payload.get("results_sha256", res_dig))
    )

    has_ed = bool(
        sig.get("ed25519_sig_b64")
        or sig.get("ed25519_sig_hex")
        or sig.get("ed25519")
    )
    has_pq = bool(
        sig.get("mldsa87_sig_b64")
        or sig.get("mldsa87_sig_hex")
        or sig.get("ml_dsa_87_sig_b64")
        or sig.get("mldsa87")
    )

    return LevsigMetadata(
        schema=str(doc.get("schema", payload.get("attest_version", "LEVICH-ATTEST-v1"))),
        attest_version=str(payload.get("attest_version", "LEVICH-ATTEST-v1")),
        software=str(payload.get("software", "")),
        edition=str(payload.get("edition", "")),
        tier=str(payload.get("tier", "")),
        license_id=str(payload.get("license_id", "")),
        user_key_id=str(payload.get("user_key_id", "")),
        user_salt_hex=str(payload.get("user_salt_hex", "")),
        watermark=payload.get("watermark"),
        input_sha256=str(input_sha),
        results_sha256=str(results_sha),
        out_body_sha256=str(payload.get("out_body_sha256", "")),
        completed_utc=str(payload.get("completed_utc", "")),
        tsa_status=str(payload.get("tsa_status", "")),
        signature_context=sig.get("context") or sig.get("domain_context"),
        has_ed25519=has_ed,
        has_mldsa87=has_pq,
        audit_metrics=dict(payload.get("audit_metrics") or {}),
        raw=doc,
    )


def parse_levsig_file(sig_path: Union[str, Path]) -> LevsigMetadata:
    """Read and parse a `.levsig` file from disk."""
    text = Path(sig_path).read_text(encoding="utf-8")
    return parse_levsig_json(text)


class LevichVerifier:
    """Wrapper around `levich verify` and offline `.levsig` / `.out` pre-checks."""

    def __init__(self, binary_path: Optional[Union[str, Path]] = None) -> None:
        self._binary_path = Path(binary_path) if binary_path is not None else None

    def resolve_binary(self) -> Path:
        if self._binary_path is not None:
            return self._binary_path
        return discover_levich_binary()

    @staticmethod
    def quick_check_digest_match(
        out_path: Union[str, Path], sig_path: Union[str, Path]
    ) -> Tuple[bool, LevsigMetadata]:
        """
        Fast Python pre-check verifying that the `.out` pre-footer SHA-256 matches
        `out_body_sha256` inside `.levsig` (full PQ signature verification requires `verify()`).
        """
        meta = parse_levsig_file(sig_path)
        out_bytes = Path(out_path).read_bytes()
        actual_sha = compute_out_body_sha256(out_bytes)
        ok = bool(meta.out_body_sha256) and (actual_sha.lower() == meta.out_body_sha256.lower())
        return ok, meta

    def verify(
        self,
        out_path: Union[str, Path],
        sig_path: Union[str, Path],
        require_tier: Optional[str] = None,
        timeout_s: float = 30.0,
    ) -> VerifyResult:
        """
        Invoke `levich verify <out> --sig <sig> [--require-tier <TIER>]` for full offline
        Hybrid Ed25519 + Hedged-Randomized ML-DSA-87 verification.
        """
        bin_path = self.resolve_binary()
        out_p = Path(out_path)
        sig_p = Path(sig_path)

        meta: Optional[LevsigMetadata] = None
        if sig_p.is_file():
            try:
                meta = parse_levsig_file(sig_p)
            except (ValueError, OSError):
                meta = None

        cmd = [str(bin_path), "verify", str(out_p), "--sig", str(sig_p)]
        if require_tier is not None:
            cmd.extend(["--require-tier", require_tier])

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return VerifyResult(
            verified=(proc.returncode == 0),
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            metadata=meta,
        )
