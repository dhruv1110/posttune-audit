"""CSR safetensors float32 + SHA-256-verified JSON manifest snapshot serialization."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import SafetensorError
from safetensors.numpy import load_file, save_file

from posttune_audit.core.schemas import (
    KSummary,
    SnapshotManifest,
    StageLogprobs,
    TailMassSummary,
)


def summarize_stage_logprobs(logprobs: StageLogprobs) -> tuple[KSummary, TailMassSummary]:
    """Compute KSummary and TailMassSummary for a StageLogprobs payload."""
    ks = np.diff(logprobs.pos_offsets)
    tails = logprobs.tail_masses.astype(np.float64)
    k_summary = KSummary(
        min=int(np.min(ks)),
        mean=float(np.mean(ks)),
        p95=float(np.percentile(ks, 95)),
        max=int(np.max(ks)),
    )
    tail_summary = TailMassSummary(
        min=float(np.min(tails)),
        mean=float(np.mean(tails)),
        p95=float(np.percentile(tails, 95)),
        max=float(np.max(tails)),
    )
    return k_summary, tail_summary


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _resolve_snapshot_paths(path: Path) -> tuple[Path, Path]:
    """Resolve (<prefix>.safetensors, <prefix>.manifest.json) from prefix or either file."""
    path_str = str(path)
    if path_str.endswith(".safetensors"):
        prefix = path_str[: -len(".safetensors")]
    elif path_str.endswith(".manifest.json"):
        prefix = path_str[: -len(".manifest.json")]
    else:
        prefix = path_str
    return Path(f"{prefix}.safetensors"), Path(f"{prefix}.manifest.json")


def save_snapshot(
    logprobs: StageLogprobs,
    manifest_fields: dict[str, Any],
    out_prefix: Path,
) -> tuple[Path, Path]:
    """Serialize StageLogprobs to CSR safetensors + SHA-256-verified JSON manifest sidecar."""
    safetensors_path, manifest_path = _resolve_snapshot_paths(out_prefix)
    safetensors_path.parent.mkdir(parents=True, exist_ok=True)

    tensors = {
        "token_ids": np.ascontiguousarray(logprobs.token_ids, dtype=np.int32),
        "logprobs": np.ascontiguousarray(logprobs.logprobs, dtype=np.float32),
        "pos_offsets": np.ascontiguousarray(logprobs.pos_offsets, dtype=np.int32),
        "prompt_offsets": np.ascontiguousarray(logprobs.prompt_offsets, dtype=np.int32),
        "tail_masses": np.ascontiguousarray(logprobs.tail_masses, dtype=np.float32),
    }
    save_file(tensors, str(safetensors_path))
    digest = sha256_file(safetensors_path)

    k_summary, tail_summary = summarize_stage_logprobs(logprobs)
    full_manifest_data = {
        **manifest_fields,
        "num_prompts": int(logprobs.prompt_offsets.shape[0] - 1),
        "num_positions": int(logprobs.tail_masses.shape[0]),
        "k_summary": k_summary,
        "tail_mass_summary": tail_summary,
        "artifact_sha256": digest,
    }
    manifest = SnapshotManifest.model_validate(full_manifest_data)
    manifest_path.write_text(
        manifest.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    return safetensors_path, manifest_path


def load_snapshot(path: Path) -> tuple[StageLogprobs, SnapshotManifest]:
    """Load and SHA-256-verify a Snapshot Schema v1 pair from disk."""
    safetensors_path, manifest_path = _resolve_snapshot_paths(path)
    if not safetensors_path.exists():
        raise FileNotFoundError(f"Snapshot tensor file not found: {safetensors_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Snapshot manifest file not found: {manifest_path}")

    manifest = SnapshotManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    actual_sha = sha256_file(safetensors_path)
    if actual_sha != manifest.artifact_sha256:
        raise ValueError(
            f"Snapshot artifact SHA-256 mismatch for {safetensors_path}: "
            f"expected {manifest.artifact_sha256}, got {actual_sha}"
        )

    try:
        tensors = load_file(str(safetensors_path))
    except SafetensorError as exc:
        raise ValueError("Invalid snapshot tensor file.") from exc
    required = {"token_ids", "logprobs", "pos_offsets", "prompt_offsets", "tail_masses"}
    if set(tensors) != required:
        raise ValueError("Unexpected snapshot tensor names.")
    logprobs = StageLogprobs(
        token_ids=tensors["token_ids"],
        logprobs=tensors["logprobs"],
        pos_offsets=tensors["pos_offsets"],
        prompt_offsets=tensors["prompt_offsets"],
        tail_masses=tensors["tail_masses"],
        elapsed_sec=0.0,
    )
    if logprobs.tail_masses.shape[0] != manifest.num_positions:
        raise ValueError("Manifest num_positions does not match tensor tail_masses length.")
    if logprobs.prompt_offsets.shape[0] - 1 != manifest.num_prompts:
        raise ValueError("Manifest num_prompts does not match tensor prompt_offsets length.")

    return logprobs, manifest
