"""Save the exact scoring inputs beside a version 1 prediction snapshot."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from . import (
    RuntimeMetadata,
    SnapshotManifest,
    StageLogprobs,
    StageName,
    __version__,
    compute_chat_template_hash,
    compute_suite_hash,
    compute_tokenizer_hash,
    extract_teacher_forced_ids,
    load_snapshot,
    load_suite,
    save_snapshot,
)
from .adapters.hf import HFAdapter
from .core.gguf_header import Inconclusive
from .core.snapshot import sha256_file
from .core.sources import REPO, Sources, hub_input


class Inputs(BaseModel):
    """Token numbers and settings used for every pass over the built-in suite."""

    model_config = ConfigDict(extra="forbid", strict=True)
    prompts: list[list[int]]
    targets: list[list[int]]
    vocabulary_size: int = Field(gt=0, le=1000000)
    vocabulary_hash: str
    output_size: int = Field(gt=0, le=1000000)
    settings: dict[str, Any]

    def validate_positions(self, snapshot: StageLogprobs) -> None:
        if len(self.prompts) != len(load_suite()) or not np.array_equal(
            np.diff(snapshot.prompt_offsets), list(map(len, self.targets))
        ):
            raise Inconclusive("Reference inputs do not match the snapshot.")
        for p, t in zip(self.prompts, self.targets, strict=True):
            if (
                not p
                or not t
                or len(t) > 76
                or len(p + t) > 2048
                or min(p + t) < 0
                or max(p + t) >= self.vocabulary_size
            ):
                raise Inconclusive("Invalid reference token or unsupported sequence length.")
        if np.min(snapshot.token_ids) < 0 or np.max(snapshot.token_ids) >= self.output_size:
            raise Inconclusive("Invalid reference candidate ID.")


def digest(data: Any) -> str:
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def prepare(model: HFAdapter) -> Inputs:
    tok = model.tokenizer
    vocab = tok.get_vocab()
    if sorted(vocab.values()) != list(range(len(vocab))):
        raise Inconclusive("This version requires contiguous source token IDs.")
    tokens = sorted(vocab, key=lambda t: vocab[t])
    pairs = [extract_teacher_forced_ids(tok, item) for item in load_suite()]
    settings = {
        "chat_template": tok.chat_template,
        "eos_token_id": tok.eos_token_id,
        "bos_token_id": tok.bos_token_id
        if tok.bos_token_id is not None
        else getattr(model.model.config, "bos_token_id", None),
        "eos_token": tok.eos_token,
        "bos_token": tok.bos_token,
        "add_bos_token": getattr(tok, "add_bos_token", None),
        "add_eos_token": getattr(tok, "add_eos_token", None),
        "generation_eos": model.model.generation_config.eos_token_id,
    }
    return Inputs(
        prompts=[p for p, _ in pairs],
        targets=[t for _, t in pairs],
        vocabulary_size=len(tokens),
        vocabulary_hash=digest(tokens),
        output_size=int(model.model.config.vocab_size),
        settings=settings,
    )


def check_output(prefix: Path) -> list[Path]:
    """Reject filenames that would resolve to a different snapshot prefix."""
    if str(prefix).endswith((".safetensors", ".manifest.json", ".inputs.json")):
        raise Inconclusive("Use an output prefix without a snapshot file extension.")
    files = [
        Path(f"{prefix}.{suffix}") for suffix in ("safetensors", "manifest.json", "inputs.json")
    ]
    if any(p.exists() or p.is_symlink() for p in files):
        raise FileExistsError(f"Output already exists at {prefix}. Choose a fresh prefix.")
    return files


def store(
    prefix: Path,
    scores: StageLogprobs,
    inputs: Inputs,
    meta: RuntimeMetadata,
    identity: dict[str, Any],
    stage: StageName,
    origin: dict[str, Any],
) -> SnapshotManifest:
    inputs.validate_positions(scores)
    files = check_output(prefix)
    fields = dict(
        **identity,
        stage=stage,
        suite_id="builtin_fast",
        suite_version="1.0.0",
        suite_hash=compute_suite_hash(load_suite()),
        runtime_versions=meta.runtime_versions,
        chat_template_hash=compute_chat_template_hash(meta.chat_template),
        dtype=meta.dtype,
        device_class=meta.device_class,
        package_version=__version__,
        merge_method="naive" if stage == StageName.MERGED else None,
        created_at=datetime.now(timezone.utc),
    )
    data, manifest = save_snapshot(scores, fields, prefix)
    if data.stat().st_size >= 20_000_000:
        raise Inconclusive("Snapshot exceeded the 20 MB budget.")
    record = {
        "schema": 1,
        "inputs": inputs.model_dump(),
        "manifest_sha256": sha256_file(manifest),
        "origin": origin,
    }
    files[2].write_text(
        json.dumps({**record, "sha256": digest(record)}, allow_nan=False), encoding="utf-8"
    )
    return SnapshotManifest.model_validate_json(manifest.read_bytes())


def load_bundle(prefix: Path) -> tuple[StageLogprobs, SnapshotManifest, Inputs]:
    snapshot, manifest = load_snapshot(prefix)
    with Path(f"{prefix}.inputs.json").open("rb") as f:
        raw = f.read(4_194_305)
    if len(raw) > 4_194_304:
        raise Inconclusive("Reference inputs exceed 4 MiB.")
    record = json.loads(raw)
    if (
        not isinstance(record, dict)
        or record.pop("sha256", None) != digest(record)
        or record.get("schema") != 1
        or record.get("manifest_sha256") != sha256_file(Path(f"{prefix}.manifest.json"))
        or manifest.suite_hash != compute_suite_hash(load_suite())
    ):
        raise Inconclusive("Input integrity or suite validation failed. Recreate the bundle.")
    inputs = Inputs.model_validate(record.get("inputs"))
    inputs.validate_positions(snapshot)
    return snapshot, manifest, inputs


def identity_of(manifest: SnapshotManifest) -> dict[str, Any]:
    return manifest.model_dump(include={"base_repo_id", "base_revision_sha", "tokenizer_hash"})


def create_reference(
    base: str, out: Path, dtype: str, device: str, offline: bool, adapter: Path | None = None
) -> dict[str, Any]:
    base = hub_input(base)
    match = REPO.fullmatch(base)
    if not match or any(p in (".", "..") for p in re.split("[/@]", base)):
        raise Inconclusive("Use owner/model@revision for the source.")
    repo, revision = match.groups()
    if not revision or not re.fullmatch("[a-f0-9]{40}", revision):
        if offline:
            raise Inconclusive("Offline mode requires a full revision.")
        repo, revision, _ = Sources().pin(base)
    check_output(out)
    model = HFAdapter(repo, revision=revision, dtype=dtype, device=device, local_files_only=offline)
    try:
        inputs = prepare(model)
        identity = {
            "base_repo_id": repo,
            "base_revision_sha": revision,
            "tokenizer_hash": compute_tokenizer_hash(model.tokenizer),
        }
        paths = {}
        sizes = {}
        origin: dict[str, Any] = {"batch_size": 1, "precision": dtype}

        def save(stage: StageName, path: Path) -> None:
            scores = model.score_teacher_forced(inputs.prompts, inputs.targets)
            meta = model.get_metadata()
            if stage != StageName.BASE:
                meta.runtime_versions["peft"] = origin["peft"]
            store(path, scores, inputs, meta, identity, stage, origin)
            paths[stage.value] = str(path)
            sizes[stage.value] = {
                suffix: Path(f"{path}.{suffix}").stat().st_size
                for suffix in ("safetensors", "manifest.json", "inputs.json")
            }

        save(StageName.BASE, out)
        if adapter is not None:
            from peft import PeftModel
            from peft import __version__ as peft_version

            config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
            if (
                config.get("peft_type") != "LORA"
                or config.get("use_dora")
                or config.get("base_model_name_or_path") != repo
                or config.get("revision") not in (None, revision)
                or config.get("loftq_config")
                or config.get("alora_invocation_tokens")
            ):
                raise Inconclusive("Expected a standard LoRA adapter trained on this base.")
            origin.update(
                peft=peft_version,
                adapter_sha256=sha256_file(adapter / "adapter_model.safetensors"),
                config_sha256=digest(config),
            )
            model.model = PeftModel.from_pretrained(
                model.model, str(adapter), local_files_only=True, autocast_adapter_dtype=False
            ).eval()
            save(StageName.ADAPTER, out.parent / "adapter")
            model.model = model.model.merge_and_unload(safe_merge=True).eval()
            save(StageName.MERGED, out.parent / "merged")
        return {
            "base": f"{repo}@{revision}",
            "snapshots": paths,
            "file_sizes_bytes": sizes,
            "prompts": len(inputs.prompts),
            "positions": sum(map(len, inputs.targets)),
            "origin": origin,
        }
    finally:
        model.close()
