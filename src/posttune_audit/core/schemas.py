"""Snapshot Schema v1 contracts, suite JSONL schemas, and CSR log-probability containers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class CapabilityTier(str, Enum):
    """Graceful degradation tier reported by each runtime adapter."""

    FULL = "FULL"
    TEMPLATE_ONLY = "TEMPLATE-ONLY"
    UNSUPPORTED = "UNSUPPORTED"


class StageName(str, Enum):
    """Canonical post-training pipeline stage identifiers."""

    BASE = "base"
    ADAPTER = "adapter"
    MERGED = "merged"
    QUANT = "quant"


class ChatMessage(BaseModel):
    """Single chat turn in a structured diagnostic suite prompt."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal["system", "user", "assistant", "tool"]
    content: str


class SuiteItem(BaseModel):
    """Schema for a single diagnostic or custom domain_suite JSONL entry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    skill: str = Field(min_length=1)
    messages: list[ChatMessage] | None = None
    prompt: str | None = None
    canonical_target: str = Field(min_length=1)
    json_schema: dict[str, Any] | None = None
    expected_tool_call: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_prompt_exclusivity(self) -> SuiteItem:
        has_messages = self.messages is not None and len(self.messages) > 0
        has_prompt = self.prompt is not None and len(self.prompt) > 0
        if has_messages == has_prompt:
            raise ValueError("Exactly one of non-empty 'messages' or 'prompt' must be provided.")
        return self


class KSummary(BaseModel):
    """Summary statistics for per-position adaptive top-k candidate counts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    min: int = Field(ge=1, le=512)
    mean: float = Field(ge=1.0, le=512.0)
    p95: float = Field(ge=1.0, le=512.0)
    max: int = Field(ge=1, le=512)


class TailMassSummary(BaseModel):
    """Summary statistics for per-position residual probability tail mass."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    min: float = Field(ge=0.0, le=1.0)
    mean: float = Field(ge=0.0, le=1.0)
    p95: float = Field(ge=0.0, le=1.0)
    max: float = Field(ge=0.0, le=1.0)


class RuntimeMetadata(BaseModel):
    """Runtime provenance metadata reported by a RuntimeAdapter."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    runtime_name: str = Field(min_length=1)
    runtime_versions: dict[str, str]
    dtype: str = Field(min_length=1)
    device_class: str = Field(min_length=1)
    model_identifier: str = Field(min_length=1)
    revision_sha: str | None = None
    chat_template: str | None = None
    bos_token_id: int | None = None
    eos_token_id: int | None = None


class SnapshotManifest(BaseModel):
    """Frozen Snapshot Schema v1 JSON manifest sidecar."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    stage: StageName
    base_repo_id: str = Field(min_length=1)
    base_revision_sha: str = Field(min_length=7)
    tokenizer_hash: str = Field(min_length=16)
    chat_template_hash: str | None = None
    suite_id: str = Field(min_length=1)
    suite_version: str = Field(min_length=1)
    suite_hash: str = Field(min_length=16)
    num_prompts: int = Field(ge=1)
    num_positions: int = Field(ge=1)
    k_summary: KSummary
    tail_mass_summary: TailMassSummary
    merge_method: Literal["naive", "dequant_aware", "loftq", "dora_to_lora"] | None = None
    runtime_versions: dict[str, str]
    dtype: str = Field(min_length=1)
    device_class: str = Field(min_length=1)
    artifact_sha256: str = Field(min_length=64, max_length=64)
    package_version: str = Field(min_length=1)
    created_at: datetime
    git_sha: str | None = None

    def check_comparable(self, other: SnapshotManifest) -> None:
        """Verify hard preconditions required before comparing two stage snapshots."""
        if self.tokenizer_hash != other.tokenizer_hash:
            raise ValueError(
                f"Tokenizer hash mismatch: {self.tokenizer_hash} != {other.tokenizer_hash}"
            )
        if self.suite_hash != other.suite_hash:
            raise ValueError(f"Suite hash mismatch: {self.suite_hash} != {other.suite_hash}")
        if (self.base_repo_id, self.base_revision_sha) != (
            other.base_repo_id,
            other.base_revision_sha,
        ):
            raise ValueError("Base model or revision mismatch: snapshots are not comparable.")


@dataclass(frozen=True, slots=True)
class StageLogprobs:
    """CSR-packed 1D tensor payload for variable-k teacher-forced stage log-probabilities."""

    token_ids: np.ndarray  # int32[total_entries]
    logprobs: np.ndarray  # float32[total_entries]
    pos_offsets: np.ndarray  # int32[num_positions + 1]
    prompt_offsets: np.ndarray  # int32[num_prompts + 1]
    tail_masses: np.ndarray  # float32[num_positions]
    elapsed_sec: float

    def __post_init__(self) -> None:
        if self.token_ids.ndim != 1 or self.token_ids.dtype != np.int32:
            raise ValueError("token_ids must be a 1D int32 array.")
        if self.logprobs.ndim != 1 or self.logprobs.dtype != np.float32:
            raise ValueError("logprobs must be a 1D float32 array.")
        if self.token_ids.shape != self.logprobs.shape:
            raise ValueError("token_ids and logprobs must have identical length.")
        if self.pos_offsets.ndim != 1 or self.pos_offsets.dtype != np.int32:
            raise ValueError("pos_offsets must be a 1D int32 array.")
        if self.prompt_offsets.ndim != 1 or self.prompt_offsets.dtype != np.int32:
            raise ValueError("prompt_offsets must be a 1D int32 array.")
        if self.tail_masses.ndim != 1 or self.tail_masses.dtype != np.float32:
            raise ValueError("tail_masses must be a 1D float32 array.")

        num_positions = self.tail_masses.shape[0]
        if not num_positions or not self.prompt_offsets.size or np.any(self.token_ids < 0):
            raise ValueError("Snapshot positions and token IDs must be valid.")
        if (
            not np.all(np.isfinite(self.tail_masses))
            or np.any(np.isnan(self.logprobs))
            or np.any(self.logprobs > 0)
        ):
            raise ValueError("Invalid snapshot probability.")
        if self.pos_offsets.shape[0] != num_positions + 1:
            raise ValueError("pos_offsets length must equal num_positions + 1.")
        if self.pos_offsets[0] != 0 or self.pos_offsets[-1] != self.token_ids.shape[0]:
            raise ValueError("pos_offsets endpoints must span [0, total_entries].")
        if np.any(np.diff(self.pos_offsets) < 1):
            raise ValueError("Each target position must store at least 1 candidate token.")
        if self.prompt_offsets[0] != 0 or self.prompt_offsets[-1] != num_positions:
            raise ValueError("prompt_offsets endpoints must span [0, num_positions].")
        if np.any(np.diff(self.prompt_offsets) < 1):
            raise ValueError("Each prompt must span at least 1 target position.")
        if np.any((self.tail_masses < 0.0) | (self.tail_masses > 1.0)):
            raise ValueError("tail_masses entries must lie within [0.0, 1.0].")
