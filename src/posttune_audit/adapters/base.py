"""RuntimeAdapter Protocol contract shared across all model backends."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from posttune_audit.core.schemas import (
    CapabilityTier,
    RuntimeMetadata,
    StageLogprobs,
    SuiteItem,
)


class RuntimeAdapter(Protocol):
    """Strict interface implemented by HF/PEFT, llama.cpp, MLX, and Ollama adapters."""

    def capability_tier(self) -> tuple[CapabilityTier, str | None]:
        """Return graceful degradation tier and optional reason if degraded."""
        ...

    def get_metadata(self) -> RuntimeMetadata:
        """Return runtime versions, dtype, device class, and template metadata."""
        ...

    def score_teacher_forced(
        self,
        prompt_ids_list: list[list[int]],
        target_ids_list: list[list[int]],
        candidate_ids_per_pos: list[np.ndarray] | None = None,
        mass_threshold: float = 0.999,
        k_max: int = 512,
    ) -> StageLogprobs:
        """Score fixed token sequences via single teacher-forced forward passes.

        - When `candidate_ids_per_pos` is None (Snapshot Creation Mode), packs adaptive
          top-k_t candidate sets covering >= mass_threshold (clamped to k_max).
        - When `candidate_ids_per_pos` is provided (Live Audit Mode), evaluates exact
          float32 log-probabilities at those exact candidate IDs.
        """
        ...

    def generate_greedy(
        self,
        items: list[SuiteItem],
        max_new_tokens: int = 256,
        seed: int = 42,
    ) -> list[str]:
        """Run deterministic greedy generation through the backend's native template stack."""
        ...
