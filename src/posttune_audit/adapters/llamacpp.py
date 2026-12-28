"""llama.cpp (llama-cpp-python >= 0.3.38) RuntimeAdapter with memory-bounded chunked scoring."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from posttune_audit.core.packing import (
    extract_at_candidate_ids,
    pack_adaptive_top_k,
    stable_log_softmax,
)
from posttune_audit.core.schemas import (
    CapabilityTier,
    RuntimeMetadata,
    StageLogprobs,
    SuiteItem,
)


class LlamaCppAdapter:
    """Stage 3 GGUF teacher-forced adapter using per-prompt chunked logits_all=True."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        n_ctx: int = 2048,
        n_gpu_layers: int = -1,
        n_threads: int | None = None,
        dtype_label: str = "gguf",
        device_label: str | None = None,
    ) -> None:
        try:
            import llama_cpp
        except ImportError as exc:
            raise ImportError(
                "LlamaCppAdapter requires the [llamacpp] extra: "
                "pip install 'posttune-audit[llamacpp]'"
            ) from exc

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"GGUF model file not found: {self.model_path}")

        self._llama_cpp_version: str = str(getattr(llama_cpp, "__version__", "unknown"))
        self.n_ctx = int(n_ctx)
        self.n_gpu_layers = int(n_gpu_layers)
        self.dtype_label = dtype_label
        self.device_label = device_label or ("metal_or_gpu" if n_gpu_layers != 0 else "cpu")

        kwargs: dict[str, Any] = {
            "model_path": str(self.model_path),
            "n_ctx": self.n_ctx,
            "n_gpu_layers": self.n_gpu_layers,
            "logits_all": True,
            "verbose": False,
        }
        if n_threads is not None:
            kwargs["n_threads"] = int(n_threads)

        self.llm: Any = llama_cpp.Llama(**kwargs)

    def capability_tier(self) -> tuple[CapabilityTier, str | None]:
        return CapabilityTier.FULL, None

    def get_metadata(self) -> RuntimeMetadata:
        meta = getattr(self.llm, "metadata", {}) or {}
        return RuntimeMetadata(
            runtime_name="llama-cpp-python",
            runtime_versions={"llama-cpp-python": self._llama_cpp_version},
            dtype=self.dtype_label,
            device_class=self.device_label,
            model_identifier=str(self.model_path.name),
            revision_sha=None,
            chat_template=meta.get("tokenizer.chat_template"),
            bos_token_id=int(self.llm.token_bos()) if hasattr(self.llm, "token_bos") else None,
            eos_token_id=int(self.llm.token_eos()) if hasattr(self.llm, "token_eos") else None,
        )

    def _eval_prompt_logits(self, prompt_ids: list[int], target_ids: list[int]) -> np.ndarray:
        """Evaluate one prompt with kv-cache reset and extract target-position float32 logits."""
        full_ids = prompt_ids + target_ids
        if len(full_ids) > self.n_ctx:
            raise ValueError(
                f"Sequence length {len(full_ids)} exceeds configured n_ctx={self.n_ctx}."
            )
        self.llm.reset()
        self.llm.eval(full_ids)
        start = len(prompt_ids) - 1
        end = start + len(target_ids)
        # Copy immediately so the next llm.reset()/eval() can reuse the internal score buffer.
        return np.array(self.llm.scores[start:end], dtype=np.float32, copy=True)

    def score_pair(
        self,
        prompts: list[list[int]],
        targets: list[list[int]],
        candidates: list[np.ndarray],
    ) -> tuple[StageLogprobs, StageLogprobs]:
        """Save both the target's top tokens and its scores for the reference choices."""
        logits = [self._eval_prompt_logits(p, t) for p, t in zip(prompts, targets, strict=True)]
        return pack_adaptive_top_k(logits), extract_at_candidate_ids(logits, candidates)

    def score_teacher_forced(
        self,
        prompt_ids_list: list[list[int]],
        target_ids_list: list[list[int]],
        candidate_ids_per_pos: list[np.ndarray] | None = None,
        mass_threshold: float = 0.999,
        k_max: int = 512,
    ) -> StageLogprobs:
        if len(prompt_ids_list) != len(target_ids_list):
            raise ValueError("prompt_ids_list and target_ids_list must have identical length.")

        t0 = time.perf_counter()
        logits_per_prompt: list[np.ndarray] = [
            self._eval_prompt_logits(p_ids, t_ids)
            for p_ids, t_ids in zip(prompt_ids_list, target_ids_list, strict=True)
        ]
        elapsed = time.perf_counter() - t0

        if candidate_ids_per_pos is not None:
            return extract_at_candidate_ids(
                logits_per_prompt,
                candidate_ids_per_pos,
                elapsed_sec=elapsed,
            )
        return pack_adaptive_top_k(
            logits_per_prompt,
            mass_threshold=mass_threshold,
            k_max=k_max,
            elapsed_sec=elapsed,
        )

    def score_full_vocab_logprobs(
        self,
        prompt_ids_list: list[list[int]],
        target_ids_list: list[list[int]],
    ) -> tuple[np.ndarray, float]:
        """Return full-vocabulary natural logprobs [T_total, V] in float32 for validation spikes."""
        if len(prompt_ids_list) != len(target_ids_list):
            raise ValueError("prompt_ids_list and target_ids_list must have identical length.")

        t0 = time.perf_counter()
        lp_chunks: list[np.ndarray] = []
        for p_ids, t_ids in zip(prompt_ids_list, target_ids_list, strict=True):
            logits = self._eval_prompt_logits(p_ids, t_ids)
            lp = np.empty_like(logits, dtype=np.float32)
            for i in range(logits.shape[0]):
                lp[i] = stable_log_softmax(logits[i]).astype(np.float32)
            lp_chunks.append(lp)
        elapsed = time.perf_counter() - t0
        return np.vstack(lp_chunks), elapsed

    def generate_greedy(
        self,
        items: list[SuiteItem],
        max_new_tokens: int = 256,
        seed: int = 42,
    ) -> list[str]:
        results: list[str] = []
        for item in items:
            self.llm.reset()
            if item.messages is not None:
                msgs = [{"role": m.role, "content": m.content} for m in item.messages]
                out = self.llm.create_chat_completion(
                    messages=msgs,
                    max_tokens=max_new_tokens,
                    temperature=0.0,
                    top_p=1.0,
                    repeat_penalty=1.0,
                    seed=seed,
                )
                results.append(str(out["choices"][0]["message"]["content"] or ""))
            else:
                assert item.prompt is not None
                out = self.llm(
                    item.prompt,
                    max_tokens=max_new_tokens,
                    temperature=0.0,
                    top_p=1.0,
                    repeat_penalty=1.0,
                    seed=seed,
                )
                results.append(str(out["choices"][0]["text"]))
        return results

    def close(self) -> None:
        """Release underlying llama.cpp context and model weights."""
        if hasattr(self, "llm") and self.llm is not None:
            if hasattr(self.llm, "close"):
                self.llm.close()
            self.llm = None
