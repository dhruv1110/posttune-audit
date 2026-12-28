"""Hugging Face transformers RuntimeAdapter implementation (Stage 0 base models)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from posttune_audit.core.packing import extract_at_candidate_ids, pack_adaptive_top_k
from posttune_audit.core.schemas import (
    CapabilityTier,
    RuntimeMetadata,
    StageLogprobs,
    SuiteItem,
)


def _resolve_device(device: str | None, torch_mod: Any) -> str:
    if device is not None and device != "auto":
        return device
    if torch_mod.cuda.is_available():
        return "cuda"
    if (
        getattr(torch_mod.backends, "mps", None) is not None
        and torch_mod.backends.mps.is_available()
    ):
        return "mps"
    return "cpu"


def _resolve_torch_dtype(dtype_name: str, torch_mod: Any) -> Any:
    mapping = {
        "float16": torch_mod.float16,
        "fp16": torch_mod.float16,
        "bfloat16": torch_mod.bfloat16,
        "bf16": torch_mod.bfloat16,
        "float32": torch_mod.float32,
        "fp32": torch_mod.float32,
    }
    key = dtype_name.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported torch dtype {dtype_name!r}; choose from {sorted(mapping)}.")
    return mapping[key]


class HFAdapter:
    """Teacher-forced Hugging Face transformers adapter for full-precision checkpoints."""

    def __init__(
        self,
        repo_id: str,
        *,
        revision: str | None = None,
        dtype: str = "float16",
        device: str = "auto",
        local_files_only: bool = False,
    ) -> None:
        try:
            import torch
            import transformers
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "HFAdapter requires the [hf] extra: pip install 'posttune-audit[hf]'"
            ) from exc

        self._torch = torch
        self._transformers_version: str = str(transformers.__version__)
        self._torch_version: str = str(torch.__version__)
        self.repo_id = repo_id
        self.revision = revision
        self.device = _resolve_device(device, torch)
        self.dtype_name = dtype
        torch_dtype = _resolve_torch_dtype(dtype, torch)

        self.tokenizer: Any = AutoTokenizer.from_pretrained(
            repo_id,
            revision=revision,
            local_files_only=local_files_only,
        )
        # Transformers 4 uses torch_dtype. Version 5 calls this argument dtype.
        precision = "torch_dtype" if self._transformers_version.startswith("4.") else "dtype"
        model_obj: Any = AutoModelForCausalLM.from_pretrained(
            repo_id,
            revision=revision,
            **{precision: torch_dtype},
            low_cpu_mem_usage=True,
            local_files_only=local_files_only,
        )
        model_obj.to(self.device)
        model_obj.eval()
        self.model: Any = model_obj

        # Resolve concrete commit hash from HF config if available.
        self._resolved_revision: str | None = revision or getattr(
            self.model.config, "_commit_hash", None
        )

    def capability_tier(self) -> tuple[CapabilityTier, str | None]:
        return CapabilityTier.FULL, None

    def get_metadata(self) -> RuntimeMetadata:
        return RuntimeMetadata(
            runtime_name="transformers",
            runtime_versions={
                "transformers": self._transformers_version,
                "torch": self._torch_version,
            },
            dtype=self.dtype_name,
            device_class=self.device,
            model_identifier=self.repo_id,
            revision_sha=self._resolved_revision,
            chat_template=getattr(self.tokenizer, "chat_template", None),
            bos_token_id=getattr(self.tokenizer, "bos_token_id", None),
            eos_token_id=getattr(self.tokenizer, "eos_token_id", None),
        )

    def _empty_device_cache(self) -> None:
        if self.device == "cuda":
            self._torch.cuda.empty_cache()
        elif self.device == "mps":
            self._torch.mps.empty_cache()

    def _forward_prompt_logits(self, prompt_ids: list[int], target_ids: list[int]) -> np.ndarray:
        """Run a single teacher-forced forward pass and return float32 logits [T, V]."""
        full_ids = prompt_ids + target_ids
        input_tensor = self._torch.tensor([full_ids], dtype=self._torch.long, device=self.device)
        with self._torch.inference_mode():
            outputs = self.model(input_ids=input_tensor, use_cache=False)
            # Logit at position i predicts token i+1.
            start = len(prompt_ids) - 1
            end = start + len(target_ids)
            target_logits = (
                outputs.logits[0, start:end, :].detach().to("cpu", dtype=self._torch.float32)
            )
            arr: np.ndarray = np.asarray(target_logits.numpy(), dtype=np.float32).copy()
        del outputs, target_logits, input_tensor
        return arr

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
        logits_per_prompt: list[np.ndarray] = []
        for idx, (p_ids, t_ids) in enumerate(zip(prompt_ids_list, target_ids_list, strict=True)):
            logits_per_prompt.append(self._forward_prompt_logits(p_ids, t_ids))
            if (idx + 1) % 8 == 0:
                self._empty_device_cache()
        self._empty_device_cache()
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

    def generate_greedy(
        self,
        items: list[SuiteItem],
        max_new_tokens: int = 256,
        seed: int = 42,
    ) -> list[str]:
        self._torch.manual_seed(seed)
        outputs_text: list[str] = []
        for item in items:
            if item.messages is not None:
                msgs = [{"role": m.role, "content": m.content} for m in item.messages]
                prompt_text = self.tokenizer.apply_chat_template(
                    msgs,
                    add_generation_prompt=True,
                    tokenize=False,
                )
            else:
                assert item.prompt is not None
                prompt_text = item.prompt

            encoded = self.tokenizer(prompt_text, return_tensors="pt").to(self.device)
            prompt_len = int(encoded["input_ids"].shape[1])
            with self._torch.inference_mode():
                gen = self.model.generate(
                    **encoded,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            new_tokens = gen[0, prompt_len:]
            outputs_text.append(str(self.tokenizer.decode(new_tokens, skip_special_tokens=True)))
        return outputs_text

    def close(self) -> None:
        """Release model weights and clear accelerator cache."""
        if hasattr(self, "model"):
            del self.model
        self._empty_device_cache()
