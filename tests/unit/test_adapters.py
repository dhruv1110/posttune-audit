"""Pure-CPU unit tests for HFAdapter and LlamaCppAdapter using stubbed runtimes."""

from __future__ import annotations

import sys
import types
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from posttune_audit.adapters import RuntimeAdapter
from posttune_audit.adapters.hf_peft import (
    HFAdapter,
    _resolve_device,
    _resolve_torch_dtype,
)
from posttune_audit.adapters.llamacpp_adapter import LlamaCppAdapter
from posttune_audit.core.schemas import CapabilityTier, ChatMessage, SuiteItem
from posttune_audit.core.snapshot import candidate_ids_from_snapshot


class _FakeTensor:
    def __init__(self, data: np.ndarray) -> None:
        self._data = np.asarray(data)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._data.shape)

    def __getitem__(self, key: Any) -> _FakeTensor:
        return _FakeTensor(self._data[key])

    def detach(self) -> _FakeTensor:
        return self

    def to(self, _device: str, dtype: Any = None) -> _FakeTensor:
        if dtype == "float32":
            return _FakeTensor(self._data.astype(np.float32))
        return self

    def numpy(self) -> np.ndarray:
        return self._data


class _FakeBatch(dict[str, _FakeTensor]):
    def to(self, _device: str) -> _FakeBatch:
        return self


def _build_fake_hf_modules(vocab_size: int = 32) -> tuple[types.ModuleType, types.ModuleType]:
    torch_mod = types.ModuleType("torch")
    torch_mod.__version__ = "2.5.0-fake"  # type: ignore[attr-defined]
    torch_mod.float16 = "float16"  # type: ignore[attr-defined]
    torch_mod.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    torch_mod.float32 = "float32"  # type: ignore[attr-defined]
    torch_mod.long = "int64"  # type: ignore[attr-defined]

    cuda_ns = types.SimpleNamespace(
        is_available=lambda: False,
        empty_cache=lambda: None,
    )
    mps_ns = types.SimpleNamespace(
        is_available=lambda: False,
        empty_cache=lambda: None,
    )
    torch_mod.cuda = cuda_ns  # type: ignore[attr-defined]
    torch_mod.mps = mps_ns  # type: ignore[attr-defined]
    torch_mod.backends = types.SimpleNamespace(mps=mps_ns)  # type: ignore[attr-defined]
    torch_mod.tensor = lambda data, dtype=None, device=None: _FakeTensor(  # type: ignore[attr-defined]
        np.asarray(data, dtype=np.int64)
    )
    torch_mod.inference_mode = lambda: nullcontext()  # type: ignore[attr-defined]
    torch_mod.manual_seed = lambda seed: None  # type: ignore[attr-defined]

    class _FakeTokenizer:
        chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"
        bos_token_id = 1
        eos_token_id = 2

        @classmethod
        def from_pretrained(cls, *_args: Any, **_kwargs: Any) -> _FakeTokenizer:
            return cls()

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            add_generation_prompt: bool = False,
            tokenize: bool = False,
        ) -> str:
            text = " ".join(m["content"] for m in messages)
            return text + (" [GEN]" if add_generation_prompt else "")

        def __call__(self, text: str, return_tensors: str = "pt") -> _FakeBatch:
            ids = np.array([[1, 4, 5]], dtype=np.int64)
            return _FakeBatch({"input_ids": _FakeTensor(ids)})

        def decode(self, tokens: _FakeTensor, skip_special_tokens: bool = True) -> str:
            return "decoded:" + ",".join(str(int(x)) for x in tokens.numpy().tolist())

    class _FakeModel:
        def __init__(self) -> None:
            self.config = types.SimpleNamespace(_commit_hash="a1b2c3d4e5f60718")
            self.eval_called = False
            self.device = "cpu"

        @classmethod
        def from_pretrained(cls, *_args: Any, **_kwargs: Any) -> _FakeModel:
            return cls()

        def to(self, device: str) -> _FakeModel:
            self.device = device
            return self

        def eval(self) -> _FakeModel:
            self.eval_called = True
            return self

        def __call__(self, input_ids: _FakeTensor, use_cache: bool = False) -> Any:
            seq_len = input_ids.shape[1]
            rng = np.random.default_rng(seq_len)
            logits = rng.normal(0.0, 2.0, size=(1, seq_len, vocab_size)).astype(np.float32)
            return types.SimpleNamespace(logits=_FakeTensor(logits))

        def generate(self, **kwargs: Any) -> _FakeTensor:
            prompt = kwargs["input_ids"].numpy()
            appended = np.array([[7, 8]], dtype=np.int64)
            return _FakeTensor(np.concatenate([prompt, appended], axis=1))

    transformers_mod = types.ModuleType("transformers")
    transformers_mod.__version__ = "4.46.0-fake"  # type: ignore[attr-defined]
    transformers_mod.AutoTokenizer = _FakeTokenizer  # type: ignore[attr-defined]
    transformers_mod.AutoModelForCausalLM = _FakeModel  # type: ignore[attr-defined]

    return torch_mod, transformers_mod


def _build_fake_llamacpp_module(vocab_size: int = 32) -> types.ModuleType:
    mod = types.ModuleType("llama_cpp")
    mod.__version__ = "0.3.38-fake"  # type: ignore[attr-defined]

    class _FakeLlama:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.metadata = {"tokenizer.chat_template": "{% for m in messages %}{% endfor %}"}
            self.scores: np.ndarray = np.zeros((1, vocab_size), dtype=np.float32)
            self.closed = False

        def token_bos(self) -> int:
            return 1

        def token_eos(self) -> int:
            return 2

        def reset(self) -> None:
            return None

        def eval(self, tokens: list[int]) -> None:
            rng = np.random.default_rng(len(tokens))
            self.scores = rng.normal(0.0, 2.0, size=(len(tokens), vocab_size)).astype(np.float32)

        def create_chat_completion(self, **_kwargs: Any) -> dict[str, Any]:
            return {"choices": [{"message": {"content": "chat-reply"}}]}

        def __call__(self, prompt: str, **_kwargs: Any) -> dict[str, Any]:
            return {"choices": [{"text": f"raw:{prompt}"}]}

        def close(self) -> None:
            self.closed = True

    mod.Llama = _FakeLlama  # type: ignore[attr-defined]
    return mod


def test_hf_adapter_missing_extra_raises_helpful_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError, match=r"posttune-audit\[hf\]"):
        HFAdapter("Qwen/Qwen2.5-7B-Instruct")


def test_hf_device_and_dtype_resolution() -> None:
    torch_cuda = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
        float16="f16",
        bfloat16="bf16",
        float32="f32",
    )
    torch_mps = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True)),
    )
    torch_cpu = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(mps=None),
    )

    assert _resolve_device("cpu", torch_cuda) == "cpu"
    assert _resolve_device("auto", torch_cuda) == "cuda"
    assert _resolve_device("auto", torch_mps) == "mps"
    assert _resolve_device("auto", torch_cpu) == "cpu"

    assert _resolve_torch_dtype("fp16", torch_cuda) == "f16"
    assert _resolve_torch_dtype("bfloat16", torch_cuda) == "bf16"
    assert _resolve_torch_dtype("float32", torch_cuda) == "f32"
    with pytest.raises(ValueError, match="Unsupported torch dtype"):
        _resolve_torch_dtype("int8", torch_cuda)


def test_hf_adapter_scoring_generation_metadata_and_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch_mod, transformers_mod = _build_fake_hf_modules(vocab_size=32)
    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "transformers", transformers_mod)

    adapter = HFAdapter("Qwen/Qwen2.5-7B-Instruct", dtype="float16", device="auto")
    # Structural conformance with RuntimeAdapter protocol
    runtime_ref: RuntimeAdapter = adapter
    assert runtime_ref.capability_tier() == (CapabilityTier.FULL, None)

    meta = adapter.get_metadata()
    assert meta.runtime_name == "transformers"
    assert meta.revision_sha == "a1b2c3d4e5f60718"
    assert meta.device_class == "cpu"
    assert meta.eos_token_id == 2

    prompts = [[1, 4, 5], [1, 6]]
    targets = [[7, 2], [8, 9, 2]]
    snap = adapter.score_teacher_forced(prompts, targets, mass_threshold=0.999, k_max=16)
    assert snap.prompt_offsets.tolist() == [0, 2, 5]

    cand_ids = candidate_ids_from_snapshot(snap)
    live = adapter.score_teacher_forced(prompts, targets, candidate_ids_per_pos=cand_ids)
    assert np.array_equal(snap.token_ids, live.token_ids)

    with pytest.raises(ValueError, match="identical length"):
        adapter.score_teacher_forced(prompts, targets[:1])

    items = [
        SuiteItem(
            id="c1",
            skill="factual",
            messages=[ChatMessage(role="user", content="Hi")],
            canonical_target="Hello",
        ),
        SuiteItem(
            id="r1",
            skill="factual",
            prompt="Capital of France:",
            canonical_target=" Paris",
        ),
    ]
    outs = adapter.generate_greedy(items, max_new_tokens=8, seed=42)
    assert outs == ["decoded:7,8", "decoded:7,8"]

    adapter.close()
    assert not hasattr(adapter, "model")


def test_llamacpp_adapter_missing_extra_and_missing_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "llama_cpp", None)
    with pytest.raises(ImportError, match=r"posttune-audit\[llamacpp\]"):
        LlamaCppAdapter(tmp_path / "missing.gguf")

    fake_mod = _build_fake_llamacpp_module()
    monkeypatch.setitem(sys.modules, "llama_cpp", fake_mod)
    with pytest.raises(FileNotFoundError, match="GGUF model file not found"):
        LlamaCppAdapter(tmp_path / "missing.gguf")


def test_llamacpp_adapter_scoring_full_vocab_generation_and_close(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_mod = _build_fake_llamacpp_module(vocab_size=32)
    monkeypatch.setitem(sys.modules, "llama_cpp", fake_mod)

    gguf_file = tmp_path / "dummy.gguf"
    gguf_file.write_bytes(b"GGUF")

    adapter = LlamaCppAdapter(gguf_file, n_ctx=16, n_gpu_layers=0, n_threads=2)
    runtime_ref: RuntimeAdapter = adapter
    assert runtime_ref.capability_tier() == (CapabilityTier.FULL, None)

    meta = adapter.get_metadata()
    assert meta.runtime_name == "llama-cpp-python"
    assert meta.device_class == "cpu"
    assert meta.bos_token_id == 1
    assert meta.eos_token_id == 2
    assert meta.model_identifier == "dummy.gguf"

    prompts = [[1, 4, 5], [1, 6]]
    targets = [[7, 2], [8, 9, 2]]
    snap = adapter.score_teacher_forced(prompts, targets, mass_threshold=0.999, k_max=16)
    assert snap.prompt_offsets.tolist() == [0, 2, 5]

    live = adapter.score_teacher_forced(
        prompts, targets, candidate_ids_per_pos=candidate_ids_from_snapshot(snap)
    )
    assert np.array_equal(snap.token_ids, live.token_ids)

    lp_full, elapsed = adapter.score_full_vocab_logprobs(prompts, targets)
    assert lp_full.shape == (5, 32)
    assert elapsed >= 0.0

    with pytest.raises(ValueError, match="identical length"):
        adapter.score_teacher_forced(prompts, targets[:1])
    with pytest.raises(ValueError, match="identical length"):
        adapter.score_full_vocab_logprobs(prompts, targets[:1])
    with pytest.raises(ValueError, match="exceeds configured n_ctx"):
        adapter.score_teacher_forced([[1] * 12], [[2] * 6])

    items = [
        SuiteItem(
            id="c1",
            skill="factual",
            messages=[ChatMessage(role="user", content="Hi")],
            canonical_target="Hello",
        ),
        SuiteItem(
            id="r1",
            skill="factual",
            prompt="2+2=",
            canonical_target="4",
        ),
    ]
    outs = adapter.generate_greedy(items, max_new_tokens=8, seed=42)
    assert outs == ["chat-reply", "raw:2+2="]

    adapter.close()
    assert adapter.llm is None
