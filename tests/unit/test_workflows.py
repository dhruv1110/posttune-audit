"""Exercise the complete CLI using small, deterministic model substitutes."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from posttune_audit import load_suite, pack_adaptive_top_k
from posttune_audit.cli import app
from posttune_audit.core.gguf_header import Header
from posttune_audit.core.schemas import RuntimeMetadata, StageLogprobs
from posttune_audit.core.sources import Sources
from posttune_audit.reference import load_bundle

SHA = "d" * 40
BASE = "org/model@" + SHA


def test_offline_demo(tmp_path: Path) -> None:
    report = invoke(["demo"])
    assert [r["status"] for r in report["examples"]] == ["MATCH", "REVIEW", "REVIEW", "FAIL"]
    path = tmp_path / "show"
    result = CliRunner().invoke(app, ["demo", "--out", str(path)])
    assert "check-template" in result.output
    assert (path / "missing.gguf").is_file()
    assert invoke(["demo", "--out", str(path)], 1)["status"] == "ERROR"


class Tokenizer:
    chat_template = "template"
    bos_token_id = 0
    bos_token = "a"
    eos_token_id = 1
    eos_token = "b"

    def get_vocab(self) -> dict[str, int]:
        return {"a": 0, "b": 1, "c": 2}

    def apply_chat_template(self, *args: Any, **kwargs: Any) -> list[int]:
        return [0] if kwargs["add_generation_prompt"] else [0, 2, 1]


class FakeModel:
    tokenizer = Tokenizer()
    generation_config = SimpleNamespace(eos_token_id=[1])
    config = SimpleNamespace(vocab_size=3)

    def __init__(self, *args: Any, **kwargs: Any):
        self.model = self

    def score_teacher_forced(self, p: list[list[int]], t: list[list[int]]) -> StageLogprobs:
        return pack_adaptive_top_k([np.ones((len(x), 3)) for x in t])

    def get_metadata(self) -> RuntimeMetadata:
        return RuntimeMetadata(
            runtime_name="test",
            runtime_versions={"test": "1"},
            dtype="float16",
            device_class="cpu",
            model_identifier="test",
            chat_template="template",
        )

    def eval(self) -> FakeModel:
        return self

    def merge_and_unload(self, safe_merge: bool) -> FakeModel:
        assert safe_merge
        return self

    def close(self) -> None:
        pass


class Llama:
    metadata = {"tokenizer.chat_template": "template"}

    def __init__(self, **kwargs: Any):
        self.outputs = iter([i.canonical_target for i in load_suite() if i.json_schema])
        self.scores = np.ones((3, 3), dtype=np.float32)

    def eval(self, tokens: list[int]) -> None:
        assert tokens == [0, 2, 1]

    def reset(self) -> None:
        pass

    def create_completion(self, **kwargs: Any) -> dict[str, Any]:
        assert kwargs["prompt"] == [0]
        return {"choices": [{"text": next(self.outputs), "finish_reason": "stop"}]}


def invoke(args: list[str], expected: int = 0) -> dict[str, Any]:
    response = CliRunner().invoke(app, [*args, "--json"])
    assert response.exit_code == expected, (response.output, response.exception)
    obj: dict[str, Any] = json.loads(response.output)
    return obj


@pytest.fixture()
def target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Header:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("posttune_audit.reference.HFAdapter", FakeModel)
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=Llama))
    monkeypatch.setitem(
        sys.modules,
        "peft",
        SimpleNamespace(
            __version__="1",
            PeftModel=SimpleNamespace(from_pretrained=lambda model, *args, **kw: model),
        ),
    )
    Path("test.gguf").write_bytes(b"fixture")
    header = Header(
        {
            "tokenizer.chat_template": "template",
            "tokenizer.ggml.eos_token_id": 1,
            "tokenizer.ggml.bos_token_id": 0,
        },
        ["a", "b", "c"],
        7,
        "a" * 64,
    )
    monkeypatch.setattr(Sources, "header", lambda self, path: header)
    return header


def test_snapshot_check_sweep(target: Header) -> None:
    prefix = ".posttune/references/" + SHA
    args = ["snapshot", "create", "--base", BASE, "--out", prefix, "--offline"]
    saved = invoke(args)
    assert saved["positions"] == 128
    assert saved["file_sizes_bytes"]["base"]["manifest.json"] > 0
    assert invoke([*args[:-2], prefix + ".safetensors", "--offline"], 3)
    assert invoke(args, 1)["status"] == "ERROR"
    cmd = ["check", "--base", BASE, "--target", "test.gguf"]
    result = invoke([*cmd, "--repeats", "5", "--out", "export", "--generate"])
    assert result["generation"]["correct_calls"] == 6
    assert result["generation"]["valid_json"] == 14
    assert result["repeat_spread"]["jsd_lower"]["max"] == 0
    assert result["live"]["jsd"][0] == 0
    assert invoke(["diff", prefix, "export"])["num_positions"] == 128
    shown = CliRunner().invoke(app, ["diff", prefix, "export"])
    assert "0 of 128" in shown.output and "actual answers" in shown.output
    assert invoke(["check", "--target", "test.gguf", "--base", "other/source@" + SHA], 3)
    assert invoke(["check", "--target", "test.gguf", "--base", "org/model"], 3)
    assert CliRunner().invoke(app, ["check", "--target", "test.gguf"]).exit_code == 2
    assert CliRunner().invoke(app, [*cmd, "--generate"]).exit_code == 0
    sweep = ["sweep", "--reference", prefix, "test.gguf", "missing.gguf"]
    assert invoke(sweep, 3)["results"][1]["coverage"] == "UNSUPPORTED"
    assert "unavailable" in CliRunner().invoke(app, sweep).output
    target.metadata["tokenizer.ggml.eos_token_id"] = 9
    assert invoke(cmd, 3)["template"]["status"] == "FAIL"
    target.tokens[1] = "x"
    assert "Vocabulary" in invoke(cmd, 3)["message"]
    Path(prefix + ".inputs.json").write_text("{}")
    assert "integrity" in invoke(cmd, 3)["message"]


def test_four_stages(target: Header) -> None:
    adapter = Path("adapter")
    adapter.mkdir()
    path = adapter / "adapter_config.json"
    path.write_text(json.dumps({"peft_type": "LORA", "base_model_name_or_path": "org/model"}))
    args = [
        "run",
        "--base",
        BASE,
        "--adapter",
        "adapter",
        "--target",
        "test.gguf",
        "--offline",
        "--out",
        "results",
    ]
    assert invoke(args, 3)
    (adapter / "adapter_model.safetensors").touch()
    report = invoke(args)
    assert [s["to"] for s in report["transitions"]] == ["adapter", "merged", "quant"]
    assert load_bundle(Path("results/merged"))[1].merge_method == "naive"
    assert json.loads(Path("results/report.json").read_text()) == report
    assert set(report["file_sizes_bytes"]) == {"base", "adapter", "merged", "quant"}
    shown = CliRunner().invoke(app, [*args[:-1], "another"])
    assert shown.exit_code == 0 and "Saved" in shown.output
    path.write_text("{}")
    assert invoke([*args[:-1], "invalid"], 3)["status"] == "INCONCLUSIVE"


def test_missing_reference(target: Header, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Sources, "source", lambda self, name: {})
    report = invoke(["check", "--target", "test.gguf", "--base", BASE], 3)
    assert "snapshot create" in report["message"]
    assert report["coverage"] == "TEMPLATE-ONLY"
    for name in ("bad", "org/model@main"):
        assert invoke(["snapshot", "create", "--offline", "--base", name, "--out", "r"], 3)
