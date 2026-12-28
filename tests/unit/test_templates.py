"""Test byte limits, comparison decisions and the public command without a network."""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from posttune_audit.cli import app
from posttune_audit.core.gguf_header import MAX_HEADER, Inconclusive, read_header
from posttune_audit.core.sources import Sources, _safe
from posttune_audit.templates import check_template, compare_settings

SOURCE = {
    "eos_token": "end",
    "added_tokens_decoder": {"1": {"content": "end"}},
    "chat_template": "hello",
    "add_bos_token": True,
}
PIN = "1" * 40


def string(text: str) -> bytes:
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def fixture(template: str | None = "hello", eos: int = 1, extra: bytes = b"") -> bytes:
    values = [
        string("tokenizer.ggml.tokens")
        + struct.pack("<IIQ", 9, 8, 2)
        + string("start")
        + string("end"),
        string("tokenizer.ggml.eos_token_id") + struct.pack("<II", 4, eos),
        string("tokenizer.ggml.add_bos_token") + struct.pack("<I?", 7, True),
        string("ignored") + struct.pack("<IIQI", 9, 4, 1, 2),
        string("merges") + struct.pack("<IIQ", 9, 8, 1) + string("a b"),
    ]
    if template is not None:
        values.append(string("tokenizer.chat_template") + struct.pack("<I", 8) + string(template))
    if extra:
        values.append(extra)
    return struct.pack("<4sIQQ", b"GGUF", 3, 0, len(values)) + b"".join(values)


def test_command(tmp_path: Path) -> None:
    src = tmp_path / "tokenizer_config.json"
    src.write_text(json.dumps(SOURCE))
    dst = tmp_path / "test.gguf"
    args = ["check-template", "--base", str(tmp_path), "--gguf", str(dst)]
    runner = CliRunner()
    for data, status, code in [
        (fixture(), "MATCH", 0),
        (fixture(None), "REVIEW", 0),
        (fixture("hello \n"), "REVIEW", 0),
        (fixture(eos=0), "REVIEW", 0),
        (fixture(eos=2), "FAIL", 1),
        (b"bad", "INCONCLUSIVE", 3),
    ]:
        dst.write_bytes(data)
        res = runner.invoke(app, [*args, "--json"])
        assert res.exit_code == code, res.output
        assert json.loads(res.output)["status"] == status
        res = runner.invoke(app, [*args, "--strict"])
        assert res.exit_code == (1 if status == "REVIEW" else code)
        assert status in res.output
    dst.write_bytes(fixture())
    src.unlink()
    assert check_template(str(tmp_path), str(dst))["exit_code"] == 3
    assert check_template("./no-such-directory", str(dst))["coverage"] == "TEMPLATE-ONLY"
    assert check_template(str(tmp_path), "hf://bad")["coverage"] == "UNSUPPORTED"


def test_extra_stops_are_visible_without_assuming_server_behavior() -> None:
    header = read_header(io.BytesIO(fixture()).read)
    config = {**SOURCE, "generation_eos": [1, 0], "stop_strings": ["done"]}
    report = compare_settings(config, header)
    assert report["status"] == "MATCH"
    assert report["unchecked_values"]["additional_stop_ids"]["source"] == [0]
    assert "stop_strings" in report["skipped"]
    header.metadata["tokenizer.ggml.eot_token_id"] = 0
    report = compare_settings({**config, "eot_token_id": 0}, header)
    assert "additional_stop_ids" not in report["skipped"]
    assert compare_settings({**config, "generation_eos": [1, -1]}, header)["exit_code"] == 3
    header.metadata["tokenizer.ggml.eot_token_id"] = 55
    assert compare_settings(config, header)["status"] == "FAIL"


def test_settings() -> None:
    header = read_header(io.BytesIO(fixture()).read)
    optional = compare_settings({**SOURCE, "add_bos_token": None}, header, strict=True)
    assert optional["status"] == "MATCH"
    assert optional["unchecked_values"]["add_bos_token"] == {"source": None, "export": True}
    configs: list[dict[str, object]] = [
        {"add_bos_token": False},
        {"add_bos_token": 1},
        {"eos_token_id": 0},
        {"generation_eos": [1, 0]},
        {"eos_token": {"content": "end"}},
    ]
    for cfg, expected in zip(
        configs, ["REVIEW", "INCONCLUSIVE", "REVIEW", "MATCH", "MATCH"], strict=True
    ):
        report = compare_settings({**SOURCE, **cfg}, header)
        assert report["status"] == expected
    header.tokens.clear()
    assert compare_settings(SOURCE, header)["status"] == "INCONCLUSIVE"
    header.metadata["tokenizer.chat_template"] = False
    assert compare_settings(SOURCE, header)["exit_code"] == 3


@pytest.mark.parametrize(
    "data",
    [
        b"FUGG",
        fixture()[:-3],
        fixture()[:24] + struct.pack("<Q", MAX_HEADER + 1),
        fixture(extra=string("split.count") + struct.pack("<IH", 2, 2)),
        fixture(extra=string("ignored") + struct.pack("<I", 99)),
        fixture(extra=string("x") + struct.pack("<I", 99)),
        fixture(extra=string("x") + struct.pack("<IB", 7, 2)),
        fixture(extra=string("x") + struct.pack("<IIQ", 9, 8, 1000001)),
        fixture(extra=string("x") + struct.pack("<IIQ", 9, 9, 1)),
        struct.pack("<4sIQQ", b"GGUF", 3, 0, 70000),
    ],
)
def test_invalid(data: bytes) -> None:
    with pytest.raises(Inconclusive):
        read_header(io.BytesIO(data).read)


def test_public(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = fixture()
    status = 206

    def respond(req: httpx.Request) -> httpx.Response:
        _safe(req)
        path = req.url.path
        if path.startswith("/api/"):
            if status == 404:
                return httpx.Response(404)
            if status == 500:
                raise httpx.ReadTimeout("timeout")
            body = json.dumps(
                {
                    "sha": PIN,
                    "siblings": [
                        {"rfilename": x}
                        for x in ("model.gguf", "tokenizer_config.json", "chat_template.jinja")
                    ],
                }
            ).encode()
        else:
            assert PIN in path
            if path.endswith(".gguf"):
                assert req.headers["range"] == f"bytes=0-{MAX_HEADER - 1}"
                headers = {"Content-Range": f"bytes 0-{len(raw) - 1}/{len(raw) + 100}"}
                return httpx.Response(status, headers=headers, stream=httpx.ByteStream(raw))
            body = b"hello" if path.endswith(".jinja") else json.dumps(SOURCE).encode()
        return httpx.Response(200, stream=httpx.ByteStream(body))

    monkeypatch.setattr(
        Sources, "_client", lambda self: httpx.Client(transport=httpx.MockTransport(respond))
    )
    remote = "hf://org/model@main/model.gguf"
    result = check_template("org/model", remote)
    assert result["status"] == "MATCH", result
    assert PIN in result["rerun"] and result["fetched_bytes"] > len(raw)
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(SOURCE))
    file = tmp_path / "model.gguf"
    file.write_bytes(raw + b"tensor")
    local = check_template(str(tmp_path), str(file))
    assert local["findings"] == result["findings"]
    assert local["header_bytes"] == len(raw)
    assert check_template("org/model", remote + "x.gguf")["exit_code"] == 3
    for http_status, code in [(200, 3), (404, 3), (500, 1)]:
        status = http_status
        assert check_template("org/model", remote)["exit_code"] == code


def test_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    s = Sources()
    with pytest.raises(Inconclusive):
        s.pin("../org")
    with pytest.raises(Inconclusive):
        _safe(httpx.Request("GET", "https://example.org"))
    s.start -= 61
    with pytest.raises(TimeoutError):
        s.fetch("https://huggingface.co")
    monkeypatch.setattr(s, "fetch", lambda url: b"{}")
    with pytest.raises(Inconclusive):
        s.pin("org/model")
