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


def test_example_and_missing_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = CliRunner()
    assert runner.invoke(app, ["check-template"]).exit_code == 2
    assert runner.invoke(app, ["check-template", "--example", "--base", "other"]).exit_code == 2
    monkeypatch.setattr(Sources, "source", lambda self, base: SOURCE)
    monkeypatch.setattr(
        Sources, "header", lambda self, path: read_header(io.BytesIO(fixture()).read)
    )
    res = runner.invoke(app, ["check-template", "--example", "--json"])
    assert res.exit_code == 0
    report = json.loads(res.output)
    assert report["status"] == "MATCH"
    assert report["base"].endswith("@989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
    assert "@91cad51170dc346986eccefdc2dd33a9da36ead9/" in report["gguf"]


def test_ambiguous_settings_and_insertions(tmp_path: Path) -> None:
    header = read_header(io.BytesIO(fixture("Instructions\nhello")).read)
    result = compare_settings(SOURCE, header)
    assert result["findings"][0]["first_difference"]["inserted"] == "Instructions\n"
    del header.metadata["tokenizer.ggml.eos_token_id"]
    assert compare_settings(SOURCE, header)["exit_code"] == 3
    config = tmp_path / "tokenizer_config.json"
    config.write_text('{"chat_template":"first","chat_template":"second"}')
    with pytest.raises(Inconclusive, match="Duplicate"):
        Sources().source(str(tmp_path))


def test_pin_same_branch_once(monkeypatch: pytest.MonkeyPatch) -> None:
    inputs = Sources()
    urls: list[str] = []

    def fetch(url: str) -> bytes:
        urls.append(url)
        return json.dumps({"sha": PIN, "siblings": []}).encode()

    monkeypatch.setattr(inputs, "fetch", fetch)
    assert inputs.pin("org/model") == inputs.pin("org/model@main")
    assert len(urls) == 1


def test_remote_stops_reading_after_header(monkeypatch: pytest.MonkeyPatch) -> None:
    from collections.abc import Iterator

    raw = fixture()
    monkeypatch.setattr(Sources, "pin", lambda self, name: ("org/model", PIN, {"x.gguf"}))

    class Stream(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            yield raw.ljust(65536, b"\0")
            pytest.fail("Reader requested the next block after the header was complete.")

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            206, headers={"Content-Range": "bytes 0-131071/1000000"}, stream=Stream()
        )

    monkeypatch.setattr(
        Sources, "_client", lambda self: httpx.Client(transport=httpx.MockTransport(respond))
    )
    inputs = Sources()
    assert inputs.header("hf://org/model/x.gguf").size == len(raw)
    assert inputs.fetched == 65536


@pytest.mark.parametrize("view", ["blob", "resolve"])
def test_pasted_links(view: str, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = fixture()
    seen = []

    def respond(req: httpx.Request) -> httpx.Response:
        _safe(req)
        seen.append(str(req.url))
        if req.url.path.startswith("/api/"):
            assert req.url.path.endswith("/revision/release-1")
            listing = {
                "sha": PIN,
                "siblings": [
                    {"rfilename": x} for x in ["files/a model.gguf", "tokenizer_config.json"]
                ],
            }
            return httpx.Response(200, stream=httpx.ByteStream(json.dumps(listing).encode()))
        if req.url.path.endswith(".gguf"):
            assert req.headers["range"].startswith("bytes=0-")
            assert str(req.url).endswith(f"/resolve/{PIN}/files/a%20model.gguf")
            return httpx.Response(
                206,
                headers={"Content-Range": f"bytes 0-{len(raw) - 1}/10000"},
                stream=httpx.ByteStream(raw),
            )
        return httpx.Response(200, stream=httpx.ByteStream(json.dumps(SOURCE).encode()))

    monkeypatch.setattr(
        Sources, "_client", lambda self: httpx.Client(transport=httpx.MockTransport(respond))
    )
    result = CliRunner().invoke(
        app,
        [
            "check-template",
            "--json",
            "--base",
            "https://huggingface.co/org/base/tree/release-1?ignored=hidden",
            "--gguf",
            f"https://huggingface.co/org/export/{view}/release-1/files/a%20model.gguf?download=true#hidden",
        ],
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["status"] == "MATCH"
    assert report["base"] == f"org/base@{PIN}"
    assert report["gguf"] == f"hf://org/export@{PIN}/files/a model.gguf"
    assert "hidden" not in result.output and all("?" not in url for url in seen)


@pytest.mark.parametrize(
    "url",
    [
        "https://huggingface.co/owner/model",
        "https://huggingface.co/owner/model/tree/main",
        "https://other.example/org/export/blob/main/test.gguf",
        "https://huggingface.co/user/model/resolve/main/%2E%2E/test.gguf",
        "https://user:hidden@huggingface.co/org/model/blob/main/test.gguf",
        "https://huggingface.co/a/b/blob/main/model.bin",
    ],
)
def test_wrong_link_is_actionable_and_private(url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Sources, "_client", lambda self: pytest.fail("Unexpected HTTP request"))
    report = check_template("https://huggingface.co/org/model", url + "?key=hidden")
    assert report["exit_code"] == 3 and "hidden" not in json.dumps(report)
    assert "link" in report["message"]


def test_helpful_demo_output(tmp_path: Path) -> None:
    runner = CliRunner()
    dest = str(tmp_path / "demo")
    assert runner.invoke(app, ["demo", "--out", dest]).exit_code == 0
    again = runner.invoke(app, ["demo", "--out", dest])
    assert again.exit_code == 1 and "already exists" in again.output
    check = runner.invoke(
        app, ["check-template", "--base", dest, "--gguf", dest + "/custom.gguf", "--strict"]
    )
    assert check.exit_code == 1 and "intentional" in check.output
    assert "Assistant:" in check.output and "Strict mode" in check.output
