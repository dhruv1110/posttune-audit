"""Compare file settings without executing model code or chat templates."""

from __future__ import annotations

import hashlib
import json
import shlex
import time
from typing import Any

import httpx

from . import __version__
from .core.gguf_header import Header, Inconclusive
from .core.sources import Sources, report_input

Report = dict[str, Any]
ORDER = ("MATCH", "REVIEW", "FAIL", "INCONCLUSIVE")


def _excerpt(a: str, b: str) -> tuple[str, str, Report]:
    pos = next(
        (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b))
    )
    start = max(0, pos - 30)
    change: Report = {"character": pos + 1}
    # Only call text an insertion when removing it restores the entire source.
    extra = len(b) - len(a)
    if extra > 0 and a[pos:] == b[pos + extra :]:
        change["inserted"] = b[pos : pos + min(extra, 120)]
        change["truncated"] = extra > 120
    return a[start : pos + 90], b[start : pos + 90], change


def _special(source: Report, name: str) -> tuple[Any, Any]:
    text = source.get(name + "_token")
    if isinstance(text, dict):
        text = text.get("content")
    ids = source.get(name + "_token_id")
    if ids is None and name == "eos":
        ids = source.get("generation_eos")
    if isinstance(ids, list):
        ids = ids[0] if ids else None
    for k, v in source.get("added_tokens_decoder", {}).items():
        if isinstance(v, dict) and v.get("content") is not None:
            if text is not None and text == v["content"] and ids is None:
                ids = int(k)
            if text is None and str(ids) == k:
                text = v["content"]
    return ids, text


def compare_settings(source: Report, header: Header, strict: bool = False) -> Report:
    """Compare known chat settings. Leave optional, undeclared settings unchecked."""
    meta = header.metadata
    findings: list[Report] = []
    skipped: list[str] = []
    partial: Report = {}

    def add(field: str, status: str, src: Any, dst: Any, action: str = "") -> None:
        findings.append(
            {
                "field": field,
                "code": f"{field}.{status.lower()}",
                "status": status,
                "source": src,
                "export": dst,
                "next_step": action,
            }
        )

    original = source.get("chat_template")
    template = meta.get("tokenizer.chat_template")
    if not isinstance(original, str) or not original.strip():
        add(
            "template",
            "INCONCLUSIVE",
            None,
            bool(template),
            "Provide the intended source with one chat template.",
        )
    elif template is None:
        add(
            "template",
            "REVIEW",
            "present",
            None,
            "Template missing. Check whether the server supplies its own template.",
        )
    elif not isinstance(template, str):
        add("template", "INCONCLUSIVE", "present", None, "Check the GGUF template type.")
    elif original != template:
        before, after, change = _excerpt(original, template)
        add(
            "template",
            "REVIEW",
            before,
            after,
            "The model may receive a different prompt. Check the formatting and any added "
            "instructions with the publisher.",
        )
        findings[-1]["first_difference"] = change
    else:
        add("template", "MATCH", "identical", "identical")

    for name in ("eos", "bos", "eot"):
        key = name + "_token_id"
        idx = meta.get("tokenizer.ggml." + key)
        expected, text = _special(source, name)
        if name == "eot" and idx is None and expected is None and text is None:
            continue
        src = {"id": expected, "text": text}
        actual = None
        if idx is not None and (
            type(idx) is not int or idx < 0 or (header.tokens and idx >= len(header.tokens))
        ):
            add(name, "FAIL", src, idx, "Invalid token ID. Re-export with the intended tokenizer.")
            continue
        if idx is not None and header.tokens:
            actual = header.tokens[idx]
        dst = {"id": idx, "text": actual}
        if text is not None and (not isinstance(text, str) or not text):
            add(name, "INCONCLUSIVE", src, dst, "Provide a valid source token.")
        elif name != "eos" and expected is None and text is None:
            skipped.append(name)
            partial[name] = {"source": src, "export": dst}
        elif expected is not None and (type(expected) is not int or expected < 0):
            add(name, "INCONCLUSIVE", src, dst, "Check the source token ID.")
        elif (
            (expected is None and not text)
            or (idx is not None and not header.tokens)
            or (name == "eos" and idx is None)
        ):
            add(
                name,
                "INCONCLUSIVE",
                src,
                dst,
                "Provide the source token mapping, export token ID and GGUF vocabulary.",
            )
        elif (
            idx is None
            or (expected is not None and idx != expected)
            or (text is not None and text != actual)
        ):
            action = (
                "Replies may stop at a different point. Check the server's stop settings."
                if name in ("eos", "eot")
                else "Check how the server marks the start of a message."
            )
            add(name, "REVIEW", src, dst, action)
        else:
            add(name, "MATCH", src, dst)
    for key in ("add_bos_token", "add_eos_token"):
        a, b = source.get(key), meta.get("tokenizer.ggml." + key)
        if (a is not None and type(a) is not bool) or (b is not None and type(b) is not bool):
            add(key, "INCONCLUSIVE", a, b, "Expected a boolean setting.")
        elif a is None or b is None:
            skipped.append(key)
            partial[key] = {"source": a, "export": b}
        elif a is not b:
            add(key, "REVIEW", a, b, "Check automatic insertion in your runtime.")
        else:
            add(key, "MATCH", a, b)
    # A server can stop on additional tokens or strings outside the GGUF settings.
    stops = source.get("generation_eos")
    if stops is None:
        stops = source.get("eos_token_id")
    if stops is None:
        stops = _special(source, "eos")[0]
    if stops is not None:
        ids = stops if isinstance(stops, list) else [stops]
        declared = [meta.get(f"tokenizer.ggml.{key}_token_id") for key in ("eos", "eot")]
        if not ids or any(type(i) is not int or i < 0 for i in ids):
            add("stop_ids", "INCONCLUSIVE", stops, declared, "Check the source stop token IDs.")
        elif any(i not in declared for i in ids):
            skipped.append("additional_stop_ids")
            partial["additional_stop_ids"] = {
                "source": [i for i in ids if i not in declared],
                "export": None,
            }
    if source.get("stop_strings"):
        skipped.append("stop_strings")
        partial["stop_strings"] = {"source": source["stop_strings"], "export": None}
    status = max((f["status"] for f in findings), key=ORDER.index)
    return {
        "status": status,
        "findings": findings,
        "skipped": skipped,
        "unchecked_values": partial,
        "exit_code": 3
        if status == "INCONCLUSIVE"
        else int(status == "FAIL" or (strict and status == "REVIEW")),
        "source_stop_ids": stops,
        "source_stop_strings": source.get("stop_strings"),
        "export_end_of_turn": meta.get("tokenizer.ggml.eot_token_id"),
        "header_sha256": header.sha256,
        "header_bytes": header.size,
    }


def check_template(base: str, gguf: str, strict: bool = False) -> Report:
    """Return a JSON-ready report. Remote references resolve to fixed revisions."""
    inputs = Sources()
    result: Report = {
        "schema_version": 1,
        "version": __version__,
        "coverage": "UNSUPPORTED",
        "strict": strict,
        "native_rendering": False,
        "generation": False,
        "findings": [],
    }
    try:
        header = inputs.header(gguf)
        result.update(
            coverage="TEMPLATE-ONLY",
            header_bytes=header.size,
            header_sha256=header.sha256,
            template_present=bool(header.metadata.get("tokenizer.chat_template")),
            export_eos_id=header.metadata.get("tokenizer.ggml.eos_token_id"),
        )
        source = inputs.source(base)
        result.update(compare_settings(source, header, strict))
        result["source_settings_sha256"] = hashlib.sha256(
            json.dumps(source, sort_keys=True).encode()
        ).hexdigest()
    except (httpx.TimeoutException, TimeoutError, httpx.TransportError):
        result.update(
            status="ERROR",
            exit_code=1,
            error="network",
            message="Network request failed. Retry or use a local copy.",
        )
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        unavailable = status in (401, 403, 404, 416)
        result.update(
            status="INCONCLUSIVE" if unavailable else "ERROR",
            exit_code=3 if unavailable else 1,
            error=f"http_{status}",
            message=f"Hub returned HTTP {status}. Check the revision or use local files.",
        )
    except (
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RecursionError,
        OSError,
        httpx.HTTPError,
    ) as exc:
        result.update(
            status="INCONCLUSIVE",
            exit_code=3,
            error="input",
            message=str(exc)
            if isinstance(exc, Inconclusive)
            else "Missing or invalid input. Check paths, metadata and access.",
        )
    result.update(
        fetched_bytes=inputs.fetched,
        elapsed_seconds=round(time.monotonic() - inputs.start, 3),
        base=inputs.base or report_input(base),
        gguf=inputs.target or report_input(gguf),
    )
    args = ["posttune-audit", "check-template", "--base", result["base"], "--gguf", result["gguf"]]
    result["rerun"] = shlex.join(args + (["--strict"] if strict else []))
    return result
