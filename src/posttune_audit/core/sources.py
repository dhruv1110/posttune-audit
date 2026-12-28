"""Load public, revision-pinned metadata or read the same files offline."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlsplit

import httpx

from .gguf_header import MAX_HEADER, Header, Inconclusive, read_header

HUB = "https://huggingface.co"
CONFIG_LIMIT = 2 * 1024 * 1024
FILES = ("tokenizer_config.json", "config.json", "generation_config.json", "chat_template.jinja")
REPO = re.compile(r"([\w.-]+/[\w.-]+)(?:@([\w.-]+))?", re.ASCII)


def hub_input(value: str, *, file: bool = False) -> str:
    """Turn a copied Hub link into a model ID or a file reference. Never fetch the pasted URL."""
    if "://" not in value or value.startswith("hf://"):
        return value
    try:
        link = urlsplit(value)
    except ValueError as exc:
        raise Inconclusive("Copy a public model or file link from huggingface.co.") from exc
    if link.scheme != "https" or link.netloc.lower() not in {"huggingface.co", "hf.co"}:
        raise Inconclusive("Use a public https://huggingface.co link or a local path.")
    parts = link.path.removeprefix("/").removesuffix("/").split("/")
    parts = [unquote(s) for s in parts]
    if len(parts) < 2 or any(
        p in {"", ".", ".."} or not re.fullmatch(r"[\w.-]+", p, re.ASCII) for p in parts[:4]
    ):
        raise Inconclusive("Check the model name, revision and file path in your Hub link.")
    repo = "/".join(parts[:2])
    if file:
        if (
            len(parts) < 5
            or parts[2] not in {"blob", "resolve"}
            or not parts[-1].lower().endswith(".gguf")
        ):
            raise Inconclusive(
                "Open Files and versions on Hugging Face and copy the link to one .gguf file."
            )
        if any("/" in name for name in parts[4:]):
            raise Inconclusive("Copy the complete file link including any subfolders.")
        return f"hf://{repo}@{parts[3]}/{'/'.join(parts[4:])}"
    if len(parts) == 2:
        return repo
    if len(parts) == 4 and parts[2] == "tree":
        return f"{repo}@{parts[3]}"
    raise Inconclusive("For --base, copy the source model page from Hugging Face.")


def report_input(value: str) -> str:
    """Keep credentials and query strings out of reports when a URL fails validation."""
    if "://" in value and (not value.startswith("hf://") or "?" in value or "#" in value):
        return "[unresolved Hub link]"
    return value


def _safe(request: httpx.Request) -> None:
    host = request.url.host
    if request.url.scheme != "https" or not (
        host in ("huggingface.co", "hf.co") or host.endswith((".huggingface.co", ".hf.co"))
    ):
        raise Inconclusive("Unexpected Hub redirect. Use a local copy.")


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise Inconclusive("Duplicate configuration keys. Provide an unambiguous source.")
    return result


def _object(data: bytes) -> dict[str, Any]:
    value = json.loads(data, object_pairs_hook=_unique)
    if not isinstance(value, dict):
        raise Inconclusive("Expected a JSON configuration object.")
    json.dumps(value, allow_nan=False)
    return value


class Sources:
    """One network budget per inspection. Local paths do not open a connection."""

    def __init__(self) -> None:
        self.fetched = 0
        self.start = time.monotonic()
        self.base = ""
        self.target = ""
        self._pins: dict[tuple[str, str], tuple[str, str, set[str]]] = {}

    def _budget(self) -> None:
        if time.monotonic() - self.start > 60:
            raise TimeoutError("Hub metadata time limit reached. Retry or use a local copy.")

    def _client(self) -> httpx.Client:
        return httpx.Client(
            timeout=12,
            follow_redirects=True,
            max_redirects=5,
            event_hooks={"request": [_safe]},
            headers={"Accept-Encoding": "identity"},
            transport=httpx.HTTPTransport(retries=1),
        )

    def fetch(self, url: str) -> bytes:
        self._budget()
        data = bytearray()
        with self._client() as client, client.stream("GET", url) as response:
            response.raise_for_status()
            for block in response.iter_raw(65536):
                self._budget()
                self.fetched += len(block)
                if len(data) + len(block) > CONFIG_LIMIT:
                    raise Inconclusive("Hub configuration exceeds 2 MiB.")
                data.extend(block)
        return bytes(data)

    def pin(self, name: str) -> tuple[str, str, set[str]]:
        match = REPO.fullmatch(name)
        if not match or any(p in (".", "..") for p in re.split("[/@]", name)):
            raise Inconclusive("Use a local folder or owner/model@revision.")
        repo, rev = match.groups()
        key = (repo, rev or "main")
        if key in self._pins:
            return self._pins[key]
        data = _object(self.fetch(f"{HUB}/api/models/{repo}/revision/{rev or 'main'}"))
        sha = data.get("sha")
        if not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{40}", sha):
            raise Inconclusive("Could not resolve a fixed model revision.")
        if rev and re.fullmatch("[0-9a-f]{40}", rev) and sha != rev:
            raise Inconclusive("Hub returned an unexpected revision.")
        self._pins[key] = (repo, sha, {f["rfilename"] for f in data["siblings"]})
        return self._pins[key]

    def source(self, base: str) -> dict[str, Any]:
        remote = "://" in base
        base = hub_input(base)
        folder = Path(base)
        raw = {}
        if not remote and folder.is_dir():
            self.base = str(folder.resolve())
            for name in FILES:
                path = folder / name
                if path.is_file():
                    with path.open("rb") as f:
                        raw[name] = f.read(CONFIG_LIMIT + 1)
                    if len(raw[name]) > CONFIG_LIMIT:
                        raise Inconclusive("Local configuration exceeds 2 MiB.")
        else:
            if base.startswith((".", "/", "~")):
                raise Inconclusive("Local source directory was not found.")
            repo, sha, listing = self.pin(base)
            self.base = f"{repo}@{sha}"
            for name in FILES:
                if name in listing:
                    raw[name] = self.fetch(f"{HUB}/{repo}/resolve/{sha}/{name}")
        data: dict[str, Any] = {}
        for name in ("config.json", "generation_config.json", "tokenizer_config.json"):
            if name in raw:
                config = _object(raw[name])
                if name == "generation_config.json":
                    data["generation_eos"] = config.pop("eos_token_id", None)
                data.update({key: value for key, value in config.items() if value is not None})
        if "chat_template.jinja" in raw:
            data["chat_template"] = raw["chat_template.jinja"].decode()
        return data

    def header(self, target: str) -> Header:
        target = hub_input(target, file=True)
        if not target.startswith("hf://"):
            if not Path(target).is_file():
                raise Inconclusive(
                    "GGUF file not found. Check the path or paste a Hugging Face file link."
                )
            self.target = str(Path(target).resolve())
            with Path(target).open("rb") as file:
                return read_header(file.read)
        parts = target[5:].split("/", 2)
        if (
            len(parts) != 3
            or not re.fullmatch(r"[\w./+() -]+\.gguf", parts[2], re.IGNORECASE)
            or any(p in ("", ".", "..") for p in target[5:].split("/"))
        ):
            raise Inconclusive("Check the .gguf file link in Files and versions on Hugging Face.")
        repo, sha, files = self.pin("/".join(parts[:2]))
        filename = parts[2]
        self.target = f"hf://{repo}@{sha}/{filename}"
        if filename not in files:
            raise Inconclusive("GGUF file missing at this revision.")
        url = f"{HUB}/{repo}/resolve/{sha}/{quote(filename)}"
        self._budget()
        headers = {"Range": f"bytes=0-{MAX_HEADER - 1}"}
        with self._client() as client, client.stream("GET", url, headers=headers) as response:
            response.raise_for_status()
            span = re.fullmatch(r"bytes 0-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if (
                response.status_code != 206
                or not span
                or int(span[1]) >= MAX_HEADER
                or int(span[1]) >= int(span[2])
                or response.headers.get("Content-Encoding", "identity") != "identity"
            ):
                raise Inconclusive("Server did not honor the byte range. Use a local file.")
            data = bytearray()
            position = 0
            chunks = response.iter_raw(65536)

            def read(n: int) -> bytes:
                nonlocal position
                end = position + n
                while len(data) < end:
                    self._budget()
                    chunk = next(chunks, b"")
                    self.fetched += len(chunk)
                    if not chunk or len(data) + len(chunk) > int(span[1]) + 1:
                        raise Inconclusive("Incomplete or inconsistent remote range.")
                    data.extend(chunk)
                position = end
                return bytes(data[end - n : end])

            return read_header(read)
