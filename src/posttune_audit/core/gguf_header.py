"""Read bounded GGUF v3 metadata without loading tensors or running templates."""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

MAX_HEADER = 16 * 1024 * 1024
MAX_TOKENS = 1_000_000
_FORMATS = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}


class Inconclusive(ValueError):
    """The input does not support the requested comparison."""


@dataclass
class Header:
    metadata: dict[str, Any]
    tokens: list[str]
    size: int
    sha256: str


class _Reader:
    def __init__(self, read: Callable[[int], bytes]):
        self.read = read
        self.pos = 0
        self.digest = hashlib.sha256()

    def take(self, n: int) -> bytes:
        if n > MAX_HEADER - self.pos:
            raise Inconclusive("GGUF metadata exceeds the 16 MiB inspection limit.")
        data = self.read(n)
        if len(data) != n:
            raise Inconclusive("Truncated GGUF metadata. Verify the file or revision.")
        self.pos += n
        self.digest.update(data)
        return data

    def number(self, fmt: str) -> int:
        return int(struct.unpack("<" + fmt, self.take(struct.calcsize("<" + fmt)))[0])

    def string(self) -> str:
        return self.take(self.number("Q")).decode("utf-8")

    def value(self, kind: int, key: str) -> Any:
        if kind == 8:
            return self.string()
        if kind in _FORMATS:
            fmt = "<" + _FORMATS[kind]
            data = self.take(struct.calcsize(fmt))
            if kind == 7 and data not in (b"\x00", b"\x01"):
                raise Inconclusive("Invalid GGUF boolean.")
            value = struct.unpack(fmt, data)[0]
            if isinstance(value, float) and not math.isfinite(value):
                raise Inconclusive("Non-finite GGUF metadata value.")
            return value
        if kind != 9:
            raise Inconclusive("Unsupported GGUF metadata type.")
        item, count = self.number("I"), self.number("Q")
        if count > MAX_TOKENS:
            raise Inconclusive("Metadata array exceeds the inspection limit.")
        if item == 8:
            if key == "tokenizer.ggml.tokens":
                return [self.string() for _ in range(count)]
            for _ in range(count):
                self.take(self.number("Q"))
        elif item in _FORMATS:
            self.take(count * struct.calcsize("<" + _FORMATS[item]))
        else:
            raise Inconclusive("Unsupported nested GGUF metadata.")
        return None


def read_header(read: Callable[[int], bytes]) -> Header:
    """Consume only the metadata from a local file or a bounded remote reader."""
    stream = _Reader(read)
    if stream.take(4) != b"GGUF" or stream.number("I") != 3:
        raise Inconclusive("Expected a little-endian GGUF v3 file.")
    stream.take(8)  # Tensor count. The tensor directory follows the metadata.
    pairs = stream.number("Q")
    if pairs > 65536:
        raise Inconclusive("Too many GGUF metadata entries.")
    metadata: dict[str, Any] = {}
    for _ in range(pairs):
        key = stream.string()
        if len(key) > 65535 or key in metadata:
            raise Inconclusive("Invalid or duplicate GGUF key.")
        metadata[key] = stream.value(stream.number("I"), key)
    if metadata.get("split.count", 1) != 1 or metadata.get("split.no", 0) != 0:
        raise Inconclusive("Split GGUF files require a merged local copy.")
    if any(k.startswith("tokenizer.chat_template.") for k in metadata):
        raise Inconclusive("Multiple named chat templates need a manual selection.")
    tokens = metadata.pop("tokenizer.ggml.tokens", [])
    if not isinstance(tokens, list):
        raise Inconclusive("Invalid GGUF vocabulary.")
    return Header(metadata, tokens, stream.pos, stream.digest.hexdigest())
