"""Review pinned public metadata without downloading models or running inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from posttune_audit.core.sources import Sources
from posttune_audit.templates import check_template

MODELS = [
    ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct-GGUF"),
    ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct-GGUF"),
    ("HuggingFaceTB/SmolLM2-360M-Instruct", "bartowski/SmolLM2-360M-Instruct-GGUF"),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "bartowski/SmolLM2-1.7B-Instruct-GGUF"),
]


def select() -> list[dict[str, str]]:
    selected = []
    for source, target in MODELS:
        _, a, _ = Sources().pin(source)
        _, b, files = Sources().pin(target)
        for suffix in ("q4_k_m", "q5_k_m", "q8_0"):
            (filename,) = [name for name in files if name.lower().endswith(suffix + ".gguf")]
            selected.append({"base": f"{source}@{a}", "gguf": f"hf://{target}@{b}/{filename}"})
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Pinned sample or new file for --select.")
    parser.add_argument("--select", action="store_true", help="Freeze revisions without scoring.")
    args = parser.parse_args()
    if args.select:
        rows = select()
        with args.manifest.open("x", encoding="utf-8") as file:
            json.dump(rows, file, indent=2)
            file.write("\n")
        return
    for item in json.loads(args.manifest.read_text(encoding="utf-8")):
        if not item["gguf"].startswith("hf://"):
            raise ValueError("Expected public Hugging Face files.")
        print(json.dumps(check_template(**item), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
