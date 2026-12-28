"""Create a small, zero-change adapter for the Qwen 7B pipeline control."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from peft import LoraConfig
from safetensors.numpy import save_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New folder for this synthetic adapter.")
    path = parser.parse_args().out
    path.mkdir(parents=True, exist_ok=False)
    cfg = LoraConfig(
        r=1,
        lora_alpha=1,
        target_modules=["q_proj"],
        layers_to_transform=[0],
        bias="none",
        task_type="CAUSAL_LM",
        base_model_name_or_path="Qwen/Qwen2.5-7B-Instruct",
        revision="a09a35458c702b33eeacc393d103063234e8bc28",
    )
    cfg.save_pretrained(path)
    # Multiplication by the zero matrix keeps the original weights unchanged.
    stem = "base_model.model.model.layers.0.self_attn.q_proj."
    save_file(
        {
            stem + "lora_A.weight": np.ones((1, 3584), dtype=np.float16),
            stem + "lora_B.weight": np.zeros((3584, 1), dtype=np.float16),
        },
        str(path / "adapter_model.safetensors"),
    )


if __name__ == "__main__":
    main()
