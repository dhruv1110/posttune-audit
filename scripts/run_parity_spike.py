"""Gate-0 Parity Spike runner (docs/research/protocol.md).

Measures exact two-sided JSD/TVD interval containment, KLD lower-bound soundness,
CSR <20 MB snapshot sizes, upstream llama-perplexity KLD cross-check, cross-runtime
HF vs. llama.cpp parity, and Factor 5 replicate hardware spread on Qwen2.5-7B-Instruct.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from posttune_audit import __version__
from posttune_audit.adapters.hf import HFAdapter
from posttune_audit.adapters.llamacpp import LlamaCppAdapter
from posttune_audit.core.hashing import (
    compute_chat_template_hash,
    compute_suite_hash,
    compute_tokenizer_hash,
)
from posttune_audit.core.packing import candidate_ids_from_snapshot
from posttune_audit.core.schemas import StageName
from posttune_audit.core.snapshot import (
    save_snapshot,
    sha256_file,
    summarize_stage_logprobs,
)
from posttune_audit.core.suite import extract_teacher_forced_ids, load_suite
from posttune_audit.metrics.divergence import (
    compare_live,
    compare_snapshots,
    compute_full_vocab_reference,
)

DEFAULT_BASE_REPO = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_GGUF_REPO = "Qwen/Qwen2.5-7B-Instruct-GGUF"
DEFAULT_QUANTS = ("Q8_0", "Q5_K_M", "Q4_K_M")


def _run_cmd(cmd: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    print(f"[cmd] {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=cwd, check=True, text=True, capture_output=True)


def _ensure_ggufs(
    *,
    base_repo: str,
    gguf_repo: str,
    quants: tuple[str, ...],
    cache_dir: Path,
    base_revision: str | None,
) -> tuple[str, dict[str, Path]]:
    """Resolve pinned HF base revision and prepare F16 + quantized GGUF artifacts."""
    from huggingface_hub import HfApi, hf_hub_download, list_repo_files

    api = HfApi()
    info = api.model_info(base_repo, revision=base_revision)
    pinned_base_sha = str(info.sha)
    print(f"[spike] Pinned {base_repo} @ {pinned_base_sha}", flush=True)

    gguf_dir = cache_dir / "ggufs"
    gguf_dir.mkdir(parents=True, exist_ok=True)

    # Check if official GGUF repo has fp16 (possibly split) or pre-built quants
    files = list(list_repo_files(gguf_repo))
    gguf_paths: dict[str, Path] = {}

    # Prefer official fp16 GGUF (merge split parts with llama-gguf-split if split),
    # then derive Q8_0 / Q5_K_M / Q4_K_M via llama-quantize so every quant shares
    # the exact same FP16 source weights.
    fp16_target = gguf_dir / "qwen2.5-7b-instruct-fp16.gguf"
    if not fp16_target.exists():
        fp16_single = [f for f in files if f.lower().endswith("fp16.gguf")]
        fp16_splits = sorted(
            f for f in files if "fp16-" in f.lower() and f.lower().endswith(".gguf")
        )
        if fp16_single:
            print(f"[spike] Downloading single FP16 GGUF {fp16_single[0]}...", flush=True)
            dl = Path(
                hf_hub_download(
                    repo_id=gguf_repo,
                    filename=fp16_single[0],
                    local_dir=str(gguf_dir),
                )
            )
            if dl != fp16_target:
                shutil.copy2(dl, fp16_target)
        elif fp16_splits:
            print(f"[spike] Downloading {len(fp16_splits)} split FP16 GGUF shards...", flush=True)
            downloaded_shards: list[Path] = []
            for shard in fp16_splits:
                dl = Path(
                    hf_hub_download(
                        repo_id=gguf_repo,
                        filename=shard,
                        local_dir=str(gguf_dir),
                    )
                )
                downloaded_shards.append(dl)
            gguf_split_bin = (
                shutil.which("llama-gguf-split") or "/opt/homebrew/bin/llama-gguf-split"
            )
            _run_cmd([gguf_split_bin, "--merge", str(downloaded_shards[0]), str(fp16_target)])
        else:
            raise RuntimeError(f"Could not find FP16 GGUF in {gguf_repo}; available files: {files}")

    gguf_paths["FP16"] = fp16_target
    quantize_bin = shutil.which("llama-quantize") or "/opt/homebrew/bin/llama-quantize"

    for q in quants:
        q_path = gguf_dir / f"qwen2.5-7b-instruct-{q.lower()}.gguf"
        if not q_path.exists():
            print(f"[spike] Quantizing FP16 -> {q} via llama-quantize...", flush=True)
            _run_cmd([quantize_bin, str(fp16_target), str(q_path), q])
        gguf_paths[q] = q_path

    return pinned_base_sha, gguf_paths


def _run_llama_perplexity_kld(
    *,
    fp16_gguf: Path,
    quant_ggufs: dict[str, Path],
    corpus_path: Path,
    out_dir: Path,
    n_ctx: int,
) -> dict[str, dict[str, float | str]]:
    """Cross-check full-vocab KLD using upstream llama-perplexity --kl-divergence."""
    ppl_bin = shutil.which("llama-perplexity") or "/opt/homebrew/bin/llama-perplexity"
    kld_file = out_dir / "fp16_reference.kld"

    if not kld_file.exists():
        print("[spike] Generating reference .kld via llama-perplexity...", flush=True)
        _run_cmd(
            [
                ppl_bin,
                "-m",
                str(fp16_gguf),
                "-f",
                str(corpus_path),
                "-c",
                str(n_ctx),
                "-ngl",
                "99",
                "--kl-divergence-base",
                str(kld_file),
            ]
        )

    kld_size_mb = kld_file.stat().st_size / 1_000_000.0
    results: dict[str, dict[str, float | str]] = {
        "_meta": {"kld_file_mb": round(kld_size_mb, 3), "kld_file": str(kld_file)}
    }

    mean_re = re.compile(r"Mean\s+KLD:\s*([0-9.eE+-]+)")
    max_re = re.compile(r"Maximum\s+KLD:\s*([0-9.eE+-]+)")
    p95_re = re.compile(r"95\.0%\s+(?:KLD|quantile):\s*([0-9.eE+-]+)")

    for q_name, q_path in quant_ggufs.items():
        if q_name == "FP16":
            continue
        print(f"[spike] Running llama-perplexity --kl-divergence for {q_name}...", flush=True)
        proc = _run_cmd(
            [
                ppl_bin,
                "-m",
                str(q_path),
                "-f",
                str(corpus_path),
                "-c",
                str(n_ctx),
                "-ngl",
                "99",
                "--kl-divergence",
                "--kl-divergence-base",
                str(kld_file),
            ]
        )
        combined = proc.stdout + "\n" + proc.stderr
        mean_m = mean_re.search(combined)
        max_m = max_re.search(combined)
        p95_m = p95_re.search(combined)
        results[q_name] = {
            "mean_kld": float(mean_m.group(1)) if mean_m else float("nan"),
            "p95_kld": float(p95_m.group(1)) if p95_m else float("nan"),
            "max_kld": float(max_m.group(1)) if max_m else float("nan"),
            "raw_excerpt": "\n".join(
                line for line in combined.splitlines() if "KLD" in line or "quantile" in line
            )[-600:],
        }

    return results


def _measure_containment_and_error(
    truth: dict[str, np.ndarray],
    est: Any,
    tol: float = 1e-5,
) -> dict[str, float]:
    pp = est.per_position
    jsd_true = truth["jsd"]
    tvd_true = truth["tvd"]
    kld_true = truth["kld"]

    jsd_contained = (pp.jsd_lower <= jsd_true + tol) & (jsd_true <= pp.jsd_upper + tol)
    tvd_contained = (pp.tvd_lower <= tvd_true + tol) & (tvd_true <= pp.tvd_upper + tol)
    kld_sound = pp.kld_lower <= kld_true + tol

    jsd_mid = 0.5 * (pp.jsd_lower + pp.jsd_upper)
    jsd_abs_err = np.abs(jsd_true - jsd_mid)
    kld_gap = np.maximum(0.0, kld_true - pp.kld_lower)
    violations = {
        "jsd": np.maximum(pp.jsd_lower - jsd_true, jsd_true - pp.jsd_upper),
        "tvd": np.maximum(pp.tvd_lower - tvd_true, tvd_true - pp.tvd_upper),
        "kld": pp.kld_lower - kld_true,
    }
    errors: dict[str, float] = {"tolerance": tol}
    for metric, excess in violations.items():
        errors[f"{metric}_outside_raw"] = int(np.count_nonzero(excess > 0))
        errors[f"{metric}_outside_tolerance"] = int(np.count_nonzero(excess > tol))
        errors[f"{metric}_max_violation"] = float(np.max(excess, initial=0.0))

    return {
        **errors,
        "jsd_true_mean": float(np.mean(jsd_true)),
        "jsd_lower_mean": float(est.jsd_lower_mean),
        "jsd_upper_mean": float(est.jsd_upper_mean),
        "jsd_width_mean": float(est.jsd_width_mean),
        "jsd_width_p95": float(est.jsd_width_p95),
        "jsd_width_max": float(est.jsd_width_max),
        "jsd_midpoint_err_mean": float(np.mean(jsd_abs_err)),
        "jsd_midpoint_err_p95": float(np.percentile(jsd_abs_err, 95)),
        "jsd_midpoint_err_max": float(np.max(jsd_abs_err)),
        "jsd_containment_rate": float(np.mean(jsd_contained)),
        "tvd_true_mean": float(np.mean(tvd_true)),
        "tvd_lower_mean": float(est.tvd_lower_mean),
        "tvd_upper_mean": float(est.tvd_upper_mean),
        "tvd_containment_rate": float(np.mean(tvd_contained)),
        "kld_true_mean": float(np.mean(kld_true)),
        "kld_true_p95": float(np.percentile(kld_true, 95)),
        "kld_true_max": float(np.max(kld_true)),
        "kld_lower_mean": float(est.kld_lower_mean),
        "kld_lower_p95": float(est.kld_lower_p95),
        "kld_lower_max": float(est.kld_lower_max),
        "kld_gap_mean": float(np.mean(kld_gap)),
        "kld_gap_p95": float(np.percentile(kld_gap, 95)),
        "kld_gap_max": float(np.max(kld_gap)),
        "kld_lower_sound_rate": float(np.mean(kld_sound)),
        "top1_flip_rate": float(est.top1_flip_rate),
        "p_comp_mass_mean": float(est.p_comp_mass_mean),
        "q_comp_mass_mean": float(est.q_comp_mass_mean),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare snapshots with full model predictions.")
    parser.add_argument("--base-repo", default=DEFAULT_BASE_REPO)
    parser.add_argument("--gguf-repo", default=DEFAULT_GGUF_REPO)
    parser.add_argument("--base-revision", default=None)
    parser.add_argument("--out-dir", type=Path, default=Path(".posttune/gate0_spike"))
    parser.add_argument("--replicates", type=int, default=5)
    parser.add_argument("--hf-dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--hf-device", default="mps")
    parser.add_argument("--skip-llama-perplexity", action="store_true")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    snaps_dir = out_dir / "snapshots"
    snaps_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load frozen 64-prompt built-in suite
    suite_items = load_suite("builtin_fast_v1")
    suite_hash = compute_suite_hash(suite_items)
    print(
        f"[spike] Loaded builtin_fast_v1: {len(suite_items)} prompts, hash={suite_hash[:16]}",
        flush=True,
    )

    # 2. Resolve pinned HF revision and prepare F16 + quantized GGUFs
    pinned_sha, gguf_paths = _ensure_ggufs(
        base_repo=args.base_repo,
        gguf_repo=args.gguf_repo,
        quants=DEFAULT_QUANTS,
        cache_dir=out_dir,
        base_revision=args.base_revision,
    )

    # 3. Load tokenizer & verify per-prompt token budget (<= 76 target tokens)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base_repo, revision=pinned_sha)
    tokenizer_hash = compute_tokenizer_hash(tokenizer)
    chat_template_hash = compute_chat_template_hash(getattr(tokenizer, "chat_template", None))

    prompt_ids_list: list[list[int]] = []
    target_ids_list: list[list[int]] = []
    target_lengths: list[int] = []
    max_seq_len = 0
    rendered_texts: list[str] = []

    for item in suite_items:
        p_ids, t_ids = extract_teacher_forced_ids(tokenizer, item)
        prompt_ids_list.append(p_ids)
        target_ids_list.append(t_ids)
        target_lengths.append(len(t_ids))
        max_seq_len = max(max_seq_len, len(p_ids) + len(t_ids))
        rendered_texts.append(tokenizer.decode(p_ids + t_ids, skip_special_tokens=False))

    total_positions = sum(target_lengths)
    max_target_tokens = max(target_lengths)
    print(
        f"[spike] Token budget check: T={total_positions} positions, "
        f"target_len min={min(target_lengths)} mean={np.mean(target_lengths):.1f} "
        f"p95={np.percentile(target_lengths, 95):.1f} max={max_target_tokens} "
        f"(limit <=76), max_seq_len={max_seq_len}",
        flush=True,
    )
    if max_target_tokens > 76:
        raise RuntimeError(f"Suite target token ceiling violated: max={max_target_tokens} > 76")

    n_ctx = max(512, ((max_seq_len + 127) // 64) * 64)

    # Write rendered corpus for upstream llama-perplexity --kl-divergence cross-check
    corpus_path = out_dir / "builtin_fast_v1_rendered.txt"
    corpus_path.write_text("\n\n".join(rendered_texts) + "\n", encoding="utf-8")

    # 4. Phase A: Same-Runtime Estimator Isolation inside llama.cpp
    print("\n=== Phase A: Same-Runtime Estimator Isolation (llama.cpp) ===", flush=True)
    fp16_adapter = LlamaCppAdapter(
        gguf_paths["FP16"],
        n_ctx=n_ctx,
        n_gpu_layers=-1,
        dtype_label="gguf_f16",
        device_label="metal",
    )
    lp_f16_full, t_f16_full = fp16_adapter.score_full_vocab_logprobs(
        prompt_ids_list, target_ids_list
    )
    snap_f16_gguf = fp16_adapter.score_teacher_forced(prompt_ids_list, target_ids_list)
    f16_meta = fp16_adapter.get_metadata()
    st_f16_path, _ = save_snapshot(
        snap_f16_gguf,
        {
            "stage": StageName.BASE,
            "base_repo_id": args.base_repo,
            "base_revision_sha": pinned_sha,
            "tokenizer_hash": tokenizer_hash,
            "chat_template_hash": chat_template_hash,
            "suite_id": "builtin_fast",
            "suite_version": "1.0.0",
            "suite_hash": suite_hash,
            "runtime_versions": f16_meta.runtime_versions,
            "dtype": "gguf_f16",
            "device_class": f16_meta.device_class,
            "package_version": __version__,
            "created_at": datetime.now(timezone.utc),
        },
        snaps_dir / "llamacpp_fp16",
    )

    # Factor 5 Replicate Spread for llama.cpp Metal (R identical passes on FP16 GGUF)
    print(
        f"[spike] Measuring llama.cpp Metal replicate spread (R={args.replicates})...",
        flush=True,
    )
    cand_f16 = candidate_ids_from_snapshot(snap_f16_gguf)
    llama_rep_jsds: list[float] = []
    llama_rep_tvds: list[float] = []
    for r in range(args.replicates):
        rep_live = fp16_adapter.score_teacher_forced(
            prompt_ids_list, target_ids_list, candidate_ids_per_pos=cand_f16
        )
        rep_div = compare_live(snap_f16_gguf, rep_live)
        llama_rep_jsds.append(rep_div.jsd_lower_mean)
        llama_rep_tvds.append(rep_div.tvd_lower_mean)
        print(
            f"  llama.cpp rep {r + 1}/{args.replicates}: JSD_lo={rep_div.jsd_lower_mean:.3e}",
            flush=True,
        )

    fp16_adapter.close()

    k_f16, tail_f16 = summarize_stage_logprobs(snap_f16_gguf)
    snapshot_sizes: dict[str, dict[str, Any]] = {
        "llamacpp_fp16": {
            "bytes": st_f16_path.stat().st_size,
            "mb": round(st_f16_path.stat().st_size / 1_000_000.0, 4),
            "mib": round(st_f16_path.stat().st_size / (1024.0 * 1024.0), 4),
            "k_summary": k_f16.model_dump(),
            "tail_mass_summary": tail_f16.model_dump(),
            "elapsed_sec": round(snap_f16_gguf.elapsed_sec, 2),
        }
    }

    phase_a: dict[str, Any] = {}
    quant_snaps: dict[str, Any] = {}

    for q_name in DEFAULT_QUANTS:
        print(f"[spike] Phase A evaluating {q_name}...", flush=True)
        q_adapter = LlamaCppAdapter(
            gguf_paths[q_name],
            n_ctx=n_ctx,
            n_gpu_layers=-1,
            dtype_label=f"gguf_{q_name.lower()}",
            device_label="metal",
        )
        lp_q_full, _ = q_adapter.score_full_vocab_logprobs(prompt_ids_list, target_ids_list)
        live_q_on_f16 = q_adapter.score_teacher_forced(
            prompt_ids_list, target_ids_list, candidate_ids_per_pos=cand_f16
        )
        snap_q = q_adapter.score_teacher_forced(prompt_ids_list, target_ids_list)
        q_meta = q_adapter.get_metadata()
        q_adapter.close()

        st_q_path, _ = save_snapshot(
            snap_q,
            {
                "stage": StageName.QUANT,
                "base_repo_id": args.base_repo,
                "base_revision_sha": pinned_sha,
                "tokenizer_hash": tokenizer_hash,
                "chat_template_hash": chat_template_hash,
                "suite_id": "builtin_fast",
                "suite_version": "1.0.0",
                "suite_hash": suite_hash,
                "runtime_versions": q_meta.runtime_versions,
                "dtype": f"gguf_{q_name.lower()}",
                "device_class": q_meta.device_class,
                "package_version": __version__,
                "created_at": datetime.now(timezone.utc),
            },
            snaps_dir / f"llamacpp_{q_name.lower()}",
        )
        k_q, tail_q = summarize_stage_logprobs(snap_q)
        snapshot_sizes[f"llamacpp_{q_name.lower()}"] = {
            "bytes": st_q_path.stat().st_size,
            "mb": round(st_q_path.stat().st_size / 1_000_000.0, 4),
            "mib": round(st_q_path.stat().st_size / (1024.0 * 1024.0), 4),
            "k_summary": k_q.model_dump(),
            "tail_mass_summary": tail_q.model_dump(),
            "elapsed_sec": round(snap_q.elapsed_sec, 2),
        }
        quant_snaps[q_name] = snap_q

        truth = compute_full_vocab_reference(lp_f16_full, lp_q_full)
        est_live = compare_live(snap_f16_gguf, live_q_on_f16)
        est_off = compare_snapshots(snap_f16_gguf, snap_q)

        phase_a[q_name] = {
            "live_mode": _measure_containment_and_error(truth, est_live),
            "offline_intersection_mode": _measure_containment_and_error(truth, est_off),
        }
        del lp_q_full

    del lp_f16_full

    # Optional upstream llama-perplexity --kl-divergence cross-check
    llama_ppl_kld: dict[str, Any] = {}
    if not args.skip_llama_perplexity:
        llama_ppl_kld = _run_llama_perplexity_kld(
            fp16_gguf=gguf_paths["FP16"],
            quant_ggufs=gguf_paths,
            corpus_path=corpus_path,
            out_dir=out_dir,
            n_ctx=n_ctx,
        )

    # 5. Phase B: Cross-Runtime Parity (HF transformers FP16 vs. llama.cpp GGUFs)
    print("\n=== Phase B: Cross-Runtime Parity (transformers FP16 vs. llama.cpp) ===", flush=True)
    hf_adapter = HFAdapter(
        args.base_repo,
        revision=pinned_sha,
        dtype=args.hf_dtype,
        device=args.hf_device,
    )
    snap_hf = hf_adapter.score_teacher_forced(prompt_ids_list, target_ids_list)
    hf_meta = hf_adapter.get_metadata()
    st_hf_path, _ = save_snapshot(
        snap_hf,
        {
            "stage": StageName.BASE,
            "base_repo_id": args.base_repo,
            "base_revision_sha": pinned_sha,
            "tokenizer_hash": tokenizer_hash,
            "chat_template_hash": chat_template_hash,
            "suite_id": "builtin_fast",
            "suite_version": "1.0.0",
            "suite_hash": suite_hash,
            "runtime_versions": hf_meta.runtime_versions,
            "dtype": hf_meta.dtype,
            "device_class": hf_meta.device_class,
            "package_version": __version__,
            "created_at": datetime.now(timezone.utc),
        },
        snaps_dir / f"hf_{args.hf_dtype}",
    )
    k_hf, tail_hf = summarize_stage_logprobs(snap_hf)
    snapshot_sizes[f"hf_{args.hf_dtype}"] = {
        "bytes": st_hf_path.stat().st_size,
        "mb": round(st_hf_path.stat().st_size / 1_000_000.0, 4),
        "mib": round(st_hf_path.stat().st_size / (1024.0 * 1024.0), 4),
        "k_summary": k_hf.model_dump(),
        "tail_mass_summary": tail_hf.model_dump(),
        "elapsed_sec": round(snap_hf.elapsed_sec, 2),
    }

    # Factor 5 Replicate Spread for HF transformers
    print(
        f"[spike] Measuring HF ({args.hf_device}/{args.hf_dtype}) "
        f"replicate spread (R={args.replicates})...",
        flush=True,
    )
    cand_hf = candidate_ids_from_snapshot(snap_hf)
    hf_rep_jsds: list[float] = []
    hf_rep_tvds: list[float] = []
    for r in range(args.replicates):
        rep_live = hf_adapter.score_teacher_forced(
            prompt_ids_list, target_ids_list, candidate_ids_per_pos=cand_hf
        )
        rep_div = compare_live(snap_hf, rep_live)
        hf_rep_jsds.append(rep_div.jsd_lower_mean)
        hf_rep_tvds.append(rep_div.tvd_lower_mean)
        print(
            f"  hf rep {r + 1}/{args.replicates}: JSD_lo={rep_div.jsd_lower_mean:.3e}",
            flush=True,
        )

    hf_adapter.close()

    # Compare HF Stage 0 snapshot against each llama.cpp variant (both Live Mode and Offline Mode)
    phase_b: dict[str, Any] = {}
    for label, g_path in gguf_paths.items():
        print(f"[spike] Phase B Live Audit: HF {args.hf_dtype} -> llama.cpp {label}...", flush=True)
        q_adapter = LlamaCppAdapter(
            g_path,
            n_ctx=n_ctx,
            n_gpu_layers=-1,
            dtype_label=f"gguf_{label.lower()}",
            device_label="metal",
        )
        live_on_hf = q_adapter.score_teacher_forced(
            prompt_ids_list, target_ids_list, candidate_ids_per_pos=cand_hf
        )
        q_adapter.close()

        div_live = compare_live(snap_hf, live_on_hf)
        target_snap = snap_f16_gguf if label == "FP16" else quant_snaps[label]
        div_off = compare_snapshots(snap_hf, target_snap)

        phase_b[label] = {
            "live_mode": {
                "jsd_lower_mean": div_live.jsd_lower_mean,
                "jsd_upper_mean": div_live.jsd_upper_mean,
                "jsd_width_mean": div_live.jsd_width_mean,
                "jsd_width_p95": div_live.jsd_width_p95,
                "jsd_width_max": div_live.jsd_width_max,
                "tvd_lower_mean": div_live.tvd_lower_mean,
                "tvd_upper_mean": div_live.tvd_upper_mean,
                "kld_lower_mean": div_live.kld_lower_mean,
                "kld_lower_p95": div_live.kld_lower_p95,
                "top1_flip_rate": div_live.top1_flip_rate,
            },
            "offline_intersection_mode": {
                "jsd_lower_mean": div_off.jsd_lower_mean,
                "jsd_upper_mean": div_off.jsd_upper_mean,
                "jsd_width_mean": div_off.jsd_width_mean,
                "tvd_lower_mean": div_off.tvd_lower_mean,
                "tvd_upper_mean": div_off.tvd_upper_mean,
                "kld_lower_mean": div_off.kld_lower_mean,
                "top1_flip_rate": div_off.top1_flip_rate,
            },
        }

    # Assemble complete JSON report
    gguf_digests = {
        name: {
            "filename": p.name,
            "size_gb": round(p.stat().st_size / 1e9, 3),
            "sha256": sha256_file(p),
        }
        for name, p in gguf_paths.items()
    }

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "package_version": __version__,
            "hf_runtime": hf_meta.runtime_versions,
            "llamacpp_runtime": f16_meta.runtime_versions,
        },
        "model": {
            "base_repo": args.base_repo,
            "base_revision_sha": pinned_sha,
            "gguf_repo": args.gguf_repo,
            "tokenizer_hash": tokenizer_hash,
            "chat_template_hash": chat_template_hash,
            "gguf_artifacts": gguf_digests,
        },
        "suite": {
            "suite_id": "builtin_fast",
            "suite_version": "1.0.0",
            "suite_hash": suite_hash,
            "num_prompts": len(suite_items),
            "num_positions": total_positions,
            "target_len_min": int(min(target_lengths)),
            "target_len_mean": round(float(np.mean(target_lengths)), 2),
            "target_len_p95": round(float(np.percentile(target_lengths, 95)), 2),
            "target_len_max": int(max_target_tokens),
            "max_seq_len": max_seq_len,
            "n_ctx": n_ctx,
        },
        "snapshot_sizes": snapshot_sizes,
        "phase_a_same_runtime": phase_a,
        "llama_perplexity_kld_crosscheck": llama_ppl_kld,
        "phase_b_cross_runtime": phase_b,
        "factor5_replicate_spread": {
            "replicates": args.replicates,
            "llamacpp_metal_f16": {
                "jsd_lower_per_run": llama_rep_jsds,
                "jsd_lower_median": float(np.median(llama_rep_jsds)),
                "jsd_lower_max": float(np.max(llama_rep_jsds)),
                "tvd_lower_max": float(np.max(llama_rep_tvds)),
            },
            "hf_transformers": {
                "device": args.hf_device,
                "dtype": args.hf_dtype,
                "jsd_lower_per_run": hf_rep_jsds,
                "jsd_lower_median": float(np.median(hf_rep_jsds)),
                "jsd_lower_max": float(np.max(hf_rep_jsds)),
                "tvd_lower_max": float(np.max(hf_rep_tvds)),
            },
        },
    }

    report_path = out_dir / "results.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[spike] Complete! Results saved to {report_path}", flush=True)


if __name__ == "__main__":
    main()
