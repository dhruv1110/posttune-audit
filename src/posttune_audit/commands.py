"""Commands for creating and using portable reference bundles."""

from __future__ import annotations

import json
import re
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import httpx
import typer
from rich import box
from rich.console import Console
from rich.table import Table

from . import __version__
from .audit import audit, compare_files
from .core.gguf_header import Inconclusive
from .core.sources import REPO, hub_input
from .explain import prediction_summary
from .reference import create_reference, load_bundle
from .templates import Report, check_template

snapshots = typer.Typer(no_args_is_help=True)
JsonFlag = Annotated[bool, typer.Option("--json", help="Print a JSON report.")]
Generate = Annotated[bool, typer.Option(help="Generate answers for the structured prompts.")]
Cpu = Annotated[bool, typer.Option("--cpu", help="Disable GPU offload for llama.cpp.")]
Offline = Annotated[bool, typer.Option(help="Use cached weights and a full source revision.")]
Target = Annotated[Path, typer.Option(help="Trusted local GGUF v3 file.")]
Base = Annotated[
    str, typer.Option(help="Source model page on Hugging Face or owner/model@revision.")
]
Repeats = Annotated[
    int, typer.Option(min=1, max=20, help="Target scoring passes. Use 5 or more for studies.")
]


def _render(result: Report) -> None:
    console = Console(markup=False, highlight=False)
    if "examples" in result:
        table = Table(
            title="Four example files · offline demo", box=box.SIMPLE, title_justify="left"
        )
        table.add_column("Example", no_wrap=True)
        table.add_column("Result", no_wrap=True)
        table.add_column("What to check")
        for example in result["examples"]:
            name = Path(example["gguf"]).stem
            action = {
                "unchanged": "The required chat settings agree.",
                "custom": "The file adds “Assistant: ”. Was that intentional?",
                "missing": "No chat format. Check if your app supplies one.",
                "bad-token": "Invalid stop token. Fix the export before release.",
            }[name]
            table.add_row(
                name,
                example["status"],
                action,
                style={"MATCH": "green", "REVIEW": "yellow", "FAIL": "red"}[example["status"]],
            )
        console.print(table)
        if "rerun" in result:
            typer.echo("Try it   " + result["rerun"])
        else:
            typer.echo("Try a public model   posttune-audit check-template --example")
        return
    if "message" in result:
        console.print(result.get("status", "ERROR"), result["message"])
    if "snapshots" in result:
        console.print(f"Saved {result['prompts']} prompts · {result['positions']} positions")
        for stage, path in result["snapshots"].items():
            console.print(f"  {stage:<10} {path}")
    if "transitions" in result:
        console.print("JSD measures changes in next-token predictions between steps.")
        for step in result["transitions"]:
            lo, hi = step["jsd"]
            console.print(f"{step['from']} → {step['to']}   JSD {lo:.6f} – {hi:.6f}")
        console.print(result["attribution"])
    rows = result.get("results", [result] if "target" in result else [])
    if not rows:
        if result.get("snapshots"):
            console.print(
                "Next, run posttune-audit check --reference PREFIX --target FILE.gguf "
                "with your saved prefix and a trusted local file."
            )
        return
    for row in rows:
        if "live" in row:
            console.print(
                row["target"], prediction_summary(row["top1_flip"], row["live"]["positions"])
            )
            if row["template"]["status"] != "MATCH":
                console.print("Review the file settings separately with check-template.")
            if not row.get("generation"):
                console.print("Add --generate to test JSON answers and tool calls.")
    table = Table(title="Combined export and runtime change", box=box.SIMPLE)
    for name in ("File", "GB", "Settings", "Mean JSD range", "JSON", "Calls"):
        table.add_column(name)
    for row in rows:
        generated = row.get("generation")
        table.add_row(
            row["target"],
            f"{row['bytes'] / 1e9:.2f}",
            row["template"]["status"],
            " – ".join(f"{x:.6f}" for x in row["live"]["jsd"]) if "live" in row else "unavailable",
            f"{generated['valid_json']}/{generated['total']}" if generated else "—",
            f"{generated['correct_calls']}/{generated['calls']}" if generated else "—",
        )
        if "message" in row and row is not result:
            console.print(f"{row['target']}   {row['message']}")
        if row.get("repeat_spread"):
            spread = row["repeat_spread"]["jsd_upper"]
            console.print(
                f"Repeat JSD upper bounds · median {spread['median']:.6f}, max {spread['max']:.6f}"
            )
    console.print(table)
    if "results" in result:
        console.print("Peak memory was not measured. A dash means the task was skipped.")
    console.print(
        "JSD measures changes in next-token predictions. It does not rank answer quality."
    )
    if any(row.get("generation") for row in rows):
        console.print(
            "JSON = valid structure · Calls = correct tool and arguments. "
            "Both use the source prompts."
        )
    console.print("Use --json for full bounds and settings. Use check-template to inspect changes.")


def _execute(action: Callable[[], Report], json_output: bool) -> None:
    try:
        result = action()
    except (Inconclusive, ValueError, KeyError, FileNotFoundError) as exc:
        result = {
            "status": "INCONCLUSIVE",
            "coverage": "UNSUPPORTED",
            "exit_code": 3,
            "message": str(exc),
        }
    except (ImportError, RuntimeError, OSError, httpx.HTTPError) as exc:
        result = {"status": "ERROR", "exit_code": 1, "message": str(exc)}
    result.update(schema_version=1, version=__version__)
    if json_output:
        typer.echo(json.dumps(result, indent=2, allow_nan=False))
    else:
        _render(result)
    raise typer.Exit(result.get("exit_code", 0))


@snapshots.command("create")
def create(
    base: Base,
    out: Annotated[Path, typer.Option(help="New reference file prefix.")],
    dtype: str = "float16",
    device: str = "auto",
    offline: Offline = False,
    json_output: JsonFlag = False,
) -> None:
    """Load source weights and save a snapshot, manifest and scoring inputs."""
    _execute(lambda: create_reference(base, out, dtype, device, offline), json_output)


def demo(
    out: Annotated[Path | None, typer.Option(help="Keep examples in a new directory.")] = None,
    json_output: JsonFlag = False,
) -> None:
    """Try four file checks offline with no downloads or model weights."""
    from .demo import demo_files

    def action() -> Report:
        if out is not None:
            if out.exists():
                raise FileExistsError(
                    "Demo folder already exists. Pick a fresh --out folder "
                    "or run posttune-audit demo without --out."
                )
            result = demo_files(out)
            result["rerun"] = result["examples"][2]["rerun"]
            return result
        with tempfile.TemporaryDirectory() as tmp:
            result = demo_files(Path(tmp) / "fixtures")
            for example in result["examples"]:
                example.pop("base")
                example.pop("rerun")
                example["gguf"] = Path(example["gguf"]).name
            return result

    _execute(action, json_output)


def _lookup(base: str) -> Path:
    match = REPO.fullmatch(base)
    if not match or not re.fullmatch("[a-f0-9]{40}", match.group(2) or ""):
        raise Inconclusive("Use --base owner/model@FULL_COMMIT or --reference PREFIX.")
    return Path(".posttune/references") / match.group(2)


def check(
    target: Target,
    reference: Annotated[Path | None, typer.Option(help="Reference prefix.")] = None,
    base: Annotated[
        str | None, typer.Option(help="Look up owner/model@FULL_COMMIT locally.")
    ] = None,
    out: Annotated[Path | None, typer.Option(help="Optional new target snapshot prefix.")] = None,
    generate: Generate = False,
    repeats: Repeats = 1,
    cpu: Cpu = False,
    json_output: JsonFlag = False,
) -> None:
    """Compare a trusted local GGUF against saved source predictions."""
    if (reference is None) == (base is None) or base == "":
        raise typer.BadParameter("Supply exactly one of --reference or --base.")

    def action() -> Report:
        if base:
            model = hub_input(base)
            prefix = _lookup(model)
            if not Path(f"{prefix}.inputs.json").exists():
                fallback = check_template(base, str(target))
                fallback.update(
                    status="INCONCLUSIVE",
                    exit_code=3,
                    message=f"No local reference. Run posttune-audit snapshot create "
                    f"--base {model} --out {prefix} to load the base weights.",
                )
                return fallback
            _, manifest, _ = load_bundle(prefix)
            if model != f"{manifest.base_repo_id}@{manifest.base_revision_sha}" or (
                manifest.stage.value != "base"
            ):
                raise Inconclusive("Cached reference is for a different source.")
        else:
            assert reference is not None
            prefix = reference
        return audit(prefix, target, out=out, generate=generate, repeats=repeats, cpu=cpu)

    _execute(action, json_output)


def sweep(
    reference: Annotated[Path, typer.Option(help="Reference prefix.")],
    targets: Annotated[list[Path], typer.Argument(help="Local conversions of the same source.")],
    generate: Generate = False,
    cpu: Cpu = False,
    json_output: JsonFlag = False,
) -> None:
    """Compare multiple conversions one at a time, keeping individual failures visible."""

    def action() -> Report:
        rows = []
        for target in targets:
            try:
                rows.append(audit(reference, target, generate=generate, cpu=cpu))
            except (OSError, ValueError, RuntimeError) as exc:
                rows.append(
                    {
                        "target": target.name,
                        "template": {"status": "UNSUPPORTED"},
                        "bytes": target.stat().st_size if target.is_file() else 0,
                        "message": str(exc),
                        "coverage": "UNSUPPORTED",
                        "exit_code": 3,
                    }
                )
        return {"results": rows, "exit_code": max(row["exit_code"] for row in rows)}

    _execute(action, json_output)


def run(
    base: Base,
    adapter: Annotated[Path, typer.Option(help="Trusted local standard LoRA folder.")],
    target: Target,
    out: Annotated[Path, typer.Option(help="New directory for the four stages.")],
    dtype: str = "float16",
    device: str = "auto",
    offline: Offline = False,
    generate: Generate = False,
    cpu: Cpu = False,
    json_output: JsonFlag = False,
) -> None:
    """Score a base, its active LoRA, a fresh merge and a supplied export."""

    def action() -> Report:
        if not target.is_file() or not (adapter / "adapter_model.safetensors").is_file():
            raise Inconclusive("Provide a local GGUF and an adapter with safetensors weights.")
        out.mkdir(parents=True, exist_ok=False)
        info = create_reference(base, out / "base", dtype, device, offline, adapter)
        result = audit(out / "merged", target, out=out / "quant", generate=generate, cpu=cpu)
        transitions = [
            compare_files(out / "base", out / "adapter"),
            compare_files(out / "adapter", out / "merged"),
        ]
        if result["coverage"] == "FULL":
            info["snapshots"]["quant"] = str(out / "quant")
            info["file_sizes_bytes"].update(result["file_sizes_bytes"])
            transitions.append(compare_files(out / "merged", out / "quant"))
        result.update(
            **info,
            schema_version=1,
            version=__version__,
            transitions=transitions,
            attribution="The export's relationship to the fresh merge is supplied by the user.",
        )
        (out / "report.json").write_text(
            json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
        )
        return result

    _execute(action, json_output)
