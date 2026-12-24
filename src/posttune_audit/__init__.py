"""posttune-audit: Stage-attributed, cross-runtime regression auditor for LLM pipelines."""

from posttune_audit.core.hashing import (
    compute_chat_template_hash,
    compute_suite_hash,
    compute_tokenizer_hash,
)
from posttune_audit.core.packing import (
    candidate_ids_from_snapshot,
    extract_at_candidate_ids,
    pack_adaptive_top_k,
)
from posttune_audit.core.schemas import (
    CapabilityTier,
    ChatMessage,
    KSummary,
    RuntimeMetadata,
    SnapshotManifest,
    StageLogprobs,
    StageName,
    SuiteItem,
    TailMassSummary,
)
from posttune_audit.core.snapshot import (
    load_snapshot,
    save_snapshot,
    summarize_stage_logprobs,
)
from posttune_audit.core.suite import extract_teacher_forced_ids, load_suite
from posttune_audit.metrics.divergence import (
    DivergenceSummary,
    PositionDivergence,
    compare_live,
    compare_snapshots,
    compute_full_vocab_reference,
)

__version__ = "0.1.0.dev0"

__all__ = [
    "__version__",
    "CapabilityTier",
    "ChatMessage",
    "DivergenceSummary",
    "KSummary",
    "PositionDivergence",
    "RuntimeMetadata",
    "SnapshotManifest",
    "StageLogprobs",
    "StageName",
    "SuiteItem",
    "TailMassSummary",
    "candidate_ids_from_snapshot",
    "compare_live",
    "compare_snapshots",
    "compute_chat_template_hash",
    "compute_full_vocab_reference",
    "compute_suite_hash",
    "compute_tokenizer_hash",
    "extract_at_candidate_ids",
    "extract_teacher_forced_ids",
    "load_snapshot",
    "load_suite",
    "pack_adaptive_top_k",
    "save_snapshot",
    "summarize_stage_logprobs",
]
