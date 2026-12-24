"""Core schemas, hashing, suite loading, CSR packing, and snapshot serialization."""

from posttune_audit.core.hashing import (
    compute_chat_template_hash,
    compute_suite_hash,
    compute_tokenizer_hash,
)
from posttune_audit.core.packing import (
    candidate_ids_from_snapshot,
    extract_at_candidate_ids,
    pack_adaptive_top_k,
    stable_log_softmax,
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
    sha256_file,
    summarize_stage_logprobs,
)
from posttune_audit.core.suite import extract_teacher_forced_ids, load_suite

__all__ = [
    "CapabilityTier",
    "ChatMessage",
    "KSummary",
    "RuntimeMetadata",
    "SnapshotManifest",
    "StageLogprobs",
    "StageName",
    "SuiteItem",
    "TailMassSummary",
    "candidate_ids_from_snapshot",
    "compute_chat_template_hash",
    "compute_suite_hash",
    "compute_tokenizer_hash",
    "extract_at_candidate_ids",
    "extract_teacher_forced_ids",
    "load_snapshot",
    "load_suite",
    "pack_adaptive_top_k",
    "save_snapshot",
    "sha256_file",
    "stable_log_softmax",
    "summarize_stage_logprobs",
]
