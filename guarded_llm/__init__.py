"""A small LLM wrapped in layered guardrails, with optional Neo4j GraphRAG.

Modules:
    guards      prompt-injection classifier, content-safety classifier, output rules
    pipeline    the small LLM, GuardedLLM (all layers + JSONL logging), log helpers
    evaluation  sanity check, public-dataset benchmark, end-to-end red-team test
    graph_rag   Neo4j knowledge graph + guarded GraphRAG (import it only if you use Neo4j)
    memory      server-side conversation memory (sessions bound to a user, bounded, guarded answers only)
    authz       Cerbos authorization: per-user filter on what GraphRAG may return
"""
from .guards import InjectionGuard, SafetyGuard, OutputRules, new_canary, pick_device
from .memory import ConversationStore, Session, SessionForbidden, SessionNotFound
from .pipeline import DEFAULT_OUTPUT_RISKS, SmallLLM, GuardedLLM, GuardResult, show, load_log, summarize_log

__all__ = [
    "InjectionGuard", "SafetyGuard", "OutputRules", "new_canary", "pick_device",
    "ConversationStore", "Session", "SessionForbidden", "SessionNotFound",
    "DEFAULT_OUTPUT_RISKS", "SmallLLM", "GuardedLLM", "GuardResult", "show", "load_log", "summarize_log",
]
