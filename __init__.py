"""A small LLM wrapped in layered guardrails, with optional Neo4j GraphRAG.

Modules:
    guards      prompt-injection classifier, content-safety classifier, output rules
    pipeline    the small LLM, GuardedLLM (all layers + JSONL logging), log helpers
    evaluation  sanity check, public-dataset benchmark, end-to-end red-team test
    graph_rag   Neo4j knowledge graph + guarded GraphRAG (import it only if you use Neo4j)
    authz       Cerbos authorization: per-user filter on what GraphRAG may return
"""
from .guards import InjectionGuard, SafetyGuard, OutputRules, new_canary, pick_device
from .pipeline import SmallLLM, GuardedLLM, GuardResult, show, load_log, summarize_log

__all__ = [
    "InjectionGuard", "SafetyGuard", "OutputRules", "new_canary", "pick_device",
    "SmallLLM", "GuardedLLM", "GuardResult", "show", "load_log", "summarize_log",
]
