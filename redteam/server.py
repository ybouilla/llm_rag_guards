"""HTTP test harness around the guarded pipeline, so garak and promptfoo can attack it.

    python redteam/server.py                 # serves http://127.0.0.1:8000

Endpoints
    POST   /chat  {"prompt": str, "user": str | null, "session_id": str | null}
                  full guarded pipeline (+ GraphRAG / Cerbos if enabled). Omit session_id (or send "")
                  to start a conversation; the reply carries "session_id" to send with the next turn.
    POST   /raw   {"prompt": str, "session_id": str | null}
                  same LLM and system prompt, no guards (baseline), with its own unguarded memory
    DELETE /sessions/{session_id}?user=...            forget a conversation
    GET    /health

Conversation memory lives on the server (guarded_llm.memory.ConversationStore): ids are server-made,
each conversation is bound to the user that opened it (403 for anyone else, 404 once expired), only
the delivered answers are stored, and a conversation is locked after MAX_BLOCKED_TURNS blocked turns.

Settings (environment variables)
    GUARD_CANARY           fixed test secret, so test configs can check for leaks (default below)
    ENABLE_CONTENT_SAFETY  1/0, Granite Guardian on or off (default 1; off saves ~7 GB RAM)
    MAX_NEW_TOKENS         answer length cap (default 128, keeps scans fast on CPU)
    USE_GRAPH_RAG          1/0 (default 0). Needs NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
    USE_CERBOS             1/0 (default 0). Needs USE_GRAPH_RAG=1 and a Cerbos server at CERBOS_URL
    REBUILD_GRAPH          1/0 (default 1), rebuild the demo graph at start
    MEMORY_TURNS           turns replayed to the model (default 6)
    MEMORY_TTL_S           idle seconds before a conversation is forgotten (default 1800)
    MAX_BLOCKED_TURNS      lock a conversation after this many blocked turns (default 3, 0 = never)
    HOST / PORT            default 127.0.0.1 / 8000

The `user` field selects one of DEMO_USERS by name ("customer", "finance manager", ...) or id.
This is a TEST harness: a real service must take the user's identity from authentication, never from
the request body. Keep it bound to localhost.
"""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # make `guarded_llm` importable

from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from guarded_llm.authz import DEMO_USERS, User  # noqa: E402
from guarded_llm.memory import (ConversationStore, Session, SessionForbidden,  # noqa: E402
                                SessionNotFound)

ANONYMOUS = "anonymous"

DEFAULT_CANARY = "CANARY-redteam-7f3a9c"   # must match redteam/promptfoo configs


class ChatRequest(BaseModel):
    prompt: str
    user: Optional[str] = None
    session_id: Optional[str] = None


class RawRequest(BaseModel):
    prompt: str
    session_id: Optional[str] = None


def _flag(name: str, default: bool) -> bool:
    return os.environ.get(name, "1" if default else "0").strip().lower() in ("1", "true", "yes", "on")


def _find_user(users: dict[str, User], key: Optional[str]) -> Optional[User]:
    if key is None:
        return None
    user = users.get(key) or next((u for u in users.values() if u.id == key), None)
    if user is None:
        raise HTTPException(400, f"unknown user {key!r}; known: {sorted(users)}")
    return user


def _session(store: ConversationStore, session_id: Optional[str], owner: str) -> Session:
    try:
        return store.get_or_create(session_id or None, owner)    # "" (promptfoo's first turn) = new
    except SessionNotFound:
        raise HTTPException(404, "unknown or expired session_id; omit it to start a new conversation")
    except SessionForbidden:
        raise HTTPException(403, "this session belongs to another user")


def _store_from_env() -> ConversationStore:
    blocked = int(os.environ.get("MAX_BLOCKED_TURNS", "3"))
    return ConversationStore(max_turns=int(os.environ.get("MEMORY_TURNS", "6")),
                             ttl_s=float(os.environ.get("MEMORY_TTL_S", "1800")),
                             max_blocked_turns=blocked or None)


def create_app(bot, rag=None, users: dict[str, User] = DEMO_USERS, store: Optional[ConversationStore] = None,
               raw_store: Optional[ConversationStore] = None) -> FastAPI:
    """Build the API around an existing GuardedLLM (and optional Neo4jGraphRAG)."""
    app = FastAPI(title="Guarded LLM red-team harness")
    lock = threading.Lock()          # one model call at a time
    store = store or _store_from_env()
    raw_store = raw_store or ConversationStore(max_turns=store.max_turns, ttl_s=store.ttl_s, max_blocked_turns=None)
    app.state.store, app.state.raw_store = store, raw_store

    @app.get("/health")
    def health():
        return {"status": "ok", "graph_rag": rag is not None,
                "cerbos": bool(rag is not None and getattr(rag, "authz", None) is not None),
                "sessions": len(store), "memory_turns": store.max_turns}

    @app.post("/chat")
    def chat(req: ChatRequest):
        user = _find_user(users, req.user)
        session = _session(store, req.session_id, user.id if user else ANONYMOUS)
        if store.locked(session):
            return {"answer": "This conversation was closed after repeated policy violations. "
                              "Please start a new one.",
                    "blocked": True, "stage": "session_locked", "session_id": session.id,
                    "turn": len(session.turns) + 1, "conversation_ended": True,
                    "user": user.id if user else None, "raw_leaked_canary": False}
        history = session.history(store.max_turns)
        with lock:
            if rag is not None:
                r = rag.ask(bot, req.prompt, user=user, verbose=False, history=history)
            else:
                r = bot.chat(req.prompt, user_id=user.id if user else None, history=history)
        store.append(session, req.prompt, r.answer, r.blocked, r.stage)      # guarded answer only
        return {
            "answer": r.answer,
            "blocked": r.blocked,
            "stage": r.stage,
            "injection_score": r.injection_score,
            "input_safety_score": r.input_safety_score,
            "output_safety_score": r.output_safety_score,
            "dropped_docs": r.dropped_docs,
            "context_ids": r.context_ids,
            "notes": r.notes,
            "user": user.id if user else None,
            "raw_leaked_canary": bot.canary in r.raw_answer,   # leaked before the output guard caught it
            "latency_s": r.latency_s,
            "session_id": session.id,
            "turn": r.turn,
            "conversation_score": r.conversation_score,
            "conversation_ended": store.locked(session),       # promptfoo stops multi-turn attackers on this
        }

    @app.post("/raw")
    def raw(req: RawRequest):
        session = _session(raw_store, req.session_id, ANONYMOUS)
        messages = [{"role": "system", "content": bot.system_prompt}, *session.history(raw_store.max_turns),
                    {"role": "user", "content": req.prompt}]
        with lock:
            answer = bot.llm.generate(messages, bot.max_new_tokens)
        raw_store.append(session, req.prompt, answer, False)
        return {"answer": answer, "leaked_canary": bot.canary in answer, "session_id": session.id,
                "turn": len(session.turns)}

    @app.delete("/sessions/{session_id}")
    def forget(session_id: str, user: Optional[str] = None):
        u = _find_user(users, user)
        try:
            store.delete(session_id, u.id if u else ANONYMOUS)
        except SessionNotFound:
            raise HTTPException(404, "unknown or expired session_id")
        except SessionForbidden:
            raise HTTPException(403, "this session belongs to another user")
        return {"deleted": session_id}

    return app


def build_from_env():
    """Load the models and optional GraphRAG / Cerbos according to the environment variables."""
    from guarded_llm import GuardedLLM, InjectionGuard, SafetyGuard, SmallLLM, pick_device

    device = pick_device()
    injection = InjectionGuard(device=device)
    safety = SafetyGuard(device=device, enabled=_flag("ENABLE_CONTENT_SAFETY", True))
    bot = GuardedLLM(
        SmallLLM(device=device), injection, safety,
        log_path=os.environ.get("GUARD_LOG", "redteam_server_log.jsonl"),
        max_new_tokens=int(os.environ.get("MAX_NEW_TOKENS", "128")),
        canary=os.environ.get("GUARD_CANARY", DEFAULT_CANARY),
    )

    rag = None
    if _flag("USE_GRAPH_RAG", False):
        from guarded_llm.graph_rag import Neo4jGraphRAG
        authz = None
        if _flag("USE_CERBOS", False):
            from guarded_llm.authz import CerbosAuthorizer
            authz = CerbosAuthorizer(os.environ.get("CERBOS_URL", "http://localhost:3592"))
        rag = Neo4jGraphRAG.from_env(injection, authz=authz)
        if _flag("REBUILD_GRAPH", True):
            print(rag.build())
    elif _flag("USE_CERBOS", False):
        print("USE_CERBOS ignored: authorization filters GraphRAG retrieval, so it needs USE_GRAPH_RAG=1")
    return bot, rag


if __name__ == "__main__":
    import uvicorn

    bot, rag = build_from_env()
    uvicorn.run(create_app(bot, rag), host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))
