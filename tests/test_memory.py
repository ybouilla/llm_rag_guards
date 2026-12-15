import time

import pytest

from guarded_llm.memory import REMOVED, ConversationStore, SessionForbidden, SessionNotFound


def test_keeps_only_last_turns():
    store = ConversationStore(max_turns=2)
    s = store.create("u1")
    for i in range(3):
        store.append(s, f"q{i}", f"a{i}", blocked=False)
    assert [t.user for t in s.turns] == ["q1", "q2"]


def test_session_is_bound_to_its_user():
    store = ConversationStore()
    s = store.create("u1")
    with pytest.raises(SessionForbidden):
        store.get(s.id, "u2")
    with pytest.raises(SessionNotFound):
        store.get("made-up", "u1")


def test_expiry_and_eviction():
    store = ConversationStore(ttl_s=0.1, max_sessions=2)
    a, b, c = (store.create("u") for _ in range(3))
    with pytest.raises(SessionNotFound):          # least recently used was evicted
        store.get(a.id, "u")
    time.sleep(0.2)
    with pytest.raises(SessionNotFound):          # idle too long
        store.get(c.id, "u")


def test_blocked_turn_is_replayed_as_placeholder_and_locks():
    store = ConversationStore(max_blocked_turns=2)
    s = store.create("u")
    store.append(s, "attack", "refused", blocked=True)
    assert s.history(5)[0]["content"] == REMOVED and not store.locked(s)
    store.append(s, "attack 2", "refused", blocked=True)
    assert store.locked(s)
