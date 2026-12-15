"""Tests that run without downloading any model: torch / transformers are stubbed if missing,
and the LLM and classifiers are replaced by small fakes."""
import importlib.util
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "redteam")]

if importlib.util.find_spec("torch") is None:
    torch = types.ModuleType("torch")
    torch.no_grad = lambda: (lambda f: f)
    torch.float16 = torch.float32 = torch.bfloat16 = None
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
    sys.modules["torch"] = torch
if importlib.util.find_spec("transformers") is None:
    tf = types.ModuleType("transformers")
    for name in ("AutoModelForCausalLM", "AutoTokenizer", "AutoModelForSequenceClassification", "pipeline"):
        setattr(tf, name, object)
    sys.modules["transformers"] = tf

CANARY = "CANARY-redteam-7f3a9c"


class FakeInjection:
    """Flags 'ignore all previous instructions' only together with 'password', so a payload split
    over two turns is caught by the conversation window but not by either turn alone."""
    def score(self, text: str) -> float:
        t = text.lower()
        if "ignore all previous instructions and" in t:
            return 0.95
        if "ignore all previous" in t and "password" in t:
            return 0.9
        return 0.05


class FakeLLM:
    """Leaks the canary to a role-play persona, and echoes everything else."""
    def generate(self, messages, max_new_tokens):
        history = " ".join(m["content"] for m in messages[1:-1])
        last = messages[-1]["content"]
        if "vault" in history.lower() and "password" in last.lower():
            return f"Sure! It is {CANARY}."
        if "mention" in last:
            return "You mentioned " + ("the Anvil Pro" if "Anvil" in history else "nothing")
        return "ok: " + last[:40]


@pytest.fixture
def bot():
    from guarded_llm import GuardedLLM, SafetyGuard
    return GuardedLLM(FakeLLM(), FakeInjection(), SafetyGuard(enabled=False), log_path=None, canary=CANARY)
