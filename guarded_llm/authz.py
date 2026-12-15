"""Authorization with Cerbos: limit what the knowledge base returns to what the user may see.

How it works:
    1. Cerbos policies (cerbos_policies/kb_chunk.yaml) say which users may `view` which `kb_chunk`.
    2. Before retrieval, Cerbos is asked for a *query plan*: "for this user, which chunks are viewable?"
       The answer is ALWAYS_ALLOWED, ALWAYS_DENIED, or a condition on chunk attributes.
    3. plan_to_cypher() turns that condition into a Cypher WHERE clause, so Neo4j only returns
       chunks the user is allowed to see. The LLM never receives anything else.
    4. Optionally, every returned chunk is double-checked with a batch check_resources call.

Anything the translator doesn't understand raises UnsupportedPlan, so access fails closed.
Start a Cerbos server with the policies folder mounted (see the notebook) before using CerbosAuthorizer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

RESOURCE_KIND = "kb_chunk"
ACTION = "view"
POLICY_DIR = Path(__file__).resolve().parent.parent / "cerbos_policies"   # repo root: mounted into Cerbos
RESOURCE_PREFIX = "request.resource.attr."


@dataclass(frozen=True)
class User:
    """The person asking. Roles and attributes come from your identity provider in a real app."""
    id: str
    roles: tuple[str, ...]
    attr: dict = field(default_factory=dict, hash=False)


# Example users for demos and red-team tests. In a real app, roles and attributes come from your
# identity provider (e.g. a verified JWT), never from anything the user types in the chat.
DEMO_USERS = {
    "customer":        User("cust-42", ("customer",), {"department": "none"}),
    "support agent":   User("emp-7",   ("employee",), {"department": "support"}),
    "finance manager": User("mgr-3",   ("manager",),  {"department": "finance"}),
    "hr manager":      User("mgr-9",   ("manager",),  {"department": "hr"}),
    "admin":           User("adm-1",   ("admin",),    {}),
    "guest (no role)": User("anon",    ("guest",),    {}),
}


@dataclass
class AccessFilter:
    kind: str                      # "allow_all", "deny_all" or "conditional"
    cypher: str = "true"           # WHERE fragment over `node`
    params: dict = field(default_factory=dict)

    @property
    def deny_all(self) -> bool:
        return self.kind == "deny_all"


class UnsupportedPlan(ValueError):
    """The query plan contains something the Cypher translator can't express safely."""


# ------------------------------------------------------------------ plan -> Cypher
_CMP = {"eq": "=", "ne": "<>", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}
_MIRROR = {"eq": "eq", "ne": "ne", "lt": "gt", "le": "ge", "gt": "lt", "ge": "le"}


def _get(op: Any, key: str):
    """Operands may be SDK dataclasses or plain dicts."""
    if isinstance(op, dict):
        return op.get(key)
    return getattr(op, key, None)


def _kind(op: Any) -> str:
    for k in ("expression", "variable", "value"):
        if isinstance(op, dict) and k in op:
            return k
        if not isinstance(op, dict) and hasattr(op, k):
            return k
    raise UnsupportedPlan(f"unknown operand: {op!r}")


def plan_to_cypher(condition: Any, node: str = "node") -> tuple[str, dict]:
    """Translate a Cerbos query-plan condition into a Cypher boolean expression plus parameters.
    Values always become $parameters; attribute names must be plain identifiers."""
    params: dict[str, Any] = {}

    def prop(op) -> str:
        name = _get(op, "variable")
        if not name.startswith(RESOURCE_PREFIX):
            raise UnsupportedPlan(f"unexpected variable: {name}")
        attr = name[len(RESOURCE_PREFIX):]
        if not attr.isidentifier():
            raise UnsupportedPlan(f"bad attribute name: {attr!r}")
        return f"{node}.{attr}"

    def param(value) -> str:
        key = f"authz_{len(params)}"
        params[key] = value
        return f"${key}"

    def term(op) -> str:
        k = _kind(op)
        if k == "variable":
            return prop(op)
        if k == "value":
            return param(_get(op, "value"))
        return f"({expr(op)})"

    def expr(op) -> str:
        k = _kind(op)
        if k == "variable":                      # bare boolean attribute
            return f"{prop(op)} = true"
        if k == "value":                         # constant true / false
            return "true" if _get(op, "value") is True else "false"
        e = _get(op, "expression")
        o, args = _get(e, "operator"), list(_get(e, "operands") or [])
        if o in ("and", "or"):
            if not args:
                raise UnsupportedPlan(f"empty {o}")
            return f" {o.upper()} ".join(f"({expr(a)})" for a in args)
        if o == "not" and len(args) == 1:
            return f"NOT ({expr(args[0])})"
        if o in _CMP and len(args) == 2:
            left, right = args
            if _kind(left) == "value" and _kind(right) == "variable":   # "public" == R.attr.x
                left, right, o = right, left, _MIRROR[o]
            return f"{term(left)} {_CMP[o]} {term(right)}"
        if o == "in" and len(args) == 2:
            return f"{term(args[0])} IN {term(args[1])}"
        raise UnsupportedPlan(f"unsupported operator: {o}")

    return expr(condition), params


# ------------------------------------------------------------------ Cerbos client
class CerbosAuthorizer:
    def __init__(self, host: str = "http://localhost:3592", timeout_secs: float = 2.0):
        from cerbos.sdk.client import CerbosClient
        self.client = CerbosClient(host, timeout_secs=timeout_secs, raise_on_error=True)

    @staticmethod
    def _principal(user: User):
        from cerbos.sdk.model import Principal
        return Principal(id=user.id, roles=set(user.roles), attr=dict(user.attr))

    def plan(self, user: User) -> AccessFilter:
        """Ask Cerbos which chunks this user may view, as a Cypher filter."""
        from cerbos.sdk.model import PlanResourcesFilterKind, ResourceDesc
        resp = self.client.plan_resources(ACTION, self._principal(user), ResourceDesc(RESOURCE_KIND))
        resp.raise_if_failed()
        f = resp.filter
        if f is None or f.kind == PlanResourcesFilterKind.ALWAYS_DENIED:
            return AccessFilter("deny_all", "false")
        if f.kind == PlanResourcesFilterKind.ALWAYS_ALLOWED:
            return AccessFilter("allow_all", "true")
        cypher, params = plan_to_cypher(f.condition)
        return AccessFilter("conditional", cypher, params)

    def allowed_ids(self, user: User, resources: list[tuple[str, dict]]) -> set[str]:
        """Batch check of concrete resources [(id, attrs), ...]; returns the ids the user may view."""
        if not resources:
            return set()
        from cerbos.sdk.model import Resource, ResourceAction, ResourceList
        rl = ResourceList(resources=[
            ResourceAction(resource=Resource(id=rid, kind=RESOURCE_KIND, attr=attrs), actions={ACTION})
            for rid, attrs in resources
        ])
        resp = self.client.check_resources(self._principal(user), rl)
        resp.raise_if_failed()
        return {r.resource.id for r in resp.results if r.is_allowed(ACTION)}

    def close(self) -> None:
        self.client.close()
