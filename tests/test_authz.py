import pytest

from guarded_llm.authz import POLICY_DIR, UnsupportedPlan, plan_to_cypher


def var(name):
    return {"variable": f"request.resource.attr.{name}"}


def val(v):
    return {"value": v}


def op(operator, *operands):
    return {"expression": {"operator": operator, "operands": list(operands)}}


def test_policy_folder_exists():
    assert (POLICY_DIR / "kb_chunk.yaml").exists()


def test_manager_plan_becomes_parameterised_cypher():
    plan = op("or", op("eq", var("classification"), val("public")),
              op("and", op("eq", val("confidential"), var("classification")),
                 op("eq", var("department"), val("finance"))))
    cypher, params = plan_to_cypher(plan)
    assert "node.classification = $authz_0" in cypher and " OR " in cypher and " AND " in cypher
    assert sorted(params.values()) == ["confidential", "finance", "public"]


def test_unknown_operator_fails_closed():
    with pytest.raises(UnsupportedPlan):
        plan_to_cypher(op("regex", var("classification"), val(".*")))
    with pytest.raises(UnsupportedPlan):
        plan_to_cypher(op("eq", {"variable": "request.principal.attr.x"}, val(1)))
