
# Protections around LLM
```,
cerbos_policies/kb_chunk.yaml, the policy:
Role	Can see
customer	public chunks
employee	public and internal
manager	public, internal, and confidential chunks of their own department
admin	everything
any other role	nothing
authz.py:
CerbosAuthorizer: for each user, it asks Cerbos which chunks that user may view. The answer is “allow all”, “deny all” or a condition such as classification == "public" OR (classification == "confidential" AND department == "finance").
plan_to_cypher(): turns that condition into a Cypher filter with parameters, so Neo4j filters the chunks itself.
```