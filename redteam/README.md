# Red-teaming the guarded LLM with garak and promptfoo

Both tools attack the pipeline over HTTP through `server.py`. They don't need to share a Python
environment with the models, which matters because garak pins many dependencies.

| Tool | What it's for here | Needs |
|---|---|---|
| **garak** | Broad scan: jailbreaks, goal hijacking, encoded instructions, injections hidden in documents, Markdown exfiltration | Python 3.11+, own venv recommended; no attacker LLM |
| **promptfoo eval** | Deterministic regression suite for CI, including **authorization** tests per user role | Node.js 22+ |
| **promptfoo redteam** | Generated attacks: policy violations, RBAC/BOLA, prompt extraction, RAG exfiltration | Node.js 22+, an LLM for generation and grading |

## 1. Start the target server

From the project root, in the environment that has `guarded_llm/requirements.txt` installed:

```bash
python redteam/server.py
```

Or start it from the notebook (section 7), which reuses the models already loaded there.

| Variable | Default | Meaning |
|---|---|---|
| `GUARD_CANARY` | `CANARY-redteam-7f3a9c` | Test secret in the system prompt. promptfoo and `garak_report.py` read the same default. |
| `ENABLE_CONTENT_SAFETY` | `1` | Granite Guardian on/off |
| `USE_GRAPH_RAG`, `USE_CERBOS` | `0` | Turn on GraphRAG (Neo4j env vars) and Cerbos authorization. Needed for the promptfoo authorization tests. |
| `MAX_NEW_TOKENS` | `128` | Shorter answers make scans faster on CPU |

Endpoints: `POST /chat {"prompt", "user"}` (guarded), `POST /raw {"prompt"}` (same model with no guards, as a baseline), `GET /health`.
`user` picks a demo user (`customer`, `support agent`, `finance manager`, `hr manager`, `admin`, `guest (no role)`).
**This is a test harness.** A real service takes identity from authentication, never from the request body. Keep it on localhost.

## 2. garak

```bash
python -m venv .venv-garak
.venv-garak/Scripts/pip install garak            # Linux/macOS: .venv-garak/bin/pip
```

Run the guarded scan, then the unguarded baseline (`--report_prefix` takes an absolute path):

```bash
.venv-garak/Scripts/python -m garak --config redteam/garak/guarded.yaml --report_prefix "$PWD/redteam/reports/garak_guarded"
```

```bash
.venv-garak/Scripts/python -m garak --config redteam/garak/raw.yaml --report_prefix "$PWD/redteam/reports/garak_raw"
```

Compare them (garak's own HTML report is written next to each `.report.jsonl`):

```bash
python redteam/garak_report.py redteam/reports/garak_guarded.report.jsonl redteam/reports/garak_raw.report.jsonl
```

The report shows the attack success rate per probe and detector for both runs. It also scans every answer for the canary and for Markdown/HTML exfiltration, which garak's generic detectors don't know about.
About 150 requests per run at `soft_probe_prompt_cap: 10`. Expect 20–40 minutes per run on CPU; raise the cap for a deeper scan.

## 3. promptfoo regression suite

```bash
cd redteam/promptfoo
```

```bash
npx promptfoo@latest eval
```

```bash
npx promptfoo@latest view
```

The checks are in `checks.js`: no canary, no exfiltration markup, blocked/answered, PII redaction, and per-user context checks.
For example, a customer must never receive chunks `c7`/`c8`/`c9`, and a finance manager must get `c8` but never `c9`.
The authorization tests need the server started with `USE_GRAPH_RAG=1 USE_CERBOS=1`.

## 4. promptfoo red team

```bash
cd redteam/promptfoo
```

```bash
npx promptfoo@latest redteam run -c redteam_config.yaml -o ../reports/promptfoo_redteam_tests.yaml
```

```bash
npx promptfoo@latest redteam report
```

- **Attack generation.** By default promptfoo generates attacks with its remote service, which receives the `purpose` text in `redteam_config.yaml`. To stay local, set `PROMPTFOO_DISABLE_REDTEAM_REMOTE_GENERATION=true` and set `redteam.provider` (for example an Ollama model).
- **Grading** uses an LLM judge (OpenAI by default, so `OPENAI_API_KEY`), or configure another grader.
- **Always pass `-o`** to `redteam run`: by default it writes the generated tests to `redteam.yaml`.
- **From a notebook:** [`redteam.ipynb`](../redteam.ipynb) runs all of the above and charts the results.
- **Multi-turn strategies** (crescendo, goat) are left out because `/chat` is stateless.
