# marketmind-agent

A small marketing assistant. Give it brand documents and rules, then ask it to analyse a campaign or schedule one. It looks up the relevant documents, remembers rules such as a daily budget cap, and refuses a campaign that breaks them.

## What is inside

- **Search** (`rag.py`): BM25 keyword search and vector search, merged with reciprocal rank fusion. Data is kept in SQLite.
- **Memory** (`memory.py`): brand voice, audience and limits, stored per tenant.
- **Tools** (`tools.py`): campaign metrics, drafting, scheduling and a budget check.
- **API** (`api.py`): FastAPI, with a streaming endpoint.
- **MCP server** (`mcp_server.py`): the same tools as JSON-RPC over stdio.

## The model

By default (`LLM_PROVIDER=local`) **no language model is used**. A rule-based planner picks tools by keyword, so it runs offline and gives the same answer every time. With `LLM_PROVIDER=openai` and your own `OPENAI_API_KEY`, the model chooses the tools. That path is not covered by the tests.

## Run it

```bash
pip install -e ".[dev]"
pytest
python -m evals.run_evals
uvicorn marketmind.api:app --port 8000
```

Or `docker compose up --build`, then open `http://localhost:8000/docs`.

## Limitations

- The eval script checks 3 search questions and 3 tool calls using the rule-based planner. It catches broken code but does not measure AI quality.
- The default embeddings are hashed words, so they match wording rather than meaning.
- Scheduling only writes to the local database.

---

AI-assisted project.
