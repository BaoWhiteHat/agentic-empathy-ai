# SoulMate

SoulMate is a research system for non-clinical supportive dialogue. The Next.js client supports text and voice chat, reflections, and communication preferences. The FastAPI service runs a LangGraph pipeline with an entry Safety decision, emotion detection, optional Neo4j conversation memory, ChromaDB support examples, and evidence-aware response generation. An ESP32 speaker and the Python voice companion are optional.

The BME11 evaluation uses a separate research binding, Enhanced Agentic B (`AGENTIC_B_CONTEXT_REVISED`). Its final means were **2.332/6** on B1, **0.615/1** on B2, and **2.833/3** on B3 over 970 cases. [Results and reproduction](research/bme11/README.md)

| Path | Responsibility |
| --- | --- |
| [backend/soulmate_runtime](backend/soulmate_runtime) | Application runtime, API composition, graph, harnesses and runtime tests |
| [backend/agent](backend/agent), [backend/api](backend/api), [backend/core](backend/core) | Components, API routes and compatibility implementations |
| [frontend](frontend) | Next.js web client |
| [esp32](esp32) | Optional speaker firmware |
| [backend/evaluate](backend/evaluate), [backend/research_sandbox](backend/research_sandbox) | Benchmark and experimental implementations |
| [research](research) | Artifact manifest and verified aggregate release |
| [scripts](scripts), [docs](docs) | Verification, restoration, setup and architecture |

## Run locally

Install Python 3.12, [uv](https://docs.astral.sh/uv/), Node.js 24 and npm. Run the following from the repository root.

```sh
uv sync --locked
npm ci --prefix frontend
```

Copy [backend/.env.example](backend/.env.example) to `backend/.env`. Set `OPENAI_API_KEY` for live dialogue and embeddings. The gateway requests `gpt-6-luna` and `text-embedding-3-small`. Live dialogue requires an account that can access those model identifiers. Set `SOULMATE_AUTH_TOKENS` to a JSON object with an account ID and a unique token of at least 32 characters, for example by substituting the output of `python -c "import secrets; print(secrets.token_urlsafe(32))"` into the example file. Sign in using that account ID and token.

Run the backend and frontend in separate terminals from the repository root.

```sh
uv run --locked uvicorn --app-dir backend soulmate_runtime.app:app --host 127.0.0.1 --port 8000
npm run dev --prefix frontend
```

Open [the local web client](http://localhost:3000). The API schema is at [localhost:8000/docs](http://localhost:8000/docs). For another origin, set `SOULMATE_ALLOWED_ORIGINS` on the backend and `NEXT_PUBLIC_API_URL` in the frontend environment before building. Keep the browser and API on the same site if using cookie authentication. See [deployment settings](docs/development.md) for worker and HTTPS constraints.

To enable persistent memory, run Neo4j and supply `NEO4J_URI`, `NEO4J_USER`, and `NEO4J_PASSWORD`. To enable retrieved support examples, restore the matching Chroma store and set `SOULMATE_KNOWLEDGE_DB` to its absolute path. The corpus build script creates a new store and uses paid embeddings. For experiment verification, restore the exact frozen store. Voice and hardware require separate configuration. [Artifact restoration](research/README.md) · [Hardware and voice](docs/development.md#hardware-and-voice)

## Checks

```sh
uv run --locked python scripts/check_backend.py
python scripts/verify_results.py
npm run lint --prefix frontend
npm run typecheck --prefix frontend
npm run build --prefix frontend
```

The offline backend suite uses test doubles and skips split checks only if their restricted fixtures are absent. With the fixtures restored, use `--include-research-data` to require them. [Architecture](docs/architecture.md) · [Maintainer instructions](AGENTS.md)
