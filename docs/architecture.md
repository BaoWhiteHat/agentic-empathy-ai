# SoulMate architecture

```mermaid
flowchart LR
  UI[Next.js client] -->|HTTP and WebSocket| API[FastAPI]
  Voice[Voice companion] --> API
  API --> Auth[Account and origin checks]
  Auth --> Safety{Entry Safety decision}
  Safety -->|Restricted| Reply[Support response]
  Safety -->|Cleared| Perception[Perception and source selection]
  Perception --> Context[Assemble bounded evidence]
  Memory[(Neo4j owner memory)] --> Context
  Profile[Consented communication preferences] --> Context
  Store[(Chroma support examples)] --> Context
  Context --> Dialogue[Evidence-aware Dialogue]
  Dialogue --> Reply
```

The application uses `soulmate_runtime.Runtime` and the default `SoulMateGraph`. Browser routes live in `backend/soulmate_runtime/chat.py` and `backend/api`. The gateway sends language and embedding requests using the policy in `backend/soulmate_runtime/config.py`. Dialogue can use a bounded lookup of candidate owner memories on eligible requests. Mood history in the web client is scoped by account in browser storage.

The research runner substitutes a campaign graph for the application graph. Enhanced Agentic B plans Memory first, can select relevant turns and assess sufficiency in one structured call, then uses that decision to acquire support examples when appropriate. BME11 reused shared Safety decisions. See [study design](../research/bme11/README.md).
