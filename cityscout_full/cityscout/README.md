# CityScout - terminal travel agent (free-tier, LangGraph agent)

Chat in the terminal; the LLM calls tools to plan trips, find restaurants/hotels/flights in **any city**, and book.

```
pip install -r requirements.txt   # qdrant-client (memory) + langgraph (agent graph, checkpoints) [+ optional: fastembed, opentelemetry]
cp .env.example .env      # add SARVAM_API_KEY (tried first) and GEMINI_API_KEY (fallback)
python main.py            # MOCK data by default (offline, any city); add --live for OpenStreetMap/Open-Meteo
#                          --debug (live trace)  --budget 40000  --auto-approve (demo)
python -m unittest discover -s tests -t . -v      # offline tests, no keys
```
Commands: `/stats /bookings /memory /forget <id> /export /reset /resume /help /exit`

## Architecture
```
You -> Agent.turn -> LangGraph:  recall -> model -> tools -> respond      (checkpointed every step)
                                            |         ^   |
                                  LLM.generate         \__/  tools loop (one call per step; booking = approval interrupt)
   [Sarvam -> Gemini -> optional Groq]  (rate limit, token budget, tracing)
                         |  tool calls
                         v
        tools.execute -> guards (ids, dates, approval) -> Geo / Flights / BookingStore
```
| Module | Role |
|---|---|
| `llm.py` | Gemini native tool calling + OpenAI-compatible fallback; the only door to a model |
| `agent.py` | LangGraph graph (recall -> model -> tools -> respond), booking approval as an interrupt, SQLite checkpoints, `/resume`; keeps only user text + final answer in history (token saver) |
| `tools.py` | `plan_trip` (1 call = flights+hotels+daily lunch/dinner+weather+cost), searches, `book`, `cancel_booking` |
| `geo.py` | free keyless data: Nominatim, Overpass/OSM, Open-Meteo; 24h disk cache |
| `memory.py` | long-term semantic memory: embeddings chosen by `EMBED_PROVIDER` (Gemini / local fastembed / offline hash) + Qdrant local-mode vector store `data/memory_qdrant/` |
| `obs.py` | `logs/<session>.jsonl` (every LLM call w/ tokens+latency, tool call, error; PII/keys redacted) + `logs/metrics.jsonl`; optional sink for Phoenix |
| `phoenix_trace.py` | optional Arize Phoenix export (OpenTelemetry spans); only active when `PHOENIX_COLLECTOR_ENDPOINT` is set |
| `errors.py` | typed errors with `code`, `retryable`, `details` |

## Booking approval (human in the loop)
`book` / `cancel_booking` first run their guards (known id, valid date, valid args). Only then does the graph pause
(LangGraph `interrupt`) and the terminal asks `Approve: ... (y/n)`. The answer resumes the graph. No answer, no booking.
If the terminal closes while the question is open, the pause is saved; `/resume` asks again.

## Saved conversations (`/resume`)
Every graph step is checkpointed in `data/checkpoints.db`. `/resume` lists saved conversations, `/resume <number|id>`
reopens one (history, search results for the booking guard, and a pending approval if there was one).
`/reset` starts a new conversation; the old one stays resumable. Delete `data/checkpoints.db*` to wipe all.

## Long-term memory (semantic search)
Say "I'm vegan now" or "I'm allergic to peanuts" and the LLM calls `remember_preference`; it is embedded and stored in
Qdrant local mode (`data/memory_qdrant/`, embedded, no server). Every later turn, `diet`/`allergy` memories are always
injected, plus the top-4 memories semantically similar to your message. Restated facts update instead of duplicating; a
diet change also rewrites `data/profile.json`. `/memory` lists, `/forget <id>` deletes. Delete `data/memory_qdrant/` to wipe.
An existing `data/memory.db` from older versions is imported once (ids kept) and renamed to `data/memory.db.migrated`.
Only one CityScout process can use the memory folder at a time (Qdrant local-mode lock).

**Embeddings: pick with `EMBED_PROVIDER` in `.env`** (all free):

| Value | What it uses |
|---|---|
| `auto` (default) | Gemini free embeddings if `GEMINI_API_KEY` is set, else the offline hash embedder |
| `gemini` | `gemini-embedding-001` (`EMBED_MODEL`); no key -> hash fallback + warning |
| `local` | open-source model on your CPU via `fastembed` (`EMBED_LOCAL_MODEL`, default `BAAI/bge-small-en-v1.5`); no key, no quota; model downloads once into `data/models/`, then works offline. For Hindi/Telugu try `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| `hash` | offline, fuzzy-lexical, no model |

If the chosen provider fails (quota, no network, package/model missing) memory falls back to the hash embedder for that call.
When you switch provider, existing memories are re-embedded automatically at the next start (`/memory` shows them all the
whole time; diet/allergy memories are always injected regardless of embedder).

## Optional: Arize Phoenix tracing
Off by default. Set `PHOENIX_COLLECTOR_ENDPOINT` in `.env` (Phoenix Cloud free tier `https://app.phoenix.arize.com/s/<space>`
plus `PHOENIX_API_KEY`, or a Phoenix you run yourself, e.g. `http://localhost:6006`) and install the optional
`opentelemetry-*` packages. CityScout then ALSO sends OpenTelemetry spans (OpenInference attributes): one `turn` span per
message with `llm <provider>` spans (model, prompt/completion tokens, latency) and `tool <name>` spans (arguments, ERROR status
on failure) beneath it; errors and approvals are span events. The header shows `Phoenix tracing ON`.
- CityScout never starts a Phoenix server or opens a browser; viewing the traces is done in Phoenix itself, outside this app.
- `obs.py` logs are unchanged and still the terminal-only source of truth (`logs/<session>.jsonl`, `/stats`).
- Text is redacted (emails, phones, API keys) and truncated to 500 chars. `PHOENIX_HIDE_CONTENT=1` sends no prompts,
  tool arguments or free text at all. Anything you do send goes to whoever runs the endpoint.
- If the endpoint is unreachable, nothing breaks (errors are hidden unless `PHOENIX_DEBUG=1`); exit can wait up to ~5 s to flush.

## Token / free-tier discipline
Tiny system prompt, compact tool schemas, top-N results, 5 KB tool-result cap, no hidden thinking tokens,
6-turn history, one `plan_trip` call instead of many, RPM/TPM limiter, hard session budget (60k tokens), disk cache.
Each reply prints `tokens: in/out | session used/budget`.

## Be aware (honest limits)
- **Bookings are simulated** (local JSON, idempotent). Restaurant results include the venue phone when OSM has it.
- **Flight fares and hotel/meal prices are estimates** (labelled `est.`): no free live fare/rate API exists.
  Plug a real provider into `flights.py` (Duffel/Amadeus) - same return shape.
- OSM coverage varies by city; `diet_ok` only where venues are tagged.
- Verify `GEMINI_MODEL` in AI Studio; set `CITYSCOUT_CONTACT` (Nominatim policy).
- Every booking needs a human `y/n` in code; the LLM cannot skip it.

## Debugging
`grep '"kind": "error"' logs/*.jsonl` | tokens per turn: filter `llm_call` by `turn_id`. Embedder choice: `grep embed_provider logs/*.jsonl`.
