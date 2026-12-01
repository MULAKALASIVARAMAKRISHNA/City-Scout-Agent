"""Long-term semantic memory: remembers user preferences (diet, allergies, budget, travel style ...) across sessions.

    text --embed--> vector --> Qdrant (local mode, on disk: data/memory_qdrant/, cosine search)

Embeddings (free only), chosen with EMBED_PROVIDER = auto | gemini | local | hash:
  * GeminiEmbedder     - gemini-embedding-001 via the free GEMINI_API_KEY (real semantic search)
  * FastembedEmbedder  - open-source model on your CPU via fastembed/ONNX: no key, no server (model downloads once)
  * HashEmbedder       - local, offline, no key (character n-gram hashing; fuzzy-lexical, always the safety-net fallback)
A provider that is not available (no key, package missing, model cannot load) degrades to HashEmbedder, never an error.
Vector store: qdrant-client in LOCAL mode (embedded, no server, no Docker). One collection per vector size, because
Qdrant fixes the size per collection and the embedder (and its dims) can change between sessions.

Safety design: memories of category 'diet' and 'allergy' are PINNED - always injected into the prompt, even when
the current question is not semantically close to them ("hotels in Kyoto" must still know you are vegetarian).
Everything else is retrieved by similarity to the user's message.
"""
import atexit
import importlib.util
import math
import re
import sqlite3
import sys
import threading
import zlib
from array import array
from datetime import datetime, timezone
from pathlib import Path

try:
    from qdrant_client import QdrantClient, models
except ImportError:                                                     # clear message instead of a bare traceback
    QdrantClient = models = None

from .errors import AgentError, ProviderError, ToolError

CATEGORIES = ("diet", "allergy", "budget", "travel_style", "accommodation", "other")
PINNED = ("diet", "allergy")
EMBED_PROVIDERS = ("auto", "gemini", "local", "hash")


def _norm(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _dot(a, b) -> float:
    return sum(x * y for x, y in zip(a, b))


# ----------------------------------------------------------------------------- embedders
class HashEmbedder:
    """Offline fallback. Hashes word unigrams + char trigrams into a fixed-size vector (no model, no network)."""
    min_score = 0.25
    dup_score = 0.80

    def __init__(self, dims: int = 256):
        self.dims = dims
        self.tag = f"hash-{dims}"

    def embed(self, text: str, task: str = "doc") -> list[float]:
        t = re.sub(r"\s+", " ", text.lower()).strip()
        feats = re.findall(r"[a-z0-9\u0900-\u0dff]+", t) + [t[i:i + 3] for i in range(max(len(t) - 2, 0))]
        v = [0.0] * self.dims
        for f in feats:
            h = zlib.crc32(f.encode())
            v[h % self.dims] += 1.0 if (h >> 16) & 1 else -1.0
        return _norm(v)


class GeminiEmbedder:
    """gemini-embedding-001 on the free tier. Output is truncated (Matryoshka) to `dims` and re-normalised."""
    min_score = 0.55
    dup_score = 0.88

    def __init__(self, http, key: str, model: str = "gemini-embedding-001", dims: int = 256):
        self.http, self.key, self.model, self.dims = http, key, model, dims
        self.tag = f"gemini:{model}:{dims}"

    def embed(self, text: str, task: str = "doc") -> list[float]:
        body = {"model": f"models/{self.model}", "content": {"parts": [{"text": text[:2000]}]},
                "taskType": "RETRIEVAL_QUERY" if task == "query" else "RETRIEVAL_DOCUMENT",
                "outputDimensionality": self.dims}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:embedContent"
        d = self.http.post_json(url, body, headers={"x-goog-api-key": self.key}, error_cls=ProviderError)
        vals = (d.get("embedding") or {}).get("values")
        if not vals:
            raise ProviderError("embedding response had no values", code="empty_embedding")
        return _norm(vals)


# (min_score, dup_score) per local model. STARTING VALUES, not validated on real data: tune if recall is too
# strict/loose or if distinct facts get merged. Unknown models use (0.50, 0.90).
_LOCAL_THRESHOLDS = {
    "BAAI/bge-small-en-v1.5": (0.60, 0.92),
    "sentence-transformers/all-MiniLM-L6-v2": (0.40, 0.88),
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": (0.45, 0.88),
}


class FastembedEmbedder:
    """Free open-source embeddings on your own CPU (fastembed = ONNX, no API key, no server, no per-call quota).
    The model files download once from Hugging Face into `cache_dir`; after that it works offline.
    Loaded lazily on first use. If it cannot load, raises ProviderError('embedder_unavailable') and Memory falls back to
    HashEmbedder (the failure is remembered, so the download is not retried on every call)."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", cache_dir=None):
        self.model, self.cache_dir = model, cache_dir
        self.tag = f"fastembed:{model}"
        self.min_score, self.dup_score = _LOCAL_THRESHOLDS.get(model, (0.50, 0.90))
        self._m = None
        self._failed = None

    def _load(self):
        if self._failed:
            raise self._failed
        if self._m is None:
            try:
                from fastembed import TextEmbedding
                self._m = TextEmbedding(model_name=self.model, cache_dir=str(self.cache_dir) if self.cache_dir else None)
            except Exception as e:                                      # missing package, unknown model, no network ...
                self._failed = ProviderError(f"local embedding model {self.model!r} unavailable: {e}",
                                             code="embedder_unavailable", retryable=False)
                raise self._failed
        return self._m

    def embed(self, text: str, task: str = "doc") -> list[float]:
        m = self._load()
        try:
            vec = next(iter(m.embed([text[:2000]])))
        except Exception as e:
            raise ProviderError(f"local embedding failed: {e}", code="embedding_failed")
        return _norm([float(x) for x in vec])


def make_embedder(settings, http, tracer=None):
    """Pick the primary embedder from settings.embed_provider. Never raises: anything unavailable -> HashEmbedder + a warning."""
    want = (getattr(settings, "embed_provider", "auto") or "auto").strip().lower()
    dims = settings.embed_dims

    def warn(msg: str) -> None:
        print(f"[memory] {msg}", file=sys.stderr)

    def fall_back(reason: str):
        warn(f"EMBED_PROVIDER={want}: {reason}; using the offline hash embedder instead.")
        if tracer:
            tracer.event("embed_provider", requested=want, using=f"hash-{dims}", reason=reason)
        return HashEmbedder(dims)

    if want not in EMBED_PROVIDERS:
        warn(f"unknown EMBED_PROVIDER={want!r} (use auto, gemini, local or hash); treating it as 'auto'.")
        want = "auto"
    if want == "hash":
        return HashEmbedder(dims)
    if want in ("auto", "gemini"):
        if settings.gemini_key:
            return GeminiEmbedder(http, settings.gemini_key, settings.embed_model, dims)
        return HashEmbedder(dims) if want == "auto" else fall_back("GEMINI_API_KEY is not set")
    if importlib.util.find_spec("fastembed") is None:                   # want == "local"
        return fall_back("fastembed is not installed (pip install -r requirements.txt)")
    return FastembedEmbedder(settings.embed_local_model, Path(settings.data_dir) / "models")


# ----------------------------------------------------------------------------- vector store (Qdrant local mode)
_PREFIX = "memories_"
_OP_LOCK = threading.RLock()                    # local mode is embedded: serialise every operation in this process
_CLIENTS: dict[str, "QdrantClient"] = {}        # one client per path: Qdrant local mode locks the folder per client


def _client_for(path: Path):
    if QdrantClient is None:
        raise RuntimeError("qdrant-client is not installed. Run: pip install -r requirements.txt")
    key = str(Path(path).resolve())
    with _OP_LOCK:
        if key not in _CLIENTS:
            _CLIENTS[key] = QdrantClient(path=key)
        return _CLIENTS[key]


def close_all_clients() -> None:
    """Flush and release every open local Qdrant folder (also runs at interpreter exit)."""
    with _OP_LOCK:
        for c in _CLIENTS.values():
            try:
                c.close()
            except Exception:
                pass
        _CLIENTS.clear()


atexit.register(close_all_clients)


class VectorStore:
    """Qdrant-backed memory table. One point per memory: vector + payload (text, category, tag, created, updated, hits).
    Memory ids are integers (Qdrant point ids), assigned as max(existing id)+1."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self._lock = _OP_LOCK
        self.q = _client_for(self.path)
        self._known: set[str] = set()

    # ---- helpers
    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    @staticmethod
    def _filter(tag=None, category=None, not_tag=None):
        must, must_not = [], []
        if tag:
            must.append(models.FieldCondition(key="tag", match=models.MatchValue(value=tag)))
        if category:
            must.append(models.FieldCondition(key="category", match=models.MatchValue(value=category)))
        if not_tag:
            must_not.append(models.FieldCondition(key="tag", match=models.MatchValue(value=not_tag)))
        return models.Filter(must=must or None, must_not=must_not or None) if (must or must_not) else None

    def _colls(self) -> list[str]:
        return [c.name for c in self.q.get_collections().collections if c.name.startswith(_PREFIX)]

    def _coll(self, dim: int, create: bool = True):
        name = f"{_PREFIX}{dim}"
        if name not in self._known:
            if name not in self._colls():
                if not create:
                    return None
                self.q.create_collection(name, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
            self._known.add(name)
        return name

    def _scroll(self, name, flt=None, vectors=False, payload=True) -> list:
        out, off = [], None
        while True:
            recs, off = self.q.scroll(name, scroll_filter=flt, limit=256, offset=off,
                                      with_payload=payload, with_vectors=vectors)
            out += recs
            if off is None:
                return out

    def _locate(self, mid: int):
        for name in self._colls():
            recs = self.q.retrieve(name, ids=[int(mid)], with_payload=True, with_vectors=True)
            if recs:
                return name, recs[0]
        return None

    def _max_id(self) -> int:
        return max((int(r.id) for n in self._colls() for r in self._scroll(n, payload=False)), default=0)

    def _put(self, mid, text, category, tag, vec, created, updated, hits) -> None:
        name = self._coll(len(vec))
        self.q.upsert(name, points=[models.PointStruct(
            id=int(mid), vector=[float(x) for x in vec],
            payload={"text": text, "category": category, "tag": tag,
                     "created": created, "updated": updated, "hits": int(hits)})])

    @staticmethod
    def _row(rec) -> dict:
        p = rec.payload
        return {"id": int(rec.id), "text": p["text"], "category": p["category"], "tag": p["tag"],
                "vec": list(rec.vector) if rec.vector is not None else [], "updated": p["updated"], "hits": p["hits"]}

    # ---- same interface as the old SQLite store
    def add(self, text, category, tag, vec) -> int:
        with self._lock:
            mid, now = self._max_id() + 1, self._now()
            self._put(mid, text, category, tag, vec, now, now, 0)
            return mid

    def update(self, mid, text, tag, vec) -> None:
        with self._lock:
            loc = self._locate(mid)
            if not loc:
                return
            name, rec = loc
            p = rec.payload
            if name != self._coll(len(vec)):                            # embedder dims changed: move to the right collection
                self.q.delete(name, points_selector=models.PointIdsList(points=[int(mid)]))
            self._put(mid, text, p["category"], tag, vec, p["created"], self._now(), p["hits"])

    def delete(self, mid) -> bool:
        with self._lock:
            loc = self._locate(mid)
            if not loc:
                return False
            self.q.delete(loc[0], points_selector=models.PointIdsList(points=[int(mid)]))
            return True

    def touch(self, ids) -> None:
        with self._lock:
            for i in ids:
                loc = self._locate(i)
                if loc:
                    self.q.set_payload(loc[0], payload={"hits": int(loc[1].payload["hits"]) + 1}, points=[int(i)])

    def rows(self, tag=None, category=None) -> list[dict]:
        flt = self._filter(tag=tag, category=category)
        with self._lock:
            out = [self._row(r) for n in self._colls() for r in self._scroll(n, flt, vectors=True)]
        return sorted(out, key=lambda r: r["id"])

    def search(self, qvec, tag, k=5, category=None) -> list[dict]:
        with self._lock:
            name = self._coll(len(qvec), create=False)
            if name is None:
                return []
            res = self.q.query_points(name, query=[float(x) for x in qvec], query_filter=self._filter(tag=tag, category=category),
                                      limit=k, with_payload=True, with_vectors=True).points
            return [{**self._row(r), "score": float(r.score)} for r in res]

    def count(self) -> int:
        with self._lock:
            return sum(self.q.count(n, exact=True).count for n in self._colls())

    def stale(self, tag) -> list[dict]:
        flt = self._filter(not_tag=tag)
        with self._lock:
            return [{"id": int(r.id), "text": r.payload["text"]} for n in self._colls() for r in self._scroll(n, flt)]

    def import_row(self, mid, text, category, tag, vec, created, updated, hits) -> None:
        """Insert a memory with a given id (used by the one-time SQLite migration)."""
        with self._lock:
            self._put(mid, text, category, tag, vec, created, updated, hits)


def migrate_legacy_sqlite(store: VectorStore, legacy: Path) -> int:
    """One-time import of the old SQLite memory file into an EMPTY Qdrant store, keeping ids. Returns rows imported."""
    legacy = Path(legacy)
    if not legacy.is_file() or store.count():
        return 0
    db = sqlite3.connect(legacy)
    try:
        rows = db.execute("SELECT id,text,category,emb_tag,vec,created,updated,hits FROM memories ORDER BY id").fetchall()
    except sqlite3.Error:
        return 0
    finally:
        db.close()
    for mid, text, cat, tag, blob, created, updated, hits in rows:
        a = array("f")
        a.frombytes(blob)
        store.import_row(mid, text, cat, tag, list(a), created, updated, hits)
    try:
        legacy.rename(legacy.with_name(legacy.name + ".migrated"))
    except OSError:
        pass
    return len(rows)


# ----------------------------------------------------------------------------- service
class Memory:
    """What the agent talks to: remember / recall / forget / context_for(user_text)."""

    def __init__(self, store: VectorStore, primary, fallback=None, tracer=None, top_k=4, max_pinned=6):
        self.store, self.primary, self.fallback, self.tracer = store, primary, fallback or HashEmbedder(), tracer
        self.top_k, self.max_pinned = top_k, max_pinned
        self._qcache: dict[tuple, list[float]] = {}

    # ---- embedding with graceful degradation
    def _embed(self, text: str, task: str):
        """Returns (embedder, vector). Falls back to the offline embedder if the free API fails (quota, network)."""
        key = (self.primary.tag, task, text)
        if key in self._qcache:
            return self.primary, self._qcache[key]
        try:
            v = self.primary.embed(text, task)
            if len(self._qcache) > 64:
                self._qcache.clear()
            self._qcache[key] = v
            return self.primary, v
        except AgentError as e:
            if self.tracer:
                self.tracer.error(e, "memory:embed")
            return self.fallback, self.fallback.embed(text, task)

    def reindex(self) -> int:
        """Re-embed memories written under a different/fallback embedder so they are searchable again."""
        n = 0
        for r in self.store.stale(self.primary.tag):
            try:
                self.store.update(r["id"], r["text"], self.primary.tag, self.primary.embed(r["text"], "doc"))
                n += 1
            except AgentError:
                break                                                   # primary unavailable: try next session
        return n

    # ---- write
    def remember(self, text: str, category: str = "other") -> dict:
        text = re.sub(r"\s+", " ", (text or "")).strip()
        if len(text) < 3:
            raise ToolError("memory text is empty", code="invalid_args")
        if len(text) > 300:
            raise ToolError("memory must be one short fact (<=300 chars)", code="invalid_args")
        category = category if category in CATEGORIES else "other"
        emb, vec = self._embed(text, "doc")
        near = self.store.search(vec, emb.tag, 1, category)
        if near and near[0]["score"] >= emb.dup_score:                  # same fact restated/changed: update, don't pile up
            self.store.update(near[0]["id"], text, emb.tag, vec)
            return {"id": near[0]["id"], "action": "updated", "replaced": near[0]["text"]}
        return {"id": self.store.add(text, category, emb.tag, vec), "action": "saved"}

    def forget(self, mid: int) -> bool:
        return self.store.delete(int(mid))

    # ---- read
    def recall(self, query: str, k: int | None = None) -> list[dict]:
        emb, q = self._embed(query, "query")
        hits = [h for h in self.store.search(q, emb.tag, k or self.top_k) if h["score"] >= emb.min_score]
        if hits:
            self.store.touch([h["id"] for h in hits])
        return [{"id": h["id"], "text": h["text"], "category": h["category"], "score": round(h["score"], 2)} for h in hits]

    def pinned(self) -> list[dict]:
        rows = [r for c in PINNED for r in self.store.rows(category=c)]
        return [{"id": r["id"], "text": r["text"], "category": r["category"]} for r in rows[-self.max_pinned:]]

    def context_for(self, user_text: str) -> str:
        """Prompt block injected every turn: pinned safety facts + memories similar to this message. '' if none."""
        try:
            seen, lines = set(), []
            for m in self.pinned() + self.recall(user_text):
                if m["id"] not in seen:
                    seen.add(m["id"]); lines.append(f"- [{m['id']}] ({m['category']}) {m['text']}")
            if not lines:
                return ""
            return ("\nLong-term user memory (from past chats; honour these unless the user says otherwise now):\n"
                    + "\n".join(lines))
        except AgentError as e:                                         # memory must never break a chat turn
            if self.tracer:
                self.tracer.error(e, "memory:context")
            return ""

    def all(self) -> list[dict]:
        return [{"id": r["id"], "category": r["category"], "text": r["text"], "updated": r["updated"], "hits": r["hits"]}
                for r in self.store.rows()]


def build_memory(settings, http, tracer=None) -> Memory:
    """Embedder chosen by EMBED_PROVIDER (see make_embedder); always returns a working Memory.
    Vectors live in <memory_path stem>_qdrant/ (data/memory_qdrant/); an old data/memory.db is imported once.
    Memories written under another embedder are re-embedded at startup (reindex)."""
    legacy = Path(settings.memory_path)
    store = VectorStore(legacy.with_name(legacy.stem + "_qdrant"))
    migrate_legacy_sqlite(store, legacy)
    primary = make_embedder(settings, http, tracer)
    if tracer:
        tracer.event("embed_provider", requested=getattr(settings, "embed_provider", "auto"), using=primary.tag)
    mem = Memory(store, primary, HashEmbedder(settings.embed_dims), tracer, settings.memory_top_k)
    mem.reindex()
    return mem
