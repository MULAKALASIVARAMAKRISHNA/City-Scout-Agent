"""Observability: one JSONL file per session with every LLM call (tokens, latency), tool call, and error.

    logs/<session_id>.jsonl      full event stream, PII/keys redacted
    logs/metrics.jsonl           one summary line per finished session
Every event carries session_id + turn_id so a single user turn can be followed end to end.
Optional: `tracer.sink` (cityscout.phoenix_trace.PhoenixSink) receives the same events for Arize Phoenix. A sink can
never break the app: every call into it is wrapped.
"""
import json
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

_REDACT = [(re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "<email>"),
           (re.compile(r"(?<!\d)\+?\d[\d\s().-]{8,}\d"), "<phone>"),
           (re.compile(r"AIza[\w-]{20,}|gsk_[\w]{20,}|sk-[\w-]{20,}"), "<key>")]

_TYPED = ("turn_start", "llm_call", "tool_call", "error", "session_end")   # events the typed helpers forward themselves


def redact(text: str) -> str:
    for rx, rep in _REDACT:
        text = rx.sub(rep, text)
    return text


class Tracer:
    def __init__(self, log_dir: Path, debug: bool = False, session_id: str | None = None, sink=None):
        self.session_id = session_id or f"s-{uuid.uuid4().hex[:8]}"
        self.turn_id = "t0"
        self.debug, self.dir = debug, Path(log_dir)
        self.sink = sink                                                # optional Phoenix sink (None = off)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"{self.session_id}.jsonl"
        self._lock = threading.Lock()
        self.t0 = time.time()
        self.totals = {"llm_calls": 0, "in_tokens": 0, "out_tokens": 0, "tool_calls": 0,
                       "errors": 0, "turns": 0, "llm_ms": 0, "tool_ms": 0}
        self.errors_by_code: dict[str, int] = {}
        self.by_provider: dict[str, dict] = {}

    def _emit(self, name: str, *args) -> None:
        """Forward to the optional sink; observability must never break a chat turn."""
        if self.sink is not None:
            try:
                getattr(self.sink, name)(*args)
            except Exception:
                pass

    # ---- core writer
    def event(self, kind: str, **fields) -> None:
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
               "session_id": self.session_id, "turn_id": self.turn_id, "kind": kind, **fields}
        line = redact(json.dumps(rec, ensure_ascii=False, default=str))
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        if self.debug:
            print(f"\033[2m[{kind}] {line[:300]}\033[0m")
        if kind not in _TYPED:                                          # e.g. approval, embed_provider
            self._emit("event", kind, fields)

    # ---- typed helpers
    def new_turn(self, user_text: str) -> str:
        self.totals["turns"] += 1
        self.turn_id = f"t{self.totals['turns']}"
        self.event("turn_start", chars=len(user_text), text=user_text[:500])
        self._emit("turn_start", self.turn_id, user_text)
        return self.turn_id

    def llm_call(self, provider, model, in_tok, out_tok, ms, finish, tool_calls=0, waited_s=0.0):
        t = self.totals
        t["llm_calls"] += 1; t["in_tokens"] += in_tok; t["out_tokens"] += out_tok; t["llm_ms"] += ms
        p = self.by_provider.setdefault(provider, {"calls": 0, "in": 0, "out": 0})
        p["calls"] += 1; p["in"] += in_tok; p["out"] += out_tok
        self.event("llm_call", provider=provider, model=model, in_tokens=in_tok, out_tokens=out_tok,
                   latency_ms=ms, finish=finish, tool_calls=tool_calls, rate_wait_s=round(waited_s, 1))
        self._emit("llm", provider, model, in_tok, out_tok, ms, finish, tool_calls, round(waited_s, 1))

    def tool_call(self, name, args, ms, ok, result_chars=0, error_code=None):
        self.totals["tool_calls"] += 1; self.totals["tool_ms"] += ms
        self.event("tool_call", tool=name, args=args, latency_ms=ms, ok=ok,
                   result_chars=result_chars, error_code=error_code)
        self._emit("tool", name, args, ms, ok, result_chars, error_code)

    def error(self, err: Exception, where: str) -> None:
        d = err.to_dict() if hasattr(err, "to_dict") else {"type": type(err).__name__, "code": "unexpected",
                                                           "message": str(err)}
        self.totals["errors"] += 1
        self.errors_by_code[d["code"]] = self.errors_by_code.get(d["code"], 0) + 1
        self.event("error", where=where, **d)
        self._emit("error", d, where)

    # ---- reporting
    @property
    def tokens_used(self) -> int:
        return self.totals["in_tokens"] + self.totals["out_tokens"]

    def summary(self) -> dict:
        return {"session_id": self.session_id, "duration_s": round(time.time() - self.t0, 1),
                **self.totals, "total_tokens": self.tokens_used,
                "errors_by_code": self.errors_by_code, "by_provider": self.by_provider}

    def close(self) -> dict:
        s = self.summary()
        self.event("session_end", **s)
        with (self.dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(s) + "\n")
        self._emit("close")
        return s
