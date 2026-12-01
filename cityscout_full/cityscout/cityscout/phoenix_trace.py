"""Optional Arize Phoenix tracing, ALONGSIDE obs.py (obs.py keeps writing its JSONL logs exactly as before).

OFF unless PHOENIX_COLLECTOR_ENDPOINT is set. It only SENDS OpenTelemetry spans (OTLP/HTTP) to that endpoint: it never
starts a Phoenix server, UI or browser. Needs the optional packages opentelemetry-sdk and
opentelemetry-exporter-otlp-proto-http; if they are missing it prints one warning and tracing stays off.

Span tree (OpenInference attributes, which Phoenix understands):
    turn  (CHAIN)  one per user message; ends at its last child, so idle time waiting for you is not counted
      |- llm <provider>  (LLM)   model, provider, prompt/completion/total tokens, latency
      |- tool <name>     (TOOL)  arguments, result size, ERROR status + error_code when it failed
      '- span events on the turn: "error" (provider/tool errors), "approval", "embed_provider"
All text is passed through obs.redact (emails, phones, API keys) and cut to 500 chars; PHOENIX_HIDE_CONTENT=1 sends none.
"""
import json
import logging
import os
import sys
import time

from .obs import redact

_TEXT_MAX = 500
_FREE_TEXT = ("summary", "text", "message")


def _truthy(v) -> bool:
    return str(v or "").strip().lower() in ("1", "true", "yes", "on")


def _traces_url(endpoint: str) -> str:
    url = endpoint.strip().rstrip("/")
    return url if url.endswith("/v1/traces") else url + "/v1/traces"


class PhoenixSink:
    """Receives the same events obs.Tracer logs and turns them into spans. `provider` is an OpenTelemetry TracerProvider
    (from_env builds one that exports to Phoenix; tests pass one that keeps spans in memory)."""

    def __init__(self, provider, session_id: str, hide_content: bool = False):
        from opentelemetry import trace
        from opentelemetry.trace import Status, StatusCode
        self._trace, self._Status, self._Code = trace, Status, StatusCode
        self.provider, self.session_id, self.hide = provider, session_id, hide_content
        self.tracer = provider.get_tracer("cityscout")
        self._turn = None
        self._turn_end = 0

    # ---- helpers
    def _txt(self, s) -> str:
        return redact(str(s))[:_TEXT_MAX]

    @staticmethod
    def _clean(attrs: dict) -> dict:
        return {k: v for k, v in attrs.items() if isinstance(v, (str, int, float, bool))}

    def _touch(self) -> int:
        self._turn_end = max(self._turn_end, time.time_ns())
        return self._turn_end

    def _finish_turn(self) -> None:
        if self._turn is not None:
            self._turn.end(end_time=self._turn_end)
            self._turn = None

    def _child(self, name, kind, ms, attrs, error=None) -> None:
        end = time.time_ns()
        start = end - int(ms) * 1_000_000
        ctx = self._trace.set_span_in_context(self._turn) if self._turn is not None else None
        sp = self.tracer.start_span(name, context=ctx, start_time=start, attributes=self._clean(
            {"openinference.span.kind": kind, "session.id": self.session_id, **attrs}))
        if error:
            sp.set_status(self._Status(self._Code.ERROR, error))
        sp.end(end_time=end)
        self._turn_end = max(self._turn_end, end)

    # ---- events forwarded by obs.Tracer
    def turn_start(self, turn_id, text) -> None:
        self._finish_turn()
        attrs = {"openinference.span.kind": "CHAIN", "session.id": self.session_id, "cityscout.turn_id": turn_id}
        if not self.hide:
            attrs["input.value"] = self._txt(text)
        self._turn = self.tracer.start_span("turn", attributes=self._clean(attrs))
        self._turn_end = time.time_ns()

    def llm(self, provider, model, in_tok, out_tok, ms, finish, tool_calls, waited_s) -> None:
        self._child(f"llm {provider}", "LLM", ms, {
            "llm.provider": provider, "llm.model_name": model,
            "llm.token_count.prompt": in_tok, "llm.token_count.completion": out_tok,
            "llm.token_count.total": in_tok + out_tok,
            "cityscout.finish_reason": finish or "", "cityscout.tool_calls": tool_calls, "cityscout.rate_wait_s": waited_s})

    def tool(self, name, args, ms, ok, result_chars, error_code) -> None:
        attrs = {"tool.name": name, "cityscout.result_chars": result_chars}
        if not self.hide:
            attrs["input.value"] = self._txt(json.dumps(args, ensure_ascii=False, default=str))
        if error_code:
            attrs["cityscout.error_code"] = error_code
        self._child(f"tool {name}", "TOOL", ms, attrs, None if ok else (error_code or "tool failed"))

    def error(self, d: dict, where: str) -> None:
        if self._turn is None:
            return
        attrs = {"where": where, "code": d.get("code", ""), "type": d.get("type", "")}
        if not self.hide:
            attrs["message"] = self._txt(d.get("message", ""))
        self._turn.add_event("error", attributes=self._clean(attrs), timestamp=self._touch())

    def event(self, kind: str, fields: dict) -> None:
        if self._turn is None:                                          # e.g. embed_provider at startup: no turn yet
            return
        attrs = {k: (self._txt(v) if isinstance(v, str) and k in _FREE_TEXT else v) for k, v in fields.items()
                 if not (self.hide and k in _FREE_TEXT)}
        self._turn.add_event(kind, attributes=self._clean(attrs), timestamp=self._touch())

    def close(self) -> None:
        self._finish_turn()
        self.provider.force_flush()
        self.provider.shutdown()


def from_env(session_id: str, environ=None):
    """The sink if PHOENIX_COLLECTOR_ENDPOINT is set and the optional packages are installed, else None. Never raises."""
    env = os.environ if environ is None else environ
    endpoint = (env.get("PHOENIX_COLLECTOR_ENDPOINT") or "").strip()
    if not endpoint:
        return None
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        print("[phoenix] PHOENIX_COLLECTOR_ENDPOINT is set but opentelemetry-sdk / opentelemetry-exporter-otlp-proto-http "
              "are not installed; tracing stays off (pip install -r requirements.txt).", file=sys.stderr)
        return None
    if not _truthy(env.get("PHOENIX_DEBUG")):
        logging.getLogger("opentelemetry").setLevel(logging.CRITICAL)   # dead endpoint must not spam the terminal
    key = (env.get("PHOENIX_API_KEY") or "").strip()
    try:
        provider = TracerProvider(resource=Resource.create({
            "service.name": "cityscout",
            "openinference.project.name": (env.get("PHOENIX_PROJECT_NAME") or "cityscout").strip()}))
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(
            endpoint=_traces_url(endpoint), headers={"authorization": f"Bearer {key}"} if key else None, timeout=5)))
        return PhoenixSink(provider, session_id, _truthy(env.get("PHOENIX_HIDE_CONTENT")))
    except Exception as e:
        print(f"[phoenix] could not start tracing ({e}); continuing without it.", file=sys.stderr)
        return None
