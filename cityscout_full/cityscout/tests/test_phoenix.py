"""Offline tests for optional Phoenix tracing. Real OpenTelemetry SDK, spans captured in memory (nothing is sent anywhere).
Skipped automatically if the optional opentelemetry packages are not installed."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

from cityscout.errors import ToolError
from cityscout.obs import Tracer
from cityscout.phoenix_trace import PhoenixSink, _traces_url, from_env
from tests.test_all import gemini_reply
from tests.test_graph import GraphBase, Script


def _has_otel() -> bool:
    try:
        return importlib.util.find_spec("opentelemetry.sdk") is not None
    except ModuleNotFoundError:
        return False


class TestOffByDefault(unittest.TestCase):
    def test_no_endpoint_means_no_sink(self):
        self.assertIsNone(from_env("s-1", {}))
        self.assertIsNone(from_env("s-1", {"PHOENIX_COLLECTOR_ENDPOINT": "   "}))

    def test_endpoint_is_normalised_to_the_otlp_traces_path(self):
        self.assertEqual(_traces_url("http://localhost:6006"), "http://localhost:6006/v1/traces")
        self.assertEqual(_traces_url("https://app.phoenix.arize.com/s/me/"), "https://app.phoenix.arize.com/s/me/v1/traces")
        self.assertEqual(_traces_url("http://h/v1/traces"), "http://h/v1/traces")

    def test_tracer_without_sink_still_logs_jsonl(self):
        t = Tracer(Path(tempfile.mkdtemp()))
        t.new_turn("hi"); t.llm_call("gemini", "m", 1, 1, 5, "STOP"); t.close()
        self.assertEqual(t.sink, None)
        self.assertEqual(len(t.path.read_text().splitlines()), 3)       # turn_start, llm_call, session_end


class TestSinkNeverBreaksTheApp(unittest.TestCase):
    def test_a_crashing_sink_is_ignored_and_logs_are_complete(self):
        class Boom:
            def __getattr__(self, name):
                def f(*a):
                    raise RuntimeError("sink down")
                return f
        t = Tracer(Path(tempfile.mkdtemp()), sink=Boom())
        t.new_turn("hi"); t.llm_call("gemini", "m", 10, 5, 5, "STOP"); t.tool_call("x", {}, 1, True)
        t.error(ToolError("bad", code="invalid_args"), "tool:x"); t.event("approval", approved=True); t.close()
        self.assertEqual(t.totals["llm_calls"], 1)
        self.assertEqual(len(t.path.read_text().splitlines()), 6)


@unittest.skipUnless(_has_otel(), "optional: pip install opentelemetry-sdk opentelemetry-exporter-otlp-proto-http")
class TestSpans(unittest.TestCase):
    def setUp(self):
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self.logdir = Path(tempfile.mkdtemp())

    def tracer(self, hide=False):
        t = Tracer(self.logdir)
        t.sink = PhoenixSink(self.provider, t.session_id, hide)
        return t

    def spans(self):
        return self.exporter.get_finished_spans()

    def test_turn_tree_attributes_status_events_and_redaction(self):
        t = self.tracer()
        t.new_turn("mail me at a@b.com about hotels")
        t.llm_call("gemini", "gemini-2.5-flash", 100, 20, 50, "STOP", 1)
        t.tool_call("search_hotels", {"city": "Kyoto"}, 12, True, 200)
        t.tool_call("book", {"item_id": "HT-1"}, 3, False, 50, "approval_declined")
        t.error(ToolError("user declined", code="approval_declined"), "tool:book")
        t.event("approval", summary="hotel X - est. INR 5,000", approved=False)
        t.new_turn("second question")
        t.close()
        by = {s.name: s for s in self.spans()}
        turns = [s for s in self.spans() if s.name == "turn"]
        self.assertEqual(len(turns), 2)
        t1, t2 = sorted(turns, key=lambda s: s.start_time)
        self.assertEqual(t1.attributes["input.value"], "mail me at <email> about hotels")     # redacted like the logs
        self.assertEqual(t1.attributes["openinference.span.kind"], "CHAIN")
        for name in ("llm gemini", "tool search_hotels", "tool book"):                       # children of turn 1, same trace
            self.assertEqual(by[name].parent.span_id, t1.context.span_id)
            self.assertEqual(by[name].context.trace_id, t1.context.trace_id)
        llm = by["llm gemini"].attributes
        self.assertEqual((llm["llm.token_count.prompt"], llm["llm.token_count.completion"], llm["llm.token_count.total"]), (100, 20, 120))
        self.assertEqual((llm["llm.model_name"], llm["openinference.span.kind"]), ("gemini-2.5-flash", "LLM"))
        self.assertEqual(by["tool search_hotels"].attributes["input.value"], '{"city": "Kyoto"}')
        self.assertTrue(by["tool search_hotels"].status.is_ok or by["tool search_hotels"].status.status_code.name == "UNSET")
        self.assertEqual(by["tool book"].status.status_code.name, "ERROR")
        self.assertEqual(by["tool book"].attributes["cityscout.error_code"], "approval_declined")
        self.assertEqual([e.name for e in t1.events], ["error", "approval"])
        self.assertEqual(t1.events[1].attributes["approved"], False)
        self.assertLessEqual(t1.end_time, t2.start_time)                                     # no idle time inside a turn
        self.assertEqual(t1.attributes["session.id"], t.session_id)

    def test_hide_content_sends_no_text(self):
        t = self.tracer(hide=True)
        t.new_turn("secret plan"); t.tool_call("book", {"item_id": "HT-1"}, 1, True, 5)
        t.event("approval", summary="hotel X", approved=True); t.error(ToolError("oops", code="x"), "w"); t.close()
        for s in self.spans():
            self.assertNotIn("input.value", s.attributes)
            for e in s.events:
                self.assertNotIn("summary", e.attributes); self.assertNotIn("message", e.attributes)
        self.assertEqual([s for s in self.spans() if s.name == "tool book"][0].attributes["tool.name"], "book")

    def test_events_before_the_first_turn_are_dropped_not_fatal(self):
        t = self.tracer()
        t.event("embed_provider", requested="auto", using="hash-256")
        t.llm_call("gemini", "m", 1, 1, 1, "STOP")                                           # orphan span is allowed
        t.close()
        self.assertEqual([s.name for s in self.spans()], ["llm gemini"])

    def test_from_env_builds_a_real_sink_without_sending_anything(self):
        sink = from_env("s-9", {"PHOENIX_COLLECTOR_ENDPOINT": "http://127.0.0.1:9", "PHOENIX_PROJECT_NAME": "demo",
                                "PHOENIX_API_KEY": "k"})
        self.assertIsInstance(sink, PhoenixSink)
        self.assertEqual(sink.provider.resource.attributes["openinference.project.name"], "demo")
        sink.provider.shutdown()


@unittest.skipUnless(_has_otel(), "optional: opentelemetry packages not installed")
class TestAgentTurnEndToEnd(GraphBase):
    def test_real_agent_turn_produces_turn_llm_and_tool_spans_matching_obs_totals(self):
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        exporter, provider = InMemorySpanExporter(), TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        self.tracer.sink = PhoenixSink(provider, self.tracer.session_id)
        lb = {"functionCall": {"name": "list_bookings", "args": {}}}
        ag = self.agent(Script(gemini_reply([lb]), gemini_reply([{"text": "No bookings."}])), self.ctx())
        r = ag.turn("what bookings do I have?")
        self.tracer.close()
        spans = exporter.get_finished_spans()
        self.assertEqual(sorted(s.name for s in spans), ["llm gemini", "llm gemini", "tool list_bookings", "turn"])
        turn = next(s for s in spans if s.name == "turn")
        self.assertTrue(all(s.parent.span_id == turn.context.span_id for s in spans if s.name != "turn"))
        prompt = sum(s.attributes["llm.token_count.prompt"] for s in spans if s.name.startswith("llm"))
        self.assertEqual(prompt, self.tracer.totals["in_tokens"]); self.assertEqual(r.in_tokens, prompt)


if __name__ == "__main__":
    unittest.main()
