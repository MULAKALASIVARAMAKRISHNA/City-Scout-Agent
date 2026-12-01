"""Offline tests for the LangGraph agent: graph shape, approval via interrupt, checkpoint/resume.
The graph, interrupts and SQLite checkpoints are real; only the LLM HTTP endpoint is scripted (as in the existing agent tests)."""
import unittest

from cityscout.agent import Agent, sqlite_checkpointer
from cityscout.errors import ProviderError
from cityscout.http import Http
from cityscout.llm import LLM, GeminiProvider
from cityscout.ratelimit import RateLimiter
from tests.test_all import Base, gemini_reply

SEARCH = {"functionCall": {"name": "search_restaurants", "args": {"city": "Seattle"}}}


class Script:
    """Scripted Gemini endpoint: replies in order (a reply may be a callable), records request bodies."""

    def __init__(self, *replies):
        self.replies, self.bodies = list(replies), []

    def __call__(self, method, url, headers, body, timeout):
        self.bodies.append(body)
        r = self.replies.pop(0)
        return r() if callable(r) else r


class GraphBase(Base):
    def agent(self, script, ctx, cp=None, thread_id=None):
        llm = LLM([GeminiProvider(Http(retries=1, transport=script, sleep=lambda s_: None), "k", "m")],
                  RateLimiter(100, 10**6), self.tracer, self.s)
        return Agent(llm, ctx, self.tracer, self.s, "sys", checkpointer=cp, thread_id=thread_id)

    @staticmethod
    def book(ctx):
        """A book call using a real restaurant id from this conversation's search results."""
        rid = next(i for i in ctx.catalog if i.startswith("RS-"))
        return gemini_reply([{"functionCall": {"name": "book", "args": {
            "kind": "restaurant", "item_id": rid, "date": "2026-12-01", "time": "20:00", "party_size": 2}}}])


class TestGraph(GraphBase):
    def test_graph_has_the_four_nodes(self):
        ag = self.agent(Script(), self.ctx())
        self.assertTrue({"recall", "model", "tools", "respond"} <= set(ag.graph.get_graph().nodes))

    def test_booking_asks_human_once_then_books(self):
        asked = []
        ctx = self.ctx(approve=lambda s: asked.append(s) or True)
        ag = self.agent(Script(gemini_reply([SEARCH]), lambda: self.book(ctx), gemini_reply([{"text": "Booked."}])), ctx)
        r = ag.turn("book dinner")
        self.assertEqual(r.text, "Booked.")
        self.assertEqual(len(asked), 1); self.assertIn("table at", asked[0])
        self.assertEqual(len(ctx.store.list(True)), 1)

    def test_declined_booking_creates_nothing_and_llm_is_told(self):
        ctx = self.ctx(approve=lambda s: False)
        sc = Script(gemini_reply([SEARCH]), lambda: self.book(ctx), gemini_reply([{"text": "Okay, not booked."}]))
        ag = self.agent(sc, ctx)
        ag.turn("book dinner")
        self.assertEqual(ctx.store.list(True), [])
        self.assertIn(b"approval_declined", sc.bodies[2])
        self.assertEqual(self.tracer.errors_by_code, {"approval_declined": 1})

    def test_guards_run_before_the_human_is_asked(self):
        asked = []
        ctx = self.ctx(approve=lambda s: asked.append(s) or True)
        bad = {"functionCall": {"name": "book", "args": {"kind": "restaurant", "item_id": "RS-nope", "date": "2026-12-01", "time": "20:00"}}}
        sc = Script(gemini_reply([bad]), gemini_reply([{"text": "Can't."}]))
        self.agent(sc, ctx).turn("book it")
        self.assertEqual(asked, []); self.assertIn(b"hallucinated_id", sc.bodies[1])

    def test_several_tool_calls_in_one_round_all_answered_in_order(self):
        lb = {"functionCall": {"name": "list_bookings", "args": {}}}
        sc = Script(gemini_reply([lb, lb]), gemini_reply([{"text": "none"}]))
        r = self.agent(sc, self.ctx()).turn("what bookings?")
        self.assertEqual((r.text, r.tool_calls), ("none", 2))
        self.assertEqual(sc.bodies[1].count(b"functionResponse"), 2)

    def test_failed_turn_does_not_poison_the_next_one(self):
        n = []

        def t(m, u, h, b, to):
            n.append(1)
            return (500, {}, b"x") if len(n) == 1 else gemini_reply([{"text": "ok"}])
        ag = self.agent(t, self.ctx())
        with self.assertRaises(ProviderError):
            ag.turn("first")
        r = ag.turn("second")
        self.assertEqual(r.text, "ok")
        self.assertEqual(len(n), 2)                                     # a stale 'model' step would have made 3 calls
        self.assertEqual([m["text"] for m in ag.history], ["second", "ok"])


class TestResume(GraphBase):
    def test_conversation_resumes_in_a_new_process(self):
        db = self.tmp / "cp.db"
        a = self.agent(Script(gemini_reply([{"text": "Hello Asha"}])), self.ctx(), sqlite_checkpointer(db), "a")
        a.turn("my name is Asha")
        sc = Script(gemini_reply([{"text": "Asha"}]))
        b = self.agent(sc, self.ctx(), sqlite_checkpointer(db), "b")     # fresh agent, same database
        rows = b.threads()
        self.assertEqual([(r["thread_id"], r["turns"]) for r in rows], [("a", 1)])
        info, res = b.resume("1")                                       # by number from the listing
        self.assertEqual((info["thread_id"], res), ("a", None))
        self.assertEqual(len(b.history), 2)
        b.turn("what is my name?")
        self.assertIn(b"my name is Asha", sc.bodies[0])                  # earlier turn was sent to the model

    def test_reset_keeps_old_conversation_resumable(self):
        ag = self.agent(Script(gemini_reply([{"text": "hi"}])), self.ctx())
        ag.turn("hello"); old = ag.thread_id
        ag.reset()
        self.assertEqual(ag.history, [])
        self.assertEqual([r["thread_id"] for r in ag.threads()], [old])
        ag.resume(old)
        self.assertEqual(len(ag.history), 2)

    def test_unknown_conversation_is_a_clean_error(self):
        from cityscout.errors import AgentError
        with self.assertRaises(AgentError) as e:
            self.agent(Script(), self.ctx()).resume("nope")
        self.assertEqual(e.exception.code, "no_such_conversation")

    def test_pending_approval_survives_a_restart(self):
        db = self.tmp / "cp.db"

        def terminal_closed(summary):
            raise EOFError                                              # the y/n prompt dies mid-booking
        ctx_a = self.ctx(approve=terminal_closed)
        a = self.agent(Script(gemini_reply([SEARCH]), lambda: self.book(ctx_a)), ctx_a, sqlite_checkpointer(db), "a")
        with self.assertRaises(EOFError):
            a.turn("book dinner")
        self.assertEqual(ctx_a.store.list(True), [])                    # nothing booked without a yes
        self.assertTrue(a.pending())

        asked = []                                                      # "next day": new process, empty catalog
        ctx_b = self.ctx(approve=lambda s: asked.append(s) or True)
        b = self.agent(Script(gemini_reply([{"text": "Booked after restart."}])), ctx_b, sqlite_checkpointer(db), "b")
        self.assertEqual([r["thread_id"] for r in b.threads()], ["a"])
        info, res = b.resume("a")
        self.assertEqual(res.text, "Booked after restart.")
        self.assertEqual(len(asked), 1)                                 # the human was asked again
        self.assertEqual(len(ctx_b.store.list(True)), 1)                # guard still passed: catalog was restored


if __name__ == "__main__":
    unittest.main()
