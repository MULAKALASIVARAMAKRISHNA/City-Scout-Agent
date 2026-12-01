"""Offline tests: no network, no API keys. Run: python -m unittest discover -s tests -t . -v"""
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

from cityscout.agent import Agent
from cityscout.config import Settings
from cityscout.errors import BudgetExceeded, ProviderError, ToolError
from cityscout.flights import EstimateFlightProvider
from cityscout.geo import Geo
from cityscout.http import DiskCache, Http
from cityscout.llm import LLM, GeminiProvider, OpenAICompatProvider
from cityscout.obs import Tracer, redact
from cityscout.ratelimit import RateLimiter
from cityscout.store import BookingStore
from cityscout.tools import ToolContext, execute

TODAY = date(2026, 11, 10)
PLACES = {"seattle": ("47.6", "-122.3", "us", "Seattle"), "hyderabad": ("17.4", "78.5", "in", "Hyderabad")}


def els(prefix, n, tags):
    return [{"type": "node", "id": i, "lat": 47.6 + i * 0.001, "lon": -122.3, "tags": {"name": f"{prefix}{i}", **tags(i)}}
            for i in range(n)]


def make_transport(extra=None, calls=None):
    def t(method, url, headers, body, timeout):
        if calls is not None:
            calls.append(url)
        if extra and (r := extra(method, url, body)):
            return r
        if "nominatim" in url:
            q = url.split("q=")[1].split("&")[0].lower()
            lat, lon, cc, nm = PLACES.get(q, PLACES["seattle"])
            return 200, {}, json.dumps([{"name": nm, "lat": lat, "lon": lon, "address": {"country_code": cc, "country": cc}}]).encode()
        if "overpass" in url:
            if b"tourism" in body or "tourism" in body.decode():
                data = els("Hotel", 6, lambda i: {"tourism": "hotel", "stars": str(2 + i % 3)})
            else:
                data = els("Eat", 14, lambda i: {"amenity": "restaurant" if i % 3 else "cafe", "cuisine": "indian",
                                                 "diet:vegetarian": "yes" if i % 2 else "no", "phone": "+1 555 123 4567"})
            return 200, {}, json.dumps({"elements": data}).encode()
        if "open-meteo" in url:
            return 200, {}, json.dumps({"daily": {"time": ["2026-11-20"], "temperature_2m_max": [12], "temperature_2m_min": [6],
                                                  "precipitation_probability_max": [40]}}).encode()
        return 404, {}, b"nope"
    return t


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.s = Settings(log_dir=self.tmp / "logs", cache_dir=self.tmp / "cache", bookings_path=self.tmp / "b.json")
        self.tracer = Tracer(self.s.log_dir)

    def ctx(self, transport=None, approve=lambda s: True, calls=None):
        http = Http(retries=2, transport=transport or make_transport(calls=calls), sleep=lambda s: None)
        geo = Geo(http, DiskCache(self.s.cache_dir, 24), self.s, sleep=lambda s: None)
        return ToolContext(self.s, geo, EstimateFlightProvider(), BookingStore(self.s.bookings_path),
                           {"home_city": "Hyderabad", "party_size": 2, "dietary": "vegetarian"}, approve, lambda: TODAY)


class TestTools(Base):
    def test_plan_trip_shape_and_catalog(self):
        c = self.ctx()
        r = json.loads(execute(c, "plan_trip", {"destination": "Seattle", "nights": 3, "start_date": "2026-11-20", "budget_inr": 300000}))
        self.assertEqual(len(r["days"]), 4)
        self.assertNotIn("lunch", r["days"][0]); self.assertNotIn("dinner", r["days"][-1])
        self.assertTrue(r["flights"][0]["estimated"])
        self.assertIn(r["days"][0]["dinner"], c.catalog)
        self.assertIn("within_budget", r)
        self.assertEqual(r["weather"][0]["hi"], 12)

    def test_diet_prefers_vegetarian(self):
        c = self.ctx()
        rs = json.loads(execute(c, "search_restaurants", {"city": "Seattle", "limit": 4}))["restaurants"]
        self.assertTrue(rs[0]["diet_ok"])

    def test_guards(self):
        c = self.ctx()
        with self.assertRaises(ToolError) as e:
            execute(c, "book", {"kind": "hotel", "item_id": "HT-fake", "date": "2026-11-20", "nights": 2})
        self.assertEqual(e.exception.code, "hallucinated_id")
        with self.assertRaises(ToolError) as e:
            execute(c, "plan_trip", {"destination": "Seattle", "start_date": "2020-01-01"})
        self.assertEqual(e.exception.code, "invalid_dates")
        with self.assertRaises(ToolError) as e:
            execute(c, "nope", {})
        self.assertEqual(e.exception.code, "unknown_tool")

    def test_booking_idempotent_and_approval(self):
        c = self.ctx()
        rid = json.loads(execute(c, "search_restaurants", {"city": "Seattle"}))["restaurants"][0]["id"]
        a = {"kind": "restaurant", "item_id": rid, "date": "2026-11-21", "time": "20:00", "party_size": 2}
        r1, r2 = json.loads(execute(c, "book", a)), json.loads(execute(c, "book", a))
        self.assertEqual(r1["ref"], r2["ref"]); self.assertTrue(r2["replayed"]); self.assertEqual(len(c.store.list()), 1)
        self.assertTrue(r1["simulated"]); self.assertIn("call_to_confirm", r1)
        c.approve = lambda s: False
        a["date"] = "2026-11-22"
        with self.assertRaises(ToolError) as e:
            execute(c, "book", a)
        self.assertEqual(e.exception.code, "approval_declined"); self.assertEqual(len(c.store.list()), 1)
        c.approve = lambda s: True
        execute(c, "cancel_booking", {"ref": r1["ref"]})
        self.assertEqual(len(c.store.list(True)), 0)

    def test_flight_and_hotel_booking_amounts(self):
        c = self.ctx()
        f = json.loads(execute(c, "search_flights", {"destination": "Seattle", "date": "2026-11-20"}))["flights"][1]
        b = json.loads(execute(c, "book", {"kind": "flight", "item_id": f["id"], "date": "2026-11-20", "party_size": 2}))
        self.assertEqual(b["amount_inr"], f["fare_pp_inr"] * 2)
        h = json.loads(execute(c, "search_hotels", {"city": "Seattle"}))["hotels"][0]
        b = json.loads(execute(c, "book", {"kind": "hotel", "item_id": h["id"], "date": "2026-11-20", "nights": 3, "party_size": 3}))
        self.assertEqual(b["amount_inr"], h["est_night_inr"] * 3 * 2)         # 3 people -> 2 rooms

    def test_cache_saves_calls(self):
        calls = []
        c = self.ctx(calls=calls)
        execute(c, "search_hotels", {"city": "Seattle"}); n = len(calls)
        execute(c, "search_hotels", {"city": "Seattle"})
        self.assertEqual(len(calls), n)


class TestMock(Base):
    def test_mock_plan_any_city_deterministic(self):
        from cityscout.mock import MockFlightProvider, MockGeo
        c = self.ctx(transport=lambda *a: (500, {}, b"no network"))
        c.geo, c.flights = MockGeo(self.s), MockFlightProvider()
        a = json.loads(execute(c, "plan_trip", {"destination": "Zzyzx Springs", "nights": 2, "start_date": "2026-11-20"}))
        b = json.loads(execute(c, "plan_trip", {"destination": "Zzyzx Springs", "nights": 2, "start_date": "2026-11-20"}))
        self.assertEqual(a, b); self.assertTrue(a["mock"]); self.assertEqual(len(a["days"]), 3)
        self.assertIn("airline", a["flights"][0]); self.assertTrue(all(d["dinner"] in c.catalog for d in a["days"][:2]))
        self.assertTrue(a["restaurants"][a["days"][0]["dinner"]]["diet_ok"])


class TestInfra(Base):
    def test_http_retry_and_codes(self):
        seq = iter([(503, {}, b"x"), (200, {}, b'{"ok":1}')])
        self.assertEqual(Http(transport=lambda *a: next(seq), sleep=lambda s: None).get("u"), {"ok": 1})
        with self.assertRaises(ProviderError) as e:
            Http(retries=2, transport=lambda *a: (429, {}, b"q"), sleep=lambda s: None).get("u", error_cls=ProviderError)
        self.assertEqual(e.exception.code, "rate_limited")

    def test_rate_limiter_waits(self):
        now = [0.0]
        def sleep(s): now[0] += s
        rl = RateLimiter(2, 1000, clock=lambda: now[0], sleep=sleep)
        self.assertEqual(rl.acquire(10), 0); rl.acquire(10)
        self.assertGreater(rl.acquire(10), 0)

    def test_redaction(self):
        self.assertEqual(redact("a@b.com +91 90000 12345 AIza" + "x" * 30), "<email> <phone> <key>")


def gemini_reply(parts, pt=100, ct=20):
    return 200, {}, json.dumps({"candidates": [{"content": {"parts": parts}, "finishReason": "STOP"}],
                                "usageMetadata": {"promptTokenCount": pt, "candidatesTokenCount": ct}}).encode()


class TestAgent(Base):
    def agent(self, gemini, fallback=None, budget=None):
        s = Settings(log_dir=self.s.log_dir, cache_dir=self.s.cache_dir, bookings_path=self.s.bookings_path,
                     session_token_budget=budget or 60000)
        http = Http(retries=1, transport=gemini, sleep=lambda s_: None)
        provs = [GeminiProvider(http, "k", "m")]
        if fallback:
            provs.append(OpenAICompatProvider(Http(retries=1, transport=fallback, sleep=lambda s_: None), "k", "http://x/v1", "m2"))
        llm = LLM(provs, RateLimiter(100, 10**6), self.tracer, s)
        return Agent(llm, self.ctx(), self.tracer, s, "sys")

    def test_tool_loop_tokens_and_history(self):
        replies = iter([gemini_reply([{"functionCall": {"name": "search_hotels", "args": {"city": "Seattle"}}}]),
                        gemini_reply([{"text": "Here are hotels."}], 300, 30)])
        ag = self.agent(lambda *a: next(replies))
        r = ag.turn("hotels in Seattle")
        self.assertEqual(r.text, "Here are hotels."); self.assertEqual(r.tool_calls, 1)
        self.assertEqual((r.in_tokens, r.out_tokens), (400, 50))
        self.assertEqual([m["role"] for m in ag.history], ["user", "assistant"])   # tool chatter dropped
        kinds = [json.loads(l)["kind"] for l in self.tracer.path.read_text().splitlines()]
        self.assertEqual(kinds.count("llm_call"), 2); self.assertIn("tool_call", kinds)

    def test_tool_error_goes_back_to_llm_and_is_traced(self):
        replies = iter([gemini_reply([{"functionCall": {"name": "book", "args": {"kind": "hotel", "item_id": "HT-zzz", "date": "2026-12-01", "nights": 1}}}]),
                        gemini_reply([{"text": "I couldn't book that."}])])
        seen = []
        def t(m, url, h, body, to):
            seen.append(body); return next(replies)
        ag = self.agent(t)
        ag.turn("book it")
        self.assertIn(b"hallucinated_id", seen[1])
        self.assertEqual(self.tracer.errors_by_code, {"hallucinated_id": 1})

    def test_fallback_on_429_and_auth_disable(self):
        fb = lambda *a: (200, {}, json.dumps({"choices": [{"message": {"content": "from fallback"}, "finish_reason": "stop"}],
                                              "usage": {"prompt_tokens": 50, "completion_tokens": 5}}).encode())
        ag = self.agent(lambda *a: (401, {}, b"bad key"), fb)
        self.assertEqual(ag.turn("hi").text, "from fallback")
        self.assertIn("gemini", ag.llm.disabled)
        self.assertEqual(self.tracer.by_provider["fallback"]["calls"], 1)
        self.assertEqual(self.tracer.errors_by_code["auth"], 1)

    def test_all_providers_fail_and_budget(self):
        ag = self.agent(lambda *a: (500, {}, b"x"))
        with self.assertRaises(ProviderError) as e:
            ag.turn("hi")
        self.assertEqual(e.exception.code, "all_providers_failed")
        with self.assertRaises(BudgetExceeded):
            self.agent(lambda *a: gemini_reply([{"text": "x"}]), budget=10).turn("hi")

    def test_sarvam_first_then_gemini_and_think_stripped(self):
        sv = lambda *a: (200, {}, json.dumps({"choices": [{"message": {"content": "<think>hmm</think>hello"}, "finish_reason": "stop"}],
                                              "usage": {"prompt_tokens": 9, "completion_tokens": 3}}).encode())
        http = lambda t: Http(retries=1, transport=t, sleep=lambda s_: None)
        s = self.s
        mk = lambda sarvam_t: Agent(LLM([OpenAICompatProvider(http(sarvam_t), "k", "http://x/v1", "m", "sarvam"),
                                         GeminiProvider(http(lambda *a: gemini_reply([{"text": "gemini ans"}])), "k", "g")],
                                        RateLimiter(100, 10**6), self.tracer, s), self.ctx(), self.tracer, s, "sys")
        self.assertEqual(mk(sv).turn("hi").text, "hello")
        self.assertEqual(mk(lambda *a: (503, {}, b"x")).turn("hi").text, "gemini ans")
        self.assertEqual(self.tracer.by_provider["sarvam"]["calls"], 1)

    def test_step_limit(self):
        loop = lambda *a: gemini_reply([{"functionCall": {"name": "list_bookings", "args": {}}}])
        self.assertIn("step limit", self.agent(loop).turn("x").text)


if __name__ == "__main__":
    unittest.main()
