"""CityScout - terminal travel assistant.   python main.py   (see README.md)"""
import argparse
import dataclasses
import json
import sys
from datetime import date, datetime
from pathlib import Path

from cityscout import phoenix_trace
from cityscout.agent import Agent, sqlite_checkpointer
from cityscout.config import Settings
from cityscout.errors import AgentError, BudgetExceeded, ProviderError
from cityscout.flights import EstimateFlightProvider
from cityscout.geo import Geo
from cityscout.http import DiskCache, Http
from cityscout.mock import MockFlightProvider, MockGeo
from cityscout.llm import LLM, GeminiProvider, OpenAICompatProvider
from cityscout.memory import build_memory
from cityscout.obs import Tracer
from cityscout.ratelimit import RateLimiter
from cityscout.render import c, render
from cityscout.store import BookingStore
from cityscout.tools import ToolContext

DEFAULT_PROFILE = {"home_city": "Hyderabad", "party_size": 2, "dietary": "vegetarian"}
HELP = """Ask naturally, e.g.
  Plan 4 days in Seattle from Hyderabad under 150000, vegetarian
  Find dinner places in Lisbon      |  Book a table at <name> tomorrow 8pm for 2
  Hotels in Kyoto                   |  What bookings do I have?
Tell me lasting preferences ("I'm vegan now", "allergic to peanuts") and I'll remember them across sessions.
Trip plans and bookings save automatically. /resume lists saved conversations; /resume <number|id> reopens one.\nCommands: /stats  /bookings  /memory  /forget <id>  /export  /reset  /resume  /help  /exit"""


def build(settings: Settings, debug: bool, auto_approve: bool, input_fn=input, live: bool = False):
    tracer = Tracer(settings.log_dir, debug=debug)
    tracer.sink = phoenix_trace.from_env(tracer.session_id)             # None unless PHOENIX_COLLECTOR_ENDPOINT is set
    http = Http(settings.http_timeout, settings.http_retries)
    geo = Geo(http, DiskCache(settings.cache_dir, settings.cache_ttl_hours), settings) if live else MockGeo(settings)
    profile = DEFAULT_PROFILE | (json.loads(settings.profile_path.read_text()) if settings.profile_path.exists() else {})

    def approve(summary: str) -> bool:
        if auto_approve:
            return True
        ok = input_fn(c("33", f"\n  Approve: {summary}? (y/n) ")).strip().lower() in ("y", "yes")
        tracer.event("approval", summary=summary, approved=ok)
        return ok

    ctx = ToolContext(settings, geo, EstimateFlightProvider() if live else MockFlightProvider(), BookingStore(settings.bookings_path),
                      profile, approve, memory=build_memory(settings, http, tracer), profile_path=settings.profile_path)
    providers = []                                                      # order = priority
    if settings.sarvam_key:
        providers.append(OpenAICompatProvider(http, settings.sarvam_key, settings.sarvam_base, settings.sarvam_model,
                                              "sarvam", {"api-subscription-key": settings.sarvam_key}))
    if settings.gemini_key:
        providers.append(GeminiProvider(http, settings.gemini_key, settings.gemini_model, settings.gemini_thinking_budget))
    if settings.fallback_key:
        providers.append(OpenAICompatProvider(http, settings.fallback_key, settings.fallback_base, settings.fallback_model))
    if not providers:
        sys.exit("No LLM key found. Set SARVAM_API_KEY and/or GEMINI_API_KEY in .env or the environment.")
    system = (Path(__file__).parent / "prompts" / "system.txt").read_text().format(
        today=date.today().isoformat(), home=profile["home_city"], party=profile["party_size"], diet=profile["dietary"])
    if not live:
        system += "\nAll flight, hotel, restaurant and weather data is DEMO (mock) data: say so once, briefly, in trip plans."
    llm = LLM(providers, RateLimiter(settings.rpm, settings.tpm), tracer, settings)
    checkpointer = sqlite_checkpointer(settings.data_dir / "checkpoints.db")   # conversations survive restarts (/resume)
    return Agent(llm, ctx, tracer, settings, system, checkpointer), ctx, tracer


def save_export(settings, text: str) -> Path:
    settings.exports_dir.mkdir(exist_ok=True)
    p = settings.exports_dir / f"trip-{datetime.now():%Y%m%d-%H%M%S}.md"
    p.write_text(text, encoding="utf-8")
    return p


def footer(res, tracer, settings) -> str:
    return c("2", f"  tokens: in {res.in_tokens:,} / out {res.out_tokens:,} | tools {res.tool_calls} | "
                  f"session {tracer.tokens_used:,}/{settings.session_token_budget:,}")


def repl(agent, ctx, tracer, settings, input_fn=input) -> None:
    print(c("1", "CityScout - Travel Assistant"))
    print(c("2", f"Data: {'MOCK' if getattr(ctx.geo, 'is_mock', False) else 'LIVE'} | Log: {tracer.path}"
                 f"{' | Phoenix tracing ON' if getattr(tracer, 'sink', None) else ''}  (type /help)"))
    last = ""

    def guarded(fn):
        """Run an agent call; print a friendly message instead of crashing. Returns None on failure."""
        try:
            return fn()
        except BudgetExceeded as e:
            print(f"\nAssistant: {e.message}. Restart, or run with --budget N.")
        except ProviderError as e:
            print(f"\nAssistant: My language model is unavailable right now [{e.code}]. "
                  f"Try again in a minute; details are in {tracer.path}.")
        except AgentError as e:
            tracer.error(e, "turn")
            if e.code in ("no_such_conversation", "approval_pending"):
                print(f"\nAssistant: {e.message}")
            else:
                print(f"\nAssistant: Something went wrong [{e.code}].")
        return None

    def show(res) -> str:
        print("\n" + c("1;33", "Assistant: ") + render(res.text))
        print(footer(res, tracer, settings))
        if "plan_trip" in res.tools:                                    # trip plans are saved automatically
            print(c("2", f"  Plan saved: {save_export(settings, res.text)}"))
        return res.text

    while True:
        try:
            text = input_fn(c("1;36", "\nYou: ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        cmd = text.lower()
        if cmd in ("/exit", "/quit", "exit", "quit", "bye"):
            break
        if cmd == "/help":
            print(HELP)
        elif cmd == "/stats":
            print(json.dumps(tracer.summary(), indent=2))
        elif cmd == "/bookings":
            rows = ctx.store.list(True)
            print("\n".join(f"{b['ref']}  {b['kind']:<10} {b['label']}  {b['details']}  [{b['status']}]" for b in rows)
                  or "No active bookings.")
        elif cmd == "/memory":
            rows = ctx.memory.all() if ctx.memory else []
            print("\n".join(f"[{m['id']}] ({m['category']}) {m['text']}" for m in rows) or "No saved memories yet.")
        elif cmd.startswith("/forget"):
            arg = cmd.split(maxsplit=1)[1] if " " in cmd else ""
            print("Forgotten." if ctx.memory and arg.isdigit() and ctx.memory.forget(int(arg)) else "Usage: /forget <id> (see /memory)")
        elif cmd == "/reset":
            agent.reset()
            print("Conversation cleared.")
        elif cmd.startswith("/resume"):
            arg = text.split(maxsplit=1)[1].strip() if " " in text else ""
            if arg:
                out = guarded(lambda: agent.resume(arg))
                if out is None:
                    continue
                info, res = out
                print(f"Resumed {info['thread_id']}: {info['turns']} earlier turn(s). Last you asked: {info['last_user'] or '-'}")
                if res:
                    last = show(res)
            elif agent.pending():                                       # this conversation is waiting for a booking approval
                res = guarded(agent.finish_pending)
                if res:
                    last = show(res)
            else:
                rows = agent.threads()
                if not rows:
                    print("No saved conversations yet.")
                else:
                    print("\n".join(f"{i}) {r['thread_id']}  {r['ts'][:16].replace('T', ' ')}  {r['turns']} turn(s)  "
                                    f"last: {r['last_user'][:50]}" for i, r in enumerate(rows, 1)))
                    print("Use /resume <number or id>")
        elif cmd == "/export":
            if not last:
                print("Nothing to export yet.")
                continue
            print(f"Saved {save_export(settings, last)}")
        else:
            res = guarded(lambda: agent.turn(text))
            if res is None:
                continue
            last = show(res)
    s = tracer.close()
    print(c("2", f"\nSession {s['session_id']}: {s['total_tokens']:,} tokens, {s['llm_calls']} LLM calls, "
                 f"{s['tool_calls']} tool calls, {s['errors']} errors. Log: {tracer.path}"))


def main() -> None:
    ap = argparse.ArgumentParser(description="CityScout terminal travel assistant")
    ap.add_argument("--live", action="store_true", help="use live free data (OpenStreetMap/Open-Meteo) instead of mock data")
    ap.add_argument("--debug", action="store_true", help="print every trace event live")
    ap.add_argument("--budget", type=int, help="session token budget (default 60000)")
    ap.add_argument("--auto-approve", action="store_true", help="skip y/n booking approval (demo only)")
    a = ap.parse_args()
    s = Settings()
    if a.budget:
        s = dataclasses.replace(s, session_token_budget=a.budget)
    agent, ctx, tracer = build(s, a.debug, a.auto_approve, live=a.live)
    repl(agent, ctx, tracer, s)


if __name__ == "__main__":
    main()
