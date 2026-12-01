"""Agent as a LangGraph graph:   recall -> model -> tools -> respond

  recall   pinned + similar long-term memories are added to the system prompt
  model    one LLM call (LLM.generate: rate limit, token budget, provider fallback, tracing)
  tools    runs ONE pending tool call per step; loops back to itself until the batch is done
  respond  stores the final answer in history (tool chatter is dropped: token saver)

Human-in-the-loop: tools.book / cancel_booking still run their guards (ids, dates, args) and then call ctx.approve.
Inside the graph ctx.approve is a LangGraph interrupt(); Agent._run asks the human with the ORIGINAL terminal y/n
prompt and resumes the graph with the answer. Every step is checkpointed (SQLite in main.py, in-memory by default),
so a conversation - even one waiting for an approval - can be resumed later (/resume).
Graph state is plain JSON (dicts/lists/str) so checkpoints never depend on custom classes.
"""
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .errors import AgentError
from .llm import ToolCall
from .tools import SPECS, execute

LIMIT_MSG = "I hit my step limit for this request. Please try a narrower question (one city or one task)."


@dataclass
class TurnResult:
    text: str
    in_tokens: int
    out_tokens: int
    tool_calls: int
    tools: list = field(default_factory=list)       # names of tools used this turn


class State(TypedDict, total=False):
    user_text: str
    history: list        # [{"role": "user"|"assistant", "text": str}] - survives across turns
    system: str          # per-turn system prompt (+ memory block)
    msgs: list           # working messages of this turn (plain dicts)
    pending: list        # tool calls not executed yet: [{"id","name","args"}]
    results: list        # results of the current tool batch
    rounds: int          # model rounds used this turn
    final: str
    used: list           # tool names used this turn
    catalog: dict        # search results of this conversation (the "ids must come from searches" guard)


def _wire(msgs: list) -> list:
    """State messages (plain dicts) -> the neutral format LLM providers expect (ToolCall objects)."""
    out = []
    for m in msgs:
        if m["role"] == "assistant" and m.get("calls"):
            m = {**m, "calls": [ToolCall(**c) for c in m["calls"]]}
        out.append(m)
    return out


def sqlite_checkpointer(path):
    """Persistent checkpoints (conversation resume). Imported lazily so tests/offline runs can use the in-memory default."""
    import sqlite3
    from pathlib import Path
    from langgraph.checkpoint.sqlite import SqliteSaver
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))


class Agent:
    def __init__(self, llm, ctx, tracer, settings, system_prompt, checkpointer=None, thread_id=None):
        self.llm, self.ctx, self.tracer, self.s, self.system = llm, ctx, tracer, settings, system_prompt
        self.cp = checkpointer or InMemorySaver()
        self._ask = ctx.approve                          # the real human prompt (terminal y/n, or a test double)
        ctx.approve = self._graph_approve                # inside the graph, approval becomes an interrupt
        self._in_tools = False
        self.graph = self._build()
        self._new_thread(thread_id or tracer.session_id)

    # ------------------------------------------------------------------ threads / state access
    def _new_thread(self, tid: str) -> None:
        self.thread_id = tid
        self._good = {"configurable": {"thread_id": tid}}   # config of the last COMPLETED state (fork point)
        self._listing: list[dict] = []

    def _cfg(self) -> dict:
        return {"configurable": {"thread_id": self.thread_id}}

    def _invoke(self, payload, cfg) -> None:
        self.graph.invoke(payload, {**cfg, "recursion_limit": 100})

    def _interrupts(self, cfg) -> list:
        return [i for t in self.graph.get_state(cfg).tasks for i in (t.interrupts or ())]

    @property
    def history(self) -> list:
        return list((self.graph.get_state(self._good).values or {}).get("history", []))

    def pending(self) -> bool:
        """True if this conversation is paused waiting for a booking approval."""
        return bool(self._interrupts(self._good))

    def reset(self):
        """New empty conversation. The old one stays saved and can be reopened with /resume."""
        self._new_thread(f"c-{uuid.uuid4().hex[:8]}")
        self.ctx.catalog.clear()

    # ------------------------------------------------------------------ graph
    def _build(self):
        g = StateGraph(State)
        g.add_node("recall", self._recall)
        g.add_node("model", self._model)
        g.add_node("tools", self._tools)
        g.add_node("respond", self._respond)
        g.add_edge(START, "recall")
        g.add_edge("recall", "model")
        g.add_conditional_edges("model", lambda s: "tools" if s.get("pending") else "respond",
                                {"tools": "tools", "respond": "respond"})
        g.add_conditional_edges("tools", self._after_tools, {"tools": "tools", "model": "model", "respond": "respond"})
        g.add_edge("respond", END)
        return g.compile(checkpointer=self.cp)

    def _after_tools(self, s) -> str:
        if s.get("pending"):
            return "tools"
        return "respond" if s.get("rounds", 0) >= self.s.max_tool_rounds else "model"

    def _recall(self, s):
        text = s["user_text"]
        mem = getattr(self.ctx, "memory", None)                         # semantic recall: pinned diet/allergy + similar facts
        return {"system": self.system + (mem.context_for(text) if mem else ""),
                "msgs": list(s.get("history") or []) + [{"role": "user", "text": text}],
                "pending": [], "results": [], "rounds": 0, "final": "", "used": []}

    def _model(self, s):
        r = self.llm.generate(s["system"], _wire(s["msgs"]), SPECS)
        if not r.calls:
            return {"final": r.text, "pending": []}
        calls = [{"id": c.id, "name": c.name, "args": c.args} for c in r.calls]
        return {"msgs": list(s["msgs"]) + [{"role": "assistant", "text": r.text, "calls": calls}],
                "pending": calls, "results": [], "rounds": s.get("rounds", 0) + 1,
                "used": list(s.get("used") or []) + [c["name"] for c in calls]}

    def _tools(self, s):
        call, rest = s["pending"][0], s["pending"][1:]                  # one call per step: an interrupt re-runs only this call
        self._in_tools = True
        try:
            out = self._run_tool(ToolCall(**call))
        finally:
            self._in_tools = False
        results = list(s.get("results") or []) + [{"id": call["id"], "name": call["name"], "content": out}]
        upd = {"pending": rest, "results": results, "catalog": json.loads(json.dumps(self.ctx.catalog, default=str))}
        if not rest:                                                    # batch finished: hand all results to the model
            upd["msgs"] = list(s["msgs"]) + [{"role": "tool", "results": results}]
            upd["results"] = []
        return upd

    def _respond(self, s):
        final = s.get("final") or LIMIT_MSG
        hist = list(s.get("history") or []) + [{"role": "user", "text": s["user_text"]}, {"role": "assistant", "text": final}]
        del hist[:-2 * self.s.history_turns]
        return {"final": final, "history": hist, "msgs": [], "pending": [], "results": [], "system": ""}

    def _graph_approve(self, summary: str) -> bool:
        if not self._in_tools:                                          # tool run outside the graph: plain prompt
            return bool(self._ask(summary))
        return bool(interrupt({"type": "approval", "summary": summary}))

    def _run_tool(self, call) -> str:
        t0 = time.time()
        try:
            out = execute(self.ctx, call.name, call.args)
            self.tracer.tool_call(call.name, call.args, int((time.time() - t0) * 1000), True, len(out))
            return out
        except GraphInterrupt:                                          # approval pause: NOT an error, let the graph handle it
            raise
        except AgentError as e:                                        # typed: LLM can read the code and react
            self.tracer.error(e, f"tool:{call.name}")
            out = json.dumps({"error": e.code, "message": e.message})
            code = e.code
        except Exception as e:                                         # bug: never crash the chat
            self.tracer.error(e, f"tool:{call.name}")
            out, code = json.dumps({"error": "internal_error", "message": "tool crashed"}), "internal_error"
        self.tracer.tool_call(call.name, call.args, int((time.time() - t0) * 1000), False, len(out), code)
        return out

    # ------------------------------------------------------------------ running a turn
    def _totals(self):
        T = self.tracer.totals
        return T["in_tokens"], T["out_tokens"], T["tool_calls"]

    def _result(self, vals, before) -> TurnResult:
        now = self._totals()
        return TurnResult(vals.get("final", ""), now[0] - before[0], now[1] - before[1], now[2] - before[2],
                          list(vals.get("used") or []))

    def _run(self, payload) -> dict:
        """Drive the graph; each time it pauses for approval, ask the human (terminal y/n) and resume with the answer."""
        cfg, run_cfg = self._cfg(), self._good                          # first call forks from the last good checkpoint
        while True:
            self._invoke(payload, run_cfg)
            ints = self._interrupts(cfg)
            if not ints:
                break
            payload, run_cfg = Command(resume=bool(self._ask(ints[0].value["summary"]))), cfg
        snap = self.graph.get_state(cfg)
        self._good = snap.config
        return snap.values or {}

    def turn(self, user_text: str) -> TurnResult:
        if self.pending():
            raise AgentError("A booking approval is still waiting - type /resume to answer it first.", code="approval_pending")
        self.tracer.new_turn(user_text)
        before = self._totals()
        return self._result(self._run({"user_text": user_text}), before)

    def finish_pending(self) -> TurnResult:
        """Answer a paused approval (asks the human again) and finish that turn."""
        ints = self._interrupts(self._good)
        if not ints:
            raise AgentError("nothing is waiting for approval", code="nothing_pending")
        self.tracer.new_turn("(resumed approval)")
        before = self._totals()
        return self._result(self._run(Command(resume=bool(self._ask(ints[0].value["summary"])))), before)

    # ------------------------------------------------------------------ /resume
    def threads(self, limit: int = 10) -> list[dict]:
        """Saved conversations (newest first), excluding the current one. Numbers refer to this listing."""
        best = {}
        for t in self.cp.list(None, limit=2000):
            tid = t.config["configurable"]["thread_id"]
            if tid != self.thread_id and (tid not in best or t.checkpoint["ts"] > best[tid].checkpoint["ts"]):
                best[tid] = t
        rows = []
        for tid, t in best.items():
            cv = t.checkpoint.get("channel_values") or {}
            hist = cv.get("history") or []
            if hist or cv.get("msgs"):
                rows.append({"thread_id": tid, "ts": t.checkpoint["ts"], "turns": len(hist) // 2,
                             "last_user": next((m["text"] for m in reversed(hist) if m["role"] == "user"), "")})
        rows.sort(key=lambda r: r["ts"], reverse=True)
        self._listing = rows[:limit]
        return self._listing

    def _find_good(self, tid: str):
        """Newest checkpoint that is a finished turn or a clean approval pause (skips half-finished failed runs)."""
        for snap in self.graph.get_state_history({"configurable": {"thread_id": tid}}):
            if not snap.next or any(t.interrupts for t in snap.tasks):
                return snap.config
        return None

    def resume(self, ref: str):
        """Switch to a saved conversation (id, or number from the last /resume listing).
        Returns (info, TurnResult|None); the result is set when it was waiting for an approval and has now finished."""
        ref = str(ref).strip()
        if ref.isdigit() and 1 <= int(ref) <= len(self._listing):
            ref = self._listing[int(ref) - 1]["thread_id"]
        good = self._find_good(ref)
        if good is None:
            raise AgentError(f"No saved conversation {ref!r}. Type /resume to list them.", code="no_such_conversation")
        self._new_thread(ref)
        self._good = good
        vals = self.graph.get_state(good).values or {}
        self.ctx.catalog.clear()
        self.ctx.catalog.update(vals.get("catalog") or {})              # keep the "ids from searches" guard working
        hist = vals.get("history") or []
        info = {"thread_id": ref, "turns": len(hist) // 2,
                "last_user": next((m["text"] for m in reversed(hist) if m["role"] == "user"), "")}
        return info, (self.finish_pending() if self.pending() else None)
