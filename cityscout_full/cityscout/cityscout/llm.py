"""LLM layer: Gemini (native tool calling) + optional OpenAI-compatible fallback (Groq, etc.).
One neutral message format in, one LLMResponse out. Rate limiting, session token budget, provider fallback,
and token/latency tracing all happen in LLM.generate - the single door for every model call."""
import json
import re
import time
from dataclasses import dataclass, field

from .errors import BudgetExceeded, ProviderError


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class LLMResponse:
    text: str = ""
    calls: list = field(default_factory=list)
    in_tokens: int = 0
    out_tokens: int = 0
    provider: str = ""
    model: str = ""
    finish: str = ""


def _empty(finish):
    return ProviderError("model returned neither text nor a tool call", code="empty_response", finish=finish)


class GeminiProvider:
    name = "gemini"

    def __init__(self, http, key, model, thinking_budget=0):
        self.http, self.key, self.model, self.think = http, key, model, thinking_budget

    @staticmethod
    def contents(messages):
        out = []
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "parts": [{"text": m["text"]}]})
            elif m["role"] == "assistant":
                parts = ([{"text": m["text"]}] if m.get("text") else []) + \
                        [{"functionCall": {"name": c.name, "args": c.args}} for c in m.get("calls", [])]
                out.append({"role": "model", "parts": parts})
            else:
                out.append({"role": "user", "parts": [
                    {"functionResponse": {"name": r["name"], "response": {"result": r["content"]}}}
                    for r in m["results"]]})
        return out

    def generate(self, system, messages, tools, max_tokens):
        cfg = {"maxOutputTokens": max_tokens, "temperature": 0.4}
        if self.think is not None:
            cfg["thinkingConfig"] = {"thinkingBudget": self.think}      # no hidden thinking tokens on free tier
        body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": self.contents(messages),
                "tools": [{"functionDeclarations": tools}], "generationConfig": cfg}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        d = self.http.post_json(url, body, headers={"x-goog-api-key": self.key}, error_cls=ProviderError)
        cand = (d.get("candidates") or [{}])[0]
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(p["text"] for p in parts if "text" in p and not p.get("thought"))
        calls = [ToolCall(f"c{i}", p["functionCall"]["name"], p["functionCall"].get("args") or {})
                 for i, p in enumerate(x for x in parts if "functionCall" in x)]
        if not text.strip() and not calls:
            raise _empty(cand.get("finishReason") or (d.get("promptFeedback") or {}).get("blockReason"))
        u = d.get("usageMetadata", {})
        return LLMResponse(text.strip(), calls, u.get("promptTokenCount", 0),
                           u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0),
                           self.name, self.model, cand.get("finishReason", ""))


class OpenAICompatProvider:
    def __init__(self, http, key, base, model, name="fallback", extra_headers=None):
        self.http, self.key, self.base, self.model = http, key, base.rstrip("/"), model
        self.name, self.extra = name, extra_headers or {}

    @staticmethod
    def wire(system, messages):
        out = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["text"]})
            elif m["role"] == "assistant":
                msg = {"role": "assistant", "content": m.get("text") or None}
                if m.get("calls"):
                    msg["tool_calls"] = [{"id": c.id, "type": "function", "function": {
                        "name": c.name, "arguments": json.dumps(c.args)}} for c in m["calls"]]
                out.append(msg)
            else:
                out += [{"role": "tool", "tool_call_id": r["id"], "content": r["content"]} for r in m["results"]]
        return out

    def generate(self, system, messages, tools, max_tokens):
        body = {"model": self.model, "messages": self.wire(system, messages), "max_tokens": max_tokens,
                "temperature": 0.4, "tools": [{"type": "function", "function": t} for t in tools]}
        d = self.http.post_json(self.base + "/chat/completions", body,
                                headers={"Authorization": f"Bearer {self.key}", **self.extra}, error_cls=ProviderError)
        ch = (d.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        calls = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except ValueError:
                args = {}
            calls.append(ToolCall(tc.get("id") or f"c{i}", tc["function"]["name"], args))
        text = re.sub(r"<think>.*?</think>", "", msg.get("content") or "", flags=re.S).strip()   # strip reasoning
        if not text and not calls:
            raise _empty(ch.get("finish_reason"))
        u = d.get("usage", {})
        return LLMResponse(text, calls, u.get("prompt_tokens", 0), u.get("completion_tokens", 0),
                           self.name, self.model, ch.get("finish_reason", ""))


def _chars(system, messages, tools):
    dump = lambda o: json.dumps(o, default=lambda x: x.__dict__, ensure_ascii=False)
    return len(system) + len(dump(messages)) + len(dump(tools))


class LLM:
    def __init__(self, providers, limiter, tracer, settings, sleep=time.sleep):
        self.providers, self.limiter, self.tracer, self.s = providers, limiter, tracer, settings
        self.disabled: set[str] = set()                                # providers with bad keys: skipped this session

    def generate(self, system, messages, tools) -> LLMResponse:
        est_in = _chars(system, messages, tools) // 4                   # ~4 chars/token, good enough for gating
        if self.tracer.tokens_used + est_in + 200 > self.s.session_token_budget:
            raise BudgetExceeded(f"session token budget {self.s.session_token_budget:,} reached "
                                 f"({self.tracer.tokens_used:,} used)", used=self.tracer.tokens_used)
        waited = self.limiter.acquire(est_in + self.s.max_output_tokens // 2)
        last = None
        for p in self.providers:
            if p.name in self.disabled:
                continue
            t0 = time.time()
            try:
                r = p.generate(system, messages, tools, self.s.max_output_tokens)
            except ProviderError as e:
                last = e
                self.tracer.error(e, f"llm:{p.name}")
                if e.code in ("auth", "bad_request"):
                    self.disabled.add(p.name)
                continue
            self.tracer.llm_call(p.name, p.model, r.in_tokens, r.out_tokens, int((time.time() - t0) * 1000),
                                 r.finish, len(r.calls), waited)
            return r
        raise ProviderError("all LLM providers failed" + (f" (last: {last.code})" if last else ""),
                            code="all_providers_failed", last=last.to_dict() if last else None)
