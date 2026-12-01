"""Tools the LLM may call. The LLM only PROPOSES; code enforces:
  * ids must come from this session's search results   -> hallucinated_id
  * dates/party/nights validated                        -> invalid_dates / invalid_args
  * every booking/cancellation needs human approval     -> approval_declined
  * bookings are idempotent (replay != second booking)
Tool results are kept small on purpose: they are the main token cost of an agent turn."""
import json
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable

from .errors import ToolError


@dataclass
class ToolContext:
    settings: object
    geo: object
    flights: object
    store: object
    profile: dict
    approve: Callable[[str], bool] = lambda summary: False        # default deny: fail closed
    today: Callable[[], date] = date.today
    catalog: dict = field(default_factory=dict)                   # id -> item from searches this session
    memory: object = None                                         # long-term semantic memory (cityscout.memory.Memory) or None
    profile_path: object = None                                   # where to persist the profile when diet changes


# ----------------------------------------------------------------------------- helpers
def _date(ctx, value, default_days=14) -> date:
    if not value:
        return ctx.today() + timedelta(days=default_days)
    try:
        d = date.fromisoformat(str(value))
    except ValueError:
        raise ToolError(f"date must be YYYY-MM-DD, got {value!r}", code="invalid_dates")
    if d < ctx.today():
        raise ToolError(f"{d} is in the past (today is {ctx.today()})", code="invalid_dates")
    return d


def _int(v, lo, hi, name, default):
    try:
        n = int(v) if v is not None else default
    except (TypeError, ValueError):
        raise ToolError(f"{name} must be a number", code="invalid_args")
    if not lo <= n <= hi:
        raise ToolError(f"{name} must be {lo}-{hi}", code="invalid_args")
    return n


def _reg(ctx, items):
    for i in items:
        ctx.catalog[i["id"]] = i
    return items


def _rooms(travelers):
    return math.ceil(travelers / 2)


# ----------------------------------------------------------------------------- tools
def search_flights(ctx, origin=None, destination=None, date=None, travelers=None):
    dest = ctx.geo.geocode(destination)
    org = ctx.geo.geocode(origin or ctx.profile.get("home_city"))
    d = _date(ctx, date)
    n = _int(travelers, 1, 9, "travelers", ctx.profile.get("party_size", 1))
    opts = ctx.flights.search(org, dest, d.isoformat(), n)
    if not opts:
        return {"note": f"{org['name']} and {dest['name']} are too close for flights; suggest train/road."}
    return {"flights": _reg(ctx, opts), "note": "fares are estimates (no live fare API on free tier)"}


def search_hotels(ctx, city=None, limit=5):
    g = ctx.geo.geocode(city)
    hs = _reg(ctx, ctx.geo.hotels(g, _int(limit, 1, 8, "limit", 5)))
    return {"city": g["name"], "hotels": hs, "note": "prices are estimates (OSM has no rates)"}


def search_restaurants(ctx, city=None, diet=None, cuisine=None, limit=6):
    g = ctx.geo.geocode(city)
    diet = diet or ctx.profile.get("dietary")
    rs = _reg(ctx, ctx.geo.restaurants(g, diet, cuisine, _int(limit, 1, 10, "limit", 6)))
    return {"city": g["name"], "restaurants": rs, "est_meal_pp_inr": ctx.geo.meal_cost(g),
            "note": "diet_ok=true only where OpenStreetMap tags it; always confirm with the venue"}


def plan_trip(ctx, destination=None, origin=None, start_date=None, nights=3, travelers=None,
              budget_inr=None, diet=None):
    n = _int(nights, 1, 21, "nights", 3)
    t = _int(travelers, 1, 9, "travelers", ctx.profile.get("party_size", 1))
    start = _date(ctx, start_date)
    dest = ctx.geo.geocode(destination)
    org = ctx.geo.geocode(origin or ctx.profile.get("home_city"))
    diet = diet or ctx.profile.get("dietary")
    flights = ctx.flights.search(org, dest, start.isoformat(), t)
    hotels = ctx.geo.hotels(dest, 3)
    pool = ctx.geo.restaurants(dest, diet, None, min(2 * n + 4, 24))
    _reg(ctx, flights + hotels + pool)

    dinners = [r for r in pool if r["kind"] == "restaurant"] or pool
    used = {r["id"] for r in dinners[:n]}
    lunches = [r for r in pool if r["id"] not in used] or pool
    days = []
    for i in range(n + 1):
        day = {"day": i + 1, "date": (start + timedelta(days=i)).isoformat()}
        if i < n and dinners:                                         # last day = checkout, lunch only
            day["dinner"] = dinners[i % len(dinners)]["id"]
        if i > 0 and lunches:                                         # day 1 = arrival, dinner only
            day["lunch"] = lunches[(i - 1) % len(lunches)]["id"]
        days.append(day)

    meals = sum(("dinner" in d) + ("lunch" in d) for d in days)
    meal_c = ctx.geo.meal_cost(dest)
    stay = hotels[min(1, len(hotels) - 1)]["est_night_inr"] if hotels else 0
    cost = {"flights_roundtrip": (2 * flights[1]["total_inr"]) if len(flights) > 1 else (2 * flights[0]["total_inr"] if flights else 0),
            "hotel": stay * n * _rooms(t), "meals": meal_c * t * meals,
            "local_transport": ctx.settings.local_transport_per_day * (n + 1)}
    cost["total"] = sum(cost.values())
    out = {"mock": getattr(ctx.geo, "is_mock", False), "dest": dest["name"], "country": dest["country"], "from": org["name"], "start": start.isoformat(),
           "nights": n, "travelers": t, "diet": diet, "flights": flights, "hotels": hotels,
           "days": days, "meal_pp_inr": meal_c, "est_cost_inr": cost,
           "restaurants": {r["id"]: {k: v for k, v in r.items() if k in ("name", "cuisine", "kind", "diet_ok", "hours")}
                           for r in pool}, "note": "all costs are estimates; bookings are simulated"}
    if budget_inr:
        b = _int(budget_inr, 1, 10**9, "budget_inr", 0)
        out["budget_inr"], out["within_budget"], out["budget_left_inr"] = b, cost["total"] <= b, b - cost["total"]
    wx = ctx.geo.weather(dest, start.isoformat(), n)
    out["weather"] = wx if wx else "unavailable (forecast covers ~16 days ahead)"
    if not flights:
        out["flight_note"] = "origin and destination are too close for flights; suggest train/road"
    if not hotels:
        out["hotel_note"] = "no hotels found in OpenStreetMap near the centre"
    return out


def book(ctx, kind=None, item_id=None, date=None, time=None, party_size=None, nights=None):
    item = ctx.catalog.get(item_id)
    prefix = {"flight": "FL-", "hotel": "HT-", "restaurant": "RS-"}.get(kind)
    if not prefix:
        raise ToolError("kind must be flight, hotel or restaurant", code="invalid_args")
    if not item or not str(item_id).startswith(prefix):
        raise ToolError(f"{item_id!r} was not in any search result this session; search first", code="hallucinated_id")
    d = _date(ctx, date, default_days=0) if date else None
    if d is None:
        raise ToolError("date is required", code="invalid_dates")
    p = _int(party_size, 1, 9, "party_size", ctx.profile.get("party_size", 1))
    details = {"date": d.isoformat(), "party": p}
    if kind == "flight":
        amount = item["fare_pp_inr"] * p
        desc = f"flight {item['route']} {d} ({item['stops']}) x{p}"
    elif kind == "hotel":
        n = _int(nights, 1, 30, "nights", None)
        amount = item["est_night_inr"] * n * _rooms(p)
        details["nights"] = n
        desc = f"hotel {item['name']} {d} x{n} nights, {_rooms(p)} room(s)"
    else:
        try:
            datetime.strptime(str(time), "%H:%M")
        except ValueError:
            raise ToolError("time must be HH:MM (24h)", code="invalid_args")
        amount, details["time"] = 0, time
        desc = f"table at {item['name']} {d} {time} for {p}"
    if not ctx.approve(f"{desc}" + (f" - est. INR {amount:,}" if amount else " - pay at venue")):
        raise ToolError("user declined the booking", code="approval_declined")
    b, replayed = ctx.store.create(kind, item_id, item["name"] if "name" in item else item["route"], amount, details)
    res = {"ref": b["ref"], "status": b["status"], "what": desc, "amount_inr": amount, "replayed": replayed,
           "simulated": True, "note": "SIMULATED booking: nothing real was reserved or charged."}
    if kind == "restaurant" and item.get("phone"):
        res["call_to_confirm"] = item["phone"]
    return res


def list_bookings(ctx, active_only=True):
    rows = ctx.store.list(bool(active_only))
    return {"bookings": [{k: b[k] for k in ("ref", "kind", "label", "details", "amount_inr", "status")} for b in rows]}


def cancel_booking(ctx, ref=None):
    if not ctx.approve(f"cancel booking {ref}"):
        raise ToolError("user declined the cancellation", code="approval_declined")
    b = ctx.store.cancel(str(ref))
    return {"ref": b["ref"], "status": b["status"]}


def remember_preference(ctx, text=None, category="other", diet_value=None):
    if ctx.memory is None:
        raise ToolError("long-term memory is not enabled", code="memory_disabled")
    res = ctx.memory.remember(text, category)
    if category == "diet" and diet_value:                         # keep the live profile in sync so tools use it at once
        ctx.profile["dietary"] = str(diet_value).strip()[:60]
        if ctx.profile_path:
            Path(ctx.profile_path).write_text(json.dumps(ctx.profile, indent=2), encoding="utf-8")
        res["profile_diet"] = ctx.profile["dietary"]
    return res


def recall_memories(ctx, query=None):
    if ctx.memory is None:
        raise ToolError("long-term memory is not enabled", code="memory_disabled")
    return {"memories": ctx.memory.recall(query or "user preferences", 6)}


def forget_memory(ctx, memory_id=None):
    if ctx.memory is None:
        raise ToolError("long-term memory is not enabled", code="memory_disabled")
    return {"forgotten": ctx.memory.forget(_int(memory_id, 1, 10**9, "memory_id", None))}


# ----------------------------------------------------------------------------- registry (compact specs = fewer tokens)
def _spec(name, desc, props, required=()):
    return {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": list(required)}}

S, I = {"type": "string"}, {"type": "integer"}
TOOLS = {
    "plan_trip": (plan_trip, _spec("plan_trip", "Full trip plan: flights, hotels, daily lunch+dinner, weather, cost estimate. Use first for any trip request.",
        {"destination": S, "origin": {"type": "string", "description": "default: user's home city"},
         "start_date": {"type": "string", "description": "YYYY-MM-DD"}, "nights": I, "travelers": I,
         "budget_inr": I, "diet": S}, ["destination"])),
    "search_flights": (search_flights, _spec("search_flights", "Flight options (estimated fares).",
        {"origin": S, "destination": S, "date": S, "travelers": I}, ["destination", "date"])),
    "search_hotels": (search_hotels, _spec("search_hotels", "Hotels in any city (estimated prices).", {"city": S, "limit": I}, ["city"])),
    "search_restaurants": (search_restaurants, _spec("search_restaurants", "Restaurants for lunch/dinner in any city.",
        {"city": S, "diet": S, "cuisine": S, "limit": I}, ["city"])),
    "book": (book, _spec("book", "Book flight/hotel/restaurant by id from search results. Ask the user to confirm details first; the app also asks them.",
        {"kind": {"type": "string", "enum": ["flight", "hotel", "restaurant"]}, "item_id": S,
         "date": {"type": "string", "description": "YYYY-MM-DD"}, "time": {"type": "string", "description": "HH:MM, restaurants"},
         "party_size": I, "nights": {"type": "integer", "description": "hotels"}}, ["kind", "item_id", "date"])),
    "list_bookings": (list_bookings, _spec("list_bookings", "User's bookings.", {"active_only": {"type": "boolean"}})),
    "cancel_booking": (cancel_booking, _spec("cancel_booking", "Cancel a booking by ref like BK-1001.", {"ref": S}, ["ref"])),
}
TOOLS.update({
    "remember_preference": (remember_preference, _spec("remember_preference",
        "Save ONE lasting user fact/preference to long-term memory (diet, allergy, budget, travel style, hotel taste). "
        "Use when the user states or changes a standing preference, not for one-off trip details. "
        "For a diet change also pass diet_value (e.g. vegan).",
        {"text": {"type": "string", "description": "one short self-contained sentence, e.g. 'User is vegan and avoids onion/garlic'"},
         "category": {"type": "string", "enum": ["diet", "allergy", "budget", "travel_style", "accommodation", "other"]},
         "diet_value": {"type": "string", "description": "short diet label, only for category diet"}}, ["text", "category"])),
    "recall_memories": (recall_memories, _spec("recall_memories", "Semantic search of saved user preferences.",
        {"query": S}, ["query"])),
    "forget_memory": (forget_memory, _spec("forget_memory",
        "Delete an outdated/wrong memory by its numeric id (shown as [id] in the memory block).", {"memory_id": I}, ["memory_id"])),
})
SPECS = [spec for _, spec in TOOLS.values()]


def execute(ctx: ToolContext, name: str, args: dict) -> str:
    """Run a tool; always returns compact JSON text (errors included, so the LLM can react)."""
    if name not in TOOLS:
        raise ToolError(f"unknown tool {name}", code="unknown_tool")
    try:
        out = TOOLS[name][0](ctx, **(args or {}))
    except TypeError as e:
        raise ToolError(f"bad arguments: {e}", code="invalid_args")
    text = json.dumps(out, separators=(",", ":"), ensure_ascii=False)
    cap = ctx.settings.tool_result_max_chars
    return text if len(text) <= cap else text[:cap] + '..."[truncated]"'
