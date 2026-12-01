"""Offline MOCK data for everything (places, restaurants, hotels, weather, flights). Same interface as the live
Geo / EstimateFlightProvider, deterministic (same city -> same results), works for ANY city name.
Names are fictional; nothing here is real inventory."""
import hashlib
import random
from datetime import date, timedelta

from .flights import EstimateFlightProvider
from .geo import COST_LEVEL, HOTEL_BASE_INR, STAR_BASE_INR

CITIES = {  # name: (lat, lon, country_code, country)
    "hyderabad": (17.385, 78.487, "in", "India"), "goa": (15.299, 74.124, "in", "India"),
    "mumbai": (19.076, 72.878, "in", "India"), "delhi": (28.614, 77.209, "in", "India"),
    "bengaluru": (12.972, 77.595, "in", "India"), "chennai": (13.083, 80.270, "in", "India"),
    "kolkata": (22.573, 88.364, "in", "India"), "jaipur": (26.912, 75.787, "in", "India"),
    "kochi": (9.931, 76.267, "in", "India"), "udaipur": (24.586, 73.712, "in", "India"),
    "varanasi": (25.317, 82.973, "in", "India"), "seattle": (47.606, -122.332, "us", "United States"),
    "new york": (40.713, -74.006, "us", "United States"), "london": (51.507, -0.128, "gb", "United Kingdom"),
    "paris": (48.857, 2.352, "fr", "France"), "rome": (41.903, 12.496, "it", "Italy"),
    "barcelona": (41.385, 2.173, "es", "Spain"), "lisbon": (38.722, -9.139, "pt", "Portugal"),
    "dubai": (25.205, 55.271, "ae", "United Arab Emirates"), "singapore": (1.352, 103.820, "sg", "Singapore"),
    "bangkok": (13.756, 100.502, "th", "Thailand"), "tokyo": (35.676, 139.650, "jp", "Japan"),
    "kyoto": (35.012, 135.768, "jp", "Japan"), "sydney": (-33.869, 151.209, "au", "Australia"),
}
PREFIX = ["Saffron", "Green Fork", "Blue Door", "Olive & Vine", "Golden Spoon", "Spice Route", "Urban Tadka", "Lantern",
          "Maple Leaf", "Copper Pot", "Harvest", "Coastal", "Heritage", "Rooftop", "Little Italy", "Bamboo", "Terra", "Ember"]
SUFFIX = ["Table", "Kitchen", "Bistro", "House", "Cafe", "Diner", "Grill", "Eatery"]
CUISINE = ["indian", "italian", "local", "asian", "mediterranean", "cafe", "mexican", "continental", "vegetarian"]
HOTEL_A = ["Grand", "Royal", "The Park", "Comfort Inn", "Heritage", "Skyline", "City Centre", "Riverside"]
HOTEL_B = ["Residency", "Suites", "Palace", "Stay", "Plaza", "Lodge"]


def _rng(*parts):
    return random.Random(int(hashlib.sha1("|".join(parts).encode()).hexdigest()[:12], 16))


def _id(prefix, *parts):
    return prefix + "-" + hashlib.sha1("|".join(parts).encode()).hexdigest()[:6]


class MockGeo:
    is_mock = True

    def __init__(self, settings=None):
        self.s = settings

    def geocode(self, place):
        place = (place or "").strip()
        if not place:
            from .errors import DataError
            raise DataError("empty place name", code="unknown_place", retryable=False)
        k = place.lower()
        if k in CITIES:
            lat, lon, cc, country = CITIES[k]
        else:                                                           # unknown city: stable synthetic location
            r = _rng("city", k)
            lat, lon, cc, country = r.uniform(-50, 60), r.uniform(-120, 140), "xx", "(demo)"
        return {"name": place.title(), "country": country, "cc": cc, "lat": lat, "lon": lon}

    def restaurants(self, geo, diet=None, cuisine=None, limit=8):
        r, out, seen = _rng("rs", geo["name"]), [], set()
        diet = (diet or "").lower()
        for i in range(24):
            name = f"{r.choice(PREFIX)} {r.choice(SUFFIX)}"
            if name in seen:
                continue
            seen.add(name)
            cu = r.choice(CUISINE)
            veg = cu == "vegetarian" or r.random() < 0.45
            item = {"id": _id("RS", geo["name"], name), "name": name, "km": round(r.uniform(0.3, 4.5), 1),
                    "kind": "cafe" if cu == "cafe" or r.random() < 0.2 else "restaurant", "cuisine": cu,
                    "hours": "11:00-23:00"}
            if diet in ("vegetarian", "veg"):
                item["diet_ok"] = veg
            elif diet == "vegan":
                item["diet_ok"] = veg and r.random() < 0.4
            if cuisine and cuisine.lower() not in cu and cuisine.lower() not in name.lower():
                continue
            out.append(item)
        out.sort(key=lambda i: (not i.get("diet_ok", False), i["km"]))
        return out[:limit]

    def hotels(self, geo, limit=5):
        r, out = _rng("ht", geo["name"]), []
        level = COST_LEVEL.get(geo.get("cc", ""), 2.5)
        for i in range(8):
            stars, name = r.choice([2, 3, 3, 4, 4, 5]), f"{r.choice(HOTEL_A)} {geo['name']} {r.choice(HOTEL_B)}"
            out.append({"id": _id("HT", geo["name"], name), "name": name, "type": "hotel", "stars": stars,
                        "est_night_inr": int(round(STAR_BASE_INR[stars] * level / 100) * 100),
                        "km": round(r.uniform(0.2, 5), 1)})
        out.sort(key=lambda h: (-h["stars"], h["km"]))
        return list({h["name"]: h for h in out}.values())[:limit]

    def weather(self, geo, start, days):
        r, d0 = _rng("wx", geo["name"], start), date.fromisoformat(start)
        base = r.randint(8, 32)
        return [{"d": (d0 + timedelta(days=i)).isoformat(), "hi": base + r.randint(0, 4), "lo": base - r.randint(4, 9),
                 "rain%": r.choice([0, 10, 20, 40, 60])} for i in range(days + 1)]

    def meal_cost(self, geo):
        base = self.s.meal_cost_est if self.s else 450
        return int(round(base * COST_LEVEL.get(geo.get("cc", ""), 2.5) / 50) * 50)


class MockFlightProvider(EstimateFlightProvider):
    """Estimated fares plus fictional airlines and departure times (deterministic)."""
    name = "mock"
    AIRLINES = ["SkyDemo Air", "MockJet", "Aerofake", "DemoWings"]

    def search(self, origin, dest, date_, travelers):
        opts = super().search(origin, dest, date_, travelers)
        for o in opts:
            r = _rng("fl", o["id"])
            o["airline"], o["dep"] = r.choice(self.AIRLINES), f"{r.choice([6, 8, 11, 14, 18, 21]):02d}:{r.choice(['00', '15', '30', '45'])}"
        return opts
