"""Free, keyless data sources: Nominatim (geocode), Overpass/OpenStreetMap (restaurants, hotels), Open-Meteo (weather).
All responses are disk-cached. Prices are NOT in OSM, so hotel/meal costs are rough estimates (flagged est.)."""
import hashlib
import math
import time
import urllib.parse

from .errors import DataError

COST_LEVEL = {"in": 1.0, "np": 0.9, "vn": 1.0, "id": 1.1, "lk": 1.1, "th": 1.3, "my": 1.3, "cn": 1.6,
              "tr": 1.8, "mx": 1.8, "br": 1.8, "kr": 2.5, "ae": 3.0, "jp": 3.0, "es": 3.0, "it": 3.2,
              "de": 3.3, "sg": 3.5, "fr": 3.5, "nl": 3.5, "ca": 3.5, "au": 3.8, "us": 4.0, "gb": 4.0, "ch": 6.0}
HOTEL_BASE_INR = {"hostel": 900, "guest_house": 1800, "motel": 2200, "apartment": 3500, "hotel": 3200}
STAR_BASE_INR = {1: 1800, 2: 2500, 3: 3800, 4: 6500, 5: 11000}


def haversine_km(a, b) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (a["lat"], a["lon"], b["lat"], b["lon"]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


def _sid(prefix, el) -> str:
    return f"{prefix}-" + hashlib.sha1(f"{el['type']}{el['id']}".encode()).hexdigest()[:6]


class Geo:
    def __init__(self, http, cache, settings, sleep=time.sleep):
        self.http, self.cache, self.s, self.sleep = http, cache, settings, sleep
        self._last_nominatim = 0.0

    def _cached(self, key, fn):
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        val = fn()
        self.cache.put(key, val)
        return val

    # ---------------------------------------------------------------- geocoding
    def geocode(self, place: str) -> dict:
        place = (place or "").strip()
        if not place:
            raise DataError("empty place name", code="unknown_place", retryable=False)

        def fetch():
            gap = 1.1 - (time.time() - self._last_nominatim)          # Nominatim usage policy: <= 1 req/s
            if gap > 0:
                self.sleep(gap)
            self._last_nominatim = time.time()
            q = urllib.parse.urlencode({"q": place, "format": "jsonv2", "limit": 1,
                                        "addressdetails": 1, "accept-language": "en"})
            rows = self.http.get("https://nominatim.openstreetmap.org/search?" + q,
                                 headers={"User-Agent": f"CityScout/1.0 ({self.s.contact})"})
            if not rows:
                raise DataError(f"could not find a place called '{place}'", code="unknown_place", retryable=False)
            r = rows[0]
            addr = r.get("address", {})
            return {"name": r.get("name") or place.title(), "country": addr.get("country", ""),
                    "cc": addr.get("country_code", ""), "lat": float(r["lat"]), "lon": float(r["lon"])}
        return self._cached("geo:" + place.lower(), fetch)

    # ---------------------------------------------------------------- overpass
    def _overpass(self, query: str) -> list[dict]:
        def fetch():
            err = None
            for url in self.s.overpass_urls:                           # mirrors: first healthy one wins
                try:
                    body = ("data=" + urllib.parse.quote(query)).encode()
                    data = self.http.request("POST", url, body=body, headers={
                        "Content-Type": "application/x-www-form-urlencoded",
                        "User-Agent": f"CityScout/1.0 ({self.s.contact})"})
                    return data.get("elements", [])
                except DataError as e:
                    err = e
            raise err or DataError("overpass unavailable", code="overpass_down")
        return self._cached("ovp:" + query, fetch)

    def _around(self, geo, tag_filter, radius):
        q = (f'[out:json][timeout:20];nwr{tag_filter}["name"](around:{radius},{geo["lat"]},{geo["lon"]});'
             "out center tags 150;")
        return self._overpass(q)

    @staticmethod
    def _pt(el):
        c = el.get("center") or el
        return {"lat": c["lat"], "lon": c["lon"]}

    # ---------------------------------------------------------------- restaurants
    def restaurants(self, geo, diet: str | None = None, cuisine: str | None = None, limit: int = 8) -> list[dict]:
        els = self._around(geo, '["amenity"~"^(restaurant|cafe|fast_food)$"]', 3000)
        if len(els) < 8:
            els = self._around(geo, '["amenity"~"^(restaurant|cafe|fast_food)$"]', 8000)
        diet = (diet or "").lower()
        out, seen = [], set()
        for el in els:
            t = el.get("tags", {})
            name = t.get("name")
            if not name or name.lower() in seen or "lat" not in self._pt(el):
                continue
            seen.add(name.lower())
            veg, vegan = t.get("diet:vegetarian"), t.get("diet:vegan")
            diet_ok = None
            if diet in ("vegetarian", "veg"):
                diet_ok = veg in ("yes", "only") or vegan in ("yes", "only")
            elif diet == "vegan":
                diet_ok = vegan in ("yes", "only")
            cu = (t.get("cuisine") or "").replace(";", ", ")
            if cuisine and cuisine.lower() not in cu.lower() and cuisine.lower() not in name.lower():
                continue
            score = (3 if diet_ok else 0) + (2 if cu else 0) + (1 if t.get("opening_hours") else 0) \
                + (1 if t.get("website") or t.get("phone") or t.get("contact:phone") else 0) \
                + (1 if t.get("amenity") == "restaurant" else 0)
            d = round(haversine_km(geo, self._pt(el)), 1)
            item = {"id": _sid("RS", el), "name": name, "kind": t.get("amenity"), "km": d, "_score": score}
            if cu:
                item["cuisine"] = cu
            if diet_ok is not None:
                item["diet_ok"] = diet_ok
            if t.get("opening_hours"):
                item["hours"] = t["opening_hours"][:60]
            ph = t.get("phone") or t.get("contact:phone")
            if ph:
                item["phone"] = ph
            out.append(item)
        out.sort(key=lambda i: (-i["_score"], i["km"]))
        for i in out:
            i.pop("_score")
        return out[:limit]

    # ---------------------------------------------------------------- hotels (prices are estimates)
    def hotels(self, geo, limit: int = 5) -> list[dict]:
        els = self._around(geo, '["tourism"~"^(hotel|hostel|guest_house|motel|apartment)$"]', 5000)
        if len(els) < 5:
            els = self._around(geo, '["tourism"~"^(hotel|hostel|guest_house|motel|apartment)$"]', 12000)
        level = COST_LEVEL.get(geo.get("cc", ""), 2.5)
        out = []
        for el in els:
            t = el.get("tags", {})
            try:
                stars = int(float(str(t.get("stars", "")).split(";")[0])) if t.get("stars") else None
            except ValueError:
                stars = None
            base = STAR_BASE_INR.get(stars) if stars in STAR_BASE_INR else HOTEL_BASE_INR.get(t.get("tourism"), 3200)
            score = (stars or 2) * 2 + (1 if t.get("website") else 0) + (1 if t.get("phone") else 0)
            item = {"id": _sid("HT", el), "name": t["name"], "type": t.get("tourism"),
                    "est_night_inr": int(round(base * level / 100) * 100),
                    "km": round(haversine_km(geo, self._pt(el)), 1), "_score": score}
            if stars:
                item["stars"] = stars
            out.append(item)
        out.sort(key=lambda i: (-i["_score"], i["km"]))
        seen, res = set(), []
        for i in out:
            if i["name"].lower() not in seen:
                seen.add(i["name"].lower())
                i.pop("_score")
                res.append(i)
        return res[:limit]

    # ---------------------------------------------------------------- weather (free, 16-day horizon)
    def weather(self, geo, start: str, days: int) -> list[dict] | None:
        from datetime import date, timedelta
        end = (date.fromisoformat(start) + timedelta(days=days)).isoformat()
        q = urllib.parse.urlencode({"latitude": geo["lat"], "longitude": geo["lon"], "timezone": "auto",
                                    "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                                    "start_date": start, "end_date": end})
        try:
            d = self._cached("wx:" + q, lambda: self.http.get("https://api.open-meteo.com/v1/forecast?" + q))["daily"]
        except DataError:
            return None                                                # beyond forecast horizon / API down: skip
        return [{"d": d["time"][i], "hi": d["temperature_2m_max"][i], "lo": d["temperature_2m_min"][i],
                 "rain%": d["precipitation_probability_max"][i]} for i in range(len(d["time"]))]

    def meal_cost(self, geo) -> int:
        return int(round(self.s.meal_cost_est * COST_LEVEL.get(geo.get("cc", ""), 2.5) / 50) * 50)
