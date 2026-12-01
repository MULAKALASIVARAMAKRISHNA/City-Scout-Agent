"""Flight search behind a provider interface.

No free, keyless live-fare API exists, so the default provider ESTIMATES fares from great-circle distance and
labels every option `estimated: true`. To go live, implement `search()` against Duffel/Amadeus/Kiwi (same return
shape) and pass it to ToolContext(flights=...). Nothing else changes."""
import hashlib

from .geo import haversine_km


class EstimateFlightProvider:
    name = "estimate"

    def search(self, origin: dict, dest: dict, date: str, travelers: int) -> list[dict]:
        km = haversine_km(origin, dest)
        if km < 150:
            return []                                                  # too close: road/rail makes more sense
        base = 2000 + 5.0 * min(km, 1500) + 3.2 * max(0.0, km - 1500)  # one-way, per person, INR
        fly_h = km / 800 + 0.6
        long_haul = km > 7000
        opts = [("saver", "1 stop", base * 0.85, fly_h + 1.8),
                ("standard", "1 stop" if long_haul else "non-stop", base, fly_h + (1.6 if long_haul else 0)),
                ("flexible", "1 stop" if long_haul else "non-stop", base * 1.3, fly_h + (1.6 if long_haul else 0))]
        res = []
        for tier, stops, fare, hrs in opts:
            fare = int(round(fare / 100) * 100)
            res.append({"id": "FL-" + hashlib.sha1(f"{origin['name']}{dest['name']}{date}{tier}".encode()).hexdigest()[:6], "tier": tier, "route": f"{origin['name']} -> {dest['name']}",
                        "date": date, "stops": stops, "hours": round(hrs, 1), "fare_pp_inr": fare,
                        "total_inr": fare * travelers, "estimated": True})
        return res
