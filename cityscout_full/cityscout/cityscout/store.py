"""Booking store: atomic JSON file, idempotent create (replays never double-book), cancel, list.
All bookings are SIMULATED (no real ticket/room/table is issued) and say so in every record."""
import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from .errors import ToolError


class BookingStore:
    def __init__(self, path: Path, user_id: str = "local-user"):
        self.path, self.user_id, self._lock = Path(path), user_id, threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> dict:
        try:
            return json.loads(self.path.read_text())
        except FileNotFoundError:
            return {}
        except ValueError:
            raise ToolError("bookings file is corrupted", code="persistence_failed")

    def _save(self, data: dict) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        os.replace(tmp, self.path)                                      # atomic on POSIX/Windows

    def create(self, kind: str, item_id: str, label: str, amount: int, details: dict) -> tuple[dict, bool]:
        key = hashlib.sha256(json.dumps([self.user_id, kind, item_id, details], sort_keys=True).encode()).hexdigest()[:16]
        with self._lock:
            data = self._load()
            for b in data.values():
                if b["idem_key"] == key and b["status"] == "CONFIRMED":
                    return b, True                                      # replay: return existing, no new booking
            n = max([int(r.split("-")[1]) for r in data] + [1000]) + 1
            ref = f"BK-{n}"
            data[ref] = {"ref": ref, "kind": kind, "item_id": item_id, "label": label, "amount_inr": amount,
                         "details": details, "status": "CONFIRMED", "simulated": True, "idem_key": key,
                         "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            self._save(data)
            return data[ref], False

    def cancel(self, ref: str) -> dict:
        with self._lock:
            data = self._load()
            b = data.get(ref.upper())
            if not b:
                raise ToolError(f"no booking {ref}", code="booking_not_found")
            if b["status"] == "CANCELLED":
                return b
            b["status"] = "CANCELLED"
            self._save(data)
            return b

    def list(self, active_only: bool = False) -> list[dict]:
        rows = list(self._load().values())
        return [b for b in rows if b["status"] == "CONFIRMED"] if active_only else rows
