"""Tiny stdlib HTTP client: retries with backoff on 429/5xx, typed errors, injectable transport, disk cache."""
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from .errors import DataError, ProviderError


def urllib_transport(method, url, headers, body, timeout):
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers or {}), e.read()
    except (urllib.error.URLError, TimeoutError, OSError) as e:        # network down / DNS / timeout
        return 0, {}, str(e).encode()


class Http:
    def __init__(self, timeout=25.0, retries=3, transport=urllib_transport, sleep=time.sleep):
        self.timeout, self.retries, self.transport, self.sleep = timeout, retries, transport, sleep

    def request(self, method, url, *, headers=None, body: bytes | None = None, error_cls=DataError):
        last = None
        for attempt in range(self.retries):
            status, hdrs, raw = self.transport(method, url, headers or {}, body, self.timeout)
            if 200 <= status < 300:
                try:
                    return json.loads(raw.decode("utf-8"))
                except ValueError:
                    raise error_cls("invalid JSON from upstream", code="bad_json", retryable=False)
            last = (status, raw[:300].decode("utf-8", "replace"))
            retryable = status in (0, 429, 500, 502, 503, 504)
            if not retryable or attempt == self.retries - 1:
                break
            ra = hdrs.get("Retry-After") or hdrs.get("retry-after")
            self.sleep(min(float(ra), 20.0) if ra and ra.replace(".", "").isdigit() else 2 ** attempt)
        status, text = last
        code = {0: "network", 401: "auth", 403: "auth", 429: "rate_limited"}.get(status, f"http_{status}")
        if status == 400 and error_cls is ProviderError:
            code = "bad_request"
        raise error_cls(f"{status}: {text}", code=code, retryable=status in (0, 429, 500, 502, 503, 504),
                        status=status)

    def get(self, url, **kw):
        return self.request("GET", url, **kw)

    def post_json(self, url, payload, headers=None, **kw):
        h = {"Content-Type": "application/json", **(headers or {})}
        return self.request("POST", url, headers=h, body=json.dumps(payload).encode(), **kw)


class DiskCache:
    """24h response cache: saves free-tier API quota and makes repeat questions instant."""

    def __init__(self, directory: Path, ttl_hours: float):
        self.dir, self.ttl = Path(directory), ttl_hours * 3600
        self.dir.mkdir(parents=True, exist_ok=True)

    def _p(self, key):
        return self.dir / (hashlib.sha256(key.encode()).hexdigest()[:24] + ".json")

    def get(self, key):
        p = self._p(key)
        if p.exists() and time.time() - p.stat().st_mtime < self.ttl:
            try:
                return json.loads(p.read_text())
            except ValueError:
                return None
        return None

    def put(self, key, value):
        tmp = self._p(key).with_suffix(".tmp")
        tmp.write_text(json.dumps(value))
        tmp.replace(self._p(key))
