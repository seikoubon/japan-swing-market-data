import os
import time
from urllib.parse import urlparse

import httpx
from .lake import digest, now


class APIError(RuntimeError):
    """Sanitized error: never includes API key, body, or signed URL."""


class Client:
    BASE = "https://api.jquants.com/v2"

    def __init__(self, key=None, transport=None, interval=1.05, sleep=time.sleep):
        self.key = key if key is not None else os.environ.get("JQUANTS_API_KEY", "")
        if not self.key:
            raise APIError("JQUANTS_API_KEY is not configured")
        self.http = httpx.Client(timeout=90, transport=transport)
        # Separate client without x-api-key for presigned download URLs.
        self.download_http = httpx.Client(timeout=180, follow_redirects=False, transport=transport)
        self.interval, self.sleep, self.last = interval, sleep, 0.0
        self.traffic = dict(bulk_files=0, bulk_bytes=0, api_responses=0, api_bytes=0,
                            error_bytes=0, attempts=0, fetch_s=0.0, wait_s=0.0)

    def _pause(self, seconds):
        start = time.monotonic()
        self.sleep(seconds)
        self.traffic["wait_s"] += time.monotonic() - start

    def _request(self, http, url, **kwargs):
        # Count bodies only. No endpoint, signed URL, parameters or credentials.
        start = time.monotonic()
        t = self.traffic
        t["attempts"] += 1
        try:
            response = http.get(url, **kwargs)
            size = response.num_bytes_downloaded or len(response.content)
            if response.status_code != 200:
                t["error_bytes"] += size
            elif http is self.download_http:
                t["bulk_files"] += 1
                t["bulk_bytes"] += size
            else:
                t["api_responses"] += 1
                t["api_bytes"] += size
            return response
        finally:
            t["fetch_s"] += time.monotonic() - start

    def close(self):
        self.http.close()
        self.download_http.close()

    def get(self, endpoint, params=None):
        if not endpoint.startswith("/") or endpoint.startswith("//") or "?" in endpoint:
            raise ValueError("Invalid endpoint")
        for attempt in range(5):
            self._pause(max(0, self.interval - (time.monotonic() - self.last)))
            self.last = time.monotonic()
            try:
                r = self._request(self.http, self.BASE + endpoint, params=params, headers={"x-api-key": self.key})
            except httpx.TransportError:
                if attempt == 4:
                    raise APIError(f"Transport error at {endpoint}") from None
                self._pause(2**attempt)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                if attempt == 4:
                    raise APIError(f"HTTP {r.status_code} at {endpoint}; retries exhausted")
                # J-Quants 429 has no Retry-After; allow full sliding window to pass.
                self._pause(65 if r.status_code == 429 else 2**attempt)
                continue
            if r.status_code != 200:
                raise APIError(f"HTTP {r.status_code} at {endpoint}")
            self.received_at, self.body_sha256 = now(), digest(r.content)
            try:
                body = r.json()
            except ValueError:
                raise APIError(f"Invalid JSON at {endpoint}") from None
            if not isinstance(body, dict):
                raise APIError(f"Unexpected response at {endpoint}")
            return body
        raise APIError("Unreachable retry state")

    def pages(self, endpoint, params=None):
        query, seen = dict(params or {}), set()
        while True:
            body = self.get(endpoint, query)
            if not isinstance(body.get("data"), list):
                raise APIError(f"Missing data array at {endpoint}")
            yield body
            token = body.get("pagination_key")
            if not token:
                break
            if token in seen:
                raise APIError(f"Repeated pagination token at {endpoint}")
            seen.add(token)
            query["pagination_key"] = token

    def download(self, key):
        for attempt in range(5):
            body = self.get("/bulk/get", {"key": key})
            url = body.get("url")
            if not isinstance(url, str) or urlparse(url).scheme != "https":
                raise APIError("Invalid bulk download URL")
            try:
                r = self._request(self.download_http, url)
                if r.status_code == 200:
                    return r.content
                if r.status_code not in {403, 429} and r.status_code < 500:
                    raise APIError(f"Bulk download HTTP {r.status_code}")
            except httpx.TransportError:
                pass
            if attempt == 4:
                raise APIError("Bulk download failed after retries") from None
            self._pause(2**attempt)
        raise APIError("Unreachable bulk retry state")
