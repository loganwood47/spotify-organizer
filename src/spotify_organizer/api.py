"""Small Spotify Web API client with paging and rate-limit handling."""

import time
from collections.abc import Iterator

import httpx

from spotify_organizer.auth import access_token

BASE_URL = "https://api.spotify.com/v1"
MAX_RETRIES = 5


class Spotify:
    def __init__(self) -> None:
        self._http = httpx.Client(base_url=BASE_URL, timeout=30)

    def get(self, path: str, params: dict | None = None) -> dict:
        return self._request("GET", path, params=params)

    def post(self, path: str, body: dict) -> dict:
        return self._request("POST", path, json=body)

    def _request(self, method: str, path: str, **kwargs) -> dict:
        for attempt in range(MAX_RETRIES):
            response = self._http.request(
                method, path, headers={"Authorization": f"Bearer {access_token()}"}, **kwargs
            )
            if response.status_code == 429:  # Not processed, so a retry is safe for every method.
                wait = int(response.headers.get("Retry-After", "5"))
                print(f"Rate limited. Waiting {wait}s.")
                time.sleep(wait)
                continue
            # A POST that failed with 5xx may still have been applied. Do not retry it.
            if method == "GET" and response.status_code >= 500 and attempt < MAX_RETRIES - 1:
                time.sleep(2**attempt)
                continue
            response.raise_for_status()
            return response.json()
        raise RuntimeError(f"{method} {path} failed after {MAX_RETRIES} attempts")

    def paginate(self, path: str, limit: int = 50) -> Iterator[dict]:
        """Yield each item of a paged endpoint, following `next` links."""
        page = self.get(path, {"limit": limit})
        while True:
            yield from page["items"]
            if not page.get("next"):
                return
            page = self.get(page["next"].removeprefix(BASE_URL))
