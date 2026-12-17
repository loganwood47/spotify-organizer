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
        for attempt in range(MAX_RETRIES):
            response = self._http.get(
                path,
                params=params,
                headers={"Authorization": f"Bearer {access_token()}"},
            )
            if response.status_code == 429:
                wait = int(response.headers.get("Retry-After", "5"))
                print(f"Rate limited. Waiting {wait}s.")
                time.sleep(wait)
                continue
            if response.status_code >= 500 and attempt < MAX_RETRIES - 1:
                time.sleep(2**attempt)
                continue
            response.raise_for_status()
            return response.json()
        raise RuntimeError(f"GET {path} failed after {MAX_RETRIES} attempts")

    def paginate(self, path: str, limit: int = 50) -> Iterator[dict]:
        """Yield each item of a paged endpoint, following `next` links."""
        page = self.get(path, {"limit": limit})
        while True:
            yield from page["items"]
            if not page.get("next"):
                return
            page = self.get(page["next"].removeprefix(BASE_URL))
