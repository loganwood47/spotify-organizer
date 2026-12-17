"""Spotify OAuth: Authorization Code with PKCE, and a local token cache."""

import base64
import hashlib
import json
import os
import secrets
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import httpx

AUTHORIZE_URL = "https://accounts.spotify.com/authorize"
TOKEN_URL = "https://accounts.spotify.com/api/token"
REDIRECT_URI = "http://127.0.0.1:8888/callback"
SCOPES = "user-library-read playlist-read-private playlist-modify-private"
TOKEN_PATH = Path(".cache.nosync/token.json")


class AuthError(RuntimeError):
    pass


def client_id() -> str:
    value = os.environ.get("CLIENT_ID")
    if not value:
        raise AuthError("CLIENT_ID is not set. Put it in .env.")
    return value


def _pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode()).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    return verifier, challenge


def _wait_for_code(expected_state: str) -> str:
    """Serve one request on the redirect URI and return the authorization code."""
    result: dict[str, str] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            result.update({k: v[0] for k, v in query.items()})
            ok = "code" in result and result.get("state") == expected_state
            self.send_response(200 if ok else 400)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            message = "Login complete. You can close this tab." if ok else "Login failed."
            self.wfile.write(message.encode())

        def log_message(self, *args: object) -> None:
            pass

    parsed = urllib.parse.urlparse(REDIRECT_URI)
    with HTTPServer((parsed.hostname, parsed.port), Handler) as server:
        server.handle_request()

    if result.get("state") != expected_state:
        raise AuthError("OAuth state does not match. Try the login again.")
    if "code" not in result:
        raise AuthError(f"Spotify refused authorization: {result.get('error', 'unknown')}")
    return result["code"]


def _save(token: dict) -> dict:
    token["expires_at"] = time.time() + token["expires_in"] - 60
    TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    TOKEN_PATH.write_text(json.dumps(token))
    TOKEN_PATH.chmod(0o600)
    return token


def login() -> dict:
    verifier, challenge = _pkce_pair()
    state = secrets.token_urlsafe(16)
    params = {
        "client_id": client_id(),
        "response_type": "code",
        "redirect_uri": REDIRECT_URI,
        "scope": SCOPES,
        "state": state,
        "code_challenge_method": "S256",
        "code_challenge": challenge,
    }
    url = f"{AUTHORIZE_URL}?{urllib.parse.urlencode(params)}"
    print(f"Opening browser for Spotify login. If it does not open, go to:\n{url}")
    webbrowser.open(url)
    code = _wait_for_code(state)
    response = httpx.post(
        TOKEN_URL,
        data={
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": REDIRECT_URI,
            "client_id": client_id(),
            "code_verifier": verifier,
        },
    )
    response.raise_for_status()
    return _save(response.json())


def _refresh(token: dict) -> dict | None:
    response = httpx.post(
        TOKEN_URL,
        data={
            "grant_type": "refresh_token",
            "refresh_token": token["refresh_token"],
            "client_id": client_id(),
        },
    )
    if response.status_code == 400:
        # Refresh tokens expire 6 months after login (invalid_grant).
        return None
    response.raise_for_status()
    new = response.json()
    new.setdefault("refresh_token", token["refresh_token"])
    return _save(new)


def access_token() -> str:
    """Return a valid access token. Refresh it, or log in again, when necessary."""
    token = json.loads(TOKEN_PATH.read_text()) if TOKEN_PATH.exists() else None
    if token and set(SCOPES.split()) - set(token.get("scope", "").split()):
        token = None  # Scopes changed since the last login.
    if token and time.time() >= token["expires_at"]:
        token = _refresh(token)
    if token is None:
        token = login()
    return token["access_token"]
