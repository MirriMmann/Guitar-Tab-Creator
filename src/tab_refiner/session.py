"""Owner-only launch state and short-lived browser pairing."""

import json
import os
import re
import secrets
import threading
import time
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile

from .runtime import data_key

TICKET_TTL = 120
LOCAL_ORIGIN = re.compile(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})")
SECRET = re.compile(r"[A-Za-z0-9_-]{43}")


def matches_secret(candidate, secret):
    return candidate.isascii() and secrets.compare_digest(candidate, secret)


class BrowserSession:
    def __init__(self):
        self.secret = secrets.token_urlsafe(32)
        self._tickets = {}
        self._lock = threading.Lock()

    def issue(self):
        ticket = secrets.token_urlsafe(32)
        now = time.monotonic()
        with self._lock:
            self._tickets = {key: expiry for key, expiry in self._tickets.items() if expiry > now}
            if len(self._tickets) >= 16:
                self._tickets.pop(next(iter(self._tickets)))
            self._tickets[ticket] = now + TICKET_TTL
        return ticket

    def redeem(self, ticket):
        if not SECRET.fullmatch(ticket):
            return False
        with self._lock:
            return self._tickets.pop(ticket, 0) > time.monotonic()


def session_path(data_root):
    if os.name == "nt":
        directory = Path(os.environ["LOCALAPPDATA"]) / "GuitarTabRefiner" / "sessions"
    else:
        directory = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state"))
        directory = directory / "guitar-tab-refiner" / "sessions"
    return directory / (data_key(data_root) + ".json")


def publish_session(data_root, origin, token):
    path = session_path(data_root)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            json.dump({"data_key": data_key(data_root), "url": origin, "token": token}, file)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_session(data_root):
    try:
        saved = json.loads(session_path(data_root).read_text(encoding="utf8"))
        address = LOCAL_ORIGIN.fullmatch(saved["url"])
        if (
            address
            and int(address[1]) <= 65535
            and saved["data_key"] == data_key(data_root)
            and isinstance(saved["token"], str)
            and saved["token"].isascii()
            and saved["token"]
        ):
            return saved
    except (KeyError, OSError, TypeError, ValueError):
        pass
    return None


def clear_session(data_root, origin, token):
    saved = read_session(data_root)
    if saved and saved["url"] == origin and matches_secret(saved["token"], token):
        session_path(data_root).unlink(missing_ok=True)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def request_ticket(origin, token):
    address = LOCAL_ORIGIN.fullmatch(origin)
    if not address or int(address[1]) > 65535:
        raise ValueError("Неверный локальный адрес приложения")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    request = urllib.request.Request(
        origin + "/api/v1/session-ticket",
        data=b"",
        method="POST",
        headers={"Authorization": "Bearer " + token, "Origin": origin},
    )
    with opener.open(request, timeout=3) as response:
        ticket = json.loads(response.read(1024))["ticket"]
    if not isinstance(ticket, str) or not SECRET.fullmatch(ticket):
        raise ValueError("Не удалось получить ссылку для входа")
    return ticket


def browser_url(origin, token):
    return origin + "/#session=" + request_ticket(origin, token)
