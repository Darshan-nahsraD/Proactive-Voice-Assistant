"""Primary Google Calendar. Run python -m src.tools.calendar once to authorize."""
import asyncio
import json
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path

import httpx

BASE = "https://www.googleapis.com/calendar/v3"
EVENTS = "/calendars/primary/events"
SCOPES = ["https://www.googleapis.com/auth/calendar.events.owned",
          "https://www.googleapis.com/auth/calendar.freebusy"]
AUTH_HINT = "Set up Google Calendar with python -m src.tools.calendar."
EVENT_ID = r"^[a-zA-Z0-9_-]{1,1024}$"


def _token_path() -> Path:
    return Path(os.getenv("GOOGLE_CALENDAR_TOKEN") or "credentials/google-token.json").expanduser()


def _save(credentials):
    token = _token_path()
    token.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=token.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(credentials.to_json())
            f.flush()
            temp.replace(token)  # Atomic replacement, mode 0600.
        finally:
            temp.unlink(missing_ok=True)


def _access_token() -> str:
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    try:
        credentials = Credentials.from_authorized_user_file(str(_token_path()), SCOPES)
        if not credentials.valid:
            credentials.refresh(Request())
            _save(credentials)
        return credentials.token
    except Exception:
        raise RuntimeError(AUTH_HINT) from None


def _date(value: str) -> datetime:
    try:
        date = datetime.fromisoformat(value)
        if date.tzinfo is None or "T" not in value:
            raise ValueError()
        return date
    except (TypeError, ValueError):
        raise ValueError("Specify the date and time with a UTC offset, e.g. 2026-12-27T15:00:00+05:30.") from None


def _range(start: str, end: str) -> dict:
    first, last = _date(start), _date(end)
    if last <= first:
        raise ValueError("End must be after start.")
    return {"timeMin": first.isoformat(), "timeMax": last.isoformat()}


def describe(event: dict) -> str:
    """Name an event for people. IDs and JSON are for the model only."""
    text = str(event.get("title") or "(untitled)")
    if event.get("start"):
        text += f", from {event['start']}" if event.get("end") else f", at {event['start']}"
    return text + (f" to {event['end']}" if event.get("start") and event.get("end") else "")


def _payload(title=None, start=None, end=None) -> dict:
    data = {}
    if title is not None:
        if not title.strip():
            raise ValueError("What should the event be called?")
        data["summary"] = title.strip()
    if start is not None or end is not None:
        if not start or not end:
            raise ValueError("Please provide both a start and an end time.")
        times = _range(start, end)
        data["start"] = {"dateTime": times["timeMin"]}
        data["end"] = {"dateTime": times["timeMax"]}
    if not data:
        raise ValueError("Please specify the new title or both start and end times.")
    return data


class Calendar:
    def __init__(self):
        self.versions: dict[str, str] = {}

    async def _request(self, method, path, *, etag=None, **kwargs):
        token = await asyncio.to_thread(_access_token)
        headers = {"Authorization": f"Bearer {token}"}
        if etag:
            headers["If-Match"] = etag
        try:
            async with httpx.AsyncClient(timeout=8) as client:
                response = await client.request(method, BASE + path, headers=headers, **kwargs)
            if response.status_code in (401, 403):
                raise RuntimeError("Google Calendar denied access. " + AUTH_HINT)
            if response.status_code in (404, 410, 412):
                raise RuntimeError("Event is missing or changed. List events again.")
            if method == "DELETE" and response.status_code == 204:
                return None
            if response.status_code in (200, 201):
                result = response.json()
                if isinstance(result, dict):
                    return result
        except (ValueError, httpx.HTTPError):
            pass
        raise RuntimeError("Google Calendar did not confirm the request. Check Calendar before retrying.")

    def _event(self, item):
        def when(key):
            value = item.get(key, {})
            return value.get("dateTime", value.get("date"))
        event_id = item.get("id", "")
        if not re.fullmatch(EVENT_ID, event_id) or item.get("status") == "cancelled":
            raise RuntimeError("Google Calendar did not return an active event. Check Calendar.")
        if item.get("etag"):
            self.versions[event_id] = item["etag"]
        return {"event_id": event_id, "title": item.get("summary", "(untitled)")[:160],
                "start": when("start"), "end": when("end")}

    def _version(self, event_id):
        if not re.fullmatch(EVENT_ID, event_id) or event_id not in self.versions:
            raise ValueError("List events first, then use the exact returned event ID.")
        return self.versions[event_id]

    async def list_events(self, start=None, end=None):
        start = start if start is not None else datetime.now().astimezone().isoformat()
        params = _range(start, end) if end is not None else {"timeMin": _date(start).isoformat()}
        params.update(singleEvents="true", orderBy="startTime", maxResults=10,
                      fields="items(id,etag,summary,start,end,status),nextPageToken")
        result = await self._request("GET", EVENTS, params=params)
        self.versions.clear()
        events = [self._event(item) for item in result.get("items", [])]
        return json.dumps({"events": events, "more": bool(result.get("nextPageToken"))})

    async def availability(self, start, end):
        request = {**_range(start, end), "items": [{"id": "primary"}]}
        result = await self._request("POST", "/freeBusy", json=request)
        calendar = result.get("calendars", {}).get("primary", {})
        if calendar.get("errors") or not isinstance(calendar.get("busy"), list):
            raise RuntimeError("Calendar could not determine availability.")
        return "Available." if not calendar["busy"] else "Busy: " + json.dumps(calendar["busy"][:10])

    async def create(self, title, start, end):
        event = await self._request("POST", EVENTS, json=_payload(title, start, end))
        return f"Created {describe(self._event(event))}."

    async def update(self, event_id, title=None, start=None, end=None):
        etag = self._version(event_id)
        event = await self._request("PATCH", EVENTS + "/" + event_id, etag=etag,
                                    json=_payload(title, start, end))
        if event.get("id") != event_id:
            raise RuntimeError("Update not confirmed. Check Calendar.")
        self.versions.pop(event_id, None)
        return f"Updated {describe(self._event(event))}."

    async def cancel(self, event_id):
        etag = self._version(event_id)
        result = await self._request("DELETE", EVENTS + "/" + event_id, etag=etag)
        if result is not None:
            raise RuntimeError("Cancellation not confirmed. Check Calendar.")
        self.versions.pop(event_id, None)
        return "Google Calendar confirmed cancellation."


def authorize():
    from dotenv import load_dotenv
    from google_auth_oauthlib.flow import InstalledAppFlow

    load_dotenv()
    client = Path(os.getenv("GOOGLE_CALENDAR_CREDENTIALS") or "credentials/google-client.json").expanduser()
    if not client.is_file():
        raise SystemExit(f"Save your Google Desktop OAuth client JSON at {client}.")
    if client.resolve() == _token_path().resolve():
        raise SystemExit("OAuth token and client files must be different.")
    try:
        flow = InstalledAppFlow.from_client_secrets_file(str(client), SCOPES)
        credentials = flow.run_local_server(host="127.0.0.1", port=0, timeout_seconds=180,
                                            authorization_prompt_message="Open the Google consent page in your browser.",
                                            prompt="consent", access_type="offline")
        _save(credentials)
    except Exception:
        raise SystemExit("Calendar setup failed. Check the desktop client and consent settings.") from None
    print("Google Calendar authorized.")


if __name__ == "__main__":
    authorize()
