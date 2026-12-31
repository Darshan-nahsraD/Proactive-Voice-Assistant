"""Deterministic tool tests. External services and OAuth are never contacted."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
import jsonschema

from src.tools import builtins
from src.tools.calculator import calculator
from src.tools.calendar import Calendar, _save
from src.tools.weather import weather

START = "2026-12-27T09:00:00+05:30"
END = "2026-12-27T10:00:00+05:30"


def mock_http(handler):
    client = httpx.AsyncClient
    transport = httpx.MockTransport(handler)
    return patch("httpx.AsyncClient", side_effect=lambda **kw: client(transport=transport, **kw))


class ToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_math(self):
        self.assertEqual(await calculator("2^3 + 6 / 3"), "10")
        self.assertEqual(await calculator("sin(pi/2)+sqrt(81)+log(8, 2)"), "13")
        for expression, value in [("15% of 200", "30"), ("200 * 15%", "30"), ("1,250 * 4", "5000"),
                                  ("10 % 3", "1"), ("log(8,2)", "3")]:
            self.assertEqual(await calculator(expression), value)

    async def test_math_rejects_code_and_bounds_resources(self):
        for value in ("__import__('os')", "pi.real", "(1).__class__", "True", "sqrt(-1)",
                      "1/0", "10**10**10", "1e900", "sin(*[])", "1+" * 500 + "1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                await calculator(value)

    def test_schemas_and_permissions(self):
        tools = {t.name: t for t in builtins({})}
        for name, tool in tools.items():
            self.assertEqual(tool.external, name != "calculator")
            self.assertEqual(tool.confirm, name in {"calendar_create", "calendar_cancel", "calendar_update"})
            jsonschema.Draft202012Validator.check_schema(tool.parameters)
        for name, args in [("calculator", {}), ("calendar_update", {"event_id": "x", "start": START}),
                           ("calendar_cancel", {"event_id": "../other"}),
                           ("weather", {"location": "London", "url": "http://bad"})]:
            with self.assertRaises(jsonschema.ValidationError):
                jsonschema.validate(args, tools[name].parameters)

    async def test_weather(self):
        def respond(request):
            if request.url.host == "geocoding-api.open-meteo.com":
                self.assertEqual(request.url.params["name"], "Delhi")
                return httpx.Response(200, json={"results": [
                    {"name": "Delhi", "country": "US", "latitude": 28.7, "longitude": -75},
                    {"name": "Delhi", "country": "India", "latitude": 28.7, "longitude": 77.1}]})
            self.assertEqual(request.url.host, "api.open-meteo.com")
            self.assertEqual(request.url.params["latitude"], "28.7")
            return httpx.Response(200, json={"current": {"temperature_2m": 22, "precipitation": 0,
                                  "relative_humidity_2m": 50, "wind_speed_10m": 5}})
        with mock_http(respond):
            self.assertIn("Delhi, India currently has 22 °C", await weather("Delhi, India"))
            self.assertIn("Delhi, US currently", await weather("Delhi, USA"))
            seen, delivered = [], respond

            def flaky(request):
                seen.append(request.url.host)
                if len(seen) % 2:
                    raise httpx.ConnectTimeout("dropped")
                return delivered(request)
        with mock_http(flaky), patch("asyncio.sleep"):
            self.assertIn("22 °C", await weather("Delhi, India"))
            self.assertEqual(len(seen), 4)
        with mock_http(lambda _: httpx.Response(500)), patch("asyncio.sleep"):
            with self.assertRaises(RuntimeError):
                await weather("Delhi")

        def offline(request):
            raise httpx.ConnectError("offline")
        with mock_http(offline), patch("asyncio.sleep"), patch("builtins.print"):
            with self.assertRaisesRegex(RuntimeError, "internet connection"):
                await weather("Delhi")

    async def test_bad_dates_no_credentials_needed(self):
        c = Calendar()
        with self.assertRaises(ValueError):
            await c.create("Call", END, START)
        with self.assertRaises(ValueError):
            await c.availability("2026-12-27T09:00:00", END)
        with self.assertRaises(ValueError):
            await c.cancel("unlisted")

    @patch("src.tools.calendar._access_token", return_value="test")
    async def test_calendar_workflow(self, _):
        event = {"id": "abc123", "etag": '"e1"', "summary": "Call", "start": {"dateTime": START},
                 "end": {"dateTime": END}}

        def respond(request):
            self.assertEqual(request.headers["authorization"], "Bearer test")
            if request.url.path.endswith("/freeBusy"):
                return httpx.Response(200, json={"calendars": {"primary": {"busy": []}}})
            if request.method == "GET":
                return httpx.Response(200, json={"items": [event]})
            if request.method == "POST":
                self.assertEqual(json.loads(request.content)["start"], event["start"])
                return httpx.Response(200, json=event)
            self.assertEqual(request.headers["if-match"], event["etag"])
            if request.method == "PATCH":
                event.update(json.loads(request.content), etag='"e2"')
                return httpx.Response(200, json=event)
            self.assertEqual(request.method, "DELETE")
            return httpx.Response(204)

        c = Calendar()
        with mock_http(respond):
            self.assertEqual(await c.create("Call", START, END), f"Created Call, from {START} to {END}.")
            self.assertIn("Call", await c.list_events())
            self.assertEqual("Available.", await c.availability(START, END))
            self.assertIn("New", await c.update("abc123", title="New", start=START, end=END))
            self.assertIn("confirmed", await c.cancel("abc123"))
            with self.assertRaises(ValueError):
                await c.cancel("abc123")

    @patch("src.tools.calendar._access_token", return_value="test")
    async def test_calendar_no_false_success(self, _):
        c = Calendar()
        for status in (200, 401, 412, 500):
            with mock_http(lambda request: httpx.Response(status, json={})):
                with self.assertRaises(RuntimeError):
                    await c.create("Call", START, END)
                with self.assertRaises(RuntimeError):
                    await c.availability(START, END)

    def test_token_permissions(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "token"
            with patch.dict(os.environ, {"GOOGLE_CALENDAR_TOKEN": str(path)}):
                credentials = Mock()
                credentials.to_json.return_value = "{}"
                _save(credentials)
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
