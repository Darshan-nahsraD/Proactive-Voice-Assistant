"""Policy tests use a deterministic LLM double. MCP and Pipecat run locally."""
import asyncio
import os
import tempfile
import unittest
from datetime import date, datetime, timedelta
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import numpy as np

from src.assistant import Assistant
from src.llm import Ollama
from src.mcps.client import connect
from src.pipeline import Session, transcript
from src.registry import InvalidCall, Registry
from src.tools import builtins
from src.tools.scheduling import local_slot
from src.voice import Voice


def call(name, args):
    return {"function": {"name": name, "arguments": args}}


def reply(*calls):
    return {"role": "assistant", "content": "", "tool_calls": list(calls)}


class RoutingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "facts.json"
        self.config = {"light": True, "memory_path": str(self.path)}
        self.llm = AsyncMock()
        self.agent = Assistant(self.config, llm=self.llm, report=lambda *_: None)

    async def test_independent_consent_and_clear(self):
        self.assertEqual(await self.agent.handle("Hmm, okay."), "")
        await self.agent.handle("My favourite sport is hockey.")
        self.assertFalse(self.path.exists())
        await self.agent.handle("/memory on")
        await self.agent.handle("My favourite sport is hockey.")
        self.assertIn("hockey", await self.agent.handle("/memory list"))
        await self.agent.handle("My password is example.")
        self.assertNotIn("example", self.path.read_text())
        self.llm.chat.return_value = {"content": "Hockey."}
        await self.agent.handle("What is my favourite sport?")
        self.assertIn("hockey", self.llm.chat.call_args.args[0][0]["content"])
        await self.agent.handle("/memory off")
        self.assertFalse(self.agent.history)
        await self.agent.handle("/memory clear")
        self.assertFalse(self.path.exists())

    async def test_tool_result_sent_once(self):
        self.llm.chat.side_effect = [reply(call("calculator", '{"expression":"10+3"}')),
                                     {"content": "The answer is 13."}]
        self.assertIn("13", await self.agent.handle("Calculate 10 + 3"))
        self.assertTrue(self.agent.tool_success)
        self.assertEqual(self.llm.chat.call_count, 2)
        self.assertEqual(self.llm.chat.call_args.args[0][-1]["role"], "tool")

    async def test_plain_math_guess_retries_with_schema(self):
        self.llm.chat.side_effect = [{"content": "I think it is 8."},
                                     reply(call("calculator", {"expression": "sqrt(81)"})),
                                     {"content": "The square root is 9."}]
        self.assertIn("9", await self.agent.handle("Calculate the square root of 81."))
        self.assertTrue(self.llm.chat.call_args_list[1].kwargs["structured"])
        self.assertTrue(self.agent.tool_success)

    async def test_rejects_malformed_repeats(self):
        item = call("calculator", {"expression": "1+2"})
        self.llm.chat.side_effect = [reply(item, item), reply(call("calculator", "{"))]
        self.assertIn("validate", await self.agent.handle("Calculate 1 + 2"))
        self.assertFalse(self.agent.tool_success)
        self.assertEqual(self.llm.chat.call_count, 2)

    async def test_argument_validation(self):
        reg = Registry(builtins({}))
        for item in [call("missing", {}), call("calculator", {}), None,
                     call("calculator", {"expression": 4}), call("weather", {"location": "X", "k": 1})]:
            with self.assertRaises(InvalidCall):
                reg.parse(item)
        with self.assertRaises(PermissionError):
            await reg.execute(reg.tools["weather"], {"location": "Tokyo"})

    async def test_no_execution_without_confirmation(self):
        run = AsyncMock(return_value="Google Calendar confirmed cancellation.")
        self.agent.events = '{"events":[{"event_id":"abc","title":"Planning"}]}'
        tools = self.agent.registry.tools
        tools["calendar_cancel"] = replace(tools["calendar_cancel"], run=run)
        self.llm.chat.return_value = reply(call("calendar_cancel", {"event_id": "abc"}))
        for cmd in ("cancel", "/tools"):
            result = await self.agent.handle("Cancel my meeting.")
            self.assertIn("Confirm", result)
            await self.agent.handle(cmd)
            await self.agent.handle("confirm")
            run.assert_not_awaited()
        await self.agent.handle("Cancel my meeting.")
        self.agent.pending.expires = 0
        await self.agent.handle("/confirm")
        run.assert_not_awaited()
        await self.agent.handle("Cancel my meeting.")
        self.assertIn("confirmed", await self.agent.handle("Confirm."))
        await self.agent.handle("Confirm.")
        run.assert_awaited_once_with(event_id="abc")

    async def test_missing_calendar_details(self):
        result = await self.agent.handle("Schedule a meeting tomorrow at 3 PM.")
        self.assertIn("duration", result)
        self.llm.chat.assert_not_awaited()

    async def test_relative_dates_override_model_guess(self):
        await self.agent.handle("Schedule a meeting tomorrow at 3 PM.")
        self.llm.chat.return_value = reply(call("calendar_create", {
            "title": "Project Review", "start": "2020-01-01T07:00:00Z", "end": "2020-01-01T07:30:00Z"}))
        result = await self.agent.handle("Call it Project Review for 30 minutes.")
        self.assertIn("Confirm", result)
        start = datetime.fromisoformat(self.agent.pending.args["start"])
        end = datetime.fromisoformat(self.agent.pending.args["end"])
        self.assertEqual(start.date(), date.today() + timedelta(days=1))
        self.assertEqual((start.hour, start.minute), (15, 0))
        self.assertEqual(end - start, timedelta(minutes=30))
        self.assertFalse(self.agent.tool_success)

    def test_clock_boundaries(self):
        slot = local_slot("Tomorrow at 12:15 AM for an hour.", date(2026, 12, 31))
        self.assertTrue(slot["end"].startswith("2027-01-01T01:15"))
        self.assertTrue(local_slot("Today at 12 PM for 30 min")["start"].endswith("12:00:00" + datetime.now().astimezone().isoformat()[-6:]))
        with self.assertRaises(ValueError):
            local_slot("Tomorrow at 8:73 AM for 30 minutes")

    async def test_explicit_memory_needs_opt_in(self):
        self.assertIn("off", await self.agent.handle("Remember that I like hockey."))
        self.assertFalse(self.path.exists())
        await self.agent.handle("/memory on")
        self.assertIn("Saved", await self.agent.handle("Remember that I like hockey."))
        self.llm.chat.assert_not_awaited()

    async def test_external_mcp_allowlist(self):
        config = {"mcp": {"enabled": True, "allow": ["brave_search", "wolfram_alpha"]}}
        with patch.dict(os.environ, BRAVE_API_KEY="sample", WOLFRAM_APP_ID="sample",
                        SLACK_BOT_TOKEN="sample", SLACK_CHANNEL_ID="example"):
            async with connect(config) as tools:
                self.assertEqual({t.name for t in tools}, {"brave_search", "wolfram_alpha"})
                reg = Registry(tools)
                for tool in tools:
                    with self.assertRaises(PermissionError):
                        await reg.execute(tool, {"query": "sample"})

    async def test_ollama_down_does_not_upload_anything(self):
        self.llm.chat.side_effect = httpx.ConnectError("offline")
        with patch.dict(os.environ, GROQ_API_KEY="example", GROQ_MODEL="test"), \
             patch("src.assistant.cloud_answer", new=AsyncMock(return_value="ok")) as cloud:
            answer = await self.agent.handle("Explain gravity.")
            self.assertIn("/groq", answer)
            cloud.assert_not_awaited()
            await self.agent.handle("/groq")
            cloud.assert_awaited_once_with("Explain gravity.")
            await self.agent.handle("/groq")
            self.assertEqual(cloud.await_count, 1)

    async def test_live_mcp_discovery_and_tool(self):
        async with connect({"mcp": {"enabled": True, "allow": ["local_time"]}}) as tools:
            self.assertEqual([t.name for t in tools], ["local_time"])
            self.llm.chat.side_effect = [reply(call("local_time", {"timezone": "UTC"})), {"content": "UTC"}]
            agent = Assistant(self.config, tools, self.llm, report=lambda *_: None)
            answer = await agent.handle("What time is it in UTC?")
            self.assertIn("UTC", answer)
            self.assertEqual(answer, self.llm.chat.call_args.args[0][-1]["content"])
            self.assertTrue(agent.tool_success)

    async def test_pipecat_final_audio_and_cancellation(self):
        voice = Voice({})
        voice.transcribe = lambda _: "Calculate 8 + 2."
        entered = asyncio.Event()
        seen = []

        async def handler(text):
            seen.append(text)
            if text == "slow":
                entered.set()
                await asyncio.sleep(10)
            return "reply"

        async with Session(voice, handler) as session:
            partial = transcript("partial")
            partial.finalized = False
            await session.worker.queue_frame(partial)
            first = asyncio.create_task(session.text("slow"))
            await asyncio.wait_for(entered.wait(), 3)
            first.cancel()
            await asyncio.gather(first, return_exceptions=True)
            answer = await asyncio.wait_for(session.audio(np.zeros(16000)), 3)
            self.assertEqual(answer, "reply")
            self.assertEqual(seen, ["slow", "Calculate 8 + 2."])

    async def test_transport_stream_and_errors(self):
        client = httpx.AsyncClient
        for payload, valid in [(b'{"message":{"content":"OK"},"done":true}\n', True),
                               (b'{"message":{"content":"partial"}}\n', False), (b'{broken', False)]:
            adapter = httpx.MockTransport(lambda req: httpx.Response(200, content=payload))
            with patch("httpx.AsyncClient", side_effect=lambda **kw: client(transport=adapter, **kw)):
                if valid:
                    self.assertEqual((await Ollama({}).chat([]))["content"], "OK")
                else:
                    with self.assertRaises(ValueError):
                        await Ollama({}).chat([])

    @unittest.skipUnless(os.getenv("RUN_OLLAMA_TESTS") == "1", "requires running local Qwen")
    async def test_local_qwen(self):
        agent = Assistant(self.config)
        answer = await agent.handle("Calculate 19 times 3.")
        self.assertTrue(agent.tool_success)
        self.assertEqual(agent.last_tool, "calculator")
        self.assertIn("57", answer)
