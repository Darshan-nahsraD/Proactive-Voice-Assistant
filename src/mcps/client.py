"""Discover a restricted local MCP server using the official Python SDK."""
import asyncio
import os
import sys
from contextlib import asynccontextmanager

from src.registry import Tool

KEYS = {"brave_search": ("BRAVE_API_KEY",), "wolfram_alpha": ("WOLFRAM_APP_ID",),
        "slack_history": ("SLACK_BOT_TOKEN", "SLACK_CHANNEL_ID")}


def _adapt(spec, session, timeout):
    async def invoke(**args):
        async with asyncio.timeout(timeout):
            result = await session.call_tool(spec.name, arguments=args)
        if result.isError:
            raise RuntimeError("MCP request failed")
        return "\n".join(c.text for c in result.content if c.type == "text")[:1600]
    return Tool(spec.name, spec.description or spec.name, spec.inputSchema, invoke,
                external=spec.name != "local_time")


@asynccontextmanager
async def connect(config):
    opts = config.get("mcp", {})
    allowed = set(opts.get("allow", []))
    if not opts.get("enabled") or not allowed:
        yield []
        return
    timeout = float(opts.get("timeout", 15))
    ready = asyncio.get_running_loop().create_future()
    stop = asyncio.Event()

    async def serve():
        # Keep the SDK's anyio cancel scopes and their teardown on a single task.
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
            env = {k: os.environ[k] for name in allowed for k in KEYS.get(name, ()) if os.getenv(k)}
            params = StdioServerParameters(command=sys.executable, args=["-m", "src.mcps.server"], env=env)
            with open(os.devnull, "w") as err:
                async with stdio_client(params, errlog=err) as streams, ClientSession(*streams) as session:
                    async with asyncio.timeout(timeout):
                        await session.initialize()
                        specs = (await session.list_tools()).tools
                    ready.set_result([_adapt(s, session, timeout) for s in specs if s.name in allowed])
                    await stop.wait()
        except Exception as exc:
            print(f"[MCP unavailable: {type(exc).__name__}]")
        finally:
            if not ready.done():
                ready.set_result([])

    task = asyncio.create_task(serve())
    try:
        yield await ready
    finally:
        stop.set()
        try:
            async with asyncio.timeout(5):
                await task
        except TimeoutError:
            task.cancel()
