"""Private stdio server. No listening sockets or shell tools."""
import os
from datetime import datetime
from zoneinfo import ZoneInfo, available_timezones

import httpx
from mcp.server.fastmcp import FastMCP

server = FastMCP("personal-tools", log_level="ERROR")


INDIA = {"india", "delhi", "new delhi", "mumbai", "bengaluru", "bangalore", "chennai", "hyderabad", "pune", "ist"}


def _zone(name: str) -> ZoneInfo:
    """Accept a city, since small models often send "New Delhi" instead of Asia/Kolkata."""
    try:
        return ZoneInfo(name)
    except (KeyError, ValueError, OSError):
        city = name.split("/")[-1].split(",")[0].replace("_", " ").strip().casefold()
        if city in INDIA:
            return ZoneInfo("Asia/Kolkata")
        for zone in sorted(available_timezones()):
            if zone.split("/")[-1].replace("_", " ").casefold() == city:
                return ZoneInfo(zone)
        raise ValueError("Unknown city or timezone") from None


@server.tool()
def local_time(timezone: str = "") -> str:
    """Current date and time on this Mac, or in a supplied IANA timezone."""
    now = datetime.now(_zone(timezone)) if timezone else datetime.now().astimezone()
    return now.strftime("%A, %d %B %Y at %I:%M %p %Z")


if os.getenv("BRAVE_API_KEY"):
    @server.tool()
    async def brave_search(query: str) -> str:
        """Search the web using Brave. Return three titles and snippets."""
        async with httpx.AsyncClient(timeout=9) as client:
            res = await client.get("https://api.search.brave.com/res/v1/web/search",
                                   params={"q": query[:300], "count": 3},
                                   headers={"X-Subscription-Token": os.environ["BRAVE_API_KEY"]})
            res.raise_for_status()
            hits = res.json().get("web", {}).get("results", [])
            return "\n".join(f"{h['title']}: {h.get('description', '')} {h['url']}" for h in hits[:3]) or "No results."


if os.getenv("WOLFRAM_APP_ID"):
    @server.tool()
    async def wolfram_alpha(query: str) -> str:
        """Ask Wolfram Alpha for a short factual or computational answer."""
        async with httpx.AsyncClient(timeout=9) as client:
            res = await client.get("https://api.wolframalpha.com/v1/result",
                                   params={"i": query[:300], "appid": os.environ["WOLFRAM_APP_ID"]})
            if res.status_code == 501:
                return "No short answer available."
            if res.status_code != 200:
                raise ValueError("Wolfram service unavailable")
            return res.text[:900]


if os.getenv("SLACK_BOT_TOKEN") and os.getenv("SLACK_CHANNEL_ID"):
    @server.tool()
    async def slack_history() -> str:
        """Read the last five Slack messages in the one locally configured channel."""
        async with httpx.AsyncClient(timeout=9) as client:
            res = await client.get("https://slack.com/api/conversations.history",
                                   params={"channel": os.environ["SLACK_CHANNEL_ID"], "limit": 5},
                                   headers={"Authorization": f"Bearer {os.environ['SLACK_BOT_TOKEN']}"})
            res.raise_for_status()
            data = res.json()
            if not data.get("ok"):
                raise ValueError("Slack denied access")
            return "\n".join(m.get("text", "")[:300] for m in data["messages"])


if __name__ == "__main__":
    server.run(transport="stdio")
