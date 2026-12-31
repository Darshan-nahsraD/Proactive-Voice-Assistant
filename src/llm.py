"""Local streaming transport. Only complete tool calls reach the dispatcher."""
import json
import os
import re
import time

import httpx


class Ollama:
    def __init__(self, config):
        self.cfg = config.get("ollama", {})
        self.last_ms = 0
        self.first_ms = 0

    async def chat(self, messages, tools=(), *, structured=False):
        payload = {
            "model": self.cfg.get("model", "qwen3:1.7b"), "think": False,
            "stream": True, "messages": messages, "keep_alive": "10m",
            "options": {"num_ctx": min(4096, int(self.cfg.get("context", 3072))),
                        "temperature": 0, "num_predict": self.cfg.get("max_tokens", 160)},
        }
        if tools and structured:
            choices = [
                {"type": "object", "required": ["name", "arguments"],
                 "properties": {"name": {"type": "string", "const": tool.name},
                                "arguments": {**tool.parameters, "additionalProperties": False}},
                 "additionalProperties": False}
                for tool in tools
            ]
            payload["format"] = choices[0] if len(choices) == 1 else {"oneOf": choices}
            instructions = ("Translate the user's last request to one JSON function call. "
                            "The fields are name and arguments. Never calculate the answer yourself. "
                            "Use sqrt(x) for square roots, * for products and ** for powers. "
                            "A list of upcoming events takes empty arguments by default. "
                            "Omit unknown optional fields. Valid functions: "
                            + json.dumps([t.schema()["function"] for t in tools]))
            payload["messages"] = [{"role": "system", "content": instructions + "\n" + messages[0]["content"]},
                                   *messages[1:]]
        elif tools:
            payload["tools"] = [tool.schema() for tool in tools]
        start = time.monotonic()
        chunks, calls = [], []
        finished = False
        async with httpx.AsyncClient(base_url="http://127.0.0.1:11434", trust_env=False,
                                     timeout=self.cfg.get("timeout", 55)) as client:
            async with client.stream("POST", "/api/chat", json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    part = json.loads(line)
                    if not isinstance(part, dict) or "error" in part:
                        raise ValueError("Ollama generation failed")
                    msg = part.get("message", {})
                    if not chunks and not calls:
                        self.first_ms = round((time.monotonic() - start) * 1000)
                    if msg.get("content"):
                        chunks.append(msg["content"])
                    calls.extend(msg.get("tool_calls", []))
                    if part.get("done"):
                        finished = True
                        break
        self.last_ms = round(1000 * (time.monotonic() - start))
        if not finished:
            raise ValueError("Incomplete response")
        answer = re.sub(r"<think>.*?</think>", "", "".join(chunks), flags=re.S).strip()
        if structured and tools:
            if calls:
                raise ValueError("Unexpected native call in JSON mode")
            return {"role": "assistant", "content": "", "tool_calls": [{"function": json.loads(answer)}]}
        if not answer and not calls:
            raise ValueError("Empty response")
        return {"role": "assistant", "content": answer, **({"tool_calls": calls} if calls else {})}


async def cloud_answer(prompt):
    """Only an explicitly confirmed single prompt goes to Groq. No memory or tools."""
    async with httpx.AsyncClient(timeout=20) as client:
        res = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": "Bearer " + os.environ["GROQ_API_KEY"]},
            json={"model": os.environ["GROQ_MODEL"],
                  "messages": [{"role": "user", "content": prompt}], "max_tokens": 150})
        res.raise_for_status()
        return res.json()["choices"][0]["message"]["content"]
