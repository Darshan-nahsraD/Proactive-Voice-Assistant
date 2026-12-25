"""Explicit capability boundary shared by native and MCP tools."""
import asyncio
import json
import re
from dataclasses import dataclass
from typing import Awaitable, Callable

from jsonschema import Draft202012Validator, FormatChecker


class InvalidCall(ValueError):
    pass


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    run: Callable[..., Awaitable[str]]
    confirm: bool = False
    external: bool = False

    def schema(self):
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": self.parameters,
        }}


class Registry:
    def __init__(self, tools):
        self.tools = {}
        self.validators = {}
        for tool in tools:
            if tool.name in self.tools or not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", tool.name):
                raise ValueError("Invalid or duplicate tool name")
            schema = {**tool.parameters, "additionalProperties": False}
            Draft202012Validator.check_schema(schema)
            self.validators[tool.name] = Draft202012Validator(schema, format_checker=FormatChecker())
            self.tools[tool.name] = tool

    def parse(self, call):
        try:
            fn = call["function"]
            name = fn["name"]
            args = fn.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(args, dict) or not isinstance(name, str) or name not in self.tools:
                raise InvalidCall("Unknown tool or invalid arguments")
            if len(json.dumps(args, allow_nan=False)) > 1800:
                raise InvalidCall("Arguments too long")
        except (KeyError, TypeError, ValueError, AttributeError, RecursionError) as exc:
            raise InvalidCall("Malformed or unknown tool call") from exc
        error = next(self.validators[name].iter_errors(args), None)
        if error:
            raise InvalidCall(f"Check {name} arguments ({error.validator})")
        return self.tools[name], args

    async def execute(self, tool, args, authorized=False):
        # Revalidate at the point of execution, including after a pending confirmation.
        registered, args = self.parse({"function": {"name": tool.name, "arguments": args}})
        if registered is not tool or ((tool.confirm or tool.external) and not authorized):
            raise PermissionError("Explicit confirmation required")
        async with asyncio.timeout(25):
            result = await registered.run(**args)
        return str(result)[:2000]
