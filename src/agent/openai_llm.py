import json
import os
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from agent.llm import LLMResponse, ToolCall


class OpenAILLM:
    """Send model decisions to OpenAI while tools execute through the local MCP client."""

    def __init__(self):
        settings = dict(
            line.split("=", 1) for line in Path(".env").read_text(encoding="utf-8-sig").splitlines()
            if "=" in line and not line.lstrip().startswith("#")
        )
        self.key = settings.get("OPENAI_API_KEY", "").strip()
        if not self.key:
            raise RuntimeError("OPENAI_API_KEY is missing from .env")
        self.model = settings.get("OPENAI_MODEL", "").strip() or "gpt-6.2-sol"

    @staticmethod
    def parse_arguments(arguments):
        try:
            return json.loads(arguments)
        except ValueError:
            return arguments

    def chat(self, messages, tools, response_format=None):
        payload = {
            "model": self.model, "messages": messages,
            "max_completion_tokens": 4096, "reasoning_effort": "low",
            "store": False,
        }
        if tools:
            payload["tools"] = tools
            payload["parallel_tool_calls"] = False
        if response_format is not None:
            payload["response_format"] = {"type": "json_object"}
            payload["messages"] = list(messages) + [
                {"role": "system", "content": "Return JSON matching this schema: " + json.dumps(response_format)}
            ]
        endpoint = "chat/completions"
        if tools:
            endpoint = "responses"
            payload = {
                "model": self.model, "input": messages, "store": False,
                "max_output_tokens": 4096, "reasoning": {"effort": "low"},
                "parallel_tool_calls": False,
                "tools": [{"type": "function", **tool["function"], "strict": False} for tool in tools],
            }
        request = Request(
            f"https://api.openai.com/v1/{endpoint}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
        )
        started = time.monotonic()
        try:
            with urlopen(request, timeout=180) as response:
                result = json.load(response)
        except HTTPError as error:
            detail = json.load(error).get("error", {})
            message = str(detail.get("message", "")).replace(self.key, "[redacted]")
            raise RuntimeError(f"OpenAI HTTP {error.code}: {message[:500]}") from None
        if tools:
            output = result.get("output", [])
            usage = result.get("usage", {})
            return LLMResponse(
                content="".join(part.get("text", "") for item in output if item["type"] == "message"
                                for part in item.get("content", [])).strip(),
                tool_calls=[ToolCall(item["name"], self.parse_arguments(item["arguments"]))
                            for item in output if item["type"] == "function_call"],
                metrics={"model": result.get("model"), "finish_reason": result.get("status"),
                         "prompt_eval_count": usage.get("input_tokens"), "eval_count": usage.get("output_tokens"),
                         "wall_seconds": round(time.monotonic() - started, 3)},
            )
        choice = result["choices"][0]
        msg = choice["message"]
        calls = []
        for call in msg.get("tool_calls") or []:
            fn = call["function"]
            try:
                arguments = json.loads(fn["arguments"])
            except ValueError:
                arguments = fn["arguments"]
            calls.append(ToolCall(fn["name"], arguments))
        usage = result.get("usage", {})
        return LLMResponse(
            content=(msg.get("content") or "").strip(),
            tool_calls=calls,
            metrics={"model": result.get("model"), "finish_reason": choice.get("finish_reason"),
                     "prompt_eval_count": usage.get("prompt_tokens"), "eval_count": usage.get("completion_tokens"),
                     "wall_seconds": round(time.monotonic() - started, 3)},
        )


def make_llm(**kwargs):
    if os.environ.get("RAG_LLM_PROVIDER") == "openai":
        return OpenAILLM()
    from agent.llm import OllamaLLM
    return OllamaLLM(**kwargs)
