"""
The LLM side of the agent.

The agent loop only needs one thing from a model: given the conversation so far
and the available tools, return EITHER some text (a final answer) OR a request
to call tools. That is the `LLM.chat` contract below.

  OllamaLLM    - the starter project's local model (qwen3:4b by default)
  ScriptedLLM  - replays canned responses; used by the unit tests so the loop's
                 control flow (multi-step, errors, limits) is tested without a model

IMPORTANT: the LLM never runs anything. It only *asks*; agent.react_agent
executes the tool.
"""

import os
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


@dataclass
class ToolCall:
    name: str
    arguments: Any            # normally a dict; kept as-is so malformed values can be detected


@dataclass
class LLMResponse:
    content: str = ""                     # free text (reasoning, or the final answer)
    thinking: str = ""                    # model's hidden reasoning, if it exposes any
    tool_calls: list[ToolCall] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


class LLM(Protocol):
    def chat(self, messages: list[dict], tools: list[dict], response_format: Any | None = None) -> LLMResponse: ...


class OllamaLLM:
    """Local model served by Ollama (same stack as the starter's steps/04_rag.py)."""

    def __init__(
        self,
        model: str | None = None,
        think: bool | None = False,
        temperature: float = 0.1,
        num_ctx: int = 4096,
        num_gpu: int = 0,
        num_predict: int = 512,
        timeout: float = 900.0,
    ):
        self.model = model or os.environ.get("OLLAMA_MODEL", "qwen3:4b")
        self.think = think            # None = do not send the parameter (models without thinking)
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.num_gpu = num_gpu
        self.num_predict = num_predict
        self.timeout = timeout

    def chat(self, messages: list[dict], tools: list[dict],
             response_format: Any | None = None) -> LLMResponse:
        import ollama  # imported here so the tests do not need a running Ollama

        kwargs: dict[str, Any] = {
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_gpu": self.num_gpu,
                "num_predict": self.num_predict,
            }
        }
        if self.think is not None:
            kwargs["think"] = self.think
        if response_format is not None:
            kwargs["format"] = response_format
        response = ollama.Client(timeout=self.timeout).chat(
            model=self.model, messages=messages, tools=tools or None, **kwargs
        )
        msg = response.message
        calls = [ToolCall(c.function.name, dict(c.function.arguments) if c.function.arguments is not None else {})
                 for c in (msg.tool_calls or [])]
        return LLMResponse(content=(msg.content or "").strip(),
                           thinking=(getattr(msg, "thinking", None) or "").strip(),
                           tool_calls=calls,
                           metrics={key: getattr(response, key, None) for key in
                                    ("total_duration", "load_duration", "prompt_eval_count",
                                     "prompt_eval_duration", "eval_count", "eval_duration")})


class ScriptedLLM:
    """Test double: returns the given responses in order (a response may also be a callable
    taking the messages, so a test can assert on what the agent passed back to the model)."""

    def __init__(self, script: list[LLMResponse | Callable[[list[dict]], LLMResponse]]):
        self.script = list(script)
        self.calls: list[list[dict]] = []

    def chat(self, messages: list[dict], tools: list[dict], response_format: Any | None = None) -> LLMResponse:
        self.calls.append([dict(m) for m in messages])
        if not self.script:
            raise RuntimeError("ScriptedLLM ran out of responses")
        item = self.script.pop(0)
        return item(messages) if callable(item) else item
