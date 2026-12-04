"""
The iterative ReAct agent - a plain loop, no agent framework.

    while steps < MAX_STEPS:
        decision = LLM(messages, tools)          # REASON  : the LLM decides
        if decision is a final answer: return it
        observation = toolbox.execute(decision)  # ACT     : the APPLICATION runs the MCP tool
        messages += [tool_call, observation]     # OBSERVE : result goes back to the LLM
    return safe_stop_message

Where each ReAct element happens:
    Reasoning / decision : the LLM call at the top of each iteration (its text/thinking is the "thought")
    Action               : toolbox.execute() - run by this application over MCP, never by the LLM
    Observation          : the tool result appended to `messages`, read by the LLM next iteration

Safeguards implemented here:
    * MAX_STEPS limit -> deterministic safe-stop message (no guessing)
    * invalid tool names / malformed arguments / tool errors -> returned as observations (see mcp_tools)
    * identical repeated calls are not re-executed; the model is told to move on
    * a "final answer" before any evidence was gathered is rejected (once), then replaced by a safe message
    * every .txt file the final answer cites must really have been retrieved (citation check)
"""

import asyncio
import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from agent.llm import LLM, LLMResponse, ToolCall
from agent.mcp_tools import MCPToolbox, Observation

MAX_STEPS_DEFAULT = 8
MAX_HISTORY_CHARS = 13000
MAX_FINAL_CORRECTIONS = 2
SYSTEM_PROMPT = """Answer using only retrieved documents.
At every turn choose one tool call with arguments, or return a final answer. For a multi-part request,
search each still-missing topic separately; read each observation before deciding whether another search is needed.
Do not finish while any part of the user's request lacks evidence. Prefer focused search_sections queries.
Do not repeat identical calls or invent facts. A rule about one entity does not establish a rule for another.
Final answers must have exactly two headings:
CONFIRMED and NOT FOUND IN THE DOCUMENTS. Use concise bullets and cite the retrieved source filename after each
confirmed fact. Do not provide hidden reasoning."""

SAFE_NO_ANSWER = ("I wasn't able to find reliable information in the cafe documents to answer that, "
                  "so I'd rather not guess. Please check with the cafe staff directly.")

_EVIDENCE = re.compile(r"source: ([\w\-]+\.txt)(?:\s*\|\s*section: ([^|\n]+?))?\s*(?:\||\()")
_CITED_FILE = re.compile(r"\b([\w\-]+\.txt)\b")


@dataclass
class Step:
    index: int
    thought: str
    tool: str
    arguments: Any
    observation_kind: str
    observation: str
    sources: list[str] = field(default_factory=list)
    next_decision: str = ""
    focus_id: str = ""


@dataclass
class AgentResult:
    answer: str
    stop_reason: str                 # final_answer | max_steps | ungrounded | llm_error | empty_answer
    iterations: int
    steps: list[Step]
    evidence: list[str]              # "file > section" strings actually retrieved
    warnings: list[str] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)  # every LLM iteration, including rejected answers/errors
    information_needs: list[dict[str, Any]] = field(default_factory=list)
    llm_metrics: list[dict[str, Any]] = field(default_factory=list)


def _short(text: str, n: int = 240) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n] + "..."


def _extract_evidence(tool: str, arguments: Any, text: str) -> list[str]:
    found = []
    for source, section in _EVIDENCE.findall(text):
        found.append(f"{source} > {section.strip()}" if section else source)
    if tool == "get_document" and isinstance(arguments, dict) and arguments.get("name") and "There is no document" not in text:
        found.append(f"{arguments['name']} > (full file)")
    return found


def _action_schema(tool_names: list[str]) -> dict[str, Any]:
    """Simple Ollama JSON Schema for model-controlled next action selection."""
    return {"type": "object", "properties": {
        "action": {"type": "string", "enum": ["call_tool", "final"]},
        "tool": {"type": "string", "enum": [*tool_names, ""]},
        "arguments": {"type": "object"},
        "answer": {"type": "string"},
    }, "required": ["action", "tool", "arguments", "answer"], "additionalProperties": False}


def _parse_structured_action(response: LLMResponse, tool_names: list[str]) -> LLMResponse:
    """Validate the constrained action envelope; MCPToolbox validates the actual tool arguments."""
    try:
        value = json.loads(response.content)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"decision was not valid JSON: {exc}") from exc
    if not isinstance(value, dict) or set(value) != {"action", "tool", "arguments", "answer"}:
        raise ValueError("decision must contain exactly action, tool, arguments and answer")
    if value["action"] == "call_tool":
        if not isinstance(value["tool"], str) or value["tool"] not in tool_names:
            raise ValueError(f"tool must be one of: {', '.join(tool_names)}")
        if not isinstance(value["arguments"], dict):
            raise ValueError("tool arguments must be a JSON object")
        if not isinstance(value["answer"], str):
            raise ValueError("answer must be a string")
        return LLMResponse(tool_calls=[ToolCall(value["tool"], value["arguments"])], metrics=response.metrics)
    if value["action"] == "final" and value["tool"] == "" and value["arguments"] == {} and isinstance(value["answer"], str):
        return LLMResponse(content=value["answer"], metrics=response.metrics)
    raise ValueError("final decisions must set tool to empty, arguments to {}, and provide a string answer")


def _planning_schema(tool_names: list[str], need_ids: list[str], sources: list[str], initial: bool,
                     pending: list[str] | None = None) -> dict[str, Any]:
    def envelope(properties):
        return {"type": "object", "properties": properties, "required": list(properties),
                "additionalProperties": False}

    tool = {"type": "string", "enum": tool_names}
    arguments = {"type": "object"}
    if initial:
        return envelope({"plan": {"type": "array", "items": {"type": "string"}, "minItems": 1,
                                  "maxItems": 8}, "tool": tool, "arguments": arguments})
    need_id_schema = {"type": "string", "enum": need_ids}
    claim_item = {"type": "object", "properties": {
        "need_id": need_id_schema,
        "claim": {"type": "string", "minLength": 4, "maxLength": 400},
        "source": {"type": "string", "enum": sources},
        "excerpts": {"type": "array", "minItems": 1, "maxItems": 4,
                     "items": {"type": "string", "minLength": 8, "maxLength": 500}}},
        "required": ["need_id", "claim", "source", "excerpts"], "additionalProperties": False}
    unresolved_item = {"type": "object", "properties": {
        "need_id": need_id_schema,
        "status": {"type": "string", "enum": ["not_documented", "unresolved"]},
        "note": {"type": "string", "minLength": 3, "maxLength": 240}},
        "required": ["need_id", "status", "note"], "additionalProperties": False}
    tool_action = envelope({
        "action": {"type": "string", "enum": ["call_tool"]},
        "focus_id": {"type": "string", "enum": pending or need_ids},
        "tool": tool, "arguments": arguments,
    })
    if pending:
        return tool_action
    return {"anyOf": [tool_action, envelope({
        "action": {"type": "string", "enum": ["final"]},
        "claims": {"type": "array", "items": claim_item, "maxItems": 16},
        "unresolved": {"type": "array", "items": unresolved_item, "maxItems": 8},
    })]}


def _parse_planned_decision(response: LLMResponse, tool_names: list[str], need_ids: list[str],
                            initial: bool) -> dict[str, Any]:
    try:
        value = json.loads(response.content)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"decision was not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("decision must be an object")
    if initial:
        plan = value.get("plan")
        if (set(value) != {"plan", "tool", "arguments"} or not isinstance(plan, list)
                or not 1 <= len(plan) <= 8
                or any(not isinstance(need, str) or not need.strip() or len(need) > 240 for need in plan)
                or len({need.strip().casefold() for need in plan}) != len(plan)):
            raise ValueError("provide a list of distinct needs and the first tool with arguments")
        value["plan"] = [{"id": str(i), "need": need.strip()} for i, need in enumerate(plan, 1)]
        value["action"] = "call_tool"
        value["focus_id"] = "1"
        need_ids = [item["id"] for item in value["plan"]]
    if value.get("action") == "call_tool":
        keys = {"action", "focus_id", "tool", "arguments"} | ({"plan"} if initial else set())
        if (set(value) != keys or value["tool"] not in tool_names
                or value["focus_id"] not in need_ids or not isinstance(value["arguments"], dict)):
            raise ValueError("choose a discovered tool, valid arguments and an existing need ID")
        return value
    if (set(value) != {"action", "claims", "unresolved"} or value["action"] != "final"
            or not isinstance(value["claims"], list) or not isinstance(value["unresolved"], list)):
        raise ValueError("final decision must contain claims and unresolved arrays")
    for claim in value["claims"]:
        fields = {"need_id", "claim", "source"}
        if (not isinstance(claim, dict) or set(claim) not in (fields | {"excerpt"}, fields | {"excerpts"})
                or claim["need_id"] not in need_ids
                or not all(isinstance(claim[k], str) and claim[k].strip() for k in ("claim", "source"))):
            raise ValueError("each claim needs a planned need_id, claim, source and excerpts")
        excerpts = _claim_excerpts(claim)
        if not isinstance(excerpts, list) or not 1 <= len(excerpts) <= 4 or not all(
                isinstance(excerpt, str) for excerpt in excerpts):
            raise ValueError("each claim must provide one to four excerpt strings")
    for item in value["unresolved"]:
        if (not isinstance(item, dict) or set(item) != {"need_id", "status", "note"} or
                item["need_id"] not in need_ids or item["status"] not in {"not_documented", "unresolved"} or
                not isinstance(item["note"], str) or not item["note"].strip()):
            raise ValueError("each unresolved item needs a planned need_id, status and note")
    return value


def _norm(text: str) -> str:
    # Normalize line wrapping only; keep characters and case identical to source text.
    return " ".join(text.split())


def _claim_excerpts(claim: dict[str, Any]) -> list[str]:
    return claim["excerpts"] if "excerpts" in claim else [claim["excerpt"]]


def _draft_fingerprint(claims: list[dict[str, Any]]) -> str:
    normalized = sorted((_norm(claim["need_id"]), _norm(claim["claim"]), _norm(claim["source"]),
                         sorted(_norm(excerpt) for excerpt in _claim_excerpts(claim))) for claim in claims)
    return hashlib.sha256(json.dumps(normalized, ensure_ascii=False).encode("utf-8")).hexdigest()


def _render_claim(claim: dict[str, Any]) -> str:
    quotes = "; ".join(f"“{excerpt}”" for excerpt in _claim_excerpts(claim))
    return f"- {claim['claim']} ({claim['source']}) — evidence: {quotes}"


def _render_verified_only(claims: list[dict[str, Any]], needs: list[dict[str, Any]]) -> str:
    rendered = ["CONFIRMED", *map(_render_claim, claims)] if claims else []
    verified_ids = {claim["need_id"] for claim in claims}
    missing = [need for need in needs if need["id"] not in verified_ids]
    if missing:
        if rendered:
            rendered.append("")
        rendered.append("COULD NOT BE VERIFIED FROM THE DOCUMENTS")
        rendered.extend(f"- {need['need']}" for need in missing)
    for need in needs:
        need["status"] = "confirmed" if need["id"] in verified_ids else "unverified"
    return "\n".join(rendered)


def _source_passages(call: ToolCall, text: str) -> list[tuple[str, str]]:
    if call.name == "get_document" and isinstance(call.arguments, dict):
        name = call.arguments.get("name")
        if isinstance(name, str):
            return [(name, text)]
    headers = list(re.finditer(r"(?m)^\[\d+\] source: ([\w-]+\.txt)[^\n]*\n", text))
    return [(header[1], text[header.end():headers[i + 1].start() if i + 1 < len(headers) else len(text)])
            for i, header in enumerate(headers)]


def _validate_and_render_plan(value: dict[str, Any], needs: list[dict[str, Any]],
                              retrieved: dict[str, list[str]], source_categories: dict[str, list[str]],
                              allow_staff_claims: bool = False) -> tuple[str, str | None, list[dict[str, Any]]]:
    claims = value["claims"]
    unresolved = value["unresolved"]
    need_by_id = {n["id"]: n for n in needs}
    unresolved_by_id = {u["need_id"]: u for u in unresolved}
    verified = []
    errors = []
    for index, claim in enumerate(claims, 1):
        source = claim["source"]
        prefix = f"claim {index} (need {claim['need_id']})"
        passages = [_norm(passage) for passage in retrieved.get(source, [])]
        if not passages:
            errors.append(f"{prefix}: source {source} was not retrieved. Retrieve it or cite an observed source.")
            continue
        if "staff" in source_categories.get(source, []) and not allow_staff_claims:
            errors.append(f"{prefix}: internal staff source {source} cannot confirm this information need. "
                          "Find a public source or mark the need unresolved.")
            continue
        failed = []
        for number, raw_excerpt in enumerate(_claim_excerpts(claim), 1):
            excerpt = _norm(raw_excerpt)
            if len(excerpt) < 8:
                failed.append(f"{prefix}: excerpt {number} is shorter than 8 characters. Quote a longer passage.")
            elif not any(excerpt in passage for passage in passages):
                failed.append(f"{prefix}: excerpt {number} is not an exact excerpt from one contiguous passage "
                              f"in a single observation from {source}. Quote one contiguous passage from one result "
                              "per excerpts entry. Split claims spanning different sources.")
        if failed:
            errors.extend(failed)
        else:
            verified.append(claim)
    if len(unresolved_by_id) != len(unresolved):
        errors.append("An information need is listed as unresolved more than once. Keep only one status per need.")
    if not claims and not unresolved:
        errors.append("Final response is empty. Provide grounded claims or explicit unresolved needs.")
    claim_need_ids = {claim["need_id"] for claim in verified}
    attempted_claim_ids = {claim["need_id"] for claim in claims}
    for need in needs:
        unresolved_item = unresolved_by_id.get(need["id"])
        if need["id"] not in attempted_claim_ids and not unresolved_item:
            errors.append(f"Information need {need['id']} is not covered. Mark it unresolved or provide supported claims.")
        if unresolved_item and unresolved_item["status"] == "not_documented" and not need["investigated"]:
            errors.append(f"Information need {need['id']} has not been investigated. Retrieve evidence or mark it unresolved.")
    if errors:
        return "", "\n".join(errors), verified
    rendered = ["CONFIRMED"]
    for claim in claims:
        need_by_id[claim["need_id"]]["status"] = "confirmed"
        rendered.append(_render_claim(claim))
    for item in unresolved:
        need = need_by_id[item["need_id"]]
        need["status"] = "partial" if item["need_id"] in claim_need_ids else item["status"]
        rendered.append("")
        heading = "NOT DOCUMENTED" if item["status"] == "not_documented" else "UNRESOLVED"
        rendered.append(f"{heading}: {need['need']} — {item['note']}")
    if not unresolved:
        rendered.extend(["", "NOT DOCUMENTED: nothing reported."])
    return "\n".join(rendered), None, verified


async def run_react(question: str, llm: LLM, toolbox: MCPToolbox, max_steps: int = MAX_STEPS_DEFAULT,
                    emit: Callable[[str], None] = print, decision_mode: str = "native",
                    document_catalog: list[dict[str, Any]] | None = None) -> AgentResult:
    if decision_mode not in {"native", "json-schema", "planning"}:
        raise ValueError("decision_mode must be 'native', 'json-schema' or 'planning'")
    tools = toolbox.llm_schemas()
    plan_tools = [name for name in ("get_document", "search_sections") if name in toolbox.tools]
    if not plan_tools:
        plan_tools = list(toolbox.tools)
    schema = _action_schema(list(toolbox.tools)) if decision_mode == "json-schema" else None
    system_prompt = SYSTEM_PROMPT
    if decision_mode in {"json-schema", "planning"}:
        discovered = [{"name": item["function"]["name"],
                       "arguments_schema": item["function"]["parameters"]} for item in tools]
    if decision_mode == "json-schema":
        system_prompt += ("\nSelect a single next action in JSON matching the response schema. For a tool call set action="
                          "call_tool, tool to its discovered name, arguments to a valid object and answer to empty. "
                          "For a final response set action=final, tool to empty, arguments to {}, and answer to the "
                          "grounded final text. Discovered MCP tool names and argument schemas: " +
                          json.dumps(discovered, ensure_ascii=False, separators=(",", ":")))
    source_names = [item["filename"] for item in (document_catalog or [])]
    source_categories = {item["filename"]: item.get("categories", []) for item in (document_catalog or [])}
    allow_staff_claims = bool(re.search(r"\b(staff|employee|barista|shift|internal procedure)\b", question.casefold()))
    if decision_mode == "planning":
        catalog_text = "\n".join(f"{entry['filename']} ({', '.join(entry['categories'])}): "
                                 f"{', '.join(entry['sections'])}" for entry in (document_catalog or []))
        discovered = sorted((tool for tool in discovered if tool["name"] in plan_tools),
                            key=lambda tool: plan_tools.index(tool["name"]))
        system_prompt = ("Answer only from retrieved documents. On the first turn, put each distinct "
                         "visitor question in plan as a short string. A single question has ONE plan item. "
                         "Keep all relevant qualifiers and constraints from the full request in each need and every search query, "
                         "including who or what accompanies the visitor, time, quantity, and location. "
                         "Never put retrieval steps such as finding a file or extracting a passage in plan. "
                         "Choose a tool for the first item. Python numbers items starting at 1. At each later "
                         "decision choose exactly one discovered tool action or a final structured answer. Before searching, "
                         "compare each need with the catalog headings. If a heading plausibly names the topic, use get_document "
                         "on that file or include the heading in a focused search query that keeps the request constraints. "
                         "Read each observation before "
                         "choosing the next need. When an observation answers the last outstanding question, return final "
                         "immediately. Never repeat calls. Staff procedures do not establish customer-facing "
                         "policies. For partially answered needs, give the confirmed facts and state what remains missing. Do not infer permission for one entity from a rule about a related entity. "
                         "A passage about another topic cannot confirm a claim. Final claims must each cite one "
                         "retrieved source and include exact excerpts from that source as separate list entries. "
                         "Each quote must be contiguous within one result. Split claims spanning different sources. "
                         "Put searched-but-unmentioned information under not_documented; put information "
                         "that remains unsearched or unclear under unresolved. Do not guess or provide hidden reasoning.\n"
                         "Discovered MCP tool names and argument schemas: " +
                         json.dumps(discovered, ensure_ascii=False, separators=(",", ":")) +
                          "\nDocument catalog from actual source files (category and section headings):\n" + catalog_text)
    messages: list[dict] = [{"role": "system", "content": system_prompt},
                            {"role": "user", "content": question}]
    steps: list[Step] = []
    evidence: list[str] = []
    decisions: list[dict[str, Any]] = []
    information_needs: list[dict[str, Any]] = []
    retrieved_by_source: dict[str, list[str]] = {}
    llm_metrics: list[dict[str, Any]] = []
    seen_calls: set[str] = set()
    rejected_fingerprints: set[str] = set()
    correction_message_index: int | None = None
    nudged = False
    citation_nudged = False
    emit(f"QUESTION: {question}\nTOOLS   : {', '.join(toolbox.tools)}   (max {max_steps} iterations)")

    iteration = 0
    while iteration < max_steps:
        history_chars = sum(len(str(message.get("content", ""))) +
                            len(json.dumps(message.get("tool_calls", []), ensure_ascii=False))
                            for message in messages)
        if history_chars > MAX_HISTORY_CHARS:
            emit(f"STOP: conversation history reached the {MAX_HISTORY_CHARS}-character safety budget")
            consulted = ", ".join(sorted({e.split(' > ')[0] for e in evidence})) or "none"
            message = ("I couldn't safely continue because the conversation and retrieved evidence reached the "
                       f"{MAX_HISTORY_CHARS}-character context budget. I won't discard evidence or guess. "
                       f"Documents consulted so far: {consulted}. Please narrow the question.")
            return AgentResult(message, "context_limit", iteration, steps, evidence,
                               ["history budget reached; no messages were silently discarded"], decisions,
                               information_needs, llm_metrics)
        iteration += 1
        emit(f"\n{'-' * 72}\nITERATION {iteration}/{max_steps}")

        # ---- REASON: the LLM decides -------------------------------------------------
        structured_raw = ""
        planning_payload: dict[str, Any] | None = None
        planning_focus = ""
        decision_metrics: dict[str, Any] = {}
        try:
            if decision_mode == "planning":
                initial = not information_needs
                need_ids = [item["id"] for item in information_needs]
                pending = [item["id"] for item in information_needs if not item["tool_calls"]]
                if iteration == max_steps:
                    pending = []
                decision_schema = _planning_schema(plan_tools, need_ids, source_names, initial, pending)
                raw_decision = await asyncio.to_thread(llm.chat, messages, [], decision_schema)
                structured_raw = raw_decision.content
                decision_metrics = raw_decision.metrics
                if decision_metrics:
                    llm_metrics.append(decision_metrics)
                try:
                    planning_payload = _parse_planned_decision(raw_decision, plan_tools, need_ids, initial)
                    if pending and (planning_payload["action"] != "call_tool"
                                    or planning_payload["focus_id"] not in pending):
                        raise ValueError(f"investigate an outstanding need first: {', '.join(pending)}")
                except ValueError as exc:
                    decisions.append({"iteration": iteration, "decision": "invalid_planned_action",
                                      "raw_response": raw_decision.content, "error": str(exc),
                                      "llm_metrics": decision_metrics})
                    emit(f"DECISION ERROR: {exc}")
                    messages += [{"role": "assistant", "content": raw_decision.content},
                                 {"role": "user", "content": "Return a valid structured plan and exactly one valid "
                                  "tool action focused on a plan item, or a final answer with every need covered."}]
                    continue
                if initial:
                    information_needs = [{"id": item["id"], "need": item["need"], "status": "unresolved",
                                          "investigated": False, "tool_calls": [], "evidence": []}
                                         for item in planning_payload["plan"]]
                if planning_payload["action"] == "call_tool":
                    planning_focus = planning_payload["focus_id"]
                    decision = LLMResponse(tool_calls=[ToolCall(planning_payload["tool"],
                                                                 planning_payload["arguments"])], metrics=decision_metrics)
                else:
                    validated_needs = [dict(need) for need in information_needs]
                    rendered, validation_error, verified = _validate_and_render_plan(
                        planning_payload, validated_needs, retrieved_by_source, source_categories,
                        allow_staff_claims=allow_staff_claims)
                    if not evidence:
                        validation_error = ("No evidence was retrieved. Investigate a planned need before finalizing."
                                            + ("\n" + validation_error if validation_error else ""))
                    if validation_error:
                        fingerprint = _draft_fingerprint(planning_payload["claims"])
                        decisions.append({"iteration": iteration, "decision": "rejected_final",
                                          "raw_structured_decision": structured_raw,
                                          "draft_fingerprint": fingerprint,
                                          "rejection": validation_error, "llm_metrics": decision_metrics})
                        emit(f"DECISION : final rejected - {validation_error}")
                        if fingerprint in rejected_fingerprints:
                            stop = "repeated_rejected_final"
                        elif len(rejected_fingerprints) >= MAX_FINAL_CORRECTIONS:
                            stop = "final_correction_limit"
                        elif iteration == max_steps:
                            stop = "max_steps"
                        else:
                            stop = None
                        if stop:
                            if steps:
                                steps[-1].next_decision = "STOPPED (verified claims only)"
                            emit(f"STOP: {stop}. Returning only claims that passed citation validation.")
                            return AgentResult(_render_verified_only(verified, information_needs), stop,
                                               iteration, steps, evidence, [validation_error], decisions,
                                               information_needs, llm_metrics)
                        rejected_fingerprints.add(fingerprint)
                        if correction_message_index is not None:
                            del messages[correction_message_index:correction_message_index + 2]
                        correction_message_index = len(messages)
                        messages += [{"role": "assistant", "content": structured_raw},
                                     {"role": "user", "content": "Final draft rejected.\n" + validation_error}]
                        continue
                    information_needs = validated_needs
                    decision = LLMResponse(content=rendered, metrics=decision_metrics)
            elif decision_mode == "json-schema":
                raw_decision: LLMResponse = await asyncio.to_thread(llm.chat, messages, [], schema)
                structured_raw = raw_decision.content
                decision_metrics = raw_decision.metrics
                if decision_metrics:
                    llm_metrics.append(decision_metrics)
                try:
                    decision = _parse_structured_action(raw_decision, list(toolbox.tools))
                except ValueError as exc:
                    decisions.append({"iteration": iteration, "decision": "invalid_structured_action",
                                      "raw_response": raw_decision.content, "error": str(exc)})
                    emit(f"DECISION ERROR: {exc}")
                    messages += [{"role": "assistant", "content": raw_decision.content},
                                 {"role": "user", "content": "Return one valid JSON action matching the required schema. "
                                  "Choose one discovered tool with an arguments object, or return a final answer."}]
                    continue
            else:
                decision = await asyncio.to_thread(llm.chat, messages, tools)
                decision_metrics = decision.metrics
        except Exception as exc:
            emit(f"LLM ERROR: {type(exc).__name__}: {exc}")
            decisions.append({"iteration": iteration, "decision": "llm_error",
                              "error": f"{type(exc).__name__}: {exc}", "llm_metrics": decision_metrics})
            return AgentResult(SAFE_NO_ANSWER, "llm_error", iteration, steps, evidence,
                               [f"LLM call failed: {exc}"], decisions, information_needs, llm_metrics)
        thought = decision.thinking or decision.content
        if decision_mode == "native" and decision_metrics:
            llm_metrics.append(decision_metrics)
        if decision.thinking:
            emit(f"THINKING : {_short(decision.thinking, 300)}")

        # ---- final answer? ----------------------------------------------------------
        if not decision.tool_calls:
            decision_record = {"iteration": iteration, "decision": "final_answer",
                               "content": decision.content, "thinking": decision.thinking,
                               "llm_metrics": decision_metrics}
            if decision_mode in {"json-schema", "planning"}:
                decision_record["raw_structured_decision"] = structured_raw
            if planning_payload is not None:
                decision_record["plan"] = planning_payload.get("plan", information_needs)
            decisions.append(decision_record)
            if (not evidence or not decision.content) and not nudged:
                nudged = True
                reason = ("You have not retrieved any information yet. Use the tools to look it up before answering."
                          if not evidence else "Your reply was empty. Give your final answer now.")
                emit(f"DECISION : answer rejected - {reason}")
                decision_record["decision"] = "rejected_final"
                decision_record["rejection"] = reason
                messages += [{"role": "assistant", "content": decision.content},
                             {"role": "user", "content": reason}]
                continue
            if not evidence:
                emit("DECISION : still no evidence -> safe message instead of an ungrounded answer")
                return AgentResult(SAFE_NO_ANSWER, "ungrounded", iteration, steps, evidence,
                                   ["model answered without retrieving anything"], decisions,
                                   information_needs, llm_metrics)
            if not decision.content:
                return AgentResult(SAFE_NO_ANSWER, "empty_answer", iteration, steps, evidence,
                                   ["empty final answer"], decisions, information_needs, llm_metrics)
            warnings = []
            known = {e.split(" > ")[0] for e in evidence}
            cited = set(_CITED_FILE.findall(decision.content))
            unsupported = sorted(cited - known)
            has_confirmed_facts = bool(re.search(r"(?im)^\s*CONFIRMED\b", decision.content))
            missing_citation = has_confirmed_facts and not (cited & known)
            if unsupported or missing_citation:
                issue = ("Your draft cites files that were not retrieved: " + ", ".join(unsupported)
                         if unsupported else "Your confirmed claims have no citation to retrieved evidence")
                reason = (issue + ". Re-read the user's question and actual observations. Do not present facts absent "
                          "from retrieved evidence. Cite the retrieved source files after each confirmed fact; call a "
                          "tool for an uncovered topic, or place it under NOT FOUND IN THE DOCUMENTS.")
                decision_record["decision"] = "rejected_final"
                decision_record["rejection"] = reason
                if steps:
                    steps[-1].next_decision = "REJECTED FINAL (citation validation)"
                emit(f"DECISION : answer rejected - {reason}")
                messages += [{"role": "assistant", "content": decision.content},
                             {"role": "user", "content": reason}]
                # One targeted correction is allowed within the existing iteration budget.
                if not citation_nudged:
                    citation_nudged = True
                    continue
                return AgentResult(SAFE_NO_ANSWER, "ungrounded", iteration, steps, evidence,
                                   [f"citation validation persisted: {', '.join(unsupported) or 'missing citation'}"], decisions,
                                   information_needs, llm_metrics)
            emit("DECISION : FINAL ANSWER (enough evidence gathered)")
            if steps:
                steps[-1].next_decision = "FINAL ANSWER"
            return AgentResult(decision.content, "final_answer", iteration, steps, evidence, warnings, decisions,
                               information_needs, llm_metrics)

        # ---- ACT: the application executes the requested tool(s) ---------------------
        # A ReAct iteration executes exactly one action. If a model emits a batch,
        # execute its first selected action and ask the model again after observing it.
        calls = decision.tool_calls[:1]
        decision_record = {"iteration": iteration, "decision": "tool_call",
                           "content": decision.content, "thinking": decision.thinking,
                           "requested_calls": [{"name": c.name, "arguments": c.arguments}
                                               for c in decision.tool_calls],
                           "executed_call": {"name": calls[0].name, "arguments": calls[0].arguments},
                           "ignored_same_decision_calls": max(0, len(decision.tool_calls) - 1)}
        if decision_mode in {"json-schema", "planning"}:
            decision_record["raw_structured_decision"] = structured_raw
        if decision_mode == "planning":
            decision_record["focus_id"] = planning_focus
            decision_record["focus_need"] = next((n["need"] for n in information_needs
                                                  if n["id"] == planning_focus), "")
            if planning_payload and planning_payload.get("plan"):
                decision_record["plan"] = information_needs
        decision_record["llm_metrics"] = decision_metrics
        decisions.append(decision_record)
        if len(decision.tool_calls) > 1:
            emit(f"DECISION : model requested {len(decision.tool_calls)} calls; executing only the first this iteration")
        if decision_mode in {"json-schema", "planning"}:
            messages.append({"role": "assistant", "content": structured_raw})
        else:
            messages.append({"role": "assistant", "content": decision.content,
                             "tool_calls": [{"function": {"name": c.name,
                                                          "arguments": c.arguments if isinstance(c.arguments, dict) else {}}}
                                            for c in calls]})
        if decision.content:
            emit(f"THOUGHT  : {_short(decision.content, 300)}")
        for call in calls:
            action = f"{call.name}({json.dumps(call.arguments, ensure_ascii=False)})"
            emit(f"ACTION   : {action}")
            key = json.dumps([call.name, call.arguments], sort_keys=True, default=str)
            if key in seen_calls:
                obs = Observation("duplicate", "You already made this exact call; its result is above. "
                                               "Try a different query or tool, or give your final answer.")
            else:
                seen_calls.add(key)
                obs = await toolbox.execute(call)

            # ---- OBSERVE: result goes back into the history ---------------------------
            found = _extract_evidence(call.name, call.arguments, obs.text) if obs.ok else []
            evidence.extend(e for e in found if e not in evidence)
            emit(f"OBSERVE  : [{obs.kind}] {_short(obs.text)}")
            if found:
                emit(f"           evidence: {', '.join(found)}")
            if decision_mode in {"json-schema", "planning"}:
                messages.append({"role": "user", "content": f"Observation from MCP tool {call.name}:\n{obs.text}"})
            else:
                messages.append({"role": "tool", "tool_name": call.name, "content": obs.text})
            decision_record["observation"] = {"kind": obs.kind, "text": obs.text}
            if steps:
                steps[-1].next_decision = f"call {call.name}"
            step = Step(iteration, thought, call.name, call.arguments, obs.kind, obs.text, found,
                        focus_id=planning_focus)
            steps.append(step)
            if decision_mode == "planning":
                need = next((item for item in information_needs if item["id"] == planning_focus), None)
                if need:
                    need["tool_calls"].append({"tool": call.name, "arguments": call.arguments,
                                               "observation_kind": obs.kind})
                    if obs.ok:
                        need["investigated"] = True
                        need["status"] = "investigated"
                        need["evidence"] = list(dict.fromkeys(need["evidence"] + found))
                        for source_name, passage in _source_passages(call, obs.text):
                            retrieved_by_source.setdefault(source_name, []).append(passage)
                    tracker = [{"id": item["id"], "need": item["need"], "status": item["status"],
                                "investigated": item["investigated"], "evidence": item["evidence"]}
                               for item in information_needs]
                    messages.append({"role": "user", "content": "Application coverage tracker after the actual "
                                    "observation (not a model claim): " +
                                    json.dumps(tracker, ensure_ascii=False, separators=(",", ":"))})
        # (the LLM's next iteration IS the decision about whether another tool is needed)

    # ---- safe stop ---------------------------------------------------------------------
    if steps:
        steps[-1].next_decision = "STOPPED (max iterations)"
    emit(f"\nSTOP: reached MAX_STEPS={max_steps} without a final answer")
    consulted = ", ".join(sorted({e.split(' > ')[0] for e in evidence})) or "none"
    message = (f"I couldn't finish within {max_steps} steps, so I'm not giving a full answer rather than guessing. "
               f"Documents consulted so far: {consulted}. Please check with the cafe staff for anything else.")
    return AgentResult(message, "max_steps", iteration, steps, evidence, ["max iterations reached"], decisions,
                       information_needs, llm_metrics)


def trace_table(result: AgentResult) -> str:
    """Trace every LLM decision, including rejected finals and errors."""
    rows = ["ITER | DECISION | ACTION / OBSERVATION | NEXT", "-" * 100]
    steps_by_iteration: dict[int, list[Step]] = {}
    for step in result.steps:
        steps_by_iteration.setdefault(step.index, []).append(step)
    for record in result.decisions:
        i = record["iteration"]
        related = steps_by_iteration.get(i, [])
        action = ""
        next_decision = record.get("decision", "")
        if related:
            action = f"{related[0].tool}({json.dumps(related[0].arguments, ensure_ascii=False)}) [{related[0].observation_kind}]"
            next_decision = related[0].next_decision or "LLM decides next"
        elif record.get("rejection"):
            action = "final rejected: " + _short(record["rejection"], 100)
        elif record.get("error"):
            action = record["error"]
        else:
            action = _short(record.get("content", ""), 100)
        rows.append(f"{i:>4} | {record['decision']} | {action} | {next_decision}")
    rows.append(f"stop reason: {result.stop_reason} after {result.iterations} LLM iteration(s)")
    return "\n".join(rows)
