"""
Tests for the ReAct loop (Part D).

The MCP server is REAL (started over stdio, as in production). Only the LLM is replaced by
ScriptedLLM, so each test fixes the model's decisions and checks what the APPLICATION does:
executes tools, feeds observations back, handles errors, and stops correctly.
"""

import os
import json
import subprocess
import sys
from contextlib import asynccontextmanager

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent.llm import LLMResponse, ScriptedLLM, ToolCall
from agent.mcp_tools import MCPToolbox
from agent.react_agent import (MAX_HISTORY_CHARS, SAFE_NO_ANSWER, _source_passages, _validate_and_render_plan,
                               run_react, trace_table)

QUIET = lambda _msg: None


@asynccontextmanager
async def real_toolbox():
    server = StdioServerParameters(command=sys.executable, args=["-m", "server.main"], env=dict(os.environ))
    async with stdio_client(server, errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            box = MCPToolbox(session)
            await box.load()
            yield box


def call(name, **args):
    return LLMResponse(tool_calls=[ToolCall(name, args)])


def answer(text):
    return LLMResponse(content=text)


async def test_tools_are_discovered_over_mcp():
    async with real_toolbox() as box:
        assert {"search", "search_sections", "list_documents", "get_document"} <= set(box.tools)
        assert all(s["type"] == "function" for s in box.llm_schemas())


async def test_multi_step_task_then_final_answer():
    """Three LLM iterations: two dependent/complementary tool calls, then a grounded answer."""
    seen_by_llm = []

    def final(messages):
        seen_by_llm.append([m for m in messages if m["role"] == "tool"])
        return answer("CONFIRMED: dogs on the terrace (faq.txt); nut traces possible (allergens.txt).\n"
                      "NOT FOUND IN THE DOCUMENTS: cats.")

    llm = ScriptedLLM([call("search_sections", query="dogs on the terrace", top_k=2),
                       call("search_sections", query="nut allergy pastries", top_k=2),
                       final])
    async with real_toolbox() as box:
        result = await run_react("cat + terrace + allergies?", llm, box, max_steps=6, emit=QUIET)

    assert result.stop_reason == "final_answer" and result.iterations == 3 and len(result.steps) == 2
    assert any(e.startswith("faq.txt") for e in result.evidence)
    assert any(e.startswith("allergens.txt") for e in result.evidence)
    assert result.warnings == []
    # history is kept and tool results were passed back to the model before its last decision
    assert len(seen_by_llm[0]) == 2 and "ANIMALS" in seen_by_llm[0][0]["content"]
    assert [s.next_decision for s in result.steps] == ["call search_sections", "FINAL ANSWER"]
    assert "ITER" in trace_table(result)


async def test_only_first_call_from_a_multi_call_decision_executes():
    """A batch is not treated as multiple ReAct iterations; the next LLM call follows observation."""
    llm = ScriptedLLM([
        LLMResponse(tool_calls=[ToolCall("search_sections", {"query": "dogs on terrace", "top_k": 2}),
                                ToolCall("search_sections", {"query": "nut allergy", "top_k": 2})]),
        call("search_sections", query="nut allergy", top_k=2),
        answer("CONFIRMED: dogs are welcome on the terrace (faq.txt); almond croissants may have nut traces (allergens.txt).\n"
               "NOT FOUND IN THE DOCUMENTS: cats.")])
    async with real_toolbox() as box:
        result = await run_react("pets and allergens?", llm, box, emit=QUIET)
    assert result.stop_reason == "final_answer" and result.iterations == 3
    assert len(result.steps) == 2
    assert result.decisions[0]["ignored_same_decision_calls"] == 1
    assert result.decisions[0]["executed_call"]["arguments"]["query"] == "dogs on terrace"
    assert "ANIMALS" in llm.calls[1][-1]["content"]


async def test_json_schema_action_mode_keeps_tool_choice_model_controlled():
    llm = ScriptedLLM([
        answer(json.dumps({"action": "call_tool", "tool": "search_sections",
                           "arguments": {"query": "opening hours", "top_k": 2}, "answer": ""})),
        answer(json.dumps({"action": "final", "tool": "", "arguments": {},
                           "answer": "CONFIRMED: Opens at 9:00 Sunday (hours_access.txt).\\n"
                                     "NOT FOUND IN THE DOCUMENTS: nothing."}))])
    async with real_toolbox() as box:
        result = await run_react("Sunday opening time?", llm, box, emit=QUIET, decision_mode="json-schema")
    assert result.stop_reason == "final_answer" and result.iterations == 2
    assert "search_sections" in llm.calls[0][0]["content"]
    assert any(m.get("role") == "user" and "Observation from MCP tool search_sections" in m["content"]
               and "hours_access.txt" in m["content"] for m in llm.calls[1])


async def test_planning_first_decision_includes_catalog_and_tracks_grounded_need():
    catalog = [{"filename": "hours_access.txt", "categories": ["visiting"],
                "sections": ["WHEN WE ARE OPEN", "WHERE WE ARE"]}]
    first = {"tool": "get_document", "arguments": {"name": "hours_access.txt"},
             "plan": ["Sunday opening time"]}
    final = {"action": "final", "claims": [
        {"need_id": "1", "claim": "The cafe opens Sunday at 9:00.", "source": "hours_access.txt",
         "excerpt": "Sunday: 9:00 to 17:00"}], "unresolved": []}
    llm = ScriptedLLM([answer(json.dumps(first)), answer(json.dumps(final))])
    async with real_toolbox() as box:
        result = await run_react("What time does the cafe open on Sunday?", llm, box,
                                 emit=QUIET, decision_mode="planning", document_catalog=catalog)
    assert result.stop_reason == "final_answer" and result.iterations == 2
    assert result.information_needs[0]["status"] == "confirmed"
    assert result.information_needs[0]["investigated"]
    assert result.steps[0].focus_id == "1"
    assert any("Sunday: 9:00 to 17:00" in m["content"] for m in llm.calls[1])
    assert "WHEN WE ARE OPEN" in llm.calls[0][0]["content"]
    assert "Sunday: 9:00 to 17:00" in result.answer


async def test_planning_rejects_final_before_pending_need_is_attempted():
    catalog = [{"filename": "hours_access.txt", "categories": ["visiting"],
                "sections": ["WHEN WE ARE OPEN"]}]
    first = {"tool": "get_document", "arguments": {"name": "hours_access.txt"},
             "plan": ["Sunday opening time", "Wi-Fi availability"]}
    final = {"action": "final", "claims": [
        {"need_id": "1", "claim": "Opens Sunday at 9:00.", "source": "hours_access.txt",
         "excerpt": "Sunday: 9:00 to 17:00"}],
        "unresolved": [{"need_id": "2", "status": "unresolved", "note": "No answer yet."}]}
    llm = ScriptedLLM([answer(json.dumps(first)), answer(json.dumps(final))])
    async with real_toolbox() as box:
        result = await run_react("Sunday opening time and Wi-Fi?", llm, box, max_steps=3,
                                 emit=QUIET, decision_mode="planning", document_catalog=catalog)
    assert result.decisions[1]["decision"] == "invalid_planned_action"
    assert "outstanding need first: 2" in result.decisions[1]["error"]


def test_search_quotes_are_bound_to_their_own_document():
    passages = dict(_source_passages(ToolCall("search_sections", {"query": "hours and wifi"}),
        "[1] source: faq.txt | section: WIRELESS | category: visiting\nWi-Fi is available.\n\n"
        "[2] source: hours_access.txt | section: HOURS | category: visiting\nSunday: 9:00 to 17:00"))
    assert "Sunday" not in passages["faq.txt"]
    assert "Wi-Fi" not in passages["hours_access.txt"]


@pytest.mark.parametrize("repeat", [True, False], ids=["repeated-draft", "correction-limit"])
async def test_planning_stops_final_retries_and_keeps_verified_claims(repeat):
    catalog = [
        {"filename": "hours_access.txt", "categories": ["visiting"], "sections": ["WHEN WE ARE OPEN"]},
        {"filename": "faq.txt", "categories": ["visiting"], "sections": ["IS THERE WIRELESS INTERNET?"]},
    ]
    first = {"tool": "get_document", "arguments": {"name": "hours_access.txt"},
             "plan": ["Weekend opening times", "Wi-Fi availability"]}
    second = {"action": "call_tool", "focus_id": "2", "tool": "get_document",
              "arguments": {"name": "faq.txt"}}
    valid = {"need_id": "1", "claim": "Opens at 9:00 both weekend days.", "source": "hours_access.txt",
             "excerpts": ["Saturday: 9:00 to 22:00", "Sunday: 9:00 to 17:00"]}

    def draft(excerpt, apology=""):
        invalid = {"need_id": "2", "claim": "Unsupported Wi-Fi claim.", "source": "faq.txt",
                   "excerpts": ["The network is called kettle-guest", excerpt]}
        return answer(json.dumps({"action": "final", "claims": [valid, invalid],
                     "unresolved": [{"need_id": "2", "status": "unresolved", "note": apology}]
                     if apology else []}))

    first_draft = draft("fabricated passage A")
    second_draft = draft("fabricated  passage A", "Different unresolved note.") if repeat else draft("fabricated passage B")
    llm = ScriptedLLM([answer(json.dumps(first)), answer(json.dumps(second)), first_draft, second_draft,
                       draft("fabricated passage C"), answer("Must not be called")])
    async with real_toolbox() as box:
        result = await run_react("Weekend hours and Wi-Fi?", llm, box, emit=QUIET,
                                 decision_mode="planning", document_catalog=catalog)
    assert result.stop_reason == ("repeated_rejected_final" if repeat else "final_correction_limit")
    assert len(llm.calls) == (4 if repeat else 5)
    assert "CONFIRMED" in result.answer and "Opens at 9:00 both weekend days." in result.answer
    assert "Saturday: 9:00 to 22:00" in result.answer and "Sunday: 9:00 to 17:00" in result.answer
    assert "Unsupported Wi-Fi claim." not in result.answer
    assert "COULD NOT BE VERIFIED FROM THE DOCUMENTS\n- Wi-Fi availability" in result.answer
    assert [need["status"] for need in result.information_needs] == ["confirmed", "unverified"]
    rejected = result.decisions[2:]
    assert all("claim 2 (need 2): excerpt 2" in decision["rejection"] for decision in rejected)
    assert all("Quote one contiguous passage from one result" in decision["rejection"] for decision in rejected)
    feedback = llm.calls[3][len(llm.calls[2]):]
    assert len(feedback) == 2 and feedback[0]["content"] == first_draft.content
    if repeat:
        assert rejected[0]["draft_fingerprint"] == rejected[1]["draft_fingerprint"]
    else:
        assert llm.calls[3][:-2] == llm.calls[4][:-2] == llm.calls[2]
        assert sum(len(m["content"]) for m in llm.calls[3]) == sum(len(m["content"]) for m in llm.calls[4])
        assert llm.calls[4][-2]["content"] == second_draft.content


def test_planning_rejects_fabricated_excerpt_and_uninvestigated_not_documented():
    need = [{"id": "hours", "need": "Sunday opening time", "status": "investigated",
             "investigated": True, "tool_calls": [], "evidence": ["hours_access.txt > WHEN WE ARE OPEN"]}]
    got = {"hours_access.txt": ["Sunday: 9:00 to 17:00"]}
    categories = {"hours_access.txt": ["visiting"]}
    false_quote = {"claims": [{"need_id": "hours", "claim": "Opens Sunday at 8.",
                                "source": "hours_access.txt", "excerpt": "Sunday: 8:00 to 17:00"}],
                   "unresolved": []}
    _, error, _ = _validate_and_render_plan(false_quote, need, got, categories)
    assert "not an exact excerpt" in error
    unsearched = [{**need[0], "investigated": False}]
    not_documented = {"claims": [], "unresolved": [{"need_id": "hours", "status": "not_documented",
                                                      "note": "The document did not mention it."}]}
    _, error, _ = _validate_and_render_plan(not_documented, unsearched, {}, categories)
    assert "has not been investigated" in error


def test_internal_staff_document_cannot_support_customer_policy():
    needs = [{"id": "hours", "need": "Customer opening time", "status": "investigated",
              "investigated": True, "tool_calls": [], "evidence": ["staff_handbook.txt > OPENING"]}]
    value = {"claims": [{"need_id": "hours", "claim": "Opens at a time.", "source": "staff_handbook.txt",
                          "excerpt": "Arrive forty minutes before the door opens."}], "unresolved": []}
    _, error, _ = _validate_and_render_plan(value, needs,
                                            {"staff_handbook.txt": ["Arrive forty minutes before the door opens."]},
                                            {"staff_handbook.txt": ["staff"]})
    assert "internal staff source" in error


async def test_single_call_then_stop():
    llm = ScriptedLLM([call("search_sections", query="wireless internet password"),
                       answer("CONFIRMED: password is on the coaster (faq.txt)\nNOT FOUND IN THE DOCUMENTS: nothing")])
    async with real_toolbox() as box:
        result = await run_react("wifi?", llm, box, emit=QUIET)
    assert result.stop_reason == "final_answer" and result.iterations == 2


async def test_unknown_tool_becomes_observation_and_agent_recovers():
    llm = ScriptedLLM([call("book_table", people=2), call("search_sections", query="reservations"),
                       answer("CONFIRMED: groups of five or more message the day before (faq.txt)")])
    async with real_toolbox() as box:
        result = await run_react("book?", llm, box, emit=QUIET)
    assert result.steps[0].observation_kind == "unknown_tool"
    assert "Available tools" in result.steps[0].observation
    assert result.steps[1].observation_kind == "ok" and result.stop_reason == "final_answer"


async def test_malformed_arguments_are_rejected_or_repaired():
    llm = ScriptedLLM([
        LLMResponse(tool_calls=[ToolCall("search_sections", {"top_k": 2})]),                  # missing query
        LLMResponse(tool_calls=[ToolCall("search_sections", "this is not json")]),             # not JSON
        LLMResponse(tool_calls=[ToolCall("search_sections", {"query": "kids", "top_k": "2"})]),  # "2" -> 2
        answer("CONFIRMED: high chairs (faq.txt)")])
    async with real_toolbox() as box:
        result = await run_react("kids?", llm, box, emit=QUIET)
    kinds = [s.observation_kind for s in result.steps]
    assert kinds == ["bad_arguments", "bad_arguments", "ok"]
    assert "'query' is a required property" in result.steps[0].observation
    assert result.stop_reason == "final_answer"


async def test_tool_exception_is_reported_not_raised():
    class BrokenSession:
        async def list_tools(self):
            real = type("R", (), {})()
            tool = type("T", (), {"name": "search_sections", "description": "", "input_schema":
                                  {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}})()
            real.tools = [tool]
            return real

        async def call_tool(self, name, arguments):
            raise RuntimeError("server crashed")

    box = MCPToolbox(BrokenSession())
    await box.load()
    llm = ScriptedLLM([call("search_sections", query="x"), answer("done"), answer("done again")])
    result = await run_react("q", llm, box, emit=QUIET)
    assert result.steps[0].observation_kind == "tool_error" and "server crashed" in result.steps[0].observation
    assert result.stop_reason == "ungrounded"      # an error is not evidence, so it cannot ground an answer


async def test_max_iterations_gives_safe_stop():
    llm = ScriptedLLM([call("search_sections", query=f"topic {i}") for i in range(10)])
    async with real_toolbox() as box:
        result = await run_react("endless", llm, box, max_steps=3, emit=QUIET)
    assert result.stop_reason == "max_steps" and result.iterations == 3
    assert "couldn't finish within 3 steps" in result.answer
    assert result.steps[-1].next_decision.startswith("STOPPED")


async def test_identical_repeat_call_is_not_executed_twice():
    llm = ScriptedLLM([call("list_documents"), call("list_documents"), answer("CONFIRMED: faq.txt exists")])
    async with real_toolbox() as box:
        result = await run_react("what exists?", llm, box, emit=QUIET)
    assert [s.observation_kind for s in result.steps] == ["ok", "duplicate"]


async def test_answer_before_any_evidence_is_rejected_then_allowed_to_retry():
    llm = ScriptedLLM([answer("Cats are definitely welcome!"),          # ungrounded guess
                       call("search_sections", query="animals"),
                       answer("CONFIRMED: dogs on terrace (faq.txt)\nNOT FOUND IN THE DOCUMENTS: cats")])
    async with real_toolbox() as box:
        result = await run_react("cats?", llm, box, emit=QUIET)
    assert result.stop_reason == "final_answer" and "Cats are definitely" not in result.answer
    assert "have not retrieved any information" in llm.calls[1][-1]["content"]


async def test_persistent_ungrounded_answer_is_replaced_by_safe_message():
    llm = ScriptedLLM([answer("Sure, cats are fine!"), answer("Yes, definitely.")])
    async with real_toolbox() as box:
        result = await run_react("cats?", llm, box, emit=QUIET)
    assert result.stop_reason == "ungrounded" and result.answer == SAFE_NO_ANSWER


async def test_citation_check_flags_files_that_were_never_retrieved():
    llm = ScriptedLLM([call("search_sections", query="wireless internet password", top_k=1),
                       answer("CONFIRMED\n- Wi-Fi is available (faq.txt). Soup is vegan (menu_food.txt)."),
                       answer("CONFIRMED\n- Wi-Fi details are in the returned FAQ (faq.txt).")])
    async with real_toolbox() as box:
        result = await run_react("q", llm, box, emit=QUIET)
    assert result.stop_reason == "final_answer"
    assert result.decisions[-2]["decision"] == "rejected_final"
    assert "menu_food.txt" in result.decisions[-2]["rejection"]
    assert result.iterations == 3


async def test_confirmed_heading_without_colon_still_requires_citation():
    llm = ScriptedLLM([call("search_sections", query="wireless internet password", top_k=1),
                       answer("CONFIRMED\n- Wi-Fi is available."),
                       answer("CONFIRMED\n- Wi-Fi password is on the coaster (faq.txt).")])
    async with real_toolbox() as box:
        result = await run_react("q", llm, box, emit=QUIET)
    assert result.stop_reason == "final_answer"
    assert "no citation" in result.decisions[-2]["rejection"]


async def test_llm_failure_gives_safe_message():
    class Down:
        def chat(self, messages, tools):
            raise ConnectionError("ollama is not running")

    async with real_toolbox() as box:
        result = await run_react("q", Down(), box, emit=QUIET)
    assert result.stop_reason == "llm_error" and result.answer == SAFE_NO_ANSWER
    assert result.decisions[-1]["decision"] == "llm_error"


async def test_context_budget_stops_without_dropping_history():
    llm = ScriptedLLM([answer("should not be called")])
    async with real_toolbox() as box:
        result = await run_react("q" * (MAX_HISTORY_CHARS + 1), llm, box, emit=QUIET)
    assert result.stop_reason == "context_limit"
    assert result.iterations == 0 and not llm.calls
    assert "no messages were silently discarded" in result.warnings[0]
