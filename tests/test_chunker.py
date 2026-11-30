"""Tests for the Part A improvement: section-level chunking with metadata, and the search_sections tool."""

from pathlib import Path

from server.chunker import CATEGORIES, chunk_directory, split_sections
from server.config import CONFIG
from server.main import mcp

DOCS = Path(__file__).parent.parent / "data" / "documents"


def test_every_file_is_split_at_its_headings():
    chunks = chunk_directory(DOCS)
    by_file = {}
    for c in chunks:
        by_file.setdefault(c.metadata["source"], []).append(c)
    assert len(by_file) == 7
    assert len(chunks) == 35
    assert [c.metadata["section"] for c in by_file["faq.txt"]][5] == "ANIMALS"


def test_chunk_text_keeps_title_and_heading_for_context():
    animals = next(c for c in chunk_directory(DOCS) if c.metadata["section"] == "ANIMALS")
    assert animals.text.startswith("The Wandering Kettle - Questions We Get Asked > ANIMALS")
    assert "terrace" in animals.text
    assert "Wi-Fi" not in animals.text and "kettle-guest" not in animals.text   # unrelated topics are gone


def test_metadata_fields_and_categories():
    for c in chunk_directory(DOCS):
        assert set(c.metadata) == {"source", "title", "section", "category", "chunk_index"}
        assert c.metadata["category"] in CATEGORIES
    staff = [c for c in chunk_directory(DOCS) if c.metadata["source"] == "staff_handbook.txt"]
    assert staff and all(c.metadata["category"] == "staff" for c in staff)


def test_file_without_headings_stays_one_chunk():
    chunks = split_sections("notes.txt", "Just a title\n\nplain text with no headings at all.")
    assert len(chunks) == 1 and chunks[0].metadata["section"] == "(whole file)"


async def test_search_sections_returns_focused_cited_sections():
    result = await mcp.call_tool("search_sections", {"query": "dogs on the terrace", "top_k": 3})
    text = result.content[0].text
    assert "source: faq.txt | section: ANIMALS" in text
    assert len(text) < 2000                      # a few sections, not whole files


async def test_category_filter_restricts_results():
    result = await mcp.call_tool("search_sections", {"query": "opening time", "top_k": 5, "category": "staff"})
    text = result.content[0].text
    assert "category: staff" in text
    assert "category: visiting" not in text and "category: menu" not in text


async def test_unknown_category_is_reported_not_crashed():
    result = await mcp.call_tool("search_sections", {"query": "x", "category": "bogus"})
    assert "Unknown category" in result.content[0].text


async def test_relevance_gate_says_nothing_relevant(monkeypatch):
    monkeypatch.setitem(CONFIG, "max_distance", 0.0001)    # stricter than any real hit
    result = await mcp.call_tool("search_sections", {"query": "do you serve cocktails", "top_k": 3})
    assert "No sufficiently relevant passages" in result.content[0].text
