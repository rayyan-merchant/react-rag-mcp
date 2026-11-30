"""
Section-level chunking with metadata (the Part A retrieval improvement).

The starter indexes ONE FILE = ONE DOCUMENT. Every café file bundles several
unrelated topics, so a question about the terrace is answered with the whole
FAQ (Wi-Fi, payment, lost property ...) and one 'document vector' has to
average all of those topics together.

Every file in data/documents/ uses the same layout:

    Title line
    <blank>
    ALL-CAPS HEADING
    <blank>
    body text ...

so a chunk = one heading + its body. Each chunk keeps the file title for
context and carries metadata (source, section, category, position) that the
server can use for filtering and for citations.
"""

import re
from dataclasses import dataclass
from pathlib import Path

# A heading is a line made only of capitals, spaces and light punctuation.
HEADING = re.compile(r"^[A-Z][A-Z0-9 ?&/,'\-]{2,}$")

# Which kind of information each file holds. Used as a metadata filter.
CATEGORY_BY_FILE = {
    "menu_drinks.txt": "menu",
    "menu_food.txt": "menu",
    "allergens.txt": "dietary",
    "hours_access.txt": "visiting",
    "faq.txt": "visiting",
    "staff_handbook.txt": "staff",
    "story.txt": "about",
}
CATEGORIES = sorted(set(CATEGORY_BY_FILE.values()))


@dataclass
class Chunk:
    id: str
    text: str          # what gets embedded and returned (title > heading + body)
    metadata: dict


def split_sections(filename: str, content: str) -> list[Chunk]:
    """Split one document into heading-delimited chunks."""
    lines = content.strip().splitlines()
    title = lines[0].strip() if lines else filename
    category = CATEGORY_BY_FILE.get(filename, "other")

    sections: list[tuple[str, list[str]]] = []
    heading, body = None, []
    for line in lines[1:]:
        if HEADING.match(line.strip()):
            if heading is not None:
                sections.append((heading, body))
            heading, body = line.strip(), []
        elif heading is not None:
            body.append(line)
        # text before the first heading (rare) is ignored
    if heading is not None:
        sections.append((heading, body))

    if not sections:  # no headings at all: keep the file as a single chunk
        return [Chunk(f"{filename}#0", content.strip(),
                      {"source": filename, "title": title, "section": "(whole file)",
                       "category": category, "chunk_index": 0})]

    chunks = []
    for i, (heading, body) in enumerate(sections):
        text = "\n".join(body).strip()
        chunks.append(Chunk(
            id=f"{filename}#{i}",
            text=f"{title} > {heading}\n{text}",
            metadata={"source": filename, "title": title, "section": heading,
                      "category": category, "chunk_index": i},
        ))
    return chunks


def chunk_directory(documents_path: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for txt_file in sorted(documents_path.glob("*.txt")):
        chunks.extend(split_sections(txt_file.name, txt_file.read_text(encoding="utf-8")))
    return chunks
