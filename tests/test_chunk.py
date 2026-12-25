import json
import re
from pathlib import Path
from typing import Any

import pytest

from rag_showoff.ingest.chunk import (
    MAX_TOKENS,
    MIN_TOKENS,
    OVERLAP_RATIO,
    TARGET_TOKENS,
    build_section_path,
    chunk_document,
    extract_short_title,
    sha1_8,
    slugify,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHUNKED_DIR = PROJECT_ROOT / "data" / "chunked"
CHUNK_ID_RE = re.compile(r"^[^:]+:[a-z]{2}:[^:]*:[0-9a-f]{8}$")
REQUIRED_CHUNK_FIELDS = (
    "chunk_id",
    "doc_id",
    "celex",
    "lang",
    "title",
    "section_path",
    "section_title",
    "page_start",
    "page_end",
    "source_url",
    "chunk_index",
    "total_chunks",
)


class WhitespaceTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return text.split()


def _synthetic_parsed_doc() -> dict[str, Any]:
    text = "\n\n".join(" ".join(f"s{i}t{j}" for j in range(120)) for i in range(4))
    return {
        "doc_id": "synthetic_doc",
        "celex": "32016R0679",
        "lang": "en",
        "lang_code": "eng",
        "title": "General Data Protection Regulation (GDPR)",
        "theme": "data_protection",
        "parser": "oj_html",
        "sections": [
            {
                "title": "Article 5",
                "text": text,
                "page_start": 1,
                "page_end": 2,
            }
        ],
    }


@pytest.fixture(scope="module")
def chunks() -> list[dict[str, Any]]:
    files = sorted(CHUNKED_DIR.glob("*/*.jsonl"))
    assert files, f"No chunk files found under {CHUNKED_DIR}"
    rows: list[dict[str, Any]] = []
    for path in files:
        with path.open(encoding="utf-8") as fh:
            rows.extend(json.loads(line) for line in fh if line.strip())
    assert rows, "Chunk files are empty"
    return rows


def test_token_bound_constants() -> None:
    assert (MIN_TOKENS, TARGET_TOKENS, MAX_TOKENS) == (350, 500, 650)
    assert MIN_TOKENS < TARGET_TOKENS < MAX_TOKENS
    assert pytest.approx(0.12) == OVERLAP_RATIO


def test_chunk_document_respects_token_bounds() -> None:
    chunks = chunk_document(
        _synthetic_parsed_doc(),
        WhitespaceTokenizer(),
        "https://example.com/act",
    )

    assert len(chunks) == 1
    chunk = chunks[0]
    assert MIN_TOKENS <= chunk.token_count <= MAX_TOKENS
    assert chunk.token_count == len(chunk.text.split())
    assert chunk.char_count == len(chunk.text)


def test_chunk_document_ids_are_deterministic() -> None:
    first = chunk_document(
        _synthetic_parsed_doc(),
        WhitespaceTokenizer(),
        "https://example.com/act",
    )
    second = chunk_document(
        _synthetic_parsed_doc(),
        WhitespaceTokenizer(),
        "https://example.com/act",
    )

    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]

    chunk = first[0]
    content = (
        f"{chunk.doc_id}:{chunk.lang}:{chunk.section_title}:{chunk.chunk_index}:{chunk.text[:100]}"
    )
    expected_id = f"{chunk.doc_id}:{chunk.lang}:{slugify(chunk.section_title)}:{sha1_8(content)}"
    assert chunk.chunk_id == expected_id
    assert CHUNK_ID_RE.match(chunk.chunk_id)


def test_corpus_chunks_have_no_empty_content(chunks: list[dict[str, Any]]) -> None:
    for row in chunks:
        assert row["text"].strip()
        assert row["token_count"] > 0
        assert row["char_count"] == len(row["text"])


def test_corpus_chunk_ids_are_stable(chunks: list[dict[str, Any]]) -> None:
    for row in chunks:
        content = (
            f"{row['doc_id']}:{row['lang']}:{row['section_title']}:"
            f"{row['chunk_index']}:{row['text'][:100]}"
        )
        expected_id = (
            f"{row['doc_id']}:{row['lang']}:{slugify(row['section_title'])}:{sha1_8(content)}"
        )
        assert row["chunk_id"] == expected_id
        assert CHUNK_ID_RE.match(row["chunk_id"])


def test_corpus_chunk_metadata_is_complete(chunks: list[dict[str, Any]]) -> None:
    string_fields = (
        "chunk_id",
        "doc_id",
        "celex",
        "lang",
        "lang_code",
        "section_path",
        "section_title",
        "source_url",
    )
    for row in chunks:
        for field in REQUIRED_CHUNK_FIELDS:
            assert field in row
        for field in string_fields:
            assert isinstance(row[field], str)
            assert row[field].strip()
        assert isinstance(row["title"], str)
        assert isinstance(row["text"], str)
        assert isinstance(row["chunk_index"], int)
        assert isinstance(row["total_chunks"], int)
        assert 0 <= row["chunk_index"] < row["total_chunks"]
        assert isinstance(row["token_count"], int)
        assert isinstance(row["char_count"], int)

        page_start = row["page_start"]
        page_end = row["page_end"]
        if page_start is None:
            assert page_end is None
        else:
            assert isinstance(page_start, int)
            assert isinstance(page_end, int)
            assert page_start <= page_end


def test_corpus_chunk_breadcrumb_prefix_present(chunks: list[dict[str, Any]]) -> None:
    for row in chunks:
        section_path = row["section_path"]
        short_title = extract_short_title(row["title"])
        assert section_path == build_section_path(row["title"], [row["section_title"]])
        if short_title:
            assert section_path.startswith(f"{short_title} > ")
        parts = section_path.split(" > ")
        assert len(parts) >= 2
        assert parts[0] == short_title
        assert parts[-1] == row["section_title"]
