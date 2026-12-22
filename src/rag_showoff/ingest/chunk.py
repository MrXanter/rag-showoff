#!/usr/bin/env python3
"""
Structure-aware chunker for EU legal documents.

Chunks parsed documents on article/recital/section headings with:
- ~400-600 tokens by Qwen3 tokenizer
- 10-15% overlap
- Breadcrumb prefix (title > section path)
- Stable IDs: {doc_id}:{lang}:{section_slug}:{sha1_8}
- Payload metadata (doc_id, celex, lang, title, section, pages, source_url, chunk_index)
"""

import hashlib
import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("chunk")

PARSED_DIR = Path("data/parsed")
CHUNKED_DIR = Path("data/chunked")
MANIFEST_PATH = Path("data/corpus_manifest.yaml")

# Chunking parameters
TARGET_TOKENS = 500
MIN_TOKENS = 350
MAX_TOKENS = 650
OVERLAP_RATIO = 0.12  # 12% overlap


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    celex: str
    lang: str
    lang_code: str
    title: str
    section_path: str  # breadcrumb: "GDPR > Chapter II > Article 5"
    section_title: str
    text: str
    token_count: int
    char_count: int
    page_start: int | None
    page_end: int | None
    source_url: str
    chunk_index: int
    total_chunks: int
    metadata: dict[str, Any]


def load_manifest() -> dict:
    with MANIFEST_PATH.open() as f:
        return yaml.safe_load(f)


def get_tokenizer():
    """Get Qwen3 tokenizer for token counting."""
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B", trust_remote_code=True)
    except Exception as e:
        logger.warning(f"Could not load Qwen3 tokenizer: {e}, using rough estimation")
        return None


# Cache tokenizer encodes for performance
_tokenizer_cache: dict[str, int] = {}


def count_tokens(text: str, tokenizer) -> int:
    """Count tokens in text with caching."""
    if not text:
        return 0
    # Use first 100 chars + length as cache key (good enough for deduplication)
    key = text[:100] + str(len(text))
    if key in _tokenizer_cache:
        return _tokenizer_cache[key]

    if tokenizer:
        try:
            count = len(tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            count = max(1, len(text) // 4)
    else:
        count = max(1, len(text) // 4)

    _tokenizer_cache[key] = count
    return count


def slugify(text: str, max_len: int = 64) -> str:
    """Create URL-safe slug from text."""
    slug = re.sub(r"[^\w\s-]", "", text.lower())
    slug = re.sub(r"[\s_]+", "-", slug)
    slug = slug.strip("-")
    return slug[:max_len]


def sha1_8(text: str) -> str:
    """First 8 chars of SHA1 hash."""
    return hashlib.sha1(text.encode()).hexdigest()[:8]


def extract_short_title(full_title: str) -> str:
    """Extract short title from full EU regulation title."""
    # Try to get "GDPR", "AI Act", "DMA", etc.
    if "General Data Protection Regulation" in full_title or "GDPR" in full_title:
        return "GDPR"
    if "Artificial Intelligence Act" in full_title or "AI Act" in full_title:
        return "AI Act"
    if "Digital Markets Act" in full_title or "DMA" in full_title:
        return "DMA"
    if "Digital Services Act" in full_title or "DSA" in full_title:
        return "DSA"
    if "Data Governance Act" in full_title:
        return "Data Governance Act"
    if "ePrivacy" in full_title:
        return "ePrivacy"
    if "Law Enforcement Directive" in full_title:
        return "LED"
    if "Cyber Resilience" in full_title:
        return "Cyber Resilience Act"
    if "Data Act" in full_title:
        return "Data Act"
    if "Chips Act" in full_title:
        return "Chips Act"
    if "Interoperable Europe" in full_title:
        return "Interoperable Europe Act"
    if "European Media Freedom" in full_title:
        return "Media Freedom Act"
    if "AI Liability" in full_title:
        return "AI Liability Directive"
    if "Product Liability" in full_title:
        return "Product Liability Directive"
    if "Consumer Rights" in full_title:
        return "Consumer Rights Directive"
    if "Copyright" in full_title:
        return "Copyright Directive"
    if "Audiovisual Media" in full_title:
        return "AVMS Directive"
    if "Electronic Communications" in full_title:
        return "EECC"
    if "Free Flow" in full_title:
        return "Free Flow of Data"
    if "Open Data" in full_title:
        return "Open Data Directive"
    if "EUDPR" in full_title:
        return "EUDPR"
    if "Adequacy" in full_title:
        return "Adequacy Decision"
    if "Standard Contractual" in full_title:
        return "SCCs"
    if "Health Data Space" in full_title:
        return "EHDS"
    if "White Paper" in full_title:
        return "AI White Paper"
    if "AI for Europe" in full_title:
        return "AI for Europe"
    if "Data Strategy" in full_title:
        return "EU Data Strategy"
    if "High Performance Computing" in full_title:
        return "Digital Europe Programme"
    if "ENISA" in full_title:
        return "Cybersecurity Act"
    if "DORA" in full_title:
        return "DORA"
    if "Boosting" in full_title:
        return "AI Innovation"
    if "Geo-blocking" in full_title:
        return "Geo-blocking Regulation"
    if "E-Commerce" in full_title:
        return "E-Commerce Directive"
    if "P2B" in full_title or "fairness and transparency" in full_title:
        return "P2B Regulation"
    if "Cross-border parcel" in full_title:
        return "Parcel Regulation"
    if "Russia" in full_title or "sanctions" in full_title.lower():
        return "Russia Sanctions"
    if "NIS" in full_title or "cybersecurity" in full_title.lower():
        return "NIS2 Directive"

    # Fallback: first 3-4 words
    words = full_title.split()[:4]
    return " ".join(words)


def build_section_path(doc_title: str, section_titles: list[str]) -> str:
    """Build breadcrumb path from short document title and section hierarchy."""
    short_title = extract_short_title(doc_title)
    parts = [short_title]
    parts.extend(section_titles[:3])  # Limit depth
    return " > ".join(parts)


def split_text_into_chunks(
    text: str,
    tokenizer,
    target_tokens: int = TARGET_TOKENS,
    overlap_ratio: float = OVERLAP_RATIO,
) -> list[str]:
    """Split text into overlapping chunks of ~target_tokens."""
    if not text.strip():
        return []

    # Split by paragraphs first
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        paragraphs = [text]

    chunks = []
    current_chunk = []
    current_tokens = 0
    overlap_tokens = int(target_tokens * overlap_ratio)

    for para in paragraphs:
        para_tokens = count_tokens(para, tokenizer)

        # If single paragraph exceeds max, split it by sentences
        if para_tokens > MAX_TOKENS:
            if current_chunk:
                chunks.append("\n\n".join(current_chunk))
                current_chunk = []
                current_tokens = 0

            # Split long paragraph by sentences
            sentences = re.split(r"(?<=[.!?])\s+", para)
            sent_chunk = []
            sent_tokens = 0
            for sent in sentences:
                sent_tok = count_tokens(sent, tokenizer)
                if sent_tokens + sent_tok > target_tokens and sent_chunk:
                    chunks.append(" ".join(sent_chunk))
                    # Keep overlap - last sentence
                    overlap_text = sent_chunk[-1] if sent_chunk else ""
                    sent_chunk = [overlap_text, sent] if overlap_text else [sent]
                    sent_tokens = count_tokens(overlap_text, tokenizer) + sent_tok
                else:
                    sent_chunk.append(sent)
                    sent_tokens += sent_tok
            if sent_chunk:
                chunks.append(" ".join(sent_chunk))
            continue

        # Normal paragraph accumulation
        if current_tokens + para_tokens > target_tokens and current_chunk:
            chunks.append("\n\n".join(current_chunk))

            # Create overlap from end of current chunk
            overlap_text = "\n\n".join(current_chunk)
            overlap_tok = count_tokens(overlap_text, tokenizer)
            if overlap_tok > overlap_tokens:
                words = overlap_text.split()
                lo, hi = 0, len(words)
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    test_text = " ".join(words[mid:])
                    if count_tokens(test_text, tokenizer) <= overlap_tokens:
                        lo = mid
                    else:
                        hi = mid - 1
                overlap_text = " ".join(words[lo:])
            current_chunk = [overlap_text, para]
            current_tokens = count_tokens(overlap_text, tokenizer) + para_tokens
        else:
            current_chunk.append(para)
            current_tokens += para_tokens

    if current_chunk:
        chunks.append("\n\n".join(current_chunk))

    # Filter out too-small chunks (merge with previous)
    final_chunks = []
    for chunk in chunks:
        tok = count_tokens(chunk, tokenizer)
        if tok < MIN_TOKENS and final_chunks:
            final_chunks[-1] += "\n\n" + chunk
        else:
            final_chunks.append(chunk)

    return final_chunks


def chunk_document(parsed_doc: dict, tokenizer, source_url: str) -> list[Chunk]:
    """Chunk a parsed document into overlapping chunks with breadcrumbs."""
    doc_id = parsed_doc["doc_id"]
    celex = parsed_doc["celex"]
    lang = parsed_doc["lang"]
    lang_code = parsed_doc["lang_code"]
    doc_title = parsed_doc["title"]
    theme = parsed_doc.get("theme", "")

    sections = parsed_doc.get("sections", [])
    if not sections:
        logger.warning(f"  No sections to chunk for {doc_id} [{lang}]")
        return []

    all_chunks = []

    for section in sections:
        section_title = section.get("title", "").strip()
        section_text = section.get("text", "").strip()
        if not section_text or len(section_text) < 50:
            continue

        page_start = section.get("page_start")
        page_end = section.get("page_end")

        # Build section path (breadcrumb)
        section_path = build_section_path(doc_title, [section_title])

        # Split section text into chunks
        text_chunks = split_text_into_chunks(section_text, tokenizer)

        for chunk_idx, chunk_text in enumerate(text_chunks):
            token_count = count_tokens(chunk_text, tokenizer)
            char_count = len(chunk_text)

            # Generate stable chunk ID
            chunk_content_hash = sha1_8(
                f"{doc_id}:{lang}:{section_title}:{chunk_idx}:{chunk_text[:100]}"
            )
            section_slug = slugify(section_title)
            chunk_id = f"{doc_id}:{lang}:{section_slug}:{chunk_content_hash}"

            chunk = Chunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                celex=celex,
                lang=lang,
                lang_code=lang_code,
                title=doc_title,
                section_path=section_path,
                section_title=section_title,
                text=chunk_text,
                token_count=token_count,
                char_count=char_count,
                page_start=page_start,
                page_end=page_end,
                source_url=source_url,
                chunk_index=chunk_idx,
                total_chunks=len(text_chunks),
                metadata={
                    "parser": parsed_doc.get("parser", "unknown"),
                    "theme": theme,
                },
            )
            all_chunks.append(chunk)

    return all_chunks


def save_chunks(chunks: list[Chunk], out_path: Path):
    """Save chunks as JSONL (one chunk per line)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")


def load_parsed(doc_id: str, lang: str) -> dict | None:
    """Load parsed document JSON."""
    path = PARSED_DIR / doc_id / f"{lang}.json"
    if not path.exists():
        return None
    with path.open() as f:
        return json.load(f)


def get_source_url(manifest: dict, doc_id: str, lang: str) -> str:
    """Get source URL from manifest."""
    for doc in manifest["documents"]:
        if doc["doc_id"] == doc_id:
            return doc["languages"].get(lang, {}).get("source_url", "")
    return ""


def main():
    logger.info("=" * 60)
    logger.info("EU Legal Corpus Chunker (Qwen3 tokenizer)")
    logger.info("=" * 60)

    manifest = load_manifest()
    documents = manifest["documents"]

    tokenizer = get_tokenizer()
    if tokenizer:
        logger.info(f"Using Qwen3 tokenizer: {tokenizer.__class__.__name__}")
    else:
        logger.warning("Using rough token estimation (~4 chars/token)")

    total_docs = len(documents)
    total_chunks = 0
    total_tokens = 0

    for i, doc in enumerate(documents, 1):
        doc_id = doc["doc_id"]
        logger.info(f"\n[{i}/{total_docs}] {doc_id} ({doc['celex']}) [{doc['theme']}]")

        for lang in ["en", "de", "fr"]:
            parsed = load_parsed(doc_id, lang)
            if not parsed:
                logger.warning(f"  {lang}: no parsed data, skipping")
                continue

            source_url = get_source_url(manifest, doc_id, lang)
            chunks = chunk_document(parsed, tokenizer, source_url)
            if not chunks:
                logger.warning(f"  {lang}: no chunks produced")
                continue

            out_path = CHUNKED_DIR / doc_id / f"{lang}.jsonl"
            save_chunks(chunks, out_path)

            lang_tokens = sum(c.token_count for c in chunks)
            total_chunks += len(chunks)
            total_tokens += lang_tokens

            logger.info(f"  {lang}: {len(chunks)} chunks, {lang_tokens} tokens")

    logger.info("\n" + "=" * 60)
    logger.info("Chunking Summary")
    logger.info("=" * 60)
    logger.info(f"Documents: {total_docs}")
    logger.info(f"Total chunks: {total_chunks}")
    logger.info(f"Total tokens: {total_tokens}")
    logger.info(f"Avg tokens/chunk: {total_tokens // total_chunks if total_chunks else 0}")
    logger.info(f"Avg chunks/doc-lang: {total_chunks / (total_docs * 3) if total_docs else 0:.1f}")
    logger.info("✅ Chunking complete!")


if __name__ == "__main__":
    main()
