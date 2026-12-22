#!/usr/bin/env python3
"""
Parse EU legal documents using Docling (primary) with PyMuPDF fallback,
plus custom HTML parser for EUR-Lex Official Journal format.

Outputs normalized markdown/JSON per doc-language to data/parsed/{doc_id}/{lang}.json
with headings, tables, page numbers, title, and structure.
"""

import json
import logging
import re
import sys
import time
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
logger = logging.getLogger("parse")

RAW_DIR = Path("data/raw")
PARSED_DIR = Path("data/parsed")
MANIFEST_PATH = Path("data/corpus_manifest.yaml")


@dataclass
class ParsedSection:
    level: int
    title: str
    text: str
    page_start: int | None = None
    page_end: int | None = None


@dataclass
class ParsedTable:
    caption: str | None
    headers: list[str]
    rows: list[list[str]]
    page: int | None = None


@dataclass
class ParsedDocument:
    doc_id: str
    celex: str
    theme: str
    lang: str
    lang_code: str
    title: str
    source_file: str
    source_type: str  # "html" or "pdf"
    parsed_at: str
    parser: str  # "docling", "pymupdf", "oj_html"
    sections: list[ParsedSection]
    tables: list[ParsedTable]
    page_count: int
    warnings: list[str]
    stats: dict[str, Any]


def load_manifest() -> dict:
    with MANIFEST_PATH.open() as f:
        return yaml.safe_load(f)


def get_source_files(doc: dict, lang: str) -> tuple[Path, str]:
    """Get source file path and type for a document/language."""
    lang_info = doc["languages"][lang]
    path = Path(lang_info["file_path"])
    ftype = lang_info["file_type"]
    return path, ftype


def parse_with_docling(
    file_path: Path, file_type: str
) -> tuple[list[ParsedSection], list[ParsedTable], int, list[str]]:
    """Parse using Docling. Returns (sections, tables, page_count, warnings)."""
    warnings = []
    try:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter
    except ImportError:
        warnings.append("Docling not installed")
        return [], [], 0, warnings

    try:
        if file_type == "pdf":
            pipeline_options = PdfPipelineOptions()
            pipeline_options.do_table_structure = True
            pipeline_options.table_structure_options.do_cell_matching = True
            converter = DocumentConverter(format_options={InputFormat.PDF: pipeline_options})
        else:
            # HTML/XHTML
            converter = DocumentConverter()

        result = converter.convert(str(file_path))
        docling_doc = result.document

        # Extract sections from headings
        sections = []
        for heading in docling_doc.headings:
            heading_text = ""
            for item in docling_doc.iterate_items():
                if hasattr(item, "parent") and item.parent == heading:
                    heading_text += item.text + "\n"
                elif item == heading:
                    pass

            sections.append(
                ParsedSection(
                    level=heading.level,
                    title=heading.text,
                    text=heading_text.strip(),
                    page_start=heading.prov[0].page_no if heading.prov else None,
                    page_end=None,
                )
            )

        # Extract tables
        tables = []
        for table in docling_doc.tables:
            table_data = table.export_to_dataframe()
            headers = table_data.columns.tolist()
            rows = table_data.values.tolist()
            caption = table.caption.text if table.caption else None

            tables.append(
                ParsedTable(
                    caption=caption,
                    headers=headers,
                    rows=rows,
                    page=table.prov[0].page_no if table.prov else None,
                )
            )

        page_count = max((s.page_start or 0) for s in sections) if sections else 1

        return sections, tables, page_count, warnings

    except Exception as e:
        warnings.append(f"Docling parse error: {type(e).__name__}: {e}")
        return [], [], 0, warnings


def parse_with_oj_html(
    file_path: Path,
) -> tuple[list[ParsedSection], list[ParsedTable], int, list[str]]:
    """Parse EUR-Lex Official Journal HTML using BeautifulSoup.

    The HTML has structure:
    - <div class="eli-main-title"> with <p class="oj-doc-ti"> for document title
    - <div class="eli-subdivision" id="..."> for sections/articles/recitals
    - Headings in <p class="oj-doc-ti"> or <p class="oj-ti-..."> within subdivisions
    - Content in <p class="oj-normal">, <p class="oj-l">, etc.
    - Tables with class "oj-table" or similar
    """
    warnings = []
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        warnings.append("BeautifulSoup not installed")
        return [], [], 0, warnings

    try:
        html = file_path.read_text(encoding="utf-8", errors="replace")
        soup = BeautifulSoup(html, "lxml")

        sections = []
        tables = []

        # Extract document title from eli-main-title
        main_title_div = soup.find("div", class_="eli-main-title")
        if main_title_div:
            title_parts = main_title_div.find_all("p", class_="oj-doc-ti")
            _ = " ".join(p.get_text(strip=True) for p in title_parts)

        # Find all subdivisions (articles, recitals, chapters, etc.)
        subdivisions = soup.find_all("div", class_="eli-subdivision")

        # Also look for other structural elements
        if not subdivisions:
            # Try finding by id pattern like cit_1, tit_1, etc.
            pattern = re.compile(r"^(cit|tit|chp|sec|art|rec|ann)_\d+")
            subdivisions = soup.find_all("div", id=pattern)

        for section_counter, subdiv in enumerate(subdivisions, 1):
            # Get the heading/title for this subdivision
            # Look for oj-doc-ti, oj-ti-art, oj-ti-rec, oj-ti-chp, etc.
            heading_elem = subdiv.find("p", class_=re.compile(r"oj-ti|oj-doc-ti"))
            section_title = (
                heading_elem.get_text(strip=True) if heading_elem else f"Section {section_counter}"
            )

            # Determine level from class or id
            level = 1
            if "id" in subdiv.attrs:
                id_val = subdiv["id"]
                if isinstance(id_val, str):
                    if id_val.startswith("art_") or id_val.startswith("rec_"):
                        level = 2
                    elif id_val.startswith("chp_") or id_val.startswith("sec_"):
                        level = 1

            # Extract all text content from this subdivision
            # Get paragraphs with content classes
            content_class_pattern = re.compile(r"oj-normal|oj-l|oj-sti|oj-tt|oj-ti")
            content_paragraphs = subdiv.find_all("p", class_=content_class_pattern)
            # Exclude the heading itself
            content_text = []
            for p in content_paragraphs:
                if p != heading_elem:
                    txt = p.get_text(strip=True)
                    if txt:
                        content_text.append(txt)

            # Also get any other text nodes that aren't in specific classes
            if not content_text:
                # Fallback: get all text from the subdivision
                all_text = subdiv.get_text(separator="\n", strip=True)
                # Remove the title from the beginning
                if all_text.startswith(section_title):
                    all_text = all_text[len(section_title) :].strip()
                if all_text:
                    content_text = [all_text]

            section_text = "\n".join(content_text)

            # Only add sections with meaningful content
            if section_text.strip() and len(section_text) > 20:
                sections.append(
                    ParsedSection(
                        level=level,
                        title=section_title,
                        text=section_text,
                        page_start=None,  # HTML doesn't have page numbers
                        page_end=None,
                    )
                )

        # Extract tables
        for table in soup.find_all("table", class_=re.compile(r"oj-table|table")):
            # Simple table extraction
            headers = []
            rows = []
            caption_elem = table.find("caption")
            caption = caption_elem.get_text(strip=True) if caption_elem else None

            # Get headers from thead or first row
            thead = table.find("thead")
            if thead:
                for th in thead.find_all("th"):
                    headers.append(th.get_text(strip=True))

            tbody = table.find("tbody") or table
            for tr in tbody.find_all("tr"):
                cells = tr.find_all(["td", "th"])
                row = [cell.get_text(strip=True) for cell in cells]
                if row and not headers:
                    headers = row
                elif row:
                    rows.append(row)

            if headers or rows:
                tables.append(
                    ParsedTable(
                        caption=caption,
                        headers=headers,
                        rows=rows,
                        page=None,
                    )
                )

        # If no sections found, try a more general approach
        if not sections:
            # Look for any numbered sections/articles
            for elem in soup.find_all(["p", "div"], class_=re.compile(r"oj-ti|oj-doc-ti|oj-sti")):
                txt = elem.get_text(strip=True)
                if re.match(r"^(Article|Recital|Chapter|Section|Annex)\s+\d+", txt, re.I):
                    # Get following siblings until next heading
                    content = []
                    for sib in elem.find_next_siblings():
                        if sib.name in ["p", "div"] and "oj-ti" in sib.get("class", []):
                            break
                        if sib.name in ["p", "div"]:
                            t = sib.get_text(strip=True)
                            if t:
                                content.append(t)
                    if content:
                        sections.append(
                            ParsedSection(
                                level=2,
                                title=txt,
                                text="\n".join(content),
                                page_start=None,
                                page_end=None,
                            )
                        )

        # Estimate page count from section count (rough heuristic)
        page_count = max(1, len(sections) // 5)

        return sections, tables, page_count, warnings

    except Exception as e:
        warnings.append(f"OJ HTML parse error: {type(e).__name__}: {e}")
        return [], [], 0, warnings


def parse_with_pymupdf(
    file_path: Path,
) -> tuple[list[ParsedSection], list[ParsedTable], int, list[str]]:
    """Parse using PyMuPDF (fitz). Returns (sections, tables, page_count, warnings)."""
    warnings = []
    try:
        import fitz
    except ImportError:
        warnings.append("PyMuPDF not installed")
        return [], [], 0, warnings

    try:
        doc = fitz.open(str(file_path))
        page_count = doc.page_count

        sections = []
        tables = []

        for page_num in range(page_count):
            page = doc[page_num]
            text = page.get_text("text")
            lines = text.split("\n")
            current_section = None
            section_text = []

            for line in lines:
                stripped = line.strip()
                if not stripped:
                    continue
                if (stripped.isupper() and len(stripped) < 100) or (
                    stripped[0].isdigit() and "." in stripped[:10] and len(stripped) < 150
                ):
                    if current_section:
                        sections.append(
                            ParsedSection(
                                level=1,
                                title=current_section,
                                text="\n".join(section_text).strip(),
                                page_start=page_num + 1,
                                page_end=page_num + 1,
                            )
                        )
                    current_section = stripped
                    section_text = []
                else:
                    section_text.append(line)

            if current_section:
                sections.append(
                    ParsedSection(
                        level=1,
                        title=current_section,
                        text="\n".join(section_text).strip(),
                        page_start=page_num + 1,
                        page_end=page_num + 1,
                    )
                )

            # Extract tables
            try:
                tabs = page.find_tables()
                for table in tabs:
                    tbl_data = table.extract()
                    if tbl_data:
                        headers = tbl_data[0] if tbl_data else []
                        rows = tbl_data[1:] if len(tbl_data) > 1 else []
                        tables.append(
                            ParsedTable(
                                caption=None,
                                headers=[str(h) for h in headers],
                                rows=[[str(c) for c in row] for row in rows],
                                page=page_num + 1,
                            )
                        )
            except Exception:
                pass

        doc.close()
        return sections, tables, page_count, warnings

    except Exception as e:
        warnings.append(f"PyMuPDF parse error: {type(e).__name__}: {e}")
        return [], [], 0, warnings


def parse_document(doc_id: str, doc: dict, lang: str) -> ParsedDocument:
    """Parse a single document in a single language."""
    lang_info = doc["languages"][lang]
    title = doc["titles"].get(lang, "")
    source_file = lang_info["file_path"]
    source_type = lang_info["file_type"]
    lang_code = {"en": "eng", "de": "deu", "fr": "fra"}[lang]

    file_path = Path(source_file)
    if not file_path.exists():
        raise FileNotFoundError(f"Source file not found: {source_file}")

    logger.info(f"  Parsing {doc_id} [{lang}] ({source_type.upper()})")

    # Choose parser based on file type
    parser_used = "docling"
    sections, tables, page_count, warnings = [], [], 0, []

    if source_type == "html":
        # Try custom OJ HTML parser first
        logger.info("    Trying OJ HTML parser...")
        sections, tables, page_count, warnings = parse_with_oj_html(file_path)
        parser_used = "oj_html"

        # Fallback to Docling if OJ parser failed
        if not sections:
            logger.info("    OJ HTML produced no sections, trying Docling...")
            parser_used = "docling"
            sections, tables, page_count, docling_warnings = parse_with_docling(
                file_path, source_type
            )
            warnings.extend(docling_warnings)
    else:
        # PDF: try Docling first
        sections, tables, page_count, warnings = parse_with_docling(file_path, source_type)

        # Fallback to PyMuPDF if Docling failed
        if not sections:
            logger.info("    Docling produced no sections, trying PyMuPDF...")
            parser_used = "pymupdf"
            sections, tables, page_count, pymupdf_warnings = parse_with_pymupdf(file_path)
            warnings.extend(pymupdf_warnings)

    # Final check
    if not sections:
        warnings.append("No sections extracted by any parser")

    # Build stats
    total_chars = sum(len(s.text) for s in sections)
    total_words = sum(len(s.text.split()) for s in sections)

    stats = {
        "sections": len(sections),
        "tables": len(tables),
        "pages": page_count,
        "total_chars": total_chars,
        "total_words": total_words,
        "avg_section_chars": total_chars // len(sections) if sections else 0,
    }

    parsed = ParsedDocument(
        doc_id=doc_id,
        celex=doc["celex"],
        theme=doc["theme"],
        lang=lang,
        lang_code=lang_code,
        title=title,
        source_file=source_file,
        source_type=source_type,
        parsed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        parser=parser_used,
        sections=sections,
        tables=tables,
        page_count=page_count,
        warnings=warnings,
        stats=stats,
    )

    logger.info(
        f"    {parser_used}: {len(sections)} sections, "
        f"{len(tables)} tables, {page_count} pages, {len(warnings)} warnings"
    )
    return parsed


def save_parsed(parsed: ParsedDocument, out_path: Path):
    """Save parsed document as JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = asdict(parsed)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main():
    logger.info("=" * 60)
    logger.info("EU Legal Corpus Parser (OJ HTML + Docling + PyMuPDF)")
    logger.info("=" * 60)

    manifest = load_manifest()
    documents = manifest["documents"]

    total_docs = len(documents)
    total_langs = 3
    parsed_count = 0
    failed_count = 0

    for i, doc in enumerate(documents, 1):
        doc_id = doc["doc_id"]
        logger.info(f"\n[{i}/{total_docs}] {doc_id} ({doc['celex']}) [{doc['theme']}]")

        for lang in ["en", "de", "fr"]:
            out_path = PARSED_DIR / doc_id / f"{lang}.json"

            # Skip if already parsed (idempotent)
            if out_path.exists():
                logger.info(f"  {lang}: already parsed, skipping")
                parsed_count += 1
                continue

            try:
                parsed = parse_document(doc_id, doc, lang)
                save_parsed(parsed, out_path)
                parsed_count += 1
            except Exception as e:
                logger.error(f"  {lang}: FAILED - {type(e).__name__}: {e}")
                failed_count += 1

    logger.info("\n" + "=" * 60)
    logger.info("Parse Summary")
    logger.info("=" * 60)
    logger.info(f"Total documents: {total_docs}")
    logger.info(f"Total language variants: {total_docs * total_langs}")
    logger.info(f"Successfully parsed: {parsed_count}")
    logger.info(f"Failed: {failed_count}")

    if failed_count > 0:
        logger.warning(f"⚠️  {failed_count} parse failures")
        sys.exit(1)
    else:
        logger.info("✅ All documents parsed successfully!")


if __name__ == "__main__":
    main()
