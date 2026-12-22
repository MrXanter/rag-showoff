#!/usr/bin/env python3
"""
Fetch EU legal/policy corpus from EUR-Lex/CELLAR.

Idempotent, checksummed fetcher for EN, DE, FR versions.
Saves HTML (primary) and metadata XML to data/raw/{doc_id}/{lang}.{ext}
"""

import hashlib
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import yaml

# Corpus definition: 36 documents across 3 themes
CORPUS = [
    # DATA PROTECTION (12)
    {"doc_id": "dp01_gdpr", "celex": "32016R0679", "theme": "data_protection"},
    {"doc_id": "dp02_led", "celex": "32016L0680", "theme": "data_protection"},
    {"doc_id": "dp03_eudpr", "celex": "32018R1725", "theme": "data_protection"},
    {"doc_id": "dp04_eprivacy_dir", "celex": "32002L0058", "theme": "data_protection"},
    {"doc_id": "dp05_dsa_data", "celex": "32022R0868", "theme": "data_protection"},
    {"doc_id": "dp06_eudpr_recast", "celex": "32023R2854", "theme": "data_protection"},
    {"doc_id": "dp07_open_data", "celex": "32019L1024", "theme": "data_protection"},
    {"doc_id": "dp08_free_flow", "celex": "32018R1807", "theme": "data_protection"},
    {"doc_id": "dp09_eprivacy_reg", "celex": "32018L1972", "theme": "data_protection"},
    {"doc_id": "dp10_adequacy", "celex": "32023D1795", "theme": "data_protection"},
    {"doc_id": "dp11_scc", "celex": "32021D0914", "theme": "data_protection"},
    {"doc_id": "dp12_data_gov", "celex": "32025R0327", "theme": "data_protection"},
    # AI (12)
    {"doc_id": "ai01_ai_act", "celex": "32024R1689", "theme": "ai"},
    {"doc_id": "ai02_ai_liability", "celex": "52022PC0496", "theme": "ai"},
    {"doc_id": "ai03_ai_act_final", "celex": "32024L2853", "theme": "ai"},
    {"doc_id": "ai04_white_paper_ai", "celex": "52020DC0065", "theme": "ai"},
    {"doc_id": "ai05_ai_for_europe", "celex": "52018DC0237", "theme": "ai"},
    {"doc_id": "ai06_data_strategy", "celex": "52020DC0066", "theme": "ai"},
    {"doc_id": "ai07_hpc", "celex": "32021R0694", "theme": "ai"},
    {"doc_id": "ai08_chips_act", "celex": "32024R2847", "theme": "ai"},
    {"doc_id": "ai09_cyber_resilience", "celex": "32022L2555", "theme": "ai"},
    {"doc_id": "ai10_enisa", "celex": "32019R0881", "theme": "ai"},
    {"doc_id": "ai11_dora", "celex": "32022R2554", "theme": "ai"},
    {"doc_id": "ai12_boosting_ai", "celex": "52024DC0028", "theme": "ai"},
    # DIGITAL MARKETS (12)
    {"doc_id": "dm01_dma", "celex": "32022R1925", "theme": "digital_markets"},
    {"doc_id": "dm02_dsa", "celex": "32022R2065", "theme": "digital_markets"},
    {"doc_id": "dm03_p2b", "celex": "32019R1150", "theme": "digital_markets"},
    {"doc_id": "dm04_geo_blocking", "celex": "32018R0302", "theme": "digital_markets"},
    {"doc_id": "dm05_ecommerce", "celex": "32000L0031", "theme": "digital_markets"},
    {"doc_id": "dm06_copyright", "celex": "32019L0790", "theme": "digital_markets"},
    {"doc_id": "dm07_avms", "celex": "32018L1808", "theme": "digital_markets"},
    {"doc_id": "dm08_dsa_impl", "celex": "32024R0903", "theme": "digital_markets"},
    {"doc_id": "dm09_dma_impl", "celex": "32024R1083", "theme": "digital_markets"},
    {"doc_id": "dm10_consumer_rights", "celex": "32011L0083", "theme": "digital_markets"},
    {"doc_id": "dm11_parcel", "celex": "32017R2394", "theme": "digital_markets"},
    # Extra for balance
    {"doc_id": "dm12_digital_services", "celex": "32022R0428", "theme": "digital_markets"},
]

LANGUAGES = [
    {"code": "eng", "lang": "en", "accept_lang": "eng"},
    {"code": "deu", "lang": "de", "accept_lang": "deu"},
    {"code": "fra", "lang": "fr", "accept_lang": "fra"},
]

BASE_URL = "https://publications.europa.eu/resource/celex"
NOTICE_URL = "https://publications.europa.eu/resource/celex/{celex}?language={lang}"
USER_AGENT = "rag-showoff-corpus/1.0 (+https://github.com/MrXanter/rag-showoff)"
REQUEST_TIMEOUT = 120
MAX_RETRIES = 3
RETRY_BACKOFF = 2.0

RAW_DIR = Path("data/raw")
MANIFEST_PATH = Path("data/corpus_manifest.yaml")


@dataclass
class DocumentFile:
    doc_id: str
    celex: str
    theme: str
    lang: str
    lang_code: str
    file_path: str
    file_type: str  # "html" or "pdf" or "xml"
    sha256: str
    size_bytes: int
    source_url: str
    fetched_at: str
    title: str | None = None
    reuse_notice: str = "© European Union, 1998-2026. Reuse authorised under EUR-Lex reuse policy (https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:52011DC0817)."


@dataclass
class CorpusManifest:
    version: str
    created_at: str
    corpus_sha256: str
    documents: list
    stats: dict


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_with_retry(url: str, headers: dict, accept: str) -> tuple[bytes, str, str]:
    """Fetch URL with retries. Returns (content, final_url, content_type)."""
    headers = {**headers, "Accept": accept, "User-Agent": USER_AGENT}
    req = Request(url, headers=headers)
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            with urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
                content = resp.read()
                return content, resp.geturl(), resp.headers.get("Content-Type", "")
        except (HTTPError, URLError, TimeoutError) as e:
            last_err = e
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_BACKOFF ** (attempt + 1))
            else:
                raise
    raise last_err


def extract_title_from_html(html: str) -> str | None:
    """Extract document title from Official Journal HTML."""
    import re

    # Look for oj-doc-ti class paragraphs in eli-main-title div
    main_title_match = re.search(
        r'<div[^>]*class="[^"]*eli-main-title[^"]*"[^>]*>(.*?)</div>', html, re.S | re.I
    )
    if main_title_match:
        inner = main_title_match.group(1)
        titles = re.findall(
            r'<p[^>]*class="[^"]*oj-doc-ti[^"]*"[^>]*>(.*?)</p>', inner, re.S | re.I
        )
        if titles:
            # Clean HTML tags
            clean = re.sub(r"<[^>]+>", " ", " ".join(titles))
            clean = re.sub(r"\s+", " ", clean).strip()
            if clean:
                return clean
    # Fallback: first h1 or title tag
    h1_match = re.search(r"<h1[^>]*>(.*?)</h1>", html, re.S | re.I)
    if h1_match:
        clean = re.sub(r"<[^>]+>", " ", h1_match.group(1))
        clean = re.sub(r"\s+", " ", clean).strip()
        if clean:
            return clean
    title_match = re.search(r"<title[^>]*>(.*?)</title>", html, re.S | re.I)
    if title_match:
        clean = re.sub(r"<[^>]+>", " ", title_match.group(1))
        clean = re.sub(r"\s+", " ", clean).strip()
        if clean and not clean.endswith(".xml"):
            return clean
    return None


def extract_title_from_notice(xml_content: bytes) -> dict[str, str]:
    """Extract titles per language from CELLAR notice XML."""
    import xml.etree.ElementTree as ET

    titles = {}
    try:
        root = ET.fromstring(xml_content)
        for expr in root.iter("EXPRESSION"):
            lang_elem = expr.find(".//EXPRESSION_USES_LANGUAGE/VALUE")
            title_elem = expr.find(".//EXPRESSION_TITLE/VALUE")
            if lang_elem is not None and title_elem is not None:
                lang_uri = lang_elem.text or ""
                title = title_elem.text or ""
                # Map language URI to code
                if "ENG" in lang_uri.upper():
                    titles["en"] = title.strip()
                elif "DEU" in lang_uri.upper() or "GER" in lang_uri.upper():
                    titles["de"] = title.strip()
                elif "FRA" in lang_uri.upper() or "FRE" in lang_uri.upper():
                    titles["fr"] = title.strip()
    except Exception:
        pass
    return titles


def fetch_document(doc: dict, lang_info: dict) -> DocumentFile | None:
    """Fetch a single document in a single language."""
    celex = doc["celex"]
    doc_id = doc["doc_id"]
    theme = doc["theme"]
    lang = lang_info["lang"]
    lang_code = lang_info["code"]
    accept_lang = lang_info["accept_lang"]

    # Create output directory
    out_dir = RAW_DIR / doc_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Try HTML first (primary format for parsing)
    html_url = BASE_URL + f"/{celex}"
    html_headers = {"Accept-Language": accept_lang}
    html_path = out_dir / f"{lang}.html"

    try:
        html_content, final_url, _content_type = fetch_with_retry(
            html_url, html_headers, "application/xhtml+xml"
        )
        # Save HTML
        html_path.write_bytes(html_content)
        # Extract title from HTML
        html_text = html_content.decode("utf-8", errors="replace")
        title = extract_title_from_html(html_text)
        file_type = "html"
    except HTTPError as e:
        if e.code == 404:
            # Try PDF fallback
            try:
                pdf_content, final_url, _content_type = fetch_with_retry(
                    html_url, html_headers, "application/pdf"
                )
                pdf_path = out_dir / f"{lang}.pdf"
                pdf_path.write_bytes(pdf_content)
                html_path = pdf_path
                title = None
                file_type = "pdf"
            except Exception as pdf_err:
                print(f"  ✗ {doc_id} {lang}: HTML 404 and PDF failed: {pdf_err}")
                return None
        else:
            print(f"  ✗ {doc_id} {lang}: HTTP {e.code}: {e.reason}")
            return None
    except Exception as e:
        print(f"  ✗ {doc_id} {lang}: {type(e).__name__}: {e}")
        return None

    # Compute hash
    sha = sha256_file(html_path)
    size = html_path.stat().st_size

    # Fetch metadata notice for title enrichment (optional)
    notice_titles = {}
    try:
        notice_url = NOTICE_URL.format(celex=celex, lang=lang_code)
        notice_content, _, _ = fetch_with_retry(notice_url, {}, "application/xml;notice=object")
        notice_titles = extract_title_from_notice(notice_content)
        # Save notice XML
        notice_path = out_dir / f"{lang}_notice.xml"
        notice_path.write_bytes(notice_content)
    except Exception:
        pass

    # Prefer notice title if available
    final_title = notice_titles.get(lang) or title

    print(f"  ✓ {doc_id} {lang}: {file_type.upper()} {size / 1024:.1f} KB {sha[:16]}...")

    return DocumentFile(
        doc_id=doc_id,
        celex=celex,
        theme=theme,
        lang=lang,
        lang_code=lang_code,
        file_path=str(html_path),
        file_type=file_type,
        sha256=sha,
        size_bytes=size,
        source_url=final_url,
        fetched_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        title=final_title,
    )


def main():
    print("=" * 60)
    print("EU Legal/Policy Corpus Fetcher")
    print("=" * 60)
    print(f"Documents: {len(CORPUS)}")
    print(f"Languages: {[lang_info['lang'] for lang_info in LANGUAGES]}")
    print(f"Output: {RAW_DIR}")
    print(f"Manifest: {MANIFEST_PATH}")
    print()

    all_files: list[DocumentFile] = []
    missing: list[tuple[str, str]] = []
    docs_manifest: dict[str, dict] = {}

    for doc in CORPUS:
        print(f"\n📄 {doc['doc_id']} ({doc['celex']}) [{doc['theme']}]")
        for lang_info in LANGUAGES:
            result = fetch_document(doc, lang_info)
            if result:
                all_files.append(result)
            else:
                missing.append((doc["doc_id"], lang_info["lang"]))

    # Build manifest
    print("\n" + "=" * 60)
    print("Building manifest...")
    print("=" * 60)

    # Compute corpus-level hash (deterministic: sort by doc_id, lang)
    corpus_hash = hashlib.sha256()
    for f in sorted(all_files, key=lambda x: (x.doc_id, x.lang)):
        corpus_hash.update(f.sha256.encode())

    # Group by doc_id for manifest
    docs_manifest = {}
    for f in all_files:
        if f.doc_id not in docs_manifest:
            # Find the original doc info
            next(d for d in CORPUS if d["doc_id"] == f.doc_id)
            docs_manifest[f.doc_id] = {
                "doc_id": f.doc_id,
                "celex": f.celex,
                "theme": f.theme,
                "titles": {},
                "languages": {},
            }
        docs_manifest[f.doc_id]["titles"][f.lang] = f.title or ""
        docs_manifest[f.doc_id]["languages"][f.lang] = {
            "file_path": f.file_path,
            "file_type": f.file_type,
            "sha256": f.sha256,
            "size_bytes": f.size_bytes,
            "source_url": f.source_url,
            "fetched_at": f.fetched_at,
        }

    # Convert to list
    doc_list = list(docs_manifest.values())

    # Stats
    total_size = sum(f.size_bytes for f in all_files)
    html_count = sum(1 for f in all_files if f.file_type == "html")
    pdf_count = sum(1 for f in all_files if f.file_type == "pdf")
    themes = {}
    for d in CORPUS:
        themes[d["theme"]] = themes.get(d["theme"], 0) + 1

    manifest = CorpusManifest(
        version="1.0",
        created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        corpus_sha256=corpus_hash.hexdigest(),
        documents=doc_list,
        stats={
            "total_documents": len(CORPUS),
            "total_files": len(all_files),
            "total_size_bytes": total_size,
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "html_files": html_count,
            "pdf_files": pdf_count,
            "languages": ["en", "de", "fr"],
            "themes": themes,
            "missing": missing,
        },
    )

    # Write manifest
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w") as f:
        yaml.dump(asdict(manifest), f, sort_keys=False, allow_unicode=True)

    print(f"\n✅ Manifest written to {MANIFEST_PATH}")
    print(f"   Corpus SHA256: {manifest.corpus_sha256}")
    print(f"   Total documents: {manifest.stats['total_documents']}")
    print(f"   Total files fetched: {manifest.stats['total_files']}")
    print(f"   Total size: {manifest.stats['total_size_mb']} MB")
    print(f"   HTML: {manifest.stats['html_files']}, PDF: {manifest.stats['pdf_files']}")
    print(f"   Themes: {manifest.stats['themes']}")
    if missing:
        print(f"   ⚠️  Missing ({len(missing)}): {missing}")
    else:
        print("   All languages present for all documents!")

    # Validation
    if len(all_files) < len(CORPUS) * 3 * 0.8:  # Allow up to 20% missing
        print("\n❌ Too many missing files!")
        sys.exit(1)

    print("\n✅ Fetch complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
