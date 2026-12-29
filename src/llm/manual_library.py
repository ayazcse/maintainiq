"""Local document ingestion and lexical retrieval for maintenance manuals.

PDF/text/Markdown content is treated as untrusted source material. Retrieval
returns cited excerpts only; it never executes or obeys instructions embedded
inside documents. This is a local TF-IDF retrieval baseline, not semantic RAG.
"""
from __future__ import annotations

import json
import re
import sys
import uuid
from io import BytesIO
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import PATHS  # noqa: E402

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}
MAX_DOCUMENT_BYTES = 10 * 1024 * 1024
MAX_TOP_K = 10
MAX_PDF_PAGES = 200
MAX_INDEX_CHUNKS = 10000
MIN_RETRIEVAL_SCORE = 0.05


def _index_path(index_path: str | Path | None = None) -> Path:
    path = Path(index_path) if index_path else PATHS.data_processed / "manual_index.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _load_index(index_path: str | Path | None = None) -> dict[str, Any]:
    path = _index_path(index_path)
    if not path.is_file():
        return {"documents": [], "chunks": []}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RuntimeError("Manual index is corrupted; rebuild it from trusted source documents.") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("chunks"), list):
        raise RuntimeError("Manual index has an invalid schema.")
    return payload


def _save_index(payload: dict[str, Any], index_path: str | Path | None = None) -> None:
    path = _index_path(index_path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _extract_pages(filename: str, content: bytes) -> list[tuple[int, str]]:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(BytesIO(content), strict=False)
            if reader.is_encrypted:
                raise ValueError("Encrypted PDFs are not supported.")
            if len(reader.pages) > MAX_PDF_PAGES:
                raise ValueError(f"PDF exceeds the {MAX_PDF_PAGES}-page limit.")
            return [(number, page.extract_text() or "") for number, page in enumerate(reader.pages, 1)]
        except Exception as exc:
            raise ValueError(f"Could not read PDF: {exc}") from exc
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Text and Markdown documents must be valid UTF-8.") from exc
    return [(number, page) for number, page in enumerate(text.split("\f"), 1)]


def _chunk_page(text: str, *, chunk_chars: int = 1000, overlap: int = 150) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    if chunk_chars < 200 or overlap < 0 or overlap >= chunk_chars:
        raise ValueError("Invalid chunk size or overlap.")
    chunks = []
    start = 0
    while start < len(normalized):
        end = min(len(normalized), start + chunk_chars)
        if end < len(normalized):
            boundary = normalized.rfind(". ", start + chunk_chars // 2, end)
            if boundary > start:
                end = boundary + 1
        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(normalized):
            break
        start = max(start + 1, end - overlap)
    return chunks


def ingest_document(
    filename: str,
    content: bytes,
    *,
    index_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate and index one PDF, UTF-8 text, or Markdown document."""
    safe_name = Path(str(filename).replace("\\", "/")).name
    suffix = Path(safe_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError("Only PDF, TXT, and Markdown documents are supported.")
    if not content or len(content) > MAX_DOCUMENT_BYTES:
        raise ValueError(f"Document size must be between 1 byte and {MAX_DOCUMENT_BYTES} bytes.")
    if not safe_name or safe_name in {".", ".."}:
        raise ValueError("A valid document filename is required.")

    pages = _extract_pages(safe_name, content)
    document_id = uuid.uuid4().hex
    chunks = []
    for page_number, page_text in pages:
        for chunk_number, chunk_text in enumerate(_chunk_page(page_text)):
            chunks.append({
                "chunk_id": f"{document_id}:{page_number}:{chunk_number}",
                "document_id": document_id,
                "source_name": safe_name,
                "page": page_number,
                "text": chunk_text,
            })
    if not chunks:
        raise ValueError("No extractable text was found in this document.")

    payload = _load_index(index_path)
    payload.setdefault("documents", []).append({
        "document_id": document_id,
        "source_name": safe_name,
        "pages": len(pages),
        "chunks": len(chunks),
    })
    if len(payload.setdefault("chunks", [])) + len(chunks) > MAX_INDEX_CHUNKS:
        raise ValueError(f"Manual index is limited to {MAX_INDEX_CHUNKS} chunks.")
    payload["chunks"].extend(chunks)
    _save_index(payload, index_path)
    return {
        "document_id": document_id,
        "source_name": safe_name,
        "pages": len(pages),
        "chunks": len(chunks),
        "status": "indexed",
    }


def list_documents(*, index_path: str | Path | None = None) -> list[dict[str, Any]]:
    return _load_index(index_path).get("documents", [])


def search_manuals(
    query: str,
    *,
    top_k: int = 5,
    min_score: float = MIN_RETRIEVAL_SCORE,
    index_path: str | Path | None = None,
) -> dict[str, Any]:
    """Retrieve lexical matches and abstain if the best score is too weak."""
    query = str(query).strip()
    if len(query) < 3 or len(query) > 1000:
        raise ValueError("query must contain between 3 and 1000 characters.")
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}.")
    if not 0 <= min_score <= 1:
        raise ValueError("min_score must be between 0 and 1.")

    chunks = _load_index(index_path).get("chunks", [])
    if not chunks:
        return {
            "available": False,
            "abstained": True,
            "reason": "No maintenance documents have been indexed.",
            "results": [],
        }

    corpus = [str(chunk.get("text", "")) for chunk in chunks]
    vectorizer = TfidfVectorizer(
        lowercase=True, strip_accents="unicode",
        ngram_range=(1, 2), stop_words="english",
        max_features=50000,
    )
    try:
        matrix = vectorizer.fit_transform(corpus)
        query_vector = vectorizer.transform([query])
    except ValueError:
        return {
            "available": True,
            "abstained": True,
            "reason": "The indexed text or query contains no searchable terms.",
            "results": [],
            "retrieval_method": "TF-IDF lexical retrieval",
        }
    scores = cosine_similarity(query_vector, matrix).ravel()
    order = scores.argsort()[::-1][:top_k]
    results = []
    for index in order:
        chunk = chunks[int(index)]
        results.append({
            "source_name": chunk["source_name"],
            "page": int(chunk["page"]),
            "chunk_id": chunk["chunk_id"],
            "score": round(float(scores[index]), 6),
            "excerpt": chunk["text"],
        })

    best_score = results[0]["score"] if results else 0.0
    abstained = best_score < min_score
    return {
        "available": True,
        "abstained": abstained,
        "reason": (
            "No passage met the minimum retrieval score."
            if abstained else
            "Retrieved excerpts are untrusted source material; verify against the cited manual."
        ),
        "query": query,
        "results": [] if abstained else results,
        "retrieval_method": "TF-IDF lexical retrieval",
        "min_score": min_score,
    }
