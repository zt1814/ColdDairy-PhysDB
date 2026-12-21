"""Read-only locator and Markdown table extractor for corpus_index.db and parsed documents.

Strictly read-only (`?mode=ro`); never mutates `data/` or `dairy_wastewater_llm/`.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PACKAGE_ROOT.parent

_CANDIDATE_DATA_ROOTS = (
    WORKSPACE_ROOT / "dairy_wastewater_llm",
    WORKSPACE_ROOT,
)

_PIPE_TABLE_RE = re.compile(
    r"(?:^\|.*\|\r?\n)+\|\s*---[^\r\n]*\r?\n(?:^\|.*\|(?:\r?\n|$))*",
    flags=re.MULTILINE,
)
_CAPTION_RE = re.compile(r"^\*\*(Table\s+[^\*\n]+)\*\*(.*)$", flags=re.MULTILINE)


def resolve_corpus_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve the existing `corpus_index.db` path without creating or modifying files."""
    if db_path is not None:
        p = Path(db_path).resolve()
        if not p.exists():
            raise FileNotFoundError(f"corpus_index.db not found at {p}")
        return p
    for root in _CANDIDATE_DATA_ROOTS:
        candidate = (root / "data" / "corpus_index.db").resolve()
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate data/corpus_index.db under workspace or dairy_wastewater_llm/"
    )


def resolve_corpus_file_path(rel_path: str | None, db_path: str | Path | None = None) -> Path | None:
    """Resolve a relative path stored in `papers.parsed_md_path` or `papers.raw_file_path`."""
    if not rel_path:
        return None
    raw = Path(rel_path)
    if raw.is_absolute() and raw.exists():
        return raw
    resolved_db = resolve_corpus_db_path(db_path)
    corpus_root = resolved_db.parent.parent  # .../dairy_wastewater_llm
    candidate = (corpus_root / rel_path).resolve()
    if candidate.exists():
        return candidate
    fallback = (WORKSPACE_ROOT / rel_path).resolve()
    if fallback.exists():
        return fallback
    return candidate


def open_corpus_db_readonly(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open `corpus_index.db` strictly in SQLite URI read-only mode (`?mode=ro`)."""
    resolved = resolve_corpus_db_path(db_path)
    uri = f"file:{resolved.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def extract_markdown_tables(md_text: str, doc_id: str = "") -> list[dict[str, Any]]:
    """Extract all pipe-formatted Markdown table blocks with captions and line spans."""
    tables: list[dict[str, Any]] = []
    for idx, match in enumerate(_PIPE_TABLE_RE.finditer(md_text), start=1):
        start_pos = match.start()
        end_pos = match.end()
        start_line = md_text.count("\n", 0, start_pos) + 1
        end_line = md_text.count("\n", 0, end_pos) + 1

        # Look back up to 350 chars before table start for **Table X.** caption
        prefix_window = md_text[max(0, start_pos - 350) : start_pos]
        captions = list(_CAPTION_RE.finditer(prefix_window))
        if captions:
            last_cap = captions[-1]
            table_label = last_cap.group(1).strip().rstrip(".")
            caption_text = (last_cap.group(1) + last_cap.group(2)).strip()
        else:
            table_label = f"Table_{idx}"
            caption_text = ""

        block_text = match.group(0).strip()
        lines = [ln for ln in block_text.splitlines() if ln.strip()]
        tables.append(
            {
                "table_uid": f"{doc_id}#T{idx}" if doc_id else f"T{idx}",
                "table_index": idx,
                "table_label": table_label,
                "caption": caption_text,
                "start_line": start_line,
                "end_line": end_line,
                "row_count": max(0, len(lines) - 2),
                "markdown": block_text,
            }
        )
    return tables
