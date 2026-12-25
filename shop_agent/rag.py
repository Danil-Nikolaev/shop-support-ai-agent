"""Hybrid SQLite FTS5 RAG index over shop/rules.md and shop/courses.md."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DocChunk:
    chunk_id: int
    source: str
    doc_name: str
    section: str
    text: str


@dataclass(frozen=True)
class SearchHit:
    source: str
    doc_name: str
    section: str
    text: str
    score: float


def _split_markdown_sections(path: Path) -> list[tuple[str, str, str]]:
    """Split a Markdown file into logical sections by H2 headings."""
    raw = path.read_text(encoding="utf-8").strip()
    doc_name = path.name
    lines = raw.splitlines()
    doc_title = doc_name
    sections: list[tuple[str, list[str]]] = []
    current_section = "Общая информация"
    current_lines: list[str] = []

    for line in lines:
        if line.startswith("# ") and doc_title == doc_name:
            doc_title = line[2:].strip()
            current_lines.append(line)
            continue
        if line.startswith("## "):
            if any(item.strip() for item in current_lines):
                sections.append((current_section, current_lines))
            current_section = line[3:].strip()
            current_lines = [line]
        else:
            current_lines.append(line)

    if any(item.strip() for item in current_lines):
        sections.append((current_section, current_lines))

    result: list[tuple[str, str, str]] = []
    for section, sec_lines in sections:
        text = "\n".join(sec_lines).strip()
        if text:
            result.append((doc_name, section, text))
    return result


class DocIndex:
    """In-memory SQLite FTS5 hybrid index (word BM25 + trigram BM25 + RRF fusion)."""

    def __init__(self, doc_paths: list[Path]) -> None:
        self.chunks: list[DocChunk] = []
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE chunks (id INTEGER PRIMARY KEY, source TEXT, doc_name TEXT, section TEXT, text TEXT)"
        )
        self._conn.execute("CREATE VIRTUAL TABLE words USING fts5(text, tokenize='unicode61')")
        self._conn.execute("CREATE VIRTUAL TABLE trigrams USING fts5(text, tokenize='trigram')")

        idx = 0
        for path in doc_paths:
            if not path.exists():
                continue
            for doc_name, section, text in _split_markdown_sections(path):
                source = f"{doc_name} :: {section}"
                chunk = DocChunk(
                    chunk_id=idx,
                    source=source,
                    doc_name=doc_name,
                    section=section,
                    text=text,
                )
                self.chunks.append(chunk)
                indexed_text = f"{doc_name} {section}\n{text}"
                self._conn.execute(
                    "INSERT INTO chunks (id, source, doc_name, section, text) VALUES (?, ?, ?, ?, ?)",
                    (idx, source, doc_name, section, text),
                )
                self._conn.execute(
                    "INSERT INTO words (rowid, text) VALUES (?, ?)", (idx, indexed_text)
                )
                self._conn.execute(
                    "INSERT INTO trigrams (rowid, text) VALUES (?, ?)", (idx, indexed_text)
                )
                idx += 1
        self._conn.commit()

    def _fts_search(self, query: str, table: str, limit: int = 12) -> list[int]:
        min_len = 3 if table == "trigrams" else 2
        tokens = re.findall(r"[0-9A-Za-zА-Яа-яЁё]+", query.lower())
        terms = [t for t in tokens if len(t) >= min_len]
        if not terms:
            return []
        if table == "words":
            match_expr = " OR ".join(f'"{t}"*' for t in terms[:12])
        else:
            # Trigram tokenizer handles Russian morphology (возврат / возврата / вернуть)
            stems = []
            for token in terms[:12]:
                stems.append(token)
                if len(token) >= 6:
                    stems.append(token[:5])
            unique_stems = list(dict.fromkeys(stems))
            match_expr = " OR ".join(f'"{s}"' for s in unique_stems[:16])

        try:
            rows = self._conn.execute(
                f"SELECT rowid FROM {table} WHERE {table} MATCH ? ORDER BY bm25({table}) LIMIT ?",
                (match_expr, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [row[0] for row in rows]

    def _keyword_overlap(self, query: str) -> list[int]:
        """Fallback lexical stem overlap when FTS query is very short or noisy."""
        tokens = [
            t[:5] if len(t) >= 5 else t
            for t in re.findall(r"[0-9A-Za-zА-Яа-яЁё]+", query.lower())
            if len(t) >= 3
        ]
        if not tokens:
            return []
        scored: list[tuple[int, int]] = []
        for chunk in self.chunks:
            haystack = f"{chunk.section} {chunk.text}".lower()
            hits = sum(1 for tok in tokens if tok in haystack)
            if hits > 0:
                scored.append((hits, chunk.chunk_id))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [cid for _, cid in scored[:12]]

    def search(self, query: str, top_k: int = 4) -> list[SearchHit]:
        """Run hybrid BM25 + trigram search fused with Reciprocal Rank Fusion."""
        word_ids = self._fts_search(query, "words", limit=12)
        trigram_ids = self._fts_search(query, "trigrams", limit=12)
        overlap_ids = self._keyword_overlap(query)

        rrf_scores: dict[int, float] = {}
        for weight, ranking in ((1.0, word_ids), (1.1, trigram_ids), (0.6, overlap_ids)):
            for rank, chunk_id in enumerate(ranking, start=1):
                rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + weight / (60.0 + rank)

        ranked_ids = sorted(rrf_scores, key=lambda cid: (-rrf_scores[cid], cid))[:top_k]
        return [
            SearchHit(
                source=self.chunks[cid].source,
                doc_name=self.chunks[cid].doc_name,
                section=self.chunks[cid].section,
                text=self.chunks[cid].text,
                score=round(rrf_scores[cid], 5),
            )
            for cid in ranked_ids
        ]
