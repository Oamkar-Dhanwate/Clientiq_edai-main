"""Persistent BM25 index for document chunks used by hybrid retrieval."""

import json
import math
import re
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from backend.utils.config import settings
from backend.utils.logger import logger


_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> List[str]:
    return _TOKEN_PATTERN.findall((text or "").lower())


def _metadata_matches(document: Dict[str, Any], metadata_filter: Optional[Dict]) -> bool:
    """Apply the Pinecone-style metadata filters used by the retriever."""
    if not metadata_filter:
        return True

    metadata = document.get("metadata") or {}

    def matches_clause(clause: Dict[str, Any]) -> bool:
        if not isinstance(clause, dict):
            return False

        for field, expected in clause.items():
            if field == "$and":
                if not isinstance(expected, list) or not all(matches_clause(item) for item in expected):
                    return False
                continue
            if field == "$or":
                if not isinstance(expected, list) or not any(matches_clause(item) for item in expected):
                    return False
                continue
            if field == "$not":
                if matches_clause(expected):
                    return False
                continue

            actual = document.get(field, metadata.get(field))
            if isinstance(expected, dict):
                for operator, value in expected.items():
                    if operator == "$eq" and actual != value:
                        return False
                    if operator == "$ne" and actual == value:
                        return False
                    if operator == "$in" and actual not in value:
                        return False
                    if operator == "$nin" and actual in value:
                        return False
                    if operator == "$exists" and (actual is not None) != bool(value):
                        return False
                    if operator in {"$gt", "$gte", "$lt", "$lte"}:
                        if actual is None:
                            return False
                        try:
                            if operator == "$gt" and not actual > value:
                                return False
                            if operator == "$gte" and not actual >= value:
                                return False
                            if operator == "$lt" and not actual < value:
                                return False
                            if operator == "$lte" and not actual <= value:
                                return False
                        except TypeError:
                            return False
                    if operator not in {"$eq", "$ne", "$in", "$nin", "$exists", "$gt", "$gte", "$lt", "$lte"}:
                        return False
            elif actual != expected:
                return False

        return True

    return matches_clause(metadata_filter)


class LexicalStore:
    """A file-backed BM25 chunk index with Pinecone-compatible metadata filters."""

    def __init__(self, index_path: Optional[str] = None):
        self.index_path = Path(index_path or settings.lexical_index_path)
        self._documents: Dict[str, Dict[str, Any]] = {}
        self._loaded = False
        self._file_signature = None
        self._lock = threading.RLock()

    def _signature(self):
        try:
            stat = self.index_path.stat()
            return stat.st_mtime_ns, stat.st_size
        except FileNotFoundError:
            return None

    def _load_if_changed(self) -> None:
        signature = self._signature()
        if self._loaded and signature == self._file_signature:
            return

        if signature is None:
            self._documents = {}
            self._loaded = True
            self._file_signature = None
            return

        try:
            with self.index_path.open("r", encoding="utf-8") as index_file:
                payload = json.load(index_file)
            if not isinstance(payload, list):
                raise ValueError("Lexical index must contain a JSON list")
            documents = {}
            for document in payload:
                if isinstance(document, dict) and document.get("chunk_id"):
                    documents[str(document["chunk_id"])] = document
            self._documents = documents
            self._loaded = True
            self._file_signature = signature
            logger.info("[Lexical] Loaded {} chunks", len(documents))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            logger.error("[Lexical] Failed to load index '{}': {}", self.index_path, exc)
            raise RuntimeError(f"Unable to load lexical index: {exc}") from exc

    def upsert(self, documents: Iterable[Dict[str, Any]]) -> int:
        """Insert or replace chunk records and atomically persist the index."""
        incoming = [document for document in documents if document.get("chunk_id")]
        if not incoming:
            return 0

        with self._lock:
            self._load_if_changed()
            for document in incoming:
                self._documents[str(document["chunk_id"])] = dict(document)

            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = self.index_path.with_suffix(self.index_path.suffix + ".tmp")
            try:
                with temporary_path.open("w", encoding="utf-8") as index_file:
                    json.dump(
                        list(self._documents.values()),
                        index_file,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                temporary_path.replace(self.index_path)
            finally:
                if temporary_path.exists():
                    temporary_path.unlink()

            self._loaded = True
            self._file_signature = self._signature()

        logger.info("[Lexical] Upserted {} chunks | total={}", len(incoming), len(self._documents))
        return len(incoming)

    def search(
        self,
        query: str,
        top_k: int = 50,
        metadata_filter: Optional[Dict] = None,
    ) -> List[Dict[str, Any]]:
        """Return the highest BM25 ranked chunks matching query and metadata."""
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        query_terms = _tokens(query)
        if not query_terms:
            return []

        with self._lock:
            self._load_if_changed()
            candidates = [
                document.copy()
                for document in self._documents.values()
                if _metadata_matches(document, metadata_filter)
            ]

        if not candidates:
            return []

        tokenized_documents = [_tokens(document.get("text", "")) for document in candidates]
        document_lengths = [len(tokens) for tokens in tokenized_documents]
        average_length = sum(document_lengths) / len(document_lengths) or 1.0
        document_frequency = Counter(
            term
            for tokens in tokenized_documents
            for term in set(tokens)
        )
        scored = []
        for document, tokens, length in zip(candidates, tokenized_documents, document_lengths):
            frequencies = Counter(tokens)
            score = 0.0
            for term in query_terms:
                frequency = frequencies[term]
                if not frequency:
                    continue
                inverse_frequency = math.log(
                    1.0 + (len(candidates) - document_frequency[term] + 0.5)
                    / (document_frequency[term] + 0.5)
                )
                denominator = frequency + 1.2 * (1 - 0.75 + 0.75 * length / average_length)
                score += inverse_frequency * frequency * 2.2 / denominator
            if score > 0:
                document["score"] = score
                scored.append(document)

        scored.sort(key=lambda document: document["score"], reverse=True)
        return scored[:top_k]


lexical_store = LexicalStore()
