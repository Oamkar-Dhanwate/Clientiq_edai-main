
"""
ClientIQ — Hybrid Retriever v2
Dense retrieval: Pinecone
Lexical retrieval: BM25 index
Fusion: Reciprocal Rank Fusion (RRF)
"""

from typing import List, Dict, Optional
from backend.rag.embedder import embedder
from backend.rag.lexical_store import lexical_store as default_lexical_store
from backend.rag.pinecone_store import pinecone_store
from backend.graph.state import RetrievedChunk
from backend.utils.config import settings
from backend.utils.logger import logger


class HybridRetriever:

    def __init__(self, lexical_store=None):
        self.top_k = settings.top_k_results
        self.candidate_k = 50
        self.rrf_k = 60
        self.lexical_store = (
            lexical_store if lexical_store is not None else default_lexical_store
        )

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        metadata_filter: Optional[Dict] = None,
        occurred_on: Optional[str] = None,
    ) -> List[RetrievedChunk]:

        # 1. Input validation
        query = query.strip() if query else ""

        if not query:
            return []

        k = top_k if top_k is not None else self.top_k

        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("top_k must be a positive integer")

        # 2. Build metadata filter
        filters = []

        if metadata_filter:
            filters.append(metadata_filter)

        if occurred_on:
            filters.append({
                "occurred_date": {"$eq": occurred_on}
            })

        final_filter = None

        if len(filters) == 1:
            final_filter = filters[0]
        elif len(filters) > 1:
            final_filter = {"$and": filters}

        # 3. Generate embedding
        query_vector = embedder.embed(query)

        # 4. Dense retrieval
        dense_results = pinecone_store.query(
            vector=query_vector,
            top_k=self.candidate_k,
            metadata_filter=final_filter,
        )

        # 5. Independent BM25 retrieval
        lexical_results = self.lexical_store.search(
            query=query,
            top_k=self.candidate_k,
            metadata_filter=final_filter,
        )

        # 6. Fuse rankings using RRF
        ranked_results = self._rrf_fusion(
            dense_results,
            lexical_results,
        )

        # 7. Deduplicate and prepare output
        chunks = []

        for result in ranked_results[:k]:

            if not result.get("chunk_id"):
                logger.warning(
                    "[HybridRetriever] Missing chunk ID"
                )
                continue

            chunk: RetrievedChunk = {
                "chunk_id": result["chunk_id"],
                "source": result.get("source", ""),
                "source_type": result.get("source_type", ""),
                "company_id": result.get("company_id", ""),
                "text": result.get("text", ""),
                "score": result["score"],
                "source_id": result.get("source_id", ""),
                "company_name": result.get("company_name", ""),
                "occurred_at": result.get("occurred_at", ""),
            }

            chunks.append(chunk)

        logger.info(
            "[HybridRetriever] Query='{}' | dense={} | lexical={} | returned={}",
            query[:60],
            len(dense_results),
            len(lexical_results),
            len(chunks),
        )

        return chunks

    def _rrf_fusion(
        self,
        dense_results: List[Dict],
        lexical_results: List[Dict],
    ) -> List[Dict]:

        scores = {}
        documents = {}

        # Process both ranking lists
        for result_list in (dense_results, lexical_results):

            seen_in_list = set()

            for rank, result in enumerate(result_list, start=1):

                chunk_id = result.get("chunk_id")

                if not chunk_id or chunk_id in seen_in_list:
                    continue

                seen_in_list.add(chunk_id)

                scores[chunk_id] = (
                    scores.get(chunk_id, 0.0)
                    + 1.0 / (self.rrf_k + rank)
                )

                # Prefer dense metadata, filling any missing fields from BM25.
                if chunk_id not in documents:
                    documents[chunk_id] = result.copy()
                else:
                    for key, value in result.items():
                        if documents[chunk_id].get(key) in (None, "") and value not in (None, ""):
                            documents[chunk_id][key] = value

        # Sort by fused ranking score
        ranked = sorted(
            documents.values(),
            key=lambda doc: scores[doc["chunk_id"]],
            reverse=True,
        )

        # Attach RRF score
        for document in ranked:
            document["score"] = scores[document["chunk_id"]]

        return ranked

    def retrieve_by_company(
        self,
        query: str,
        company_id: str,
        source_types: Optional[List[str]] = None,
        top_k: int = 5,
    ) -> List[RetrievedChunk]:

        if not company_id:
            raise ValueError("company_id is required")

        filters = [
            {"company_id": {"$eq": company_id}}
        ]

        if source_types:
            filters.append({
                "source_type": {"$in": source_types}
            })

        metadata_filter = (
            filters[0] if len(filters) == 1
            else {"$and": filters}
        )

        return self.retrieve(
            query=query,
            top_k=top_k,
            metadata_filter=metadata_filter,
        )

    def retrieve_multi_company(
        self,
        query: str,
        authorized_company_ids: List[str],
        top_k: int = 10,
    ) -> List[RetrievedChunk]:

        if not authorized_company_ids:
            raise ValueError(
                "Authorized company scope is required"
            )

        return self.retrieve(
            query=query,
            top_k=top_k,
            metadata_filter={
                "company_id": {
                    "$in": authorized_company_ids
                }
            },
        )
