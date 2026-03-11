import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

logger = logging.getLogger("rag-engine")


class RAGEngine:
    def __init__(self) -> None:
        # Why keep Gemini embeddings:
        # You already have the Gemini API key and want consistency with the rest of your stack.
        # For the interview, this is a reasonable design choice as long as it is documented.
        self.embedding_model_name = "models/gemini-embedding-001"
        self.embeddings = GoogleGenerativeAIEmbeddings(model=self.embedding_model_name)

        # Why FAISS:
        # The assignment only needs a local proof-of-concept vector store.
        # FAISS is fast, simple, and commonly used for this exact purpose.
        self.vector_store: Optional[FAISS] = None
        self.retriever = None

        # Why these chunk settings:
        # We want enough context to preserve policy meaning, while keeping chunks small enough
        # for precise retrieval. Overlap reduces context loss at chunk boundaries.
        self.chunk_size = 700
        self.chunk_overlap = 120
        self.default_top_k = 3
        self.last_ingested_file: Optional[str] = None

    def ingest_document(self, file_path: str) -> Tuple[int, float]:
        started = time.time()

        if not os.path.exists(file_path):
            logger.error(
                json.dumps(
                    {
                        "service": "rag-service",
                        "component": "engine",
                        "event": "ingest_failed",
                        "reason": "file_not_found",
                        "file_path": file_path,
                    }
                )
            )
            raise FileNotFoundError(f"File not found: {file_path}")

        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read().strip()

        if not text:
            logger.error(
                json.dumps(
                    {
                        "service": "rag-service",
                        "component": "engine",
                        "event": "ingest_failed",
                        "reason": "empty_document",
                        "file_path": file_path,
                    }
                )
            )
            raise ValueError("The handbook file is empty.")

        # Why recursive splitting:
        # Handbook-style content is usually paragraph-oriented. Recursive splitting tends
        # to preserve meaning better than naive fixed-length slicing.
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        chunks = [chunk.strip() for chunk in splitter.split_text(text) if chunk.strip()]

        if not chunks:
            raise ValueError("No chunks were created from the handbook.")

        docs = [
            Document(
                page_content=chunk,
                metadata={
                    "source": os.path.basename(file_path),
                    "chunk_index": idx,
                },
            )
            for idx, chunk in enumerate(chunks)
        ]

        embedding_started = time.time()
        self.vector_store = FAISS.from_documents(docs, self.embeddings)

        # Why use a retriever:
        # This keeps the main retrieval flow idiomatic and aligned with LangChain patterns,
        # instead of manually re-implementing retrieval behavior.
        self.retriever = self.vector_store.as_retriever(
            search_kwargs={"k": self.default_top_k}
        )

        embedding_time_ms = round((time.time() - embedding_started) * 1000, 2)
        total_latency_ms = round((time.time() - started) * 1000, 2)

        self.last_ingested_file = file_path

        logger.info(
            json.dumps(
                {
                    "service": "rag-service",
                    "component": "engine",
                    "event": "ingest_complete",
                    "file_processed": file_path,
                    "chunks_created": len(docs),
                    "chunk_size": self.chunk_size,
                    "chunk_overlap": self.chunk_overlap,
                    "embedding_model": self.embedding_model_name,
                    "vector_store": "FAISS",
                    "retriever_k": self.default_top_k,
                    "embedding_time_ms": embedding_time_ms,
                    "total_latency_ms": total_latency_ms,
                }
            )
        )

        return len(docs), total_latency_ms / 1000.0

    def _distance_to_display_similarity(self, distance: float) -> float:
        # Why this helper exists:
        # The retriever itself should remain the primary retrieval path.
        # For debug readability, we convert the FAISS raw distance into a bounded score
        # that is easier for humans to interpret in logs and /api/debug.
        return round(1.0 / (1.0 + max(distance, 0.0)), 4)

    def search(
        self, query: str, k: Optional[int] = None
    ) -> Tuple[List[Dict[str, Any]], float, List[Dict[str, Any]]]:
        started = time.time()

        if not self.vector_store or not self.retriever:
            logger.warning(
                json.dumps(
                    {
                        "service": "rag-service",
                        "component": "engine",
                        "event": "query_on_empty_store",
                        "query": query,
                        "top_k": k or self.default_top_k,
                    }
                )
            )
            return [], 0.0, []

        if not query or not query.strip():
            logger.warning(
                json.dumps(
                    {
                        "service": "rag-service",
                        "component": "engine",
                        "event": "query_rejected",
                        "reason": "empty_query",
                        "top_k": k or self.default_top_k,
                    }
                )
            )
            return [], 0.0, []

        top_k = k or self.default_top_k

        # Why refresh the retriever here:
        # This keeps the requested top-k aligned with the actual retrieval call rather than
        # forcing the default configured value for every query.
        retriever = self.vector_store.as_retriever(search_kwargs={"k": top_k})

        # Main path: use the retriever for actual retrieval.
        retrieved_docs = retriever.invoke(query)

        # Debug path: inspect raw FAISS scores from the same vector store so the debug
        # output reflects the same underlying retrieval source.
        docs_and_scores = self.vector_store.similarity_search_with_score(query, k=top_k)

        debug_by_chunk_index: Dict[int, Dict[str, Any]] = {}
        debug_results: List[Dict[str, Any]] = []

        for doc, distance in docs_and_scores:
            chunk_index = int(doc.metadata.get("chunk_index", -1))
            raw_distance = float(distance)

            debug_item = {
                "chunk": doc.page_content,
                "source": doc.metadata.get("source", "unknown"),
                "chunk_index": chunk_index,
                "raw_distance": round(raw_distance, 4),
                "display_similarity": self._distance_to_display_similarity(raw_distance),
            }

            debug_results.append(debug_item)
            debug_by_chunk_index[chunk_index] = debug_item

        results: List[Dict[str, Any]] = []
        for doc in retrieved_docs:
            chunk_index = int(doc.metadata.get("chunk_index", -1))
            debug_match = debug_by_chunk_index.get(
                chunk_index,
                {
                    "raw_distance": None,
                    "display_similarity": None,
                },
            )

            results.append(
                {
                    "chunk": doc.page_content,
                    "source": doc.metadata.get("source", "unknown"),
                    "chunk_index": chunk_index,
                    "similarity": debug_match["display_similarity"],
                    "raw_distance": debug_match["raw_distance"],
                }
            )

        latency_ms = round((time.time() - started) * 1000, 2)

        logger.info(
            json.dumps(
                {
                    "service": "rag-service",
                    "component": "engine",
                    "event": "query_complete",
                    "query": query,
                    "top_k": top_k,
                    "retrieved_docs_count": len(retrieved_docs),
                    "returned_results": len(results),
                    "raw_distances": [item["raw_distance"] for item in debug_results],
                    "display_similarities": [
                        item["display_similarity"] for item in debug_results
                    ],
                    "latency_ms": latency_ms,
                }
            )
        )

        return results, latency_ms / 1000.0, debug_results

    def get_status(self) -> Dict[str, Any]:
        chunk_count = 0

        if self.vector_store is not None and hasattr(self.vector_store, "docstore"):
            doc_dict = getattr(self.vector_store.docstore, "_dict", {})
            chunk_count = len(doc_dict)

        return {
            "status": "ok",
            "vector_store_ready": self.vector_store is not None,
            "retriever_ready": self.retriever is not None,
            "chunks": chunk_count,
            "embedding_model": self.embedding_model_name,
            "vector_store": "FAISS",
            "retrieval_mode": "langchain_retriever_with_faiss_debug_scores",
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "default_top_k": self.default_top_k,
            "last_ingested_file": self.last_ingested_file,
        }