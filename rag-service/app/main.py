import json
import logging
import os
import time
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .engine import RAGEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag-service")

app = FastAPI(title="DeskMate RAG Service", version="1.0.0")
engine = RAGEngine()


class IngestRequest(BaseModel):
    file_path: Optional[str] = None


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2)
    top_k: int = Field(default=3, ge=1, le=10)
    include_debug: bool = Field(
        default=False,
        description="Whether to include retrieval debug details such as raw distances.",
    )


HANDBOOK_PATH= os.path.abspath(os.path.join(os.path.dirname(__file__),"..","..","data","IT_Handbook.txt"))


@app.post("/rag/ingest")
async def ingest(request: Optional[IngestRequest] = None):
    started = time.time()
    file_path = request.file_path if request and request.file_path else HANDBOOK_PATH

    try:
        chunks_count, _ = engine.ingest_document(file_path)

        logger.info(
            json.dumps(
                {
                    "service": "rag-service",
                    "endpoint": "/rag/ingest",
                    "event": "request_complete",
                    "file_processed": file_path,
                    "chunks_created": chunks_count,
                    "response_time_ms": round((time.time() - started) * 1000, 2),
                }
            )
        )

        return {
            "status": "success",
            "chunks_created": chunks_count,
            "file": file_path,
        }

    except FileNotFoundError as exc:
        logger.error(
            json.dumps(
                {
                    "service": "rag-service",
                    "endpoint": "/rag/ingest",
                    "event": "request_failed",
                    "reason": "file_not_found",
                    "file_processed": file_path,
                    "response_time_ms": round((time.time() - started) * 1000, 2),
                }
            )
        )
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    except Exception as exc:
        logger.exception(
            json.dumps(
                {
                    "service": "rag-service",
                    "endpoint": "/rag/ingest",
                    "event": "request_failed",
                    "reason": "unexpected_error",
                    "file_processed": file_path,
                    "error": str(exc),
                    "response_time_ms": round((time.time() - started) * 1000, 2),
                }
            )
        )
        raise HTTPException(status_code=500, detail="Failed to ingest the handbook.") from exc


@app.post("/rag/query")
async def query_kb(request: QueryRequest):
    started = time.time()

    try:
        results, _, debug_results = engine.search(request.query, request.top_k)

        response = {"results": results}

        if request.include_debug:
            response["debug"] = {
                "query": request.query,
                "top_k": request.top_k,
                "scored_candidates": debug_results,
            }

        logger.info(
            json.dumps(
                {
                    "service": "rag-service",
                    "endpoint": "/rag/query",
                    "event": "request_complete",
                    "input_query": request.query,
                    "top_k": request.top_k,
                    "chunks_retrieved": len(results),
                    "similarity_scores": [item["similarity"] for item in results],
                    "response_time_ms": round((time.time() - started) * 1000, 2),
                }
            )
        )

        return response

    except Exception as exc:
        logger.exception(
            json.dumps(
                {
                    "service": "rag-service",
                    "endpoint": "/rag/query",
                    "event": "request_failed",
                    "input_query": request.query,
                    "top_k": request.top_k,
                    "error": str(exc),
                    "response_time_ms": round((time.time() - started) * 1000, 2),
                }
            )
        )
        raise HTTPException(status_code=500, detail="Failed to execute semantic search.") from exc


@app.get("/rag/health")
async def health():
    return engine.get_status()
 