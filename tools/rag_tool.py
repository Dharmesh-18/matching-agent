import os
import json
from pathlib import Path
from typing import List, Dict, Any, Optional

from rag.rag_pipeline import HybridRAGPipeline
from rag.schemas import UserRole

# Singleton instance so we don't reload SentenceTransformer on every query
_RAG_PIPELINE: Optional[HybridRAGPipeline] = None


def get_rag_pipeline(
    persist_dir: str = "./chroma_store",
    collection_name: str = "resumes_collection",
) -> HybridRAGPipeline:
    """Lazy-initializes and caches the HybridRAGPipeline instance."""
    global _RAG_PIPELINE
    if _RAG_PIPELINE is None:
        _RAG_PIPELINE = HybridRAGPipeline(
            persist_dir=persist_dir,
            collection_name=collection_name,
        )
    return _RAG_PIPELINE


def _ensure_resume_metadata(resumes_dir: str, metadata_path: str) -> None:
    """
    Auto-generates a metadata.json mapping for all resumes in resumes_dir
    so Milestone 2's fail-safe RBAC policy doesn't lock them to 'executive' only.
    """
    r_dir = Path(resumes_dir)
    if not r_dir.exists():
        raise FileNotFoundError(f"Resumes directory not found: {resumes_dir}")

    supported_exts = {".pdf", ".docx", ".md", ".txt"}
    meta_map: Dict[str, Dict[str, Any]] = {}

    for p in sorted(r_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in supported_exts and not p.name.startswith("."):
            candidate_id = p.stem
            meta_map[p.name] = {
                "doc_id": candidate_id,
                "title": candidate_id.replace("_", " ").replace("-", " ").title(),
                "department": "recruitment",
                "sensitivity": "internal",
                "allowed_roles": [UserRole.HR.value, UserRole.MANAGER.value, UserRole.EXECUTIVE.value],
            }

    meta_file = Path(metadata_path)
    meta_file.parent.mkdir(parents=True, exist_ok=True)
    meta_file.write_text(json.dumps(meta_map, indent=2), encoding="utf-8")


def index_resumes(
    resumes_dir: str = "./data/resumes",
    metadata_path: str = "./data/resume_metadata.json",
    force_reindex: bool = False,
) -> Dict[str, Any]:
    """
    Indexes all resumes in resumes_dir into ChromaDB + BM25 using Milestone 2's pipeline.
    Skips re-indexing if chunks are already persisted unless force_reindex=True.
    """
    try:
        pipeline = get_rag_pipeline()
        if pipeline.chunks and not force_reindex:
            return {
                "status": "success",
                "message": f"Loaded existing index with {len(pipeline.chunks)} chunks.",
                "chunk_count": len(pipeline.chunks),
            }

        _ensure_resume_metadata(resumes_dir, metadata_path)
        chunk_count = pipeline.ingest_directory(
            docs_dir=resumes_dir,
            metadata_path=metadata_path,
            reset_index=True,
        )
        return {
            "status": "success",
            "message": f"Successfully indexed {chunk_count} resume chunks from {resumes_dir}.",
            "chunk_count": chunk_count,
        }
    except Exception as e:
        return {"status": "error", "message": f"Resume indexing failed: {str(e)}"}


def rag_search_resumes(query: str, top_k: int = 10, mode: str = "hybrid") -> List[Dict[str, Any]]:
    """
    Milestone 2 RAG search tool adapted for candidate retrieval.
    Returns candidate-grouped chunks with semantic, BM25, and RRF scores.
    """
    if not query or not query.strip():
        return []

    pipeline = get_rag_pipeline()
    if not pipeline.chunks:
        index_resumes()

    # Fetch extra chunks because a single candidate may have multiple chunks
    traces, _ = pipeline.retrieve(
        question=query,
        user_role=UserRole.HR.value,
        top_k=max(top_k * 3, 20),
        mode=mode,
    )

    # Group chunks by candidate_id (doc_id) and keep the best RRF score per candidate
    grouped: Dict[str, Dict[str, Any]] = {}
    for t in traces:
        cid = t.doc_id
        if cid not in grouped:
            grouped[cid] = {
                "candidate_id": cid,
                "best_rrf_score": t.rrf_score,
                "semantic_score": t.semantic_score,
                "bm25_score": t.bm25_score,
                "matched_excerpts": [t.excerpt],
            }
        else:
            grouped[cid]["matched_excerpts"].append(t.excerpt)
            if t.rrf_score > grouped[cid]["best_rrf_score"]:
                grouped[cid]["best_rrf_score"] = t.rrf_score
                grouped[cid]["semantic_score"] = t.semantic_score
                grouped[cid]["bm25_score"] = t.bm25_score

    ranked = sorted(grouped.values(), key=lambda x: x["best_rrf_score"], reverse=True)
    return ranked[:top_k]