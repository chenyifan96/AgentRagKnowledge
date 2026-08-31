# -*- coding: utf-8 -*-
"""
迪士尼RAG助手 — Web 端（FastAPI）

启动方式（任选其一）:
    python src/web_app.py
    cd src && uvicorn web_app:app --port 8000

端点:
    GET  /api/health          启动自检（索引条目数）
    POST /api/chat            问答（阻塞，一次性返回完整结果）
    POST /api/chat/stream     问答（流式 NDJSON：meta → delta* → done）
    GET  /                    前端聊天页面（src/static/）
"""
import json
import os
import sys
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from query import load_vectorstore, rag_pipeline, rag_pipeline_stream

# 全局索引单例（lifespan 启动时加载一次，加载约 3s）
_vectorstore = None
_bm25 = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _vectorstore, _bm25
    print("正在加载索引（FAISS + BM25）...")
    _vectorstore, _bm25 = load_vectorstore()
    print("索引加载完毕，Web 服务就绪")
    yield


app = FastAPI(title="迪士尼RAG助手", lifespan=lifespan)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, description="用户问题")


def _sanitize_media(meta: Optional[dict]) -> Optional[dict]:
    """媒体 metadata 防御性清洗：只保留基础类型，其余转字符串（避免 numpy 类型破坏 JSON 序列化）。"""
    if not meta:
        return None
    return {
        k: (v if isinstance(v, (str, int, float, bool, type(None))) else str(v))
        for k, v in meta.items()
    }


def _serialize_retrieval(results: list, top_k_text: int) -> tuple:
    """把 hybrid_search 的 Document 结果转成可 JSON 序列化的精简结构。

    返回 (retrieval 列表, Top-K 文本来源统计)。
    注意：FAISS 返回的距离是 numpy.float32（非 Python float，jsonable_encoder 不认），必须 float() 显式转换。
    """
    retrieval = []
    for rank, r in enumerate(results, start=1):
        m = r["doc"].metadata
        snippet = (r["doc"].page_content or "").strip().replace("\n", " ")
        faiss_dist = r.get("faiss_distance")
        retrieval.append({
            "rank": rank,
            "source_type": r.get("source_type", "?"),        # FAISS+BM25 / FAISS-only / BM25-only
            "doc_type": m.get("type", "?"),                   # text / image / video
            "source": m.get("source", "?"),
            "similarity": round(float(r["similarity"]), 6),   # RRF 分数
            "rerank_score": round(float(r["rerank_score"]), 4) if r.get("rerank_score") is not None else None,  # gte-rerank 精排分
            "faiss_distance": round(float(faiss_dist), 4) if faiss_dist is not None and faiss_dist != float("inf") else None,
            "faiss_rank": r.get("faiss_rank"),
            "bm25_rank": r.get("bm25_rank"),
            "bm25_score": round(float(r["bm25_score"]), 4) if r.get("bm25_score") is not None else None,
            "snippet": snippet[:100],
        })

    # Top-K 文本来源统计（对应 CLI 的 print_retrieval_log 汇总行）
    text_results = [r for r in results if r["doc"].metadata.get("type") == "text"][:top_k_text]
    summary = {
        "faiss_only": sum(1 for r in text_results if r.get("source_type") == "FAISS-only"),
        "bm25_only": sum(1 for r in text_results if r.get("source_type") == "BM25-only"),
        "both": sum(1 for r in text_results if r.get("source_type") == "FAISS+BM25"),
    }
    return retrieval, summary


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "faiss_count": _vectorstore.index.ntotal if _vectorstore else 0,
        "bm25_count": len(_bm25.docs) if _bm25 else 0,
    }


def _chat_payload(query: str, r: dict) -> dict:
    """/api/chat 与流式端点 done 事件共用的响应结构"""
    retrieval, summary = _serialize_retrieval(r["results"], len(r["text_results"]))
    intent = (r.get("intent") or {}).get("intent")  # classify_intent 判定的真实意图
    return {
        "answer": r["answer"],
        "gated": r.get("gated", False),  # True=触发相关性兜底（未调 LLM，直接返回标准话术）
        "intent": intent,                # knowledge / image / video / chitchat
        "summary": summary,
        "media": {
            "intent": intent,
            "intent_image": intent == "image",
            "intent_video": intent == "video",
            "matched_image": _sanitize_media(r["matched_image"]),
            "matched_video": _sanitize_media(r["matched_video"]),
        },
        "retrieval": retrieval,
    }


@app.post("/api/chat")
def chat(req: ChatRequest):
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=422, detail="问题不能为空")

    try:
        r = rag_pipeline(query, _vectorstore, _bm25)
    except Exception as e:
        return JSONResponse(
            status_code=502,
            content={"detail": f"RAG 流水线执行失败: {type(e).__name__}: {e}"},
        )

    return _chat_payload(query, r)


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest):
    """流式问答（NDJSON，每行一个 JSON 事件）：

        {"type": "meta",  "gated": bool}     检索完成
        {"type": "delta", "text": str}       回答文本增量（可多次）
        {"type": "done",  "payload": {...}}  结束，payload 与 /api/chat 响应同构
        {"type": "error", "detail": str}     中途失败（此时 HTTP 状态已是 200）
    """
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=422, detail="问题不能为空")
    if _vectorstore is None:
        raise HTTPException(status_code=503, detail="索引未加载")

    def event_gen():
        try:
            for event in rag_pipeline_stream(query, _vectorstore, _bm25):
                if event["type"] == "done":
                    event = {"type": "done", "payload": _chat_payload(query, event["result"])}
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except Exception as e:
            yield json.dumps(
                {"type": "error", "detail": f"{type(e).__name__}: {e}"},
                ensure_ascii=False,
            ) + "\n"

    return StreamingResponse(event_gen(), media_type="application/x-ndjson")


# 前端静态页面（挂载在最后，避免遮蔽 /api 路由）
_STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
app.mount("/", StaticFiles(directory=_STATIC_DIR, html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
