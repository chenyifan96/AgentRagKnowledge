# -*- coding: utf-8 -*-
"""
迪士尼RAG助手 — Web 端（FastAPI）

启动方式（任选其一）:
    python src/web_app.py
    cd src && uvicorn web_app:app --port 8081

端点:
    GET  /api/health          启动自检（索引条目数）
    POST /api/chat            问答（阻塞，一次性返回完整结果）
    POST /api/chat/stream     问答（流式 NDJSON：meta → delta* → done）
    GET  /api/history         本会话历史（刷新恢复用）
    POST /api/session/reset   新对话（清旧会话数据 + 换新会话号）
    GET  /                    前端聊天页面（src/static/）

多轮会话：历史存服务端 SQLite（history_store.py），会话由 httpOnly cookie
（disney_session，uuid4）标识——前端不持有历史，客户端无法伪造 assistant
消息注入意图识别；服务端只回放自己记录的轮次。
"""
import json
import os
import sys
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import HISTORY_MAX_MESSAGES, HISTORY_TTL_HOURS
from history_store import HistoryStore
from query import load_vectorstore, rag_pipeline, rag_pipeline_stream

# 全局索引单例（lifespan 启动时加载一次，加载约 3s）
_vectorstore = None
_bm25 = None
_history: Optional[HistoryStore] = None

SESSION_COOKIE = "disney_session"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _vectorstore, _bm25, _history
    print("正在加载索引（FAISS + BM25）...")
    _vectorstore, _bm25 = load_vectorstore()
    _history = HistoryStore()
    expired = _history.cleanup_expired()
    if expired:
        print(f"已清理 {expired} 条过期会话记录（TTL {HISTORY_TTL_HOURS}h）")
    print("索引加载完毕，Web 服务就绪")
    yield


app = FastAPI(title="迪士尼RAG助手", lifespan=lifespan)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, description="用户问题")
    # 注意：不接受客户端传入的历史——历史只来自服务端存储（防伪造注入），
    # body 里多塞的 history 等字段会被 pydantic 直接忽略。


def _session_id(request: Request) -> tuple:
    """读 cookie 里的会话号；无则新建。返回 (sid, is_new)。"""
    sid = request.cookies.get(SESSION_COOKIE)
    if sid and _history is not None and sid.isalnum() and len(sid) == 32:
        return sid, False
    return HistoryStore.new_session_id(), True


def _set_session_cookie(response, sid: str) -> None:
    """httpOnly：JS 读不到（防 XSS 窃取）；SameSite=Lax：跨站请求不带；
    Max-Age 与会话 TTL 对齐，过期自然失效。"""
    response.set_cookie(
        SESSION_COOKIE, sid,
        max_age=HISTORY_TTL_HOURS * 3600,
        httponly=True,
        samesite="lax",
        path="/api",
    )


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


def _chat_payload(query: str, r: dict, sid: str = "") -> dict:
    """/api/chat 与流式端点 done 事件共用的响应结构"""
    retrieval, summary = _serialize_retrieval(r["results"], len(r["text_results"]))
    intent = (r.get("intent") or {}).get("intent")  # classify_intent 判定的真实意图
    return {
        "answer": r["answer"],
        "gated": r.get("gated", False),  # True=触发相关性兜底（未调 LLM，直接返回标准话术）
        "intent": intent,                # knowledge / image / video / chitchat
        "rewritten_query": (r.get("intent") or {}).get("rewritten_query") or "",  # 多轮改写/规范化后的完整问句
        "analysis": r.get("analysis", ""),  # 两段式 COT 的 pass 1 内部核对（未开/兜底/寒暄为空）
        "session_id": sid,               # 本轮所用会话（调试/透明用；前端凭 cookie 自动续接）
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
def chat(req: ChatRequest, request: Request):
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=422, detail="问题不能为空")
    if _vectorstore is None:
        raise HTTPException(status_code=503, detail="索引未加载")

    sid, is_new = _session_id(request)
    history = _history.get_history(sid, HISTORY_MAX_MESSAGES)

    try:
        r = rag_pipeline(query, _vectorstore, _bm25, history=history)
    except Exception as e:
        return JSONResponse(
            status_code=502,
            content={"detail": f"RAG 流水线执行失败: {type(e).__name__}: {e}"},
        )

    # 服务端入史：只记录自己产出的轮次（含兜底/寒暄回答，与 CLI 口径一致）
    _history.append(sid, "user", query)
    _history.append(sid, "assistant", r["answer"])

    resp = JSONResponse(_chat_payload(query, r, sid))
    if is_new:
        _set_session_cookie(resp, sid)
    return resp


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest, request: Request):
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

    # 会话与历史在生成器外先取好：cookie 要设在 StreamingResponse 头上，
    # 且避免生成器惰性执行时序带来的竞态
    sid, is_new = _session_id(request)
    history = _history.get_history(sid, HISTORY_MAX_MESSAGES)

    def event_gen():
        answer_parts = []
        try:
            for event in rag_pipeline_stream(query, _vectorstore, _bm25, history=history):
                if event["type"] == "delta":
                    answer_parts.append(event["text"])
                if event["type"] == "done":
                    event = {"type": "done", "payload": _chat_payload(query, event["result"], sid)}
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except Exception as e:
            yield json.dumps(
                {"type": "error", "detail": f"{type(e).__name__}: {e}"},
                ensure_ascii=False,
            ) + "\n"
            return
        # 正常收尾才入史（中途异常的半截回答不入，避免污染下一轮改写）
        if answer_parts:
            _history.append(sid, "user", query)
            _history.append(sid, "assistant", "".join(answer_parts))

    resp = StreamingResponse(event_gen(), media_type="application/x-ndjson")
    if is_new:
        _set_session_cookie(resp, sid)
    return resp


@app.get("/api/history")
def get_history(request: Request):
    """本会话全量历史（前端刷新恢复用）。无 cookie 返回空列表，不新建会话。"""
    sid = request.cookies.get(SESSION_COOKIE)
    messages = _history.get_all(sid) if sid else []
    return {"session_id": sid or "", "messages": messages}


@app.post("/api/session/reset")
def session_reset(request: Request):
    """新对话：清掉旧会话数据并换新会话号（旧 cookie 立即失效）"""
    sid = request.cookies.get(SESSION_COOKIE)
    if sid:
        _history.clear(sid)
    new_sid = HistoryStore.new_session_id()
    resp = JSONResponse({"session_id": new_sid, "cleared": bool(sid)})
    _set_session_cookie(resp, new_sid)
    return resp


# 前端静态页面（挂载在最后，避免遮蔽 /api 路由）
_STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
app.mount("/", StaticFiles(directory=_STATIC_DIR, html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    # Serverless/容器部署：平台注入 PORT，且网关只转发监听 0.0.0.0 的服务；
    # 本地不设环境变量时同样默认 0.0.0.0:8081（本机仍可用 127.0.0.1 访问）
    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "8081")))
