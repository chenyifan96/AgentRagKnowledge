# -*- coding: utf-8 -*-
"""
迪士尼RAG助手 — 交互查询（LangChain版）

使用 LangChain FAISS 加载索引、ChatOpenAI 调用 LLM、LCEL 链组合
"""
import os
import sys
from typing import Optional
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    DASHSCOPE_API_KEY,
    INDEX_PATH,
    LLM_MODEL,
    LLM_BASE_URL,
    IMAGE_KEYWORDS,
    VIDEO_KEYWORDS,
    MEDIA_DISTANCE_THRESHOLD,
    TOP_K,
    RERANK_ENABLED,
    RERANK_RELEVANCE_THRESHOLD,
)
from embeddings import DashScopeMultiModalEmbeddings
from retriever import load_bm25, hybrid_search, print_retrieval_log, search_media, rerank_results

# 相关性兜底的标准话术（与 system prompt 规则 2 口径一致）
NO_CONTEXT_ANSWER = (
    "亲爱的游客，您好！很抱歉，我目前的资料库中暂时没有找到与您问题相关的资料。"
    "建议您咨询园区演职人员，或通过迪士尼度假区官网、官方App、客服热线等官方渠道获取帮助。"
    "如还有其他问题，我随时为您服务！"
)


def load_vectorstore() -> tuple:
    embeddings = DashScopeMultiModalEmbeddings()
    vs = FAISS.load_local(INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
    bm25 = load_bm25()
    bm25_info = f", BM25: {len(bm25.docs)} chunk" if bm25 else ", BM25: 未加载"
    print(f"已加载索引: FAISS {vs.index.ntotal} 条{bm25_info}")
    return vs, bm25


def detect_media_intent(query: str) -> tuple:
    q = query.lower()
    return (
        any(kw in q for kw in IMAGE_KEYWORDS),
        any(kw in q for kw in VIDEO_KEYWORDS),
    )


# ---------- 流水线（分阶段实现，阻塞版 rag_pipeline 与流式版 rag_pipeline_stream 共用） ----------

def _retrieve(query: str, vectorstore: FAISS, bm25_retriever) -> dict:
    """检索阶段：向量化 → 混合检索 → 精排 → 媒体匹配 → 相关性兜底判定（不调 LLM）。"""
    query_vec = vectorstore.embeddings.embed_query(query)

    # 混合检索：FAISS + BM25 → RRF 融合 → rerank 精排
    results = hybrid_search(query, query_vec, vectorstore, bm25_retriever)
    if RERANK_ENABLED:
        results = rerank_results(query, results)

    # 检测媒体意图
    want_image, want_video = detect_media_intent(query)

    # Top-k 文本
    text_results = [r for r in results if r["doc"].metadata.get("type") == "text"][:TOP_K]

    # 匹配图片/视频：独立的类型过滤召回 + 距离阈值。
    # 跨模态距离系统性偏大，媒体在文本为主的融合结果里排不进 Top-K，
    # 不能从 results 里筛（见 retriever.search_media 注释）。
    matched_image: Optional[dict] = None
    if want_image:
        doc = search_media(query_vec, vectorstore, "image", MEDIA_DISTANCE_THRESHOLD)
        matched_image = doc.metadata if doc else None

    matched_video: Optional[dict] = None
    if want_video:
        doc = search_media(query_vec, vectorstore, "video", MEDIA_DISTANCE_THRESHOLD)
        matched_video = doc.metadata if doc else None

    # 相关性兜底：无文本候选，或精排最高分低于阈值 → 判定知识库无相关资料，
    # 跳过 LLM 调用直接返回标准话术（省一次 LLM 开销，也避免模型在无关
    # 上下文里强行找答案）。媒体命中仍会追加在末尾。
    # rerank 不可用（降级回 RRF，无 rerank_score）时不兜底，保持旧行为。
    gated = not text_results or (
        "rerank_score" in text_results[0]
        and text_results[0]["rerank_score"] < RERANK_RELEVANCE_THRESHOLD
    )

    return {
        "results": results,
        "text_results": text_results,
        "matched_image": matched_image,
        "matched_video": matched_video,
        "gated": gated,
    }


def _build_chain():
    """LCEL 链: prompt → llm → string"""
    prompt = ChatPromptTemplate.from_messages([
        ("system",
            "你是一个迪士尼客服助手。请严格遵守以下规则：\n"
            "1. 仅根据[背景知识]中的内容回答用户问题，禁止编造背景知识中没有的信息；\n"
            "2. 如果背景知识不足以回答，请如实告知暂时缺少相关资料，"
            "并建议用户咨询园区演职人员或迪士尼官方渠道；\n"
            "3. 始终保持迪士尼客服的友好、热情语气。"
        ),
        ("user",
            "[背景知识]\n{context}\n[用户问题]\n{question}"
        ),
    ])
    llm = ChatOpenAI(
        model=LLM_MODEL,
        api_key=DASHSCOPE_API_KEY,
        base_url=LLM_BASE_URL,
    )
    return prompt | llm | StrOutputParser()


def _build_context(text_results: list) -> str:
    """拼接 LLM 上下文（相关度优先展示精排分，rerank 降级时退回 RRF 分数）"""
    parts = []
    for i, r in enumerate(text_results):
        m = r["doc"].metadata
        score = r.get("rerank_score", r["similarity"])
        parts.append(
            f"背景知识 {i+1} (来源: {m['source']}, 相关度: {score:.4f}):\n"
            f"{r['doc'].page_content}\n\n"
        )
    return "".join(parts)


def _append_media(answer: str, matched_image: Optional[dict], matched_video: Optional[dict]) -> str:
    if matched_image:
        answer += f"\n\n[相关图片]: {matched_image['path']}"
    if matched_video:
        answer += f"\n\n[相关视频]: {matched_video['url']}"
    return answer


def _final_result(answer: str, state: dict) -> dict:
    return {
        "answer": answer,
        "gated": state["gated"],
        "results": state["results"],
        "text_results": state["text_results"],
        "matched_image": state["matched_image"],
        "matched_video": state["matched_video"],
    }


def rag_pipeline(query: str, vectorstore: FAISS, bm25_retriever) -> dict:
    """完整 RAG 流水线（阻塞版）：向量化 → 混合检索 → 精排 → 相关性兜底 → 媒体匹配 → LLM 生成。

    返回结构化结果（不打印日志），供 CLI 与 Web 端共用：
    {
        "answer": str,                  # 回答文本（命中媒体时末尾附图片路径/视频链接）
        "gated": bool,                  # True=触发相关性兜底（无相关资料，未调 LLM）
        "results": List[dict],          # hybrid_search 全量融合结果（含精排分）
        "text_results": List[dict],     # 精排后送入 LLM 的 Top-K 文本
        "matched_image": dict | None,   # 图片 metadata（含 path）
        "matched_video": dict | None,   # 视频 metadata（含 url）
    }
    """
    state = _retrieve(query, vectorstore, bm25_retriever)
    if state["gated"]:
        answer = NO_CONTEXT_ANSWER
    else:
        answer = _build_chain().invoke({
            "context": _build_context(state["text_results"]),
            "question": query,
        })
    answer = _append_media(answer, state["matched_image"], state["matched_video"])
    return _final_result(answer, state)


def rag_pipeline_stream(query: str, vectorstore: FAISS, bm25_retriever):
    """流式 RAG 流水线（Web 端用）：LLM 回答逐块产出。

    依次 yield 事件 dict（由 Web 层序列化为 NDJSON）：
      {"type": "meta",  "gated": bool}          检索完成，先告知是否触发兜底
      {"type": "delta", "text": str}            回答文本增量（含末尾媒体追加）
      {"type": "done",  "result": dict}         结束，附与 rag_pipeline 同构的结果
    """
    state = _retrieve(query, vectorstore, bm25_retriever)
    yield {"type": "meta", "gated": state["gated"]}

    if state["gated"]:
        answer = NO_CONTEXT_ANSWER
        yield {"type": "delta", "text": answer}
    else:
        parts = []
        for chunk in _build_chain().stream({
            "context": _build_context(state["text_results"]),
            "question": query,
        }):
            parts.append(chunk)
            yield {"type": "delta", "text": chunk}
        answer = "".join(parts)

    # 媒体追加也作为增量推送，前端无需特殊处理
    if state["matched_image"]:
        tail = f"\n\n[相关图片]: {state['matched_image']['path']}"
        answer += tail
        yield {"type": "delta", "text": tail}
    if state["matched_video"]:
        tail = f"\n\n[相关视频]: {state['matched_video']['url']}"
        answer += tail
        yield {"type": "delta", "text": tail}

    yield {"type": "done", "result": _final_result(answer, state)}


def rag_ask(query: str, vectorstore: FAISS, bm25_retriever) -> str:
    """CLI 入口：跑流水线并打印检索日志，返回回答文本。"""
    r = rag_pipeline(query, vectorstore, bm25_retriever)
    print_retrieval_log(r["results"], TOP_K)
    return r["answer"]


if __name__ == "__main__":
    vs, bm25 = load_vectorstore()
    print("\n迪士尼RAG助手已就绪，输入问题开始查询（输入 quit 退出）\n")

    while True:
        try:
            query = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break
        if not query:
            continue
        if query.lower() == "quit":
            print("再见！")
            break
        answer = rag_ask(query, vs, bm25)
        print(f"\n{answer}\n")
