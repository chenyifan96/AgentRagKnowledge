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
)
from embeddings import DashScopeMultiModalEmbeddings
from retriever import load_bm25, hybrid_search, print_retrieval_log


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


def rag_pipeline(query: str, vectorstore: FAISS, bm25_retriever) -> dict:
    """完整 RAG 流水线：向量化 → 混合检索 → 媒体匹配 → LLM 生成。

    返回结构化结果（不打印日志），供 CLI 与 Web 端共用：
    {
        "answer": str,                  # 回答文本（命中媒体时末尾附图片路径/视频链接）
        "results": List[dict],          # hybrid_search 全量融合结果
        "text_results": List[dict],     # 送入 LLM 的 Top-K 文本
        "matched_image": dict | None,   # 图片 metadata（含 path）
        "matched_video": dict | None,   # 视频 metadata（含 url）
    }
    """
    embeddings: DashScopeMultiModalEmbeddings = vectorstore.embeddings
    query_vec = embeddings.embed_query(query)

    # 混合检索：FAISS + BM25 → RRF 融合
    results = hybrid_search(query, query_vec, vectorstore, bm25_retriever)

    # 检测媒体意图
    want_image, want_video = detect_media_intent(query)

    # Top-k 文本
    text_results = [r for r in results if r["doc"].metadata.get("type") == "text"][:TOP_K]

    # 匹配图片（用原始 FAISS L2 距离做阈值判断）
    matched_image: Optional[dict] = None
    if want_image:
        imgs = [r for r in results if r["doc"].metadata.get("type") == "image" and r.get("faiss_distance", float("inf")) < MEDIA_DISTANCE_THRESHOLD]
        if imgs:
            imgs.sort(key=lambda x: x["faiss_distance"])
            matched_image = imgs[0]["doc"].metadata

    # 匹配视频（用原始 FAISS L2 距离做阈值判断）
    matched_video: Optional[dict] = None
    if want_video:
        vids = [r for r in results if r["doc"].metadata.get("type") == "video" and r.get("faiss_distance", float("inf")) < MEDIA_DISTANCE_THRESHOLD]
        if vids:
            vids.sort(key=lambda x: x["faiss_distance"])
            matched_video = vids[0]["doc"].metadata

    # 构建上下文
    context_str = ""
    for i, r in enumerate(text_results):
        m = r["doc"].metadata
        context_str += (
            f"背景知识 {i+1} (来源: {m['source']}, 相似度: {r['similarity']:.4f}):\n"
            f"{r['doc'].page_content}\n\n"
        )

    # LCEL 链: prompt → llm → string
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个迪士尼客服助手。"),
        ("user",
            "[背景知识]\n{context}\n[用户问题]\n{question}"
        ),
    ])
    llm = ChatOpenAI(
        model=LLM_MODEL,
        api_key=DASHSCOPE_API_KEY,
        base_url=LLM_BASE_URL,
    )
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context_str, "question": query})

    # 附加媒体
    if matched_image:
        answer += f"\n\n[相关图片]: {matched_image['path']}"
    if matched_video:
        answer += f"\n\n[相关视频]: {matched_video['url']}"

    return {
        "answer": answer,
        "results": results,
        "text_results": text_results,
        "matched_image": matched_image,
        "matched_video": matched_video,
    }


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
