# -*- coding: utf-8 -*-
"""BM25 + FAISS 混合检索器 — 通过 RRF（Reciprocal Rank Fusion）融合两路召回"""

import hashlib
import os
import pickle
import sys
from typing import List, Tuple, Optional, Dict
import jieba
import numpy as np
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import BM25_INDEX_PATH, HYBRID_TOP_K, RRF_K, RERANK_CANDIDATES
from reranker import rerank_documents


class BM25Retriever:
    """BM25 关键词检索器，用 jieba 做中文分词"""

    def __init__(self, docs: List[Document], tokenized_corpus: List[List[str]], bm25: BM25Okapi):
        self.docs = docs
        self.tokenized_corpus = tokenized_corpus
        self.bm25 = bm25

    @classmethod
    def from_documents(cls, docs: List[Document]) -> "BM25Retriever":
        tokenized = [list(jieba.cut(doc.page_content)) for doc in docs]
        return cls(docs, tokenized, BM25Okapi(tokenized))

    def search_with_ranks(self, query: str, k: int = HYBRID_TOP_K) -> List[Tuple[Document, float, int]]:
        """返回 Top-k (Document, score, rank)，score 越高越相关"""
        tokens = list(jieba.cut(query))
        scores = self.bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:k]
        results = []
        for rank, i in enumerate(top_indices, start=1):
            results.append((self.docs[i], float(scores[i]), rank))
        return results

    def search(self, query: str, k: int = HYBRID_TOP_K) -> List[Tuple[Document, float]]:
        results = self.search_with_ranks(query, k)
        return [(doc, score) for doc, score, _ in results]


def save_bm25(retriever: BM25Retriever, path: str = BM25_INDEX_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({
            "docs": retriever.docs,
            "tokenized_corpus": retriever.tokenized_corpus,
        }, f)


def load_bm25(path: str = BM25_INDEX_PATH) -> Optional[BM25Retriever]:
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        data = pickle.load(f)
    return BM25Retriever(data["docs"], data["tokenized_corpus"], BM25Okapi(data["tokenized_corpus"]))


def _chunk_key(doc: Document) -> str:
    """chunk 级身份键：同一文件内内容相同的 chunk 才视为同一条。

    不能用 metadata["source"]（文件路径）——同一文件切出的所有 chunk 共享
    source，会把不同 chunk 错误合并成一条（只保留首见 chunk 的正文）。
    """
    src = doc.metadata.get("source", "")
    return hashlib.md5(f"{src}\x00{doc.page_content or ''}".encode("utf-8")).hexdigest()


def rrf_merge(
    faiss_results: List[Tuple[Document, float]],
    bm25_results: List[Tuple[Document, float]],
    k: int = RRF_K,
) -> Tuple[List[Tuple[Document, float, float]], Dict[str, dict]]:
    """Reciprocal Rank Fusion，合并两路检索结果。

    faiss_results: [(doc, distance)]，距离越小越好
    bm25_results: [(doc, score)]，分数越大越好

    返回:
        merged: [(doc, rrf_score, original_faiss_distance)]，按 RRF 分数降序
        track: {doc_id: {"source_type": "FAISS+BM25"|"FAISS-only"|"BM25-only",
                         "faiss_rank": int|None, "bm25_rank": int|None, "bm25_score": float|None}}
    """
    rrf_scores: dict = {}
    faiss_dist_map: dict = {}
    track: dict = {}

    for rank, (doc, dist) in enumerate(faiss_results, start=1):
        doc_id = _chunk_key(doc)
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (k + rank)
        faiss_dist_map[doc_id] = dist
        track[doc_id] = {"source_type": "FAISS-only", "faiss_rank": rank, "bm25_rank": None, "bm25_score": None}

    for rank, (doc, score) in enumerate(bm25_results, start=1):
        doc_id = _chunk_key(doc)
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (k + rank)
        if doc_id in track:
            track[doc_id]["source_type"] = "FAISS+BM25"
            track[doc_id]["bm25_rank"] = rank
            track[doc_id]["bm25_score"] = score
        else:
            track[doc_id] = {"source_type": "BM25-only", "faiss_rank": None, "bm25_rank": rank, "bm25_score": score}

    doc_map = {}
    for doc, _ in faiss_results:
        doc_map[_chunk_key(doc)] = doc
    for doc, _ in bm25_results:
        key = _chunk_key(doc)
        if key not in doc_map:
            doc_map[key] = doc

    merged = [
        (doc_map[doc_id], score, faiss_dist_map.get(doc_id, float("inf")))
        for doc_id, score in rrf_scores.items()
        if doc_id in doc_map
    ]
    merged.sort(key=lambda x: x[1], reverse=True)
    return merged, track


def hybrid_search(
    query: str,
    query_vec: List[float],
    faiss_store: FAISS,
    bm25_retriever: Optional[BM25Retriever],
    top_k: int = HYBRID_TOP_K,
) -> List[dict]:
    """混合检索入口：FAISS + BM25 → RRF 融合，返回统一结构。

    返回格式: [{"doc": Document, "distance": float, "similarity": float,
                "faiss_distance": float, "source_type": str,
                "faiss_rank": int|None, "bm25_rank": int|None, "bm25_score": float|None}, ...]
    """

    # --- FAISS 检索 ---
    faiss_docs_scores = faiss_store.similarity_search_with_score_by_vector(
        query_vec, k=top_k
    )

    # --- BM25 检索 ---
    if bm25_retriever:
        bm25_docs_scores = bm25_retriever.search(query, k=top_k)
    else:
        bm25_docs_scores = []

    # --- RRF 融合 ---
    if bm25_docs_scores:
        merged, track = rrf_merge(faiss_docs_scores, bm25_docs_scores)
    else:
        merged = [(doc, 1 / (1 + dist), dist) for doc, dist in faiss_docs_scores]
        merged.sort(key=lambda x: x[1], reverse=True)
        track = {
            _chunk_key(doc): {
                "source_type": "FAISS-only", "faiss_rank": i, "bm25_rank": None, "bm25_score": None
            }
            for i, (doc, _) in enumerate(faiss_docs_scores, start=1)
        }

    # 统一成原有格式
    results = []
    for rank, (doc, rrf_score, faiss_dist) in enumerate(merged, start=1):
        doc_id = _chunk_key(doc)
        t = track.get(doc_id, {"source_type": "?", "faiss_rank": None, "bm25_rank": None, "bm25_score": None})
        similarity = rrf_score
        distance = 1 / similarity - 1 if similarity > 0 else float("inf")
        results.append({
            "doc": doc,
            "distance": distance,
            "similarity": similarity,
            "faiss_distance": faiss_dist,
            "source_type": t["source_type"],
            "faiss_rank": t["faiss_rank"],
            "bm25_rank": t["bm25_rank"],
            "bm25_score": t["bm25_score"],
        })

    return results


def rerank_results(query: str, results: List[dict], candidates: int = RERANK_CANDIDATES) -> List[dict]:
    """对混合检索结果里的文本条目做 rerank 精排：原位标注分数并重排。

    - 候选取 results 中前 candidates 条文本（图片/视频的 page_content 是
      占位符，没有语义，不送精排；媒体匹配走 search_media 独立通路）
    - 命中的文本条目写入 r["rerank_score"]，文本整体按精排分降序排到前面
    - rerank API 失败时原样返回（降级回 RRF 顺序），不中断流水线
    """
    text_idx = [i for i, r in enumerate(results)
                if r["doc"].metadata.get("type") == "text"][:candidates]
    if not text_idx:
        return results

    ranked = rerank_documents(query, [results[i]["doc"] for i in text_idx])
    if ranked is None:
        return results

    score_by_doc = {id(doc): score for doc, score in ranked}
    for i in text_idx:
        score = score_by_doc.get(id(results[i]["doc"]))
        if score is not None:
            results[i]["rerank_score"] = score

    reranked_text = sorted(
        (results[i] for i in text_idx),
        key=lambda r: r.get("rerank_score", float("-inf")),
        reverse=True,
    )
    others = [r for i, r in enumerate(results) if i not in set(text_idx)]
    return reranked_text + others


def search_media(
    query_vec: List[float],
    faiss_store: FAISS,
    media_type: str,
    threshold: float,
) -> Optional[Document]:
    """跨模态媒体检索：类型过滤的 FAISS 召回，返回阈值内最近的媒体 Document（无则 None）。

    媒体向量与文本查询的 L2 距离（~1.5）系统性大于文本-文本距离（~0.55），
    媒体在以文本为主的 Top-K 融合结果里永远排不进前列（实测全库排名 350+）。
    所以媒体匹配必须走独立的类型过滤召回，再单独过距离阈值，
    不能复用 hybrid_search 的融合结果。IndexFlatL2 本身是暴力检索，
    k=ntotal 全库取回的代价可忽略。
    """
    hits = faiss_store.similarity_search_with_score_by_vector(
        query_vec, k=faiss_store.index.ntotal
    )
    # hits 按距离升序，第一个匹配类型的即最近的；最近的都过不了阈值则无命中
    for doc, dist in hits:
        if doc.metadata.get("type") == media_type:
            return doc if dist < threshold else None
    return None


def print_retrieval_log(results: List[dict], top_k: int = 3):
    """打印检索结果日志，标明每条数据的来源（FAISS / BM25 / FAISS+BM25）及精排分"""

    has_rerank = any(r.get("rerank_score") is not None for r in results)

    header = f"{'#':<3} {'来源':<14} {'类型':<6} {'FAISS排名':<10} {'BM25排名':<9} {'BM25分数':<9} {'RRF分数':<9} {'FAISS距离':<10} {'精排分':<9} {'来源文件'}" if has_rerank else \
             f"{'#':<3} {'来源':<14} {'类型':<6} {'FAISS排名':<10} {'BM25排名':<9} {'BM25分数':<9} {'RRF分数':<9} {'FAISS距离':<10} {'来源文件'}"
    sep = "-" * len(header)

    title = "  检索结果日志（混合检索: FAISS + BM25 → RRF 融合 → rerank 精排）" if has_rerank else \
            "  检索结果日志（混合检索: FAISS + BM25 → RRF 融合）"
    print(f"\n{'='*60}")
    print(title)
    print(f"{'='*60}")
    print(header)
    print(sep)

    for i, r in enumerate(results[:20], start=1):  # 最多展示前20条
        doc_type = r["doc"].metadata.get("type", "?")
        source = r["doc"].metadata.get("source", "?")[:50]
        faiss_rank = str(r.get("faiss_rank") or "-")
        bm25_rank = str(r.get("bm25_rank") or "-")
        bm25_score = f"{r['bm25_score']:.4f}" if r.get("bm25_score") is not None else "-"
        source_type = r.get("source_type", "?")

        # 来源标记
        if source_type == "FAISS+BM25":
            tag = "FAISS + BM25"
        elif source_type == "FAISS-only":
            tag = "FAISS only"
        elif source_type == "BM25-only":
            tag = "BM25 only"
        else:
            tag = source_type

        rerank_score = f"{r['rerank_score']:.4f}" if r.get("rerank_score") is not None else "-"
        line = f"{i:<3} {tag:<14} {doc_type:<6} {faiss_rank:<10} {bm25_rank:<9} {bm25_score:<9} {r['similarity']:.6f}  {r.get('faiss_distance', '-'):>8.4f}  {rerank_score:<9} {source}" if has_rerank else \
               f"{i:<3} {tag:<14} {doc_type:<6} {faiss_rank:<10} {bm25_rank:<9} {bm25_score:<9} {r['similarity']:.6f}  {r.get('faiss_distance', '-'):>8.4f}  {source}"
        print(line)

    # 统计汇总
    text_results = [r for r in results if r["doc"].metadata.get("type") == "text"]
    top_text = text_results[:top_k]
    faiss_only = sum(1 for r in top_text if r.get("source_type") == "FAISS-only")
    bm25_only = sum(1 for r in top_text if r.get("source_type") == "BM25-only")
    both = sum(1 for r in top_text if r.get("source_type") == "FAISS+BM25")

    print(sep)
    print(f"  最终送入LLM的Top-{top_k}文本: FAISS独有={faiss_only}, BM25独有={bm25_only}, 双路重合={both}")
    print(f"{'='*60}\n")
