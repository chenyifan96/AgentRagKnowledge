# -*- coding: utf-8 -*-
"""迪士尼RAG助手 — 检索质量评测（纯检索层，不调 LLM）

用法:
    python src/evaluate.py           # 全量评测
    python src/evaluate.py -v        # 额外打印每条的 Hybrid Top-3 来源

指标（仅统计文本 chunk）:
    hit@k — 期望来源文件出现在 Top-k 文本结果中
    MRR   — 首个命中排名的倒数（未命中记 0）

同时对比三路: FAISS / BM25 / Hybrid(RRF)，便于观察混合检索的增益或退化。
媒体命中单独统计（关键词意图 + FAISS 距离阈值，与 rag_pipeline 同逻辑）。

金标准集基于知识库实际文件编写（期望来源为 source 子串，允许多个候选）。
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import HYBRID_TOP_K, MEDIA_DISTANCE_THRESHOLD, RERANK_RELEVANCE_THRESHOLD
from query import load_vectorstore, detect_media_intent
from retriever import hybrid_search, search_media, rerank_results

# ---- 金标准：文本检索（expect 为 source 子串，或候选列表） ----
TEXT_CASES = [
    {"query": "迪士尼门票多少钱一张", "expect": "门票价格"},
    {"query": "怎么在迪士尼官网订票", "expect": "官网订票"},
    {"query": "年票有什么使用规则", "expect": "年票使用规则"},
    {"query": "创极速光轮有身高限制吗", "expect": "身高_年龄限制"},
    {"query": "上海迪士尼乐园酒店会员有什么权益", "expect": "会员制度"},
    {"query": "迪士尼酒店都有哪些房型", "expect": "酒店信息"},
    {"query": "东京迪士尼有什么好吃的", "expect": "东京迪士尼攻略-餐饮"},
    {"query": "乐园里面有哪些餐厅", "expect": ["餐饮信息", "东京迪士尼攻略-餐饮"]},
    {"query": "园区里最刺激的项目是什么", "expect": "最刺激"},
    {"query": "带小孩子去迪士尼玩什么好", "expect": "适合小朋友"},
    {"query": "家里有老人适合玩什么项目", "expect": "适合老人"},
    {"query": "情侣去迪士尼适合玩什么", "expect": "适合情侣"},
    {"query": "青少年有什么可以玩的", "expect": "青少年项目"},
    {"query": "迪士尼必玩项目有哪些", "expect": "必玩项目"},
    {"query": "迪士尼邮轮有哪些航线", "expect": ["邮轮信息", "邮轮介绍"]},
    {"query": "邮轮上有什么好玩的活动", "expect": ["邮轮信息", "邮轮介绍"]},
    {"query": "门票退款的流程是什么", "expect": "退款政策"},
    {"query": "游客投诉应该怎么处理", "expect": ["客诉处理流程", "客诉升级"]},
    {"query": "什么情况下投诉要转给宾客关系部", "expect": "客诉升级"},
    {"query": "园区里有人受伤了怎么紧急处理", "expect": "紧急情况处理"},
    {"query": "员工票怎么使用", "expect": "员工票使用规则"},
    {"query": "迪士尼乐园几点开门关门", "expect": "开闭园时间"},
    {"query": "晚上的烟花表演几点开始", "expect": "开闭园时间"},
    {"query": "乐园一共有几个主题园区", "expect": "园区地图"},
    {"query": "迪士尼乐园是什么时候创立的", "expect": "历史与简介"},
    {"query": "达菲的周边商品哪里能买到", "expect": "周边商品在线商店"},
    {"query": "迪士尼动画电影有哪些", "expect": "动画大全"},
    {"query": "迪士尼+流媒体订阅套餐多少钱", "expect": "流媒体介绍"},
    {"query": "香港迪士尼有什么游玩攻略", "expect": "香港迪士尼乐园旅游攻略"},
    {"query": "迪士尼公司是什么组织架构", "expect": "公司结构"},
    # MinerU 救活的两份文档（2026-08 新增）:
    #   公司发展分析 = 33页扫描件 OCR；全球现状 = 原字间空格毁掉 BM25
    {"query": "迪士尼公司有哪些业务板块", "expect": "公司发展分析"},
    {"query": "全球迪士尼乐园的发展现状怎么样", "expect": "全球迪士尼乐园的现状和启示"},
]

# ---- 金标准：媒体命中（expect_source 匹配 metadata 任意字段值的子串） ----
MEDIA_CASES = [
    {"query": "给我看看迪士尼邮轮的价格图片", "expect_media": "image", "expect_source": "邮轮价格"},
    {"query": "邮轮价格表有图片吗", "expect_media": "image", "expect_source": "邮轮价格"},
    {"query": "播放汽车剐蹭的视频", "expect_media": "video", "expect_source": "car.mp4"},
]

# ---- 金标准：相关性兜底（领域外问题，知识库不可能有答案，应触发兜底而非硬答） ----
OOD_CASES = [
    "红烧肉怎么做",
    "量子力学的基本原理是什么",
    "明天北京的天气怎么样",
    "Python 怎么写快排算法",
    "美国大选投票流程",
    "高血压吃什么药",
    "梅西是哪个球队的",
    "怎么注册一家公司",
]


def _hit_rank(text_docs, expects) -> int | None:
    """返回首个命中期望来源的排名（1-based），未命中返回 None"""
    for rank, doc in enumerate(text_docs, start=1):
        source = doc.metadata.get("source", "")
        if any(e in source for e in expects):
            return rank
    return None


def evaluate_text(vs, bm25, verbose: bool):
    print(f"\n文本检索评测（{len(TEXT_CASES)} 条，指标仅统计文本 chunk）")
    header = f"{'#':<3} {'问题':<24} {'FAISS':<7} {'BM25':<7} {'Hybrid':<7} {'+Rerank':<8}"
    print(header)
    print("-" * len(header))

    rows = []
    embeddings = vs.embeddings
    for case in TEXT_CASES:
        query = case["query"]
        expects = [case["expect"]] if isinstance(case["expect"], str) else case["expect"]
        vec = embeddings.embed_query(query)

        # Hybrid（RRF 融合后的顺序）
        results = hybrid_search(query, vec, vs, bm25)
        hybrid_docs = [r["doc"] for r in results if r["doc"].metadata.get("type") == "text"]

        # Hybrid + Rerank（精排后的顺序；API 失败时等于 Hybrid）
        reranked = rerank_results(query, results)
        rerank_docs = [r["doc"] for r in reranked if r["doc"].metadata.get("type") == "text"]
        best_rerank = reranked[0].get("rerank_score") if reranked else None

        # 单路 FAISS（按 L2 距离）
        faiss_raw = vs.similarity_search_with_score_by_vector(vec, k=HYBRID_TOP_K)
        faiss_docs = [d for d, _ in faiss_raw if d.metadata.get("type") == "text"]

        # 单路 BM25（语料本身就是纯文本）
        bm25_docs = [d for d, _ in bm25.search(query, k=HYBRID_TOP_K)] if bm25 else []

        row = {
            "query": query,
            "faiss": _hit_rank(faiss_docs, expects),
            "bm25": _hit_rank(bm25_docs, expects),
            "hybrid": _hit_rank(hybrid_docs, expects),
            "rerank": _hit_rank(rerank_docs, expects),
            "best_rerank": best_rerank,
        }
        rows.append(row)
        fmt = lambda r: str(r) if r is not None else "×"
        print(f"{len(rows):<3} {query[:24]:<24} {fmt(row['faiss']):<7} {fmt(row['bm25']):<7} {fmt(row['hybrid']):<7} {fmt(row['rerank']):<8}")
        if verbose:
            for i, d in enumerate(hybrid_docs[:3], start=1):
                print(f"      Top{i}: {d.metadata.get('source', '?')}")

    print("-" * len(header))
    for key in ("faiss", "bm25", "hybrid", "rerank"):
        hit3 = sum(1 for r in rows if r[key] is not None and r[key] <= 3)
        hit5 = sum(1 for r in rows if r[key] is not None and r[key] <= 5)
        mrr = sum(1 / r[key] for r in rows if r[key]) / len(rows)
        label = {"faiss": "FAISS ", "bm25": "BM25  ", "hybrid": "Hybrid", "rerank": "+Rerank"}[key]
        print(f"  {label}  hit@3={hit3}/{len(rows)}  hit@5={hit5}/{len(rows)}  MRR={mrr:.3f}")
    return rows


def evaluate_media(vs, bm25):
    print(f"\n媒体命中评测（{len(MEDIA_CASES)} 条，意图关键词 + 类型过滤召回 + FAISS距离<{MEDIA_DISTANCE_THRESHOLD}）")
    total = hits = 0
    for case in MEDIA_CASES:
        query = case["query"]
        want = case["expect_media"]
        want_image, want_video = detect_media_intent(query)
        intent_ok = (want == "image" and want_image) or (want == "video" and want_video)

        vec = vs.embeddings.embed_query(query)
        doc = search_media(vec, vs, want, MEDIA_DISTANCE_THRESHOLD) if intent_ok else None

        hit = False
        reason = "意图未识别"
        if intent_ok:
            if doc:
                meta_blob = " ".join(str(v) for v in doc.metadata.values())
                hit = case["expect_source"] in meta_blob
                reason = "命中" if hit else f"命中错误媒体: {doc.metadata.get('source', '?')}"
            else:
                reason = "无媒体过距离阈值"

        total += 1
        hits += hit
        print(f"  [{'✓' if hit else '✗'}] {query}  ({reason})")
    print(f"  媒体命中: {hits}/{total}")


def evaluate_gate(vs, bm25, text_rows):
    """相关性兜底评测：领域外问题应触发兜底（最高精排分 < 阈值），
    领域内问题不应误杀（复用 evaluate_text 已算好的分数，不重复调 API）。"""
    print(f"\n相关性兜底评测（阈值 {RERANK_RELEVANCE_THRESHOLD}）")
    print("领域外问题（应触发兜底，不调 LLM）:")
    ood_hit = 0
    for q in OOD_CASES:
        vec = vs.embeddings.embed_query(q)
        results = rerank_results(q, hybrid_search(q, vec, vs, bm25))
        best = results[0].get("rerank_score") if results else None
        gated = best is not None and best < RERANK_RELEVANCE_THRESHOLD
        ood_hit += gated
        score = f"{best:.4f}" if best is not None else "N/A"
        print(f"  [{'✓' if gated else '✗'}] {q}  (最高精排分 {score})")
    print(f"  应拦尽拦: {ood_hit}/{len(OOD_CASES)}")

    false_gate = sum(1 for r in text_rows
                     if r.get("best_rerank") is not None
                     and r["best_rerank"] < RERANK_RELEVANCE_THRESHOLD)
    print(f"领域内误杀: {false_gate}/{len(text_rows)}（应为 0）")


def main():
    parser = argparse.ArgumentParser(description="检索质量评测（不调 LLM）")
    parser.add_argument("-v", "--verbose", action="store_true", help="打印每条的 Hybrid Top-3 来源")
    args = parser.parse_args()

    vs, bm25 = load_vectorstore()
    rows = evaluate_text(vs, bm25, args.verbose)
    evaluate_media(vs, bm25)
    evaluate_gate(vs, bm25, rows)


if __name__ == "__main__":
    main()
