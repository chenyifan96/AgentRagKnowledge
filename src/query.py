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
    ANSWER_COT_ENABLED,
    DASHSCOPE_TOKEN_PLAN_API_KEY,
    INDEX_PATH,
    LLM_MODEL,
    LLM_BASE_URL,
    MEDIA_DISTANCE_THRESHOLD,
    TOP_K,
    SUBQUERY_TOP_K,
    MAX_CONTEXT_CHUNKS,
    RERANK_ENABLED,
    RERANK_RELEVANCE_THRESHOLD,
)
from embeddings import DashScopeMultiModalEmbeddings
from intent import classify_intent, CHITCHAT_FALLBACK_REPLY
from prompt_loader import load_prompt
from retriever import (
    load_bm25, hybrid_search, print_retrieval_log, search_media, rerank_results, _chunk_key,
)

# 回答生成提示词集中在 src/prompts/answer.yaml，改提示词不用动代码
_ANSWER_PROMPTS = load_prompt("answer")
# 两段式 COT 的 pass 1 内部核对提示词（src/prompts/analyze.yaml）
_ANALYZE_PROMPTS = load_prompt("analyze")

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


# ---------- 流水线（分阶段实现，阻塞版 rag_pipeline 与流式版 rag_pipeline_stream 共用） ----------

def _retrieve(query: str, vectorstore: FAISS, bm25_retriever, sub_queries: list = None) -> dict:
    """检索阶段：子问题拆分检索 → 混合检索 → 精排 → 席位融合 → 媒体匹配 → 相关性兜底判定。

    sub_queries: intent.classify_intent 拆出的 [{"intent", "query"}]。
    - 单子问题（含降级）：与旧链路完全一致（TOP_K 席位、整段兜底逻辑）。
    - 多子问题：每问独立走 嵌入+双路检索+精排，各占 SUBQUERY_TOP_K 个席位
      （chunk 级去重，防一边独占 Top-K），只保留精排分过阈值的 chunk
      （离题子问不污染上下文）；全部子问都无过线 chunk 才整体兜底。
    - 媒体检索用媒体子问题自己的向量（不再用混合原句，跨模态距离更准）。
    """
    if not sub_queries:
        sub_queries = [{"intent": "knowledge", "query": query}]
    is_multi = len(sub_queries) > 1
    seat_k = SUBQUERY_TOP_K if is_multi else TOP_K

    results_all = []      # 日志/前端展示用（多问时为各子问结果的顺序拼接）
    sub_seats = []        # 每个子问分到的文本席位
    matched_image: Optional[dict] = None
    matched_video: Optional[dict] = None

    for sq in sub_queries:
        sq_query = sq["query"] or query
        query_vec = vectorstore.embeddings.embed_query(sq_query)

        # 混合检索：FAISS + BM25 → RRF 融合 → rerank 精排
        results = hybrid_search(sq_query, query_vec, vectorstore, bm25_retriever)
        if RERANK_ENABLED:
            results = rerank_results(sq_query, results)
        if is_multi:
            for r in results:
                r["from_sub"] = sq_query
        results_all.extend(results)

        # 文本席位：多问时先按精排阈值过滤（离题子问不占席位），单问保持旧行为
        text = [r for r in results if r["doc"].metadata.get("type") == "text"]
        if is_multi:
            text = [r for r in text
                    if "rerank_score" not in r or r["rerank_score"] >= RERANK_RELEVANCE_THRESHOLD]
        sub_seats.append(text[:seat_k])

        # 匹配图片/视频：独立的类型过滤召回 + 距离阈值，用媒体子问题自己的向量。
        # 跨模态距离系统性偏大，媒体在文本为主的融合结果里排不进 Top-K，
        # 不能从 results 里筛（见 retriever.search_media 注释）。
        if sq["intent"] == "image" and matched_image is None:
            doc = search_media(query_vec, vectorstore, "image", MEDIA_DISTANCE_THRESHOLD)
            matched_image = doc.metadata if doc else None
        if sq["intent"] == "video" and matched_video is None:
            doc = search_media(query_vec, vectorstore, "video", MEDIA_DISTANCE_THRESHOLD)
            matched_video = doc.metadata if doc else None

    # 席位轮转合并：各子问按名次轮流入座（1a,1b,2a,2b,...），chunk 级去重。
    # 防止先检索的子问独占 MAX_CONTEXT_CHUNKS 上限、后面的子问颗粒无收。
    text_results = []
    seen_keys = set()
    for i in range(max(len(s) for s in sub_seats)):
        for seats in sub_seats:
            if i >= len(seats):
                continue
            key = _chunk_key(seats[i]["doc"])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            text_results.append(seats[i])

    if is_multi:
        text_results = text_results[:MAX_CONTEXT_CHUNKS]
        # 各子问已按阈值过滤，合并后仍为空 → 整体无相关资料
        gated = not text_results
    else:
        # 相关性兜底：无文本候选，或精排最高分低于阈值 → 判定知识库无相关资料，
        # 跳过 LLM 调用直接返回标准话术（省一次 LLM 开销，也避免模型在无关
        # 上下文里强行找答案）。媒体命中仍会追加在末尾。
        # rerank 不可用（降级回 RRF，无 rerank_score）时不兜底，保持旧行为。
        gated = not text_results or (
            "rerank_score" in text_results[0]
            and text_results[0]["rerank_score"] < RERANK_RELEVANCE_THRESHOLD
        )

    return {
        "results": results_all,
        "text_results": text_results,
        "matched_image": matched_image,
        "matched_video": matched_video,
        "gated": gated,
    }


def _make_llm() -> ChatOpenAI:
    """回答段 LLM（两段式 COT 的两个 pass 共用同一配置）：
    qwen3.x 默认开思考模式，长上下文回答要 18~27s；关掉后秒级返回。
    注意：本项目 COT 是"内部核对→最终回答"两段式（显式提示词），不走原生思考通道。"""
    return ChatOpenAI(
        model=LLM_MODEL,
        api_key=DASHSCOPE_TOKEN_PLAN_API_KEY,
        base_url=LLM_BASE_URL,
        extra_body={"enable_thinking": False},
    )


def _build_chain(with_analysis: bool = False):
    """LCEL 链: prompt → llm → string（提示词在 src/prompts/answer.yaml）。

    with_analysis=True 时用 user_template_with_analysis（两段式 COT 的 pass 2，
    需额外传入 {analysis}）；False 用原 user_template（关开关时与现状逐字节一致）。
    """
    template = (
        _ANSWER_PROMPTS["user_template_with_analysis"]
        if with_analysis else _ANSWER_PROMPTS["user_template"]
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", _ANSWER_PROMPTS["system"]),
        ("user", template),
    ])
    return prompt | _make_llm() | StrOutputParser()


def _run_analysis(context: str, question: str) -> str:
    """两段式 COT 的 pass 1：让模型对着背景知识产出内部核对（证据对号/缺口/矛盾），
    不写面向游客的回答。返回核对要点文本，随后作为 {analysis} 喂给 pass 2。"""
    prompt = ChatPromptTemplate.from_messages([
        ("system", _ANALYZE_PROMPTS["system"]),
        ("user", _ANALYZE_PROMPTS["user_template"]),
    ])
    return (prompt | _make_llm() | StrOutputParser()).invoke({
        "context": context,
        "question": question,
    })


def _build_context(text_results: list) -> str:
    """拼接 LLM 上下文（相关度优先展示精排分，rerank 降级时退回 RRF 分数；
    多子问题时标注该 chunk 服务于哪个子问题）"""
    parts = []
    for i, r in enumerate(text_results):
        m = r["doc"].metadata
        score = r.get("rerank_score", r["similarity"])
        sub = r.get("from_sub")
        sub_tag = f", 关于: {sub[:18]}" if sub else ""
        parts.append(
            f"背景知识 {i+1} (来源: {m['source']}{sub_tag}, 相关度: {score:.4f}):\n"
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
        "intent": state.get("intent"),       # classify_intent 的完整结果（含 source/rewritten_query）
        "analysis": state.get("analysis", ""),  # 两段式 COT 的内部核对（关开关/兜底/寒暄为空）
    }


def _chitchat_state(intent: dict) -> dict:
    """寒暄类的空检索状态：不检索、不调主 LLM、不触发兜底"""
    return {
        "results": [],
        "text_results": [],
        "matched_image": None,
        "matched_video": None,
        "gated": False,
        "intent": intent,
    }


def rag_pipeline(query: str, vectorstore: FAISS, bm25_retriever, history: list | None = None) -> dict:
    """完整 RAG 流水线（阻塞版）：意图识别 → 向量化 → 混合检索 → 精排 → 相关性兜底 → 媒体匹配 → LLM 生成。

    寒暄（chitchat）在意图识别后直接返回回应，跳过检索与主 LLM。

    history: [(role, text), ...]（role: "user"/"assistant"），多轮对话时由调用方传入
    最近 HISTORY_MAX_MESSAGES 条。意图识别结合历史做指代消解（"儿童票呢"→"迪士尼
    儿童票价格"），改写出的完整子问题驱动检索；回答阶段的问题也用改写后的完整问句
    （裸追问"为什么呢？"即使检索对了，主 LLM 也需要知道在问什么）。不传即单轮行为。

    返回结构化结果（不打印日志），供 CLI 与 Web 端共用：
    {
        "answer": str,                  # 回答文本（命中媒体时末尾附图片路径/视频链接）
        "gated": bool,                  # True=触发相关性兜底（无相关资料，未调 LLM）
        "results": List[dict],          # hybrid_search 全量融合结果（含精排分）
        "text_results": List[dict],     # 精排后送入 LLM 的 Top-K 文本
        "matched_image": dict | None,   # 图片 metadata（含 path）
        "matched_video": dict | None,   # 视频 metadata（含 url）
        "intent": dict | None,          # 意图识别结果 {intent, rewritten_query, reply, source}
    }
    """
    intent = classify_intent(query, history)
    if intent["intent"] == "chitchat":
        return _final_result(intent["reply"] or CHITCHAT_FALLBACK_REPLY, _chitchat_state(intent))

    state = _retrieve(query, vectorstore, bm25_retriever, sub_queries=intent.get("sub_queries"))
    state["intent"] = intent
    if state["gated"]:
        answer = NO_CONTEXT_ANSWER
    else:
        # 多轮时用改写后的完整问句（子问题"；"连接）；单轮保持原句（行为零漂移）
        question = (intent.get("rewritten_query") or query) if history else query
        context = _build_context(state["text_results"])
        if ANSWER_COT_ENABLED:
            # 两段式 COT：先内部核对（pass 1），再据核对结果生成话术（pass 2）
            analysis = _run_analysis(context, question)
            state["analysis"] = analysis
            answer = _build_chain(with_analysis=True).invoke({
                "context": context, "analysis": analysis, "question": question,
            })
        else:
            state["analysis"] = ""
            answer = _build_chain().invoke({"context": context, "question": question})
    answer = _append_media(answer, state["matched_image"], state["matched_video"])
    return _final_result(answer, state)


def rag_pipeline_stream(query: str, vectorstore: FAISS, bm25_retriever, history: list | None = None):
    """流式 RAG 流水线（Web 端用）：LLM 回答逐块产出。

    寒暄（chitchat）在意图识别后直接推送回应并结束，跳过检索与主 LLM。
    history 参数含义同 rag_pipeline（多轮指代消解）。

    依次 yield 事件 dict（由 Web 层序列化为 NDJSON）：
      {"type": "meta",  "gated": bool, "intent": str}   检索完成，先告知是否触发兜底与意图
      {"type": "delta", "text": str}                    回答文本增量（含末尾媒体追加）
      {"type": "done",  "result": dict}                 结束，附与 rag_pipeline 同构的结果
    """
    intent = classify_intent(query, history)
    if intent["intent"] == "chitchat":
        answer = intent["reply"] or CHITCHAT_FALLBACK_REPLY
        yield {"type": "meta", "gated": False, "intent": "chitchat"}
        yield {"type": "delta", "text": answer}
        yield {"type": "done", "result": _final_result(answer, _chitchat_state(intent))}
        return

    state = _retrieve(query, vectorstore, bm25_retriever, sub_queries=intent.get("sub_queries"))
    state["intent"] = intent
    yield {"type": "meta", "gated": state["gated"], "intent": intent["intent"]}

    if state["gated"]:
        answer = NO_CONTEXT_ANSWER
        yield {"type": "delta", "text": answer}
    else:
        question = (intent.get("rewritten_query") or query) if history else query
        context = _build_context(state["text_results"])
        if ANSWER_COT_ENABLED:
            # 两段式 COT：pass 1 内部核对是阻塞调用，结束后才流式产出 pass 2 回答
            analysis = _run_analysis(context, question)
            state["analysis"] = analysis
            chain = _build_chain(with_analysis=True)
            inputs = {"context": context, "analysis": analysis, "question": question}
        else:
            state["analysis"] = ""
            chain = _build_chain()
            inputs = {"context": context, "question": question}
        parts = []
        for chunk in chain.stream(inputs):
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


def rag_ask(query: str, vectorstore: FAISS, bm25_retriever, history: list | None = None) -> str:
    """CLI 入口：跑流水线并打印意图与检索日志，返回回答文本。history 为多轮历史。"""
    r = rag_pipeline(query, vectorstore, bm25_retriever, history=history)
    it = r.get("intent") or {}
    extra = f" 改写: {it['rewritten_query']}" if it.get("rewritten_query") else ""
    print(f"[意图] {it.get('intent', '?')}（{it.get('source', '?')}）{extra}")
    if r["results"]:  # 寒暄类没有检索结果，不打印空表
        print_retrieval_log(r["results"], TOP_K)
    if r.get("analysis"):  # 两段式 COT 的 pass 1 核对结果（调试/A-B 用，缩进展示）
        print("[内部核对]")
        for line in r["analysis"].splitlines():
            print(f"  {line}")
    return r["answer"]


if __name__ == "__main__":
    vs, bm25 = load_vectorstore()
    print("\n迪士尼RAG助手已就绪，输入问题开始查询（输入 quit 退出，支持多轮追问）\n")

    history = []  # [("user", 问), ("assistant", 答), ...]，意图识别取最近 HISTORY_MAX_MESSAGES 条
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
        answer = rag_ask(query, vs, bm25, history=history)
        print(f"\n{answer}\n")
        # 本轮结束后才入史（当前问题不该出现在自己的改写上下文里）
        history.append(("user", query))
        history.append(("assistant", answer))
