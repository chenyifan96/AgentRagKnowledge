# -*- coding: utf-8 -*-
"""迪士尼RAG助手 — 检索质量评测

用法:
    python src/evaluate.py           # 全量评测
    python src/evaluate.py -v        # 额外打印每条的 Hybrid Top-3 来源
    python src/evaluate.py --live    # 文本检索加"真实链路"列：用意图改写后的查询检索
                                    #（线上真正跑的路径；会额外调意图模型 32 次）

指标（仅统计文本 chunk）:
    hit@k — 期望来源文件出现在 Top-k 文本结果中
    MRR   — 首个命中排名的倒数（未命中记 0）

同时对比三路: FAISS / BM25 / Hybrid(RRF)，便于观察混合检索的增益或退化。
意图识别评测每条调一次 qwen3.7-flash（INTENT_ENABLED=False 时为关键词基线）；
复合问题评测走真实拆分检索链路（意图拆分 → 逐问检索 → 席位融合，all-of 命中）；
多轮对话评测结合对话历史验证指代消解改写（"儿童票呢"→完整子问题）与检索/兜底行为；
媒体命中走真实意图路径（媒体子问题向量 + 类型过滤召回 + FAISS 距离阈值，与 rag_pipeline 同逻辑）。
文本检索与相关性兜底两段默认不调 LLM（--live 时文本段额外调意图模型取改写查询）。
"真实链路"列 = 每条 TEXT_CASE 先 classify_intent、用其首个子问改写查询做 hybrid+rerank——
即 rag_pipeline 真正送检索的查询，衡量意图改写对检索的增益/退化。

金标准集基于知识库实际文件编写（期望来源为 source 子串，允许多个候选）。
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import HYBRID_TOP_K, MEDIA_DISTANCE_THRESHOLD, RERANK_RELEVANCE_THRESHOLD, INTENT_MODEL
from query import load_vectorstore, _retrieve
from intent import classify_intent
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

# ---- 金标准：意图识别（四分类；重点覆盖关键词表的误伤/漏判反例） ----
INTENT_CASES = [
    # 关键词误伤反例：含"看看/看一下"但目的是咨询信息（旧表会误触发图片检索）
    {"query": "看看门票多少钱", "expect": "knowledge"},
    {"query": "看一下年票的使用规则", "expect": "knowledge"},
    {"query": "我想看看香港迪士尼的攻略", "expect": "knowledge"},
    # 关键词漏判例：无图片/视频字样，旧表不触发媒体检索
    {"query": "有迪士尼邮轮的价格表实拍吗", "expect": "image"},
    {"query": "邮轮长什么样，想瞅一眼", "expect": "image"},
    {"query": "酒店房间有照片吗", "expect": "image"},
    {"query": "剐蹭现场有画面回放吗", "expect": "video"},
    {"query": "帮我放一下那个剐蹭的视频", "expect": "video"},
    # 寒暄（旧版走完整检索后被兜底拦截，回"没有资料"话术很生硬）
    {"query": "你好", "expect": "chitchat"},
    {"query": "在吗", "expect": "chitchat"},
    {"query": "谢谢你的帮助", "expect": "chitchat"},
    {"query": "再见啦", "expect": "chitchat"},
    {"query": "你是机器人吗", "expect": "chitchat"},
    # 常规知识
    {"query": "迪士尼门票多少钱一张", "expect": "knowledge"},
    {"query": "创极速光轮有身高限制吗", "expect": "knowledge"},
    {"query": "东京迪士尼有什么好吃的", "expect": "knowledge"},
    {"query": "门票退款的流程是什么", "expect": "knowledge"},
    {"query": "香港迪士尼有什么游玩攻略", "expect": "knowledge"},
    {"query": "迪士尼乐园几点开门关门", "expect": "knowledge"},
    # 明确的媒体意图（新旧都能判对，回归保护）
    {"query": "我想看看创极速光轮的照片", "expect": "image"},
    # 复合问题：expect 为 list 时要求拆出的实质子问题意图逐项一致（顺序敏感）
    {"query": "门票多少钱，顺便给我看看邮轮的图片", "expect": ["knowledge", "image"]},
    {"query": "门票多少钱，酒店有哪些房型", "expect": ["knowledge", "knowledge"]},
    {"query": "你好，门票多少钱，酒店有哪些房型", "expect": ["knowledge", "knowledge"]},
]

# ---- 金标准：复合问题拆分检索（一句话多问 → 逐问独立检索 → all-of 命中） ----
MULTI_CASES = [
    {"query": "门票多少钱，酒店有哪些房型", "expect_all": ["门票价格", "酒店信息"]},
    {"query": "创极速光轮有身高限制吗，东京迪士尼有什么好吃的", "expect_all": ["身高_年龄限制", "东京迪士尼攻略-餐饮"]},
    {"query": "门票退款的流程是什么，员工票怎么使用", "expect_all": ["退款政策", "员工票使用规则"]},
    # 领域内 + 领域外混问：门票部分必须照常命中，天气子问不拖垮整体（不触发兜底）
    {"query": "门票多少钱，明天天气怎么样", "expect_all": ["门票价格"]},
]

# ---- 金标准：多轮对话（history + 追问 → 指代/省略改写 → 检索） ----
# expect_intents: 拆出子问的意图序列（顺序敏感，同 INTENT_CASES 的 list 语义）
# expect_rewrite: 每个关键词都必须出现在至少一条改写子问里（验证指代已还原成完整问句）
# expect_all:     复用复合问题的 all-of 命中（期望 source 进最终上下文，不触发兜底）
# expect_media/expect_source: 同 MEDIA_CASES（媒体子问向量 + 距离阈值）
# expect_gated:   期望触发相关性兜底
# expect_none:    禁止出现在上下文的 source 子串（检测历史话题泄漏到无关新问题）
MULTI_TURN_CASES = [
    # 指代消解：历史问成人票价，追问"儿童票呢？"应改写出含"儿童票"的完整子问题
    {"history": [("user", "迪士尼门票多少钱一张"),
                 ("assistant", "上海迪士尼标准票（成人）449元，价格随季节与票种浮动。")],
     "query": "儿童票呢？",
     "expect_intents": ["knowledge"], "expect_rewrite": ["儿童票"], "expect_all": ["门票价格"]},
    # 省略消解 + 媒体：历史聊邮轮，追问"有实拍照片吗"应改写含"邮轮"且判 image
    {"history": [("user", "介绍一下迪士尼邮轮"),
                 ("assistant", "迪士尼邮轮是海上巡游主题的度假体验，设有多条航线与船上活动。")],
     "query": "长什么样，有实拍照片吗",
     "expect_intents": ["image"], "expect_rewrite": ["邮轮"], "expect_media": "image", "expect_source": "邮轮"},
    # 多轮 + 复合拆分：历史聊邮轮，追问"多少钱，有照片吗"应拆出都含"邮轮"的两条子问
    {"history": [("user", "迪士尼邮轮好玩吗"),
                 ("assistant", "迪士尼邮轮提供海上巡游度假体验，船上有多项娱乐活动与餐饮。")],
     "query": "那多少钱，有照片吗",
     "expect_intents": ["knowledge", "image"], "expect_rewrite": ["邮轮"]},
    # 历史话题不泄漏：历史聊门票，当前换话题问天气 → 改写会带上"迪士尼"语境（知识库
    # 确有"演出因恶劣天气调整"等内容，属领域边缘，不强断兜底），但绝不能召回门票内容
    {"history": [("user", "迪士尼门票多少钱"),
                 ("assistant", "上海迪士尼标准票449元。")],
     "query": "明天天气怎么样",
     "expect_intents": ["knowledge"], "expect_none": ["门票价格"]},
    # 空 history 单轮回归保护（传空历史与不传行为一致）
    {"history": [],
     "query": "迪士尼门票多少钱一张",
     "expect_intents": ["knowledge"], "expect_rewrite": ["门票"], "expect_all": ["门票价格"]},
]

# ---- 金标准：媒体命中（expect_source 匹配 metadata 任意字段值的子串） ----
MEDIA_CASES = [
    {"query": "给我看看迪士尼邮轮的价格图片", "expect_media": "image", "expect_source": "邮轮价格"},
    {"query": "邮轮价格表有图片吗", "expect_media": "image", "expect_source": "邮轮价格"},
    {"query": "播放汽车剐蹭的视频", "expect_media": "video", "expect_source": "car.mp4"},
    # 意图识别新增：关键词表漏判的口语表达（旧版连媒体检索都不会触发）
    {"query": "有迪士尼邮轮的价格表实拍吗", "expect_media": "image", "expect_source": "邮轮价格"},
    {"query": "剐蹭现场有画面回放吗", "expect_media": "video", "expect_source": "car.mp4"},
    # 复合问题中的媒体子问：用子问向量检索，不被门票子问稀释
    {"query": "门票多少钱，顺便给我看看邮轮的图片", "expect_media": "image", "expect_source": "邮轮价格"},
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


def evaluate_text(vs, bm25, verbose: bool, live: bool = False):
    print(f"\n文本检索评测（{len(TEXT_CASES)} 条，指标仅统计文本 chunk）"
          + ("，含真实链路 +改写 列" if live else ""))
    header = f"{'#':<3} {'问题':<24} {'FAISS':<7} {'BM25':<7} {'Hybrid':<7} {'+Rerank':<8}"
    if live:
        header += f"{'+改写':<9}"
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

        # 真实链路：用意图改写后的查询检索（与 rag_pipeline 单子问路径一致）。
        # 改写出错/寒暄无子问时记 ×，不阻断整条评测。
        if live:
            intent = classify_intent(query)
            subs = intent.get("sub_queries") or []
            rq = subs[0]["query"] if subs and subs[0].get("query") else None
            if rq:
                rvec = embeddings.embed_query(rq)
                rd = [r["doc"] for r in rerank_results(rq, hybrid_search(rq, rvec, vs, bm25))
                      if r["doc"].metadata.get("type") == "text"]
                row["live"] = _hit_rank(rd, expects)
            else:
                row["live"] = None

        rows.append(row)
        fmt = lambda r: str(r) if r is not None else "×"
        line = f"{len(rows):<3} {query[:24]:<24} {fmt(row['faiss']):<7} {fmt(row['bm25']):<7} {fmt(row['hybrid']):<7} {fmt(row['rerank']):<8}"
        if live:
            line += f"{fmt(row['live']):<9}"
        print(line)
        if verbose:
            for i, d in enumerate(hybrid_docs[:3], start=1):
                print(f"      Top{i}: {d.metadata.get('source', '?')}")

    print("-" * len(header))
    keys = ("faiss", "bm25", "hybrid", "rerank") + (("live",) if live else ())
    labels = {"faiss": "FAISS ", "bm25": "BM25  ", "hybrid": "Hybrid", "rerank": "+Rerank",
              "live": "+改写"}
    for key in keys:
        hit3 = sum(1 for r in rows if r[key] is not None and r[key] <= 3)
        hit5 = sum(1 for r in rows if r[key] is not None and r[key] <= 5)
        mrr = sum(1 / r[key] for r in rows if r[key]) / len(rows)
        print(f"  {labels[key]}  hit@3={hit3}/{len(rows)}  hit@5={hit5}/{len(rows)}  MRR={mrr:.3f}")
    if live:
        def _mrr(k):
            return sum(1 / r[k] for r in rows if r[k]) / len(rows)
        print(f"  → 原话+Rerank MRR {_mrr('rerank'):.3f}  vs  改写(真实链路) MRR {_mrr('live'):.3f}")
    return rows


def evaluate_intent():
    """意图准确率（每条一次 qwen3.7-flash 调用；API 失败自动降级关键词表）。
    单问: expect 为 str，比主标签；复合: expect 为 list，比拆出的实质子问题意图序列。"""
    print(f"\n意图识别评测（{len(INTENT_CASES)} 条，模型 {INTENT_MODEL}）")
    hits = 0
    for case in INTENT_CASES:
        result = classify_intent(case["query"])
        want = case["expect"]
        if isinstance(want, str):
            ok = not result["is_multi"] and result["intent"] == want
            got = result["intent"]
        else:
            got_list = [s["intent"] for s in result["sub_queries"]]
            ok = got_list == want
            got = "+".join(got_list) if got_list else "chitchat"
        hits += ok
        extra = "" if ok else f"  期望 {want}"
        print(f"  [{'✓' if ok else '✗'}] {case['query']}  → {got}（{result['source']}）{extra}")
    print(f"  意图准确率: {hits}/{len(INTENT_CASES)}")


def evaluate_multi(vs, bm25):
    """复合问题拆分检索：一句话多问 → 逐问独立检索 + 席位融合。
    all-of 命中：每个期望文件都必须出现在最终送入 LLM 的上下文里。"""
    print(f"\n复合问题评测（{len(MULTI_CASES)} 条，拆分检索 → 席位融合，all-of 命中）")
    hits = 0
    for case in MULTI_CASES:
        intent = classify_intent(case["query"])
        state = _retrieve(case["query"], vs, bm25, sub_queries=intent.get("sub_queries"))
        sources = [r["doc"].metadata.get("source", "") for r in state["text_results"]]
        missing = [e for e in case["expect_all"] if not any(e in s for s in sources)]
        ok = not missing and not state["gated"]
        hits += ok
        detail = "全部命中" if not missing else f"缺: {missing}"
        if state["gated"]:
            detail += "｜触发兜底"
        print(f"  [{'✓' if ok else '✗'}] {case['query']}  子问={len(intent.get('sub_queries', []))}  ({detail})")
    print(f"  复合命中: {hits}/{len(MULTI_CASES)}")


def evaluate_multi_turn(vs, bm25):
    """多轮对话：history + 追问 → 意图识别指代消解改写 → 检索验证。

    三类断言：改写出的子问含期望实体词（指代已还原）、意图序列正确、
    检索命中期望来源 / 兜底行为符合预期。"""
    print(f"\n多轮对话评测（{len(MULTI_TURN_CASES)} 条，指代消解改写 → 检索）")
    hits = 0
    for case in MULTI_TURN_CASES:
        intent = classify_intent(case["query"], history=case["history"] or None)
        subs = intent.get("sub_queries", [])
        intents = [s["intent"] for s in subs]
        blob = "；".join(s["query"] for s in subs)  # 全部改写子问拼接，供关键词断言
        problems = []

        if intents != case.get("expect_intents"):
            problems.append(f"意图={intents}")
        for kw in case.get("expect_rewrite", []):
            if kw not in blob:
                problems.append(f"改写缺'{kw}'")

        if "expect_all" in case or "expect_none" in case:
            state = _retrieve(case["query"], vs, bm25, sub_queries=subs)
            sources = [r["doc"].metadata.get("source", "") for r in state["text_results"]]
            missing = [e for e in case.get("expect_all", []) if not any(e in s for s in sources)]
            if missing:
                problems.append(f"检索缺{missing}")
            if "expect_all" in case and state["gated"]:
                problems.append("触发兜底")
            leaked = [e for e in case.get("expect_none", []) if any(e in s for s in sources)]
            if leaked:
                problems.append(f"历史话题泄漏{leaked}")

        if case.get("expect_gated"):
            state = _retrieve(case["query"], vs, bm25, sub_queries=subs)
            if not state["gated"]:
                problems.append("历史引入误召回（未兜底）")

        if "expect_media" in case:
            want = case["expect_media"]
            media_sub = next((s for s in subs if s["intent"] == want), None)
            doc = None
            if media_sub:
                vec = vs.embeddings.embed_query(media_sub["query"])
                doc = search_media(vec, vs, want, MEDIA_DISTANCE_THRESHOLD)
            if not (doc and case["expect_source"] in " ".join(str(v) for v in doc.metadata.values())):
                problems.append("媒体未命中")

        ok = not problems
        hits += ok
        hist_hint = f"历史:{case['history'][0][1][:10]}…" if case["history"] else "(单轮)"
        detail = "; ".join(problems) if problems else f"通过, 改写={blob[:30] or '(寒暄)'}"
        print(f"  [{'✓' if ok else '✗'}] [{hist_hint}] {case['query']}  ({detail})")
    print(f"  多轮通过: {hits}/{len(MULTI_TURN_CASES)}")


def evaluate_media(vs, bm25):
    print(f"\n媒体命中评测（{len(MEDIA_CASES)} 条，意图识别 + 类型过滤召回 + FAISS距离<{MEDIA_DISTANCE_THRESHOLD}）")
    total = hits = 0
    for case in MEDIA_CASES:
        query = case["query"]
        want = case["expect_media"]
        intent = classify_intent(query)
        # 与流水线同路径：用媒体子问题自己的向量搜（不再用混合原句）
        media_sub = next((s for s in intent.get("sub_queries", []) if s["intent"] == want), None)

        doc = None
        if media_sub:
            vec = vs.embeddings.embed_query(media_sub["query"])
            doc = search_media(vec, vs, want, MEDIA_DISTANCE_THRESHOLD)

        hit = False
        reason = f"意图判为 {intent['intent']}"
        if media_sub:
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
    parser = argparse.ArgumentParser(description="检索质量评测（默认文本/兜底段不调 LLM）")
    parser.add_argument("-v", "--verbose", action="store_true", help="打印每条的 Hybrid Top-3 来源")
    parser.add_argument("--live", action="store_true",
                        help="文本检索加'真实链路'列：用意图改写后查询检索（额外调意图模型）")
    args = parser.parse_args()

    vs, bm25 = load_vectorstore()
    evaluate_intent()
    rows = evaluate_text(vs, bm25, args.verbose, live=args.live)
    evaluate_multi(vs, bm25)
    evaluate_multi_turn(vs, bm25)
    evaluate_media(vs, bm25)
    evaluate_gate(vs, bm25, rows)


if __name__ == "__main__":
    main()
