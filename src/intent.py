# -*- coding: utf-8 -*-
"""意图识别 — 轻量 LLM（config.INTENT_MODEL）单次调用输出结构化 JSON，失败降级关键词表

标签集（4 类，对应 query.py 的下游路由）:
    knowledge  知识咨询 → 完整 RAG 链路（不带媒体检索）
    image      想看图片 → RAG + 图片检索
    video      想看视频 → RAG + 视频检索
    chitchat   问候/闲聊 → 直接回应，跳过检索与主 LLM（省 ~1.5s 检索 + 一次主 LLM 调用）

复合问题拆分: 一句话包含多个独立问题（"门票多少钱，酒店有哪些房型"）时，
输出多个子问题，query.py 对每个子问题独立检索后按席位融合（防向量稀释）。
寒暄伴随正问时（"你好，年票怎么办理"）寒暄被丢弃；纯寒暄才走 chitchat 早退。

classify_intent 返回:
    {
        "intent":          主标签（首个实质子问题；纯寒暄为 "chitchat"）
        "rewritten_query": 规范化查询（多问时用"；"连接，展示用；真正送检索的是 sub_queries）。
                           多轮对话（backlog #3）将在此基础上结合 history 做指代消解
        "reply":           仅纯寒暄非空：可直接返回给用户的简短回应
        "source":          "llm"=模型判定 / "fallback"=关键词降级（即旧版逻辑）
        "is_multi":        是否拆出了多个实质子问题
        "sub_queries":     [{"intent": "knowledge|image|video", "query": 规范问句}, ...]
                           纯寒暄时为空列表；上限 MAX_SUB_QUERIES 条
    }

降级策略: API 失败/超时/JSON 解析失败 → detect_media_intent 关键词表
（config.IMAGE_KEYWORDS/VIDEO_KEYWORDS），行为与旧版完全一致（单问、不拆分）。
"""
import json
import os
import re
import sys

from langchain_openai import ChatOpenAI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    DASHSCOPE_TOKEN_PLAN_API_KEY,
    LLM_BASE_URL,
    INTENT_MODEL,
    INTENT_TIMEOUT,
    INTENT_ENABLED,
    MAX_SUB_QUERIES,
    HISTORY_MAX_MESSAGES,
    IMAGE_KEYWORDS,
    VIDEO_KEYWORDS,
)

INTENT_LABELS = ("knowledge", "image", "video", "chitchat")

# LLM 判定 chitchat 但没给回应时的兜底话术
CHITCHAT_FALLBACK_REPLY = "亲爱的游客您好！很高兴为您服务，请问有什么可以帮您？"

# 提示词集中在 src/prompts/intent.yaml（system + few-shot + 多轮模板），改提示词不用动代码
from prompt_loader import load_prompt

_INTENT_PROMPTS = load_prompt("intent")
_SYSTEM_PROMPT = _INTENT_PROMPTS["system"]
# yaml 每项 {human, ai} → 摊平成 langchain 消息元组列表 [("human", 文本), ("ai", 文本), ...]
_FEW_SHOT = [msg
             for ex in _INTENT_PROMPTS["few_shot"]
             for msg in (("human", ex["human"]), ("ai", ex["ai"]))]

_llm = None


def _get_llm() -> ChatOpenAI:
    """懒加载单例（import 时不建客户端，evaluate 等场景可独立使用）"""
    global _llm
    if _llm is None:
        _llm = ChatOpenAI(
            model=INTENT_MODEL,
            api_key=DASHSCOPE_TOKEN_PLAN_API_KEY,
            base_url=LLM_BASE_URL,
            temperature=0,
            timeout=INTENT_TIMEOUT,
            max_retries=0,  # 失败立刻降级关键词，不在问答主链路上重试拖时
            # qwen3.x 默认开思考模式，单次分类要 4~11s；关掉后 ~1s
            extra_body={"enable_thinking": False},
        )
    return _llm


def detect_media_intent(query: str) -> tuple:
    """关键词媒体意图判定（旧版逻辑，现作为 LLM 意图识别的降级路径保留）"""
    q = query.lower()
    return (
        any(kw in q for kw in IMAGE_KEYWORDS),
        any(kw in q for kw in VIDEO_KEYWORDS),
    )


def _keyword_fallback(query: str) -> dict:
    """降级 = 旧版行为：关键词命中图片/视频就搜媒体，否则按知识处理（无寒暄/拆分概念）"""
    want_image, want_video = detect_media_intent(query)
    intent = "video" if want_video else ("image" if want_image else "knowledge")
    return {
        "intent": intent,
        "rewritten_query": query,
        "reply": None,
        "source": "fallback",
        "is_multi": False,
        "sub_queries": [{"intent": intent, "query": query}],
    }


def _parse_json(text: str) -> dict:
    """从模型输出剥出 JSON 对象（容忍 ```json 围栏与 <think> 推理段）"""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    if m:
        text = m.group(1).strip()
    else:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            text = m.group(0)
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"输出不是 JSON 对象: {type(data)}")
    return data


def classify_intent(query: str, history: list | None = None) -> dict:
    """意图四分类。

    history: [(role, text), ...]（role: "user"/"assistant"），多轮对话时由调用方
    （CLI 循环 / Web 前端）传入最近 HISTORY_MAX_MESSAGES 条；模型结合历史把
    "它/那/儿童票呢"等指代省略改写成完整子问题再检索。不传即单轮行为。
    """
    if not INTENT_ENABLED:
        return _keyword_fallback(query)

    messages = [("system", _SYSTEM_PROMPT)] + list(_FEW_SHOT)
    if history:
        lines = [f"{'用户' if role == 'user' else '助手'}: {t}" for role, t in history[-HISTORY_MAX_MESSAGES:]]
        messages.append(("human", _INTENT_PROMPTS["history_template"].format(
            history="\n".join(lines), query=query)))
    else:
        messages.append(("human", query))

    try:
        text = _get_llm().invoke(messages).content
        data = _parse_json(text)
        subs = data.get("sub_queries")
        if not isinstance(subs, list) or not subs:
            raise ValueError(f"sub_queries 缺失或不是数组: {subs!r}")

        # 归一化：校验每条子问题，丢弃寒暄条目，空问句退回原句
        substantive = []
        for s in subs:
            if not isinstance(s, dict) or s.get("intent") not in INTENT_LABELS:
                raise ValueError(f"非法子问题: {s!r}")
            if s["intent"] == "chitchat":
                continue  # 寒暄伴随正问 → 忽略；全是寒暄 → substantive 为空
            q = (s.get("query") or "").strip() or query
            substantive.append({"intent": s["intent"], "query": q})
        if len(substantive) > MAX_SUB_QUERIES:
            print(f"[意图] 拆出 {len(substantive)} 条子问题，截断为 {MAX_SUB_QUERIES}")
            substantive = substantive[:MAX_SUB_QUERIES]

        # 纯寒暄：直接走早退
        if not substantive:
            reply = (data.get("reply") or "").strip()
            return {"intent": "chitchat", "rewritten_query": "", "reply": reply,
                    "source": "llm", "is_multi": False, "sub_queries": []}

        is_multi = len(substantive) > 1
        rewritten = "；".join(s["query"] for s in substantive)
        return {
            "intent": substantive[0]["intent"],
            "rewritten_query": rewritten,
            "reply": "",
            "source": "llm",
            "is_multi": is_multi,
            "sub_queries": substantive,
        }
    except Exception as e:
        print(f"[意图] LLM 判定失败，降级关键词表: {type(e).__name__}: {e}")
        return _keyword_fallback(query)
