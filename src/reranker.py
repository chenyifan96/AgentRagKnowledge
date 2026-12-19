# -*- coding: utf-8 -*-
"""DashScope 精排（Rerank）— gte-rerank-v2 对混合检索候选做 cross-encoder 重排"""

import os
import sys
import time
from http import HTTPStatus
from typing import List, Optional, Tuple

import dashscope
from langchain_core.documents import Document

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import DASHSCOPE_API_KEY, RERANK_MODEL, MAX_RETRIES

# 通用端点 + 普通百炼密钥（Token Plan 网关没有 rerank 模型）
dashscope.api_key = DASHSCOPE_API_KEY


def _get(item, key):
    """兼容 results 元素为 dict 或对象两种返回形态"""
    return item[key] if isinstance(item, dict) else getattr(item, key)


def rerank_documents(query: str, documents: List[Document]) -> Optional[List[Tuple[Document, float]]]:
    """调 gte-rerank 精排，返回 [(doc, relevance_score)] 按分数降序。

    与 embedding 的"向量近似"不同，rerank 是 cross-encoder —— 把
    [query, 文档] 拼在一起整体读一遍直接打分，精度显著高于向量召回，
    但代价是每个 (query, doc) 对都要过一次模型，所以只用于小候选集精排。

    失败（网络/权限/限流）时返回 None，由调用方降级回 RRF 排序。
    """
    for attempt in range(MAX_RETRIES):
        try:
            resp = dashscope.TextReRank.call(
                model=RERANK_MODEL,
                query=query,
                documents=[d.page_content for d in documents],
                top_n=len(documents),
            )
            if resp.status_code != HTTPStatus.OK:
                raise Exception(f"Rerank 失败: {resp.message}")
            results = resp.output.results
            return [
                (documents[int(_get(r, "index"))], float(_get(r, "relevance_score")))
                for r in results
            ]
        except Exception as e:
            if attempt == MAX_RETRIES - 1:
                print(f"  [rerank] 不可用，降级回 RRF 排序: {e}")
                return None
            wait = 3 ** attempt
            print(f"  [rerank] 重试 {attempt+1}/{MAX_RETRIES}, 等待{wait}s: {e}")
            time.sleep(wait)
    return None
