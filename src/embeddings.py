# -*- coding: utf-8 -*-
"""DashScope 多模态 Embeddings — LangChain Embeddings 接口 + 图片/视频扩展"""

import time
import base64
import os
import sys
from typing import ClassVar, List
import numpy as np
import dashscope
from http import HTTPStatus
from langchain_core.embeddings import Embeddings
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    DASHSCOPE_API_KEY,
    MULTIMODAL_EMBEDDING_MODEL,
    MAX_RETRIES,
)

# 通用端点 + 普通百炼密钥（Token Plan 网关没有 embedding 模型）
dashscope.api_key = DASHSCOPE_API_KEY


class DashScopeMultiModalEmbeddings(BaseModel, Embeddings):
    """自定义多模态 Embeddings，支持文本 + 图片 + 视频"""

    model: str = Field(default=MULTIMODAL_EMBEDDING_MODEL)
    max_retries: int = Field(default=MAX_RETRIES)

    def _retry(self, fn, *args, **kwargs):
        for attempt in range(self.max_retries):
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                if attempt == self.max_retries - 1:
                    raise
                wait = 3 ** attempt
                print(f"    重试 {attempt+1}/{self.max_retries}, 等待{wait}s: {e}")
                time.sleep(wait)

    BATCH_SIZE: ClassVar[int] = 40

    # ====== LangChain Embeddings 标准接口 ======

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """批量文本 embedding，分批调用 API"""
        total = len(texts)
        results = []
        for batch_start in range(0, total, self.BATCH_SIZE):
            batch_end = min(batch_start + self.BATCH_SIZE, total)
            batch_texts = texts[batch_start:batch_end]
            print(f"  文本embedding: {batch_start+1}-{batch_end}/{total}")
            payload = [{"text": t} for t in batch_texts]
            batch_results = self._retry(self._call_api, payload)
            results.extend(batch_results)
        return results

    def embed_query(self, text: str) -> List[float]:
        """单条查询文本 embedding"""
        return self._retry(self._call_api, [{"text": text}])[0]

    # ====== 多模态扩展 ======

    def embed_image(self, image_path: str) -> List[float]:
        """图片 embedding（base64 编码）"""
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        ext = os.path.splitext(image_path)[1].lower().lstrip(".")
        if ext == "jpg":
            ext = "jpeg"
        image_data = f"data:image/{ext};base64,{b64}"
        return self._retry(self._call_api, [{"image": image_data}])[0]

    def embed_video(self, video_url: str) -> List[float]:
        """视频 embedding（URL，多帧取平均）"""
        result = self._retry(self._call_api, [{"video": video_url}])
        return np.mean([np.array(r) for r in result], axis=0).tolist()

    # ====== 内部 ======

    def _call_api(self, input_payload: list) -> List[List[float]]:
        """调用 DashScope MultiModalEmbedding，始终返回 List[List[float]]"""
        resp = dashscope.MultiModalEmbedding.call(
            model=self.model, input=input_payload
        )
        if resp.status_code != HTTPStatus.OK:
            raise Exception(f"Embedding 失败: {resp.message}")
        embeddings = resp.output["embeddings"]
        return [e["embedding"] for e in embeddings]
