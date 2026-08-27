# -*- coding: utf-8 -*-
"""迪士尼RAG助手 — 统一配置"""

import os

# API 配置
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
if not DASHSCOPE_API_KEY:
    raise ValueError("请设置 'DASHSCOPE_API_KEY' 环境变量")

# 路径（相对于 src/ 的上级目录，即项目根目录）
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_SRC_DIR)
DOCS_DIR = os.path.join(_PROJECT_DIR, "迪士尼RAG知识库（完整）")
INDEX_PATH = os.path.join(_PROJECT_DIR, "disney_index")

# 模型
MULTIMODAL_EMBEDDING_MODEL = "tongyi-embedding-vision-plus"
LLM_MODEL = "qwen3.7-plus"
LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# 文本切分
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# 图片
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp"}

# 构建知识库时跳过的文件（相对 DOCS_DIR）。
# 这两份 PDF 已由 MinerU 云端解析为同名 .md（见 src/mineru_parse.py），
# 原文件再入库会造成同一内容双份（含 (1) 重复副本）。
KB_EXCLUDE_FILES = {
    "1-产品与服务详情/迪士尼公司发展分析.pdf",
    "1-产品与服务详情/迪士尼公司发展分析(1).pdf",
    "1-产品与服务详情/全球迪士尼乐园的现状和启示.pdf",
    "1-产品与服务详情/全球迪士尼乐园的现状和启示(1).pdf",
}

# 视频知识库
VIDEO_KNOWLEDGE = [
    {
        "url": "https://dataset-1255932437.cos.ap-nanjing.myqcloud.com/mp4/car.mp4",
        "description": "汽车剐蹭视频",
    }
]

# 查询配置
IMAGE_KEYWORDS = ["图片", "海报", "照片", "看看", "长什么样", "图"]
VIDEO_KEYWORDS = ["视频", "录像", "影片", "看一下", "播放"]
MEDIA_DISTANCE_THRESHOLD = 3.0
TOP_K = 3

# 重试
MAX_RETRIES = 5

# BM25 + FAISS 混合检索
BM25_INDEX_PATH = os.path.join(INDEX_PATH, "bm25_index.pkl")
HYBRID_TOP_K = 20   # 每次检索从各索引取的数量（用于 RRF 融合）
RRF_K = 60           # RRF 常数

# 精排（Rerank）— 混合检索后用 cross-encoder 对文本候选重排
RERANK_MODEL = "gte-rerank-v2"  # 注意：本账号未开通旧版 gte-rerank（403），仅 v2 可用
RERANK_CANDIDATES = 20          # 送入精排的文本候选数
RERANK_ENABLED = True           # False 时跳过精排，直接用 RRF 顺序

# 相关性兜底：精排最高分低于阈值 → 判定知识库无相关资料，跳过 LLM 返回标准话术。
# 校准依据（2026-08 实测本知识库）：30 条领域内问题最高精排分 ∈ [0.20, 0.92]，
# 8 条领域外问题 ∈ [0.006, 0.118]，取中间值留双向余量。
RERANK_RELEVANCE_THRESHOLD = 0.15
