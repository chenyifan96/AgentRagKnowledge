# -*- coding: utf-8 -*-
"""迪士尼RAG助手 — 统一配置"""

import os

# API 配置 — 两套密钥分工（Token Plan 与普通百炼的 Key/端点互不相通，2026-12 实测）：
# - DASHSCOPE_TOKEN_PLAN_API_KEY（sk-sp-…）：Token Plan 专属密钥，走专属网关
#   （下方 LLM_BASE_URL）。该网关只有生成类模型（chat/音频/图像/视频），
#   供意图识别与回答生成两个 LLM 调用使用，抵扣套餐 Credits。
# - DASHSCOPE_API_KEY（sk-…）：普通百炼密钥，走通用端点。Token Plan 网关
#   没有 embedding/rerank 模型（/models 列表实测），向量与精排仍走这里。
#   旧账号欠费时通用端点报 Arrearage，充值后恢复。
DASHSCOPE_TOKEN_PLAN_API_KEY = os.getenv("DASHSCOPE_TOKEN_PLAN_API_KEY")
if not DASHSCOPE_TOKEN_PLAN_API_KEY:
    raise ValueError("请设置 'DASHSCOPE_TOKEN_PLAN_API_KEY' 环境变量")
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
if not DASHSCOPE_API_KEY:
    raise ValueError("请设置 'DASHSCOPE_API_KEY' 环境变量（embedding/rerank 使用）")

# 路径（相对于 src/ 的上级目录，即项目根目录）
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_SRC_DIR)
DOCS_DIR = os.getenv("DOCS_DIR") or os.path.join(_PROJECT_DIR, "迪士尼RAG知识库（完整）")
# 知识库源文件仅供构建索引（build_index.py / mineru_parse.py），查询运行时不读。
# 目录外置后重建索引时，用 DOCS_DIR 环境变量指向新位置即可。
INDEX_PATH = os.path.join(_PROJECT_DIR, "disney_index")

# 模型
MULTIMODAL_EMBEDDING_MODEL = "tongyi-embedding-vision-plus"  # 通用端点（Token Plan 无 embedding 模型）
LLM_MODEL = "qwen3.8-flash"  # Token Plan 网关可用（/models 实测）
# Token Plan 专属 OpenAI 兼容网关（sk-sp- 密钥只在专属域名生效，
# 打通用 dashscope.aliyuncs.com 会 401 Invalid API-key）
LLM_BASE_URL = os.getenv(
    "TOKEN_PLAN_BASE_URL",
    "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
)

# 两段式 COT（内部核对→最终回答，见 query.py）：默认关保持现状，试 export ANSWER_COT=1。
# 回答生成段先让模型产出"证据核对"再生成面向游客的话术；意图识别始终
# enable_thinking=False，不参与此开关（不引入厂商原生思考通道）。
ANSWER_COT_ENABLED = os.getenv("ANSWER_COT", "0") == "1"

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

# 意图识别（见 src/intent.py）：query 顶部一次轻量 LLM 调用，
# 四分类 knowledge/image/video/chitchat + 查询规范化；chitchat 直接回应，
# 跳过检索与主 LLM。失败/超时自动降级回下方关键词表（即旧版行为）。
# Token Plan 网关模型列表没有 qwen3.7-flash（2026-12 /models 实测），
# 改用 qwen3.6-flash（意图 JSON 输出干净；qwen3.x 系列默认开思考模式，
# intent.py 已用 enable_thinking=False 关掉，单次 ~1s）。
INTENT_MODEL = "qwen3.6-flash"
INTENT_ENABLED = True   # False 时完全回退关键词判定（旧行为）
INTENT_TIMEOUT = 8      # 秒：超时即降级，避免拖慢问答主链路

# 复合问题拆分检索（意图识别拆出多个子问题时，每问独立检索后按席位融合，
# 防止单一混合向量被多主题稀释。单问路径不受影响，仍用 TOP_K）
MAX_SUB_QUERIES = 4     # 单次提问最多拆分的子问题数（防失控）
SUBQUERY_TOP_K = 3      # 多子问题时每个子问的文本席位（精排分扁平，2 席会挤掉
                        # 分差仅 ~0.01 的目标文档，实测 3 席才能兜住；单问仍用 TOP_K）
MAX_CONTEXT_CHUNKS = 6  # 合并后上下文上限（2问×3席=6；3问以上轮转入座，每问保底 2 席）

# 多轮对话：调用方（CLI 内存列表 / Web 服务端 SQLite）持有对话历史，
# 意图识别结合历史把"它/那/儿童票呢"等指代/省略改写成完整子问题再检索。
# 此处限制意图识别可见的历史消息条数（6 条 = 3 轮问答），再早的上下文对
# 改写已无增益。
HISTORY_MAX_MESSAGES = 6

# Web 端会话历史持久化（src/history_store.py，SQLite）：会话由 httpOnly
# cookie 标识，历史只含服务端自己记录的轮次（客户端无法伪造注入）。
HISTORY_DB_PATH = os.getenv("HISTORY_DB_PATH") or os.path.join(_PROJECT_DIR, "disney_history.db")
# Serverless 只读文件系统时由 start.sh 指到可写目录（如 /tmp），代码无需感知
HISTORY_TTL_HOURS = 48          # 会话过期清理（服务启动时执行）
HISTORY_STORE_PER_SESSION = 100 # 每会话最多保留的消息条数（防无界增长）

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
