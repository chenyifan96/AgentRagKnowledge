#!/usr/bin/env bash
# build.sh — 依赖安装（火山云 Serverless 构建阶段执行；本地亦可使用）
#
# 做三件事：
#   1. 安装 requirements.txt（优先创建项目 venv；环境不支持 venv 时退回系统 pip）
#   2. 校验关键依赖可导入
#   3. 检查 disney_index/ 索引是否随包携带（索引不在此构建——嵌入调用花钱且慢，
#      应在本地 src/build_index.py 生成后随代码包一起上传）
#
# API 密钥不在 build 阶段校验，由运行环境变量注入（见 start.sh）。
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
command -v "$PY" >/dev/null 2>&1 || PY=python

# 优先 venv；venv 模块缺失/只读文件系统等场景退回系统 pip（半截 venv 一并清掉）
if "$PY" -m venv .venv 2>/dev/null && [ -x .venv/bin/pip ]; then
  PIP=(".venv/bin/pip")
  PYBIN=".venv/bin/python"
  echo "[build] 使用项目 venv (.venv)"
else
  rm -rf .venv
  PIP=("$PY" "-m" "pip")
  PYBIN="$PY"
  echo "[build] venv 不可用，退回系统 pip"
fi

"${PIP[@]}" install --upgrade pip
"${PIP[@]}" install -r requirements.txt

"$PYBIN" - <<'EOF'
import fastapi, uvicorn, faiss, numpy, jieba, rank_bm25, langchain, dashscope  # noqa: F401
print("[build] 依赖校验通过 ✓")
EOF

if [ -f disney_index/index.faiss ]; then
  echo "[build] 索引已携带: disney_index/index.faiss"
else
  echo "[build] ⚠️ 未发现 disney_index/index.faiss —— 请在本地先执行 src/build_index.py 生成，再随代码包上传"
fi

echo "[build] 完成"
