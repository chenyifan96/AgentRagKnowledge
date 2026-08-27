# -*- coding: utf-8 -*-
"""MinerU 云端 PDF 深度解析 — 一次性离线工具

针对 pypdf 处理不了的两类 PDF（扫描件 / 版面错乱），调用 MinerU 精准解析 API
（mineru.net，Token 在环境变量 MINERU_API_KEY），拿回 OCR/版面重建后的
Markdown，落盘到知识库同名 .md，再由 build_index.py 正常入库。
原 PDF 通过 config.KB_EXCLUDE_FILES 从构建中排除，避免同一内容双份。

流程（官方 v4 批量接口）:
    1. POST /api/v4/file-urls/batch             申请上传链接（batch_id + 预签名 URL）
    2. PUT 文件到预签名 URL                      上传完成后系统自动提交解析
    3. GET  /api/v4/extract-results/batch/{id}   轮询直到 done
    4. 下载 full_zip_url，解压取 full.md

用法:
    python src/mineru_parse.py <文件路径>...    # 解析指定文件（相对知识库目录或绝对路径）
历史批次（2 份问题 PDF + 5 份 .ppt）已转换完成，新文件一律传参指定。
"""
import io
import os
import sys
import time
import zipfile

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DOCS_DIR

API_BASE = "https://mineru.net/api/v4"
MODEL_VERSION = "vlm"  # vlm 版面理解最强，扫描件/双栏杂志排版效果好
POLL_INTERVAL = 5      # 轮询间隔（秒）
POLL_TIMEOUT = 1800    # 轮询超时：vlm 解析 33 页约几分钟，留足余量

# 历史批次已全部转换完成（2026-08）: 2 份问题 PDF（扫描件/版面错乱）+
# 5 份唯一 .ppt（旧格式 pypdf 管线不支持）。默认不处理任何文件，
# 新文件以参数传入: python src/mineru_parse.py <相对知识库路径>...
DEFAULT_FILES = []


def _headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def _api(resp_json: dict, what: str) -> dict:
    """统一检查响应 code，非 0 直接抛错（官方错误都在 msg 里）"""
    if resp_json.get("code") != 0:
        raise RuntimeError(f"{what}失败: {resp_json.get('msg')} (code={resp_json.get('code')})")
    return resp_json["data"]


def apply_upload_urls(token: str, names: list) -> tuple:
    """申请批量上传链接，返回 (batch_id, [预签名URL,...])"""
    resp = requests.post(
        f"{API_BASE}/file-urls/batch",
        headers=_headers(token),
        json={
            "files": [{"name": n, "data_id": str(i)} for i, n in enumerate(names)],
            "model_version": MODEL_VERSION,
        },
        timeout=60,
    )
    resp.raise_for_status()
    data = _api(resp.json(), "申请上传链接")
    return data["batch_id"], data["file_urls"]


def upload_file(upload_url: str, file_path: str):
    """PUT 文件到预签名 URL（官方要求不带 Content-Type）"""
    with open(file_path, "rb") as f:
        resp = requests.put(upload_url, data=f, timeout=300)
    if resp.status_code != 200:
        raise RuntimeError(f"上传失败 {os.path.basename(file_path)}: HTTP {resp.status_code}")


def poll_batch(token: str, batch_id: str, names: list) -> dict:
    """轮询批量任务直到全部完成，返回 {file_name: full_zip_url}"""
    start = time.time()
    while time.time() - start < POLL_TIMEOUT:
        resp = requests.get(
            f"{API_BASE}/extract-results/batch/{batch_id}",
            headers=_headers(token),
            timeout=60,
        )
        resp.raise_for_status()
        results = _api(resp.json(), "查询任务")["extract_result"]

        done_map, states = {}, {}
        for r in results:
            states[r["file_name"]] = r["state"]
            if r["state"] == "done":
                done_map[r["file_name"]] = r["full_zip_url"]
            elif r["state"] == "failed":
                raise RuntimeError(f"解析失败 {r['file_name']}: {r.get('err_msg', '未知错误')}")

        if len(done_map) == len(names):
            return done_map

        # 打印进度（running 状态带 extracted_pages/total_pages）
        parts = []
        for r in results:
            prog = r.get("extract_progress") or {}
            if r["state"] == "running" and prog.get("total_pages"):
                parts.append(f"{r['file_name']} 解析中 {prog.get('extracted_pages', '?')}/{prog['total_pages']}页")
            else:
                parts.append(f"{r['file_name']} {r['state']}")
        print(f"  [{int(time.time() - start)}s] {'; '.join(parts)}")
        time.sleep(POLL_INTERVAL)

    raise TimeoutError(f"轮询超时（{POLL_TIMEOUT}s），batch_id={batch_id}，可稍后手动查询")


def download_md(zip_url: str) -> str:
    """下载结果 zip，解压出 full.md 文本"""
    resp = requests.get(zip_url, timeout=300)
    resp.raise_for_status()
    zf = zipfile.ZipFile(io.BytesIO(resp.content))
    member = next((n for n in zf.namelist() if n.endswith("full.md")), None)
    if not member:
        raise RuntimeError(f"结果 zip 中没有 full.md: {zf.namelist()}")
    return zf.read(member).decode("utf-8")


def main():
    token = os.environ.get("MINERU_API_KEY")
    if not token:
        raise SystemExit("请先设置 MINERU_API_KEY 环境变量（mineru.net → API管理 → 创建）")

    rel_paths = sys.argv[1:] or DEFAULT_FILES
    if not rel_paths:
        raise SystemExit(__doc__.split("用法:")[1].strip() if "用法:" in __doc__ else "请传入要解析的文件路径")
    paths = [p if os.path.isabs(p) else os.path.join(DOCS_DIR, p) for p in rel_paths]
    for p in paths:
        if not os.path.exists(p):
            raise SystemExit(f"文件不存在: {p}")

    names = [os.path.basename(p) for p in paths]
    print(f"--- MinerU 云端解析（{MODEL_VERSION} 模式，{len(paths)} 个文件） ---")

    print("1/4 申请上传链接...")
    batch_id, upload_urls = apply_upload_urls(token, names)
    print(f"    batch_id: {batch_id}")

    print("2/4 上传文件...")
    for url, p in zip(upload_urls, paths):
        upload_file(url, p)
        print(f"    已上传 {os.path.basename(p)} ({os.path.getsize(p) // 1024}KB)")

    print("3/4 等待云端解析（自动提交，最长等待 %.0f 分钟）..." % (POLL_TIMEOUT / 60))
    done_map = poll_batch(token, batch_id, names)

    print("4/4 下载 Markdown 并落盘...")
    for p in paths:
        name = os.path.basename(p)
        md_text = download_md(done_map[name])
        md_path = os.path.splitext(p)[0] + ".md"
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_text)
        print(f"    {md_path}")
        print(f"      {len(md_text)} 字符 | 开头: {md_text[:60]!r}")

    print("\n完成。后续: python src/build_index.py 重建索引（原 PDF 已在 KB_EXCLUDE_FILES 排除）")


if __name__ == "__main__":
    main()
