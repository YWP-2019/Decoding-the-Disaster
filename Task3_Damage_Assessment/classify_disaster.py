"""Batch classification of visible disaster damage in VGI images.

Install: python -m pip install openai pandas openpyxl pillow

Set VLM_API_KEY, VLM_BASE_URL and VLM_MODEL in your environment.
Use a vision model that supports OpenAI-compatible Chat Completions.
VLM_BASE_URL should point to the API root, including any version prefix.
Optional: VLM_REASONING_EFFORT, VGI_IMAGE_DIR, VGI_OUTPUT_DIR.
Use a separate output directory for each model or dataset to avoid
mixing results when resuming. Images and filenames are sent to the
configured provider during inference.

Run from the project directory:
    python classify_disaster.py --limit 5
    python classify_disaster.py
    python classify_disaster.py --export-only
"""

from __future__ import annotations

import os
import sys
import json
import time
import random
import base64
import threading
import io
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from PIL import Image
from openpyxl import Workbook, load_workbook
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openai import OpenAI

# API settings. Keep credentials outside the source code.
API_KEY = os.getenv("VLM_API_KEY", "").strip()
BASE_URL = os.getenv("VLM_BASE_URL", "").strip()
MODEL_NAME = os.getenv("VLM_MODEL", "").strip()
REASONING_EFFORT_OVERRIDE = os.getenv("VLM_REASONING_EFFORT", "").strip() or None

# Relative paths are resolved from the current working directory.
IMAGE_DIR = Path(os.getenv("VGI_IMAGE_DIR", "data/VGI")).expanduser()
OUTPUT_DIR = Path(os.getenv("VGI_OUTPUT_DIR", "results")).expanduser()
OUTPUT_XLSX = OUTPUT_DIR / "damage_assessment.xlsx"
PROGRESS_JSONL = OUTPUT_DIR / "progress.jsonl"
FAILED_LOG = OUTPUT_DIR / "failed.jsonl"


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

MAX_WORKERS = 4
MAX_RETRIES = 8
RETRY_BACKOFF_SEC = 10
MAX_RETRY_SLEEP_SEC = 180

MAX_IMAGE_SIDE = 1024

# ============================================================

INDICATORS = [
    "Flooding and water impact",
    "Building and structural damage",
    "Road and access disruption",
    "Vegetation and natural damage",
    "Infrastructure and facility damage",
    "Debris and scene disruption",
]

STATIC_PROMPT = """Classify post-disaster Volunteered Geographic Information (VGI) images by visible damage evidence only.

Use exactly these six indicators, in this order:
1. Flooding and water impact
2. Building and structural damage
3. Road and access disruption
4. Vegetation and natural damage
5. Infrastructure and facility damage
6. Debris and scene disruption

Scoring scheme:
0 = Low: no visible damage or only minor/localized impact.
1 = Medium: clear but partial damage or moderate disruption.
2 = High: severe, widespread, or function-disrupting damage.

Severity mapping:
Minor: total score 0-3
Moderate: total score 4-7
Severe: total score 8-12

Output requirement:
Respond with ONLY a valid JSON array, without markdown code fences or extra commentary. The array must contain exactly 6 objects, one per indicator, in the order listed above. Each object must have exactly these keys:
- "vgi_filename": string, the exact filename of this image
- "indicator_name": string, one of the 6 indicator names above
- "reasoning": string, concise visual-evidence explanation for this indicator
- "indicator_score": integer, 0, 1, or 2
- "total_score": integer, sum of the 6 indicator scores, same value in all 6 objects
- "damage_severity_level": string, the overall damage severity level, same value in all 6 objects
"""

USER_PROMPT_PREFIX = "Classify the attached image. The exact filename is provided after the image."

REQUIRED_KEYS = {
    "vgi_filename",
    "indicator_name",
    "reasoning",
    "indicator_score",
    "total_score",
    "damage_severity_level",
}

EXCEL_COLUMNS = [
    "vgi_filename",
    "indicator_name",
    "reasoning",
    "indicator_score",
    "total_score",
    "damage_severity_level",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cached_input_tokens",
    "reasoning_tokens",
]

_write_lock = threading.Lock()
_compat_warning_printed = False


def encode_image_to_data_uri(image_path: Path) -> str:
    """读取本地图片，按需压缩后编码为 base64 data URI。"""
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        if MAX_IMAGE_SIDE is not None:
            w, h = img.size
            longest = max(w, h)
            if longest > MAX_IMAGE_SIDE:
                scale = MAX_IMAGE_SIDE / longest
                img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    return f"data:image/jpeg;base64,{b64}"


def extract_json_array(text: str):
    """从模型返回文本中提取 JSON 数组。"""
    text = text.strip()

    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        return json.loads(text[start:end + 1])

    raise ValueError("未能在模型返回内容中找到合法的 JSON 数组")


def get_reasoning_effort(model_name: str):
    """返回脚本配置的 OpenAI 兼容 reasoning_effort。"""
    return REASONING_EFFORT_OVERRIDE


def extract_usage(resp) -> dict:
    """读取兼容接口返回的 usage 字段。"""
    usage = getattr(resp, "usage", None)
    if usage is None:
        return {
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "cached_input_tokens": None,
            "reasoning_tokens": None,
        }

    def get_value(obj, key, default=None):
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    prompt_details = get_value(usage, "prompt_tokens_details")
    completion_details = get_value(usage, "completion_tokens_details")

    return {
        "input_tokens": get_value(usage, "prompt_tokens"),
        "output_tokens": get_value(usage, "completion_tokens"),
        "total_tokens": get_value(usage, "total_tokens"),
        "cached_input_tokens": get_value(prompt_details, "cached_tokens"),
        "reasoning_tokens": get_value(completion_details, "reasoning_tokens"),
    }

def create_chat_completion(client: OpenAI, request_kwargs: dict, reasoning_effort):
    """兼容不同 openai 包版本传递 reasoning_effort。"""
    global _compat_warning_printed
    if not reasoning_effort:
        return client.chat.completions.create(**request_kwargs)

    try:
        return client.chat.completions.create(
            **request_kwargs,
            reasoning_effort=reasoning_effort,
        )
    except TypeError as e:
        if "reasoning_effort" not in str(e):
            raise

    try:
        return client.chat.completions.create(
            **request_kwargs,
            extra_body={"reasoning_effort": reasoning_effort},
        )
    except TypeError as e:
        if "extra_body" not in str(e):
            raise

    with _write_lock:
        if not _compat_warning_printed:
            print(
                f"[WARN] 当前 openai Python 包不支持 reasoning_effort/extra_body，"
                f"本次请求不传 thinking 控制参数。建议升级 openai 包。"
            )
            _compat_warning_printed = True
    return client.chat.completions.create(**request_kwargs)

def call_model(client: OpenAI, image_path: Path):
    """调用一次视觉语言模型，返回解析后的 6 条指标记录。"""
    data_uri = encode_image_to_data_uri(image_path)
    request_kwargs = {
        "model": MODEL_NAME,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": STATIC_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": USER_PROMPT_PREFIX},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": f"Filename: {image_path.name}"},
                ],
            },
        ],
    }

    reasoning_effort = get_reasoning_effort(MODEL_NAME)
    resp = create_chat_completion(client, request_kwargs, reasoning_effort)
    usage = extract_usage(resp)

    raw_text = resp.choices[0].message.content
    rows = extract_json_array(raw_text)

    if not isinstance(rows, list) or len(rows) != 6:
        raise ValueError(f"返回的行数不是 6 行，实际为 {len(rows) if isinstance(rows, list) else 'N/A'} 行")

    for row in rows:
        missing = REQUIRED_KEYS - set(row.keys())
        if missing:
            raise ValueError(f"返回的记录缺少字段: {missing}")

        row["vgi_filename"] = image_path.name
        row["indicator_score"] = int(row["indicator_score"])
        row["total_score"] = int(row["total_score"])
        row.update(usage)

    print(
        f"[TOKENS] {image_path.name} "
        f"input={usage['input_tokens']} output={usage['output_tokens']} "
        f"total={usage['total_tokens']} cached={usage['cached_input_tokens']} "
        f"reasoning={usage['reasoning_tokens']}"
    )
    return rows

def append_rows_to_excel(rows, output_path: Path):
    """每处理成功一张图片，就把 6 行结果追加写入 Excel。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        wb = load_workbook(output_path)
        ws = wb.active
        for idx, col in enumerate(EXCEL_COLUMNS, start=1):
            ws.cell(row=1, column=idx, value=col)
    else:
        wb = Workbook()
        ws = wb.active
        ws.title = "results"
        ws.append(EXCEL_COLUMNS)

    for row in rows:
        ws.append([row.get(col, "") for col in EXCEL_COLUMNS])

    wb.save(output_path)


def is_transient_error(err: Exception) -> bool:
    """识别可重试的服务端繁忙/限流/网络类错误。"""
    text = str(err).lower()
    transient_markers = [
        "503",
        "429",
        "500",
        "502",
        "504",
        "unavailable",
        "high demand",
        "rate limit",
        "rate_limit",
        "temporarily",
        "timeout",
        "timed out",
        "connection",
    ]
    return any(marker in text for marker in transient_markers)


def get_retry_sleep_seconds(attempt: int, err: Exception) -> float:
    """指数退避 + 抖动，避免多线程同时重试。"""
    if is_transient_error(err):
        base_sleep = RETRY_BACKOFF_SEC * (2 ** (attempt - 1))
    else:
        base_sleep = RETRY_BACKOFF_SEC * attempt

    sleep_sec = min(base_sleep, MAX_RETRY_SLEEP_SEC)
    jitter = random.uniform(0, min(10, sleep_sec * 0.25))
    return sleep_sec + jitter

def process_one_image(
    client: OpenAI,
    image_path: Path,
    progress_path: Path = PROGRESS_JSONL,
    output_path: Path = OUTPUT_XLSX
):
    """带重试地处理单张图片。成功后同时写入 JSONL 和 Excel。"""
    last_err = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            rows = call_model(client, image_path)

            with _write_lock:
                with open(progress_path, "a", encoding="utf-8") as f:
                    for row in rows:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")

                try:
                    append_rows_to_excel(rows, output_path)
                except Exception:
                    # The JSONL is already saved. Do not repeat a paid request.
                    print("[WARN] Excel 暂时无法写入，已保存 JSONL，可稍后使用 --export-only 导出。")

            print(f"[OK] {image_path.name}")
            return True

        except Exception as e:
            # Avoid writing request details or credentials to logs.
            last_err = type(e).__name__
            status = getattr(e, "status_code", None)
            if isinstance(status, int):
                last_err += f" (HTTP {status})"
            print(f"[WARN] {image_path.name} 第 {attempt} 次尝试失败: {last_err}")

            if attempt < MAX_RETRIES:
                sleep_sec = get_retry_sleep_seconds(attempt, e)
                print(f"[RETRY] {image_path.name} {sleep_sec:.1f} 秒后重试...")
                time.sleep(sleep_sec)

    with _write_lock:
        with open(FAILED_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(
                {"vgi_filename": image_path.name, "error": str(last_err)},
                ensure_ascii=False
            ) + "\n")

    print(f"[FAIL] {image_path.name} 已放弃: {last_err}")
    return False


def load_done_filenames(progress_path: Path = PROGRESS_JSONL) -> set:
    done = set()

    if progress_path.exists():
        with open(progress_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                try:
                    row = json.loads(line)
                    done.add(row["vgi_filename"])
                except (json.JSONDecodeError, KeyError):
                    continue

    return done


def export_excel(progress_path: Path = PROGRESS_JSONL, output_path: Path = OUTPUT_XLSX):
    if not progress_path.exists():
        print(f"未找到 {progress_path}，没有可导出的结果。")
        return

    rows = []

    with open(progress_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    df = pd.DataFrame(rows, columns=EXCEL_COLUMNS)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(output_path, index=False)

    print(f"已导出 {len(df)} 行，约 {len(df) // 6} 张图片，到 {output_path}")


def _get_arg_value(flag: str):
    if flag in sys.argv:
        idx = sys.argv.index(flag)
        if idx + 1 < len(sys.argv):
            return sys.argv[idx + 1]
    return None


def main():


    limit_arg = _get_arg_value("--limit")
    limit = int(limit_arg) if limit_arg else None

    progress_path = PROGRESS_JSONL
    output_path = OUTPUT_XLSX

    if limit is not None:
        progress_path = progress_path.with_suffix(".TEST.jsonl")
        output_path = output_path.with_suffix(".TEST.xlsx")
        print(f"[测试模式] 仅处理前 {limit} 张图片，结果写入 {progress_path} / {output_path}")

    if "--export-only" in sys.argv:
        export_excel(progress_path, output_path)
        return

    if not IMAGE_DIR.is_dir():
        print(f"图片目录不存在: {IMAGE_DIR}")
        return

    all_images = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )

    if limit is not None:
        all_images = all_images[:limit]

    done = load_done_filenames(progress_path)
    todo = [p for p in all_images if p.name not in done]

    print(f"共 {len(all_images)} 张图片，已完成 {len(done)} 张，本次待处理 {len(todo)} 张。")

    if not todo:
        if progress_path.exists():
            export_excel(progress_path, output_path)
        return

    missing = [name for name, value in (
        ("VLM_API_KEY", API_KEY), ("VLM_BASE_URL", BASE_URL), ("VLM_MODEL", MODEL_NAME)
    ) if not value]
    if missing:
        raise SystemExit("请先设置环境变量 " + ", ".join(missing))

    from openai import OpenAI
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    client = OpenAI(
        api_key=API_KEY,
        base_url=BASE_URL
    )

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(process_one_image, client, p, progress_path, output_path): p
            for p in todo
        }

        for future in as_completed(futures):
            future.result()

    export_excel(progress_path, output_path)


if __name__ == "__main__":
    main()

