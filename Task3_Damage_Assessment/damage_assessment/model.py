"""OpenAI-compatible single-image requests. Real basenames stay in local outputs."""

import base64
import io
import json
import random
import time

from .protocol import parse_output, validate_rows

MAX_SIDE = 1024
QUALITY = 90
USER_PROMPT = "Classify the attached image. The exact filename is provided after the image."
ALIAS = "vgi.jpg"
STOP_STATUSES = {400, 401, 403, 404, 422}


def image_uri(path):
    from PIL import Image

    with Image.open(path) as src:
        image = src.convert("RGB")
        if max(image.size) > MAX_SIDE:
            scale = MAX_SIDE / max(image.size)
            shape = tuple(max(1, int(x * scale)) for x in image.size)
            image = image.resize(shape, Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=QUALITY)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def request_body(sample, prompt, model, effort=None):
    content = [
        {"type": "text", "text": USER_PROMPT},
        {"type": "image_url", "image_url": {"url": image_uri(sample.path)}},
        {"type": "text", "text": f"Filename: {ALIAS}"},
    ]
    if sample.description is not None:
        text = json.dumps(sample.description or "No description provided.", ensure_ascii=False)
        content.append({"type": "text", "text": "Description: " + text})
    body = {"model": model, "temperature": 0,
            "messages": [{"role": "system", "content": prompt},
                         {"role": "user", "content": content}]}
    if effort:
        body["extra_body"] = {"reasoning_effort": effort}
    return body


def _field(obj, key):
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def extract_usage(response):
    usage = _field(response, "usage")
    return {
        "input_tokens": _field(usage, "prompt_tokens"),
        "output_tokens": _field(usage, "completion_tokens"),
        "total_tokens": _field(usage, "total_tokens"),
        "cached_input_tokens": _field(_field(usage, "prompt_tokens_details"), "cached_tokens"),
        "reasoning_tokens": _field(_field(usage, "completion_tokens_details"), "reasoning_tokens"),
    }


def infer(client, sample, prompt, model, effort=None, attempts=3):
    """Retry only broken generations, rate limits and transient service errors."""
    body = request_body(sample, prompt, model, effort)
    for attempt in range(attempts):
        try:
            response = client.chat.completions.create(**body)
            if not response.choices:
                raise ValueError("No choices returned.")
            rows = parse_output(response.choices[0].message.content)
            return validate_rows(rows, sample.path.name, extract_usage(response))
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            transient = status in {408, 409, 429, 500, 502, 503, 504}
            network = isinstance(exc, (TimeoutError, ConnectionError)) or type(exc).__name__ in {
                "APIConnectionError", "APITimeoutError"
            }
            if attempt + 1 >= attempts or not (transient or network or isinstance(exc, ValueError)):
                raise
            time.sleep(min(60, 2 ** min(attempt, 6)) + random.random())
    raise ValueError("attempts must be positive")
