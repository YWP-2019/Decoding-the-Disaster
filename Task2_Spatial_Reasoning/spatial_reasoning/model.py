"""Encode the three views and submit an OpenAI-compatible multimodal request."""

import base64
import io
import json

from .protocol import ALIASES, parse_response, response_schema


def image_uri(path, max_side=1024):
    from PIL import Image
    with Image.open(path) as src:
        image = src.convert("RGB")
        longest = max(image.size)
        if longest > max_side:
            shape = tuple(max(1, int(n * (max_side / longest))) for n in image.size)
            image = image.resize(shape, Image.Resampling.LANCZOS)
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def request_prompt(prompt, response_format):
    """Return exactly the system message sent to the endpoint."""
    if response_format == "text":
        prompt += ("\nReturn only a JSON array of 30 objects. Copy the indicator names exactly. "
                   "Use these object keys: " + json.dumps(response_schema()["items"]["required"]))
    return prompt


def request_body(paths, prompt, *, model, max_tokens, response_format, description=None):
    # The model sees fixed role aliases. Matching IDs and filenames stay local.
    if len(paths) != 3:
        raise ValueError("Expected exactly three views in VGI, SVI, RSI order")
    lines = [f"{field}: {alias}" for field, alias in ALIASES.items()]
    if description is not None:
        lines.append("Description: " + description)
    text = "\n\n" + "\n\n".join(lines) + "\n\n\n\nEvaluate the three images according to the system instructions.\n\n"
    content = [{"type": "text", "text": text}]
    content.extend({"type": "image_url", "image_url": {"url": image_uri(path)}} for path in paths)
    body = {"model": model, "temperature": 0, "max_tokens": max_tokens}
    if response_format == "schema":
        body["response_format"] = {"type": "json_schema",
                                   "json_schema": {"name": "indicator_scores", "schema": response_schema()}}
    elif response_format != "text":
        raise ValueError(f"Unsupported response format: {response_format}")
    body["messages"] = [{"role": "system", "content": request_prompt(prompt, response_format)}, {"role": "user", "content": content}]
    return body


def infer(client, paths, prompt, attempts, **options):
    body = request_body(paths, prompt, **options)
    # Transport retries are handled by the SDK. Retry malformed generations separately.
    for attempt in range(attempts):
        response = client.chat.completions.create(**body)
        try:
            return parse_response(response.choices[0].message.content)
        except (IndexError, ValueError):
            if attempt + 1 == attempts:
                raise
