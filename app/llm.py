"""Thin OpenAI-compatible client (Groq or OpenRouter) shared by all agents."""
import base64
import io
import json
import re

import time

from openai import OpenAI, RateLimitError
from PIL import Image

from . import config

_client = None


def client() -> OpenAI:
    global _client
    if _client is None:
        p = config.provider()
        if not p["key"]:
            raise RuntimeError(f"No {p['name']} API key set: click LLM key at the top of the page to add one")
        _client = OpenAI(base_url=p["base_url"], api_key=p["key"], max_retries=1)
    return _client


def reset_client():
    global _client
    _client = None


def image_to_data_url(img: Image.Image, max_side: int = 2000) -> str:
    img = img.convert("RGB")
    s = max(img.size)
    if s > max_side:
        img = img.resize((round(img.width * max_side / s), round(img.height * max_side / s)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    if buf.tell() > 2_800_000:  # Groq caps base64 images at 4 MB: fall back to JPEG for photos/scans
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _create(**kw):
    """chat.completions.create that waits out per-minute rate limits (Groq's free tier allows
    only a few thousand tokens per minute per model) instead of failing the analysis."""
    for attempt in range(6):
        try:
            return client().chat.completions.create(**kw)
        except RateLimitError as e:
            if attempt == 5:
                raise
            m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", str(e))
            delay = (int(m.group(1) or 0) * 60 + float(m.group(2)) + 1.5) if m else 61.0  # no hint: wait for the minute window
            if delay > 120:  # a daily quota, not a per-minute one: waiting would just hang the analysis
                name = config.provider()["name"]
                raise RuntimeError(f"{name} usage limit reached for {kw.get('model')}: try again in about "
                                   f"{round(delay / 60)} min, or switch provider with the LLM badge.") from e
            time.sleep(delay)


def extract_json(text: str):
    """Pull the JSON object out of a model reply (handles ```json fences, trailing prose,
    unescaped quotes and truncation via json_repair)."""
    import json_repair
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    raw = m.group(1) if m else text[text.find("{"):]
    if not raw.strip():
        raise ValueError("empty reply")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        obj = json_repair.loads(raw)
        if not isinstance(obj, dict) or not obj:
            raise ValueError("no JSON object in reply")
        return obj


def chat_json(system: str, user_text: str, model: str, images=None, max_tokens: int = 4000, temperature: float = 0.1):
    content = [{"type": "text", "text": user_text}]
    for img in images or []:
        content.append({"type": "image_url", "image_url": {"url": image_to_data_url(img)}})
    last_err = None
    cap = config.provider()["max_out"]
    extra = {"reasoning_effort": "low"} if model.startswith("openai/gpt-oss") else {}  # reasoning tokens count against max_tokens
    for attempt in range(3):
        resp = _create(
            model=model,
            max_tokens=min(max_tokens, cap),
            temperature=temperature,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
            **extra,
        )
        text = resp.choices[0].message.content or ""
        if resp.choices[0].finish_reason == "length" and attempt < 2 and max_tokens < cap:
            max_tokens = int(max_tokens * 2)  # truncated: ask again with more room
            continue
        try:
            return extract_json(text), resp.usage
        except Exception as e:  # malformed JSON: ask again, quoting the error
            last_err = e
            content = content + [{"type": "text", "text": f"Your previous reply was not valid JSON ({e}). Reply with ONLY the JSON object."}]
    raise RuntimeError(f"Model {model} did not return valid JSON: {last_err}")
