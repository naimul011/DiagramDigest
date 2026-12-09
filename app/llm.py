"""Thin OpenRouter client shared by all agents."""
import base64
import io
import json
import re

from openai import OpenAI
from PIL import Image

from . import config

_client = None


def client() -> OpenAI:
    global _client
    if _client is None:
        if not config.OPENROUTER_API_KEY:
            raise RuntimeError("No OpenRouter API key set: click LLM key at the top of the page to add one")
        _client = OpenAI(base_url=config.OPENROUTER_BASE_URL, api_key=config.OPENROUTER_API_KEY)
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
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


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
    for attempt in range(3):
        resp = client().chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
        )
        text = resp.choices[0].message.content or ""
        if resp.choices[0].finish_reason == "length" and attempt < 2:
            max_tokens = int(max_tokens * 2)  # truncated: ask again with more room
            continue
        try:
            return extract_json(text), resp.usage
        except Exception as e:  # malformed JSON: ask again, quoting the error
            last_err = e
            content = content + [{"type": "text", "text": f"Your previous reply was not valid JSON ({e}). Reply with ONLY the JSON object."}]
    raise RuntimeError(f"Model {model} did not return valid JSON: {last_err}")
