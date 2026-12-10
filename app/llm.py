"""LLM access shared by all agents: Anthropic (official SDK), or Groq / OpenRouter (OpenAI-compatible API)."""
import base64
import io
import json
import re

import time
from types import SimpleNamespace

from openai import OpenAI, RateLimitError
from PIL import Image

from . import config

_client = None
_anthropic = None


def client() -> OpenAI:
    global _client
    if _client is None:
        p = config.provider()
        if not p["key"]:
            raise RuntimeError(f"No {p['name']} API key set: click LLM key at the top of the page to add one")
        _client = OpenAI(base_url=p["base_url"], api_key=p["key"], max_retries=1)
    return _client


def anthropic_client():
    global _anthropic
    if _anthropic is None:
        import anthropic
        p = config.provider()
        if not p["key"]:
            raise RuntimeError("No Anthropic API key set: click LLM key at the top of the page to add one")
        _anthropic = anthropic.Anthropic(api_key=p["key"], max_retries=4)  # the SDK retries 429/5xx itself
    return _anthropic


def reset_client():
    global _client, _anthropic
    _client = _anthropic = None


def check_key(pid: str, key: str):
    """Raise ValueError if the provider rejects the key, ConnectionError if it cannot be reached."""
    prov = config.PROVIDERS[pid]
    if pid == "anthropic":
        import anthropic
        try:
            anthropic.Anthropic(api_key=key, max_retries=1, timeout=20).models.list(limit=1)
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError):
            raise ValueError(f"Anthropic rejected this key. Copy it again from {prov['keys_url']}.")
        except anthropic.APIConnectionError:
            raise ConnectionError("Could not reach Anthropic to check the key. Check your internet connection.")
        return
    import urllib.error
    import urllib.request
    req = urllib.request.Request(prov["base_url"] + prov["check_path"],
                                 headers={"Authorization": f"Bearer {key}", "User-Agent": "DiagramDigest"})
    try:
        urllib.request.urlopen(req, timeout=15).close()
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise ValueError(f"{prov['name']} rejected this key. Copy it again from {prov['keys_url']}.")
    except (urllib.error.URLError, OSError):
        raise ConnectionError(f"Could not reach {prov['name']} to check the key. Check your internet connection.")
_anthropic = None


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


def _anthropic_json(system, user_text, model, images, max_tokens):
    """One JSON-producing call through the Anthropic SDK. Thinking is always on for these models
    (it counts against max_tokens, so give room); effort is high for reading drawings, medium otherwise.
    No temperature: current Claude models reject sampling parameters."""
    import anthropic
    content = []
    for img in images or []:
        url = image_to_data_url(img)
        media, data = url[5:].split(";base64,", 1)
        content.append({"type": "image", "source": {"type": "base64", "media_type": media, "data": data}})
    content.append({"type": "text", "text": user_text})
    kw = dict(model=model, max_tokens=max(max_tokens, 16000), system=system,
              output_config={"effort": "high" if images else "medium"})
    if not model.startswith("claude-haiku"):  # server-side fallback re-runs a declined request on a fallback model
        kw.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    messages = [{"role": "user", "content": content}]
    last_err = None
    for attempt in range(2):
        try:
            resp = anthropic_client().beta.messages.create(messages=messages, **kw)
        except anthropic.RateLimitError as e:
            raise RuntimeError(f"Anthropic rate limit for {model} (after retries): {e.message}") from e
        if resp.stop_reason == "refusal":
            cat = resp.stop_details.category if resp.stop_details else None
            raise RuntimeError(f"{model} declined the request (category: {cat}).")
        text = "".join(b.text for b in resp.content if b.type == "text")
        usage = SimpleNamespace(prompt_tokens=resp.usage.input_tokens, completion_tokens=resp.usage.output_tokens)
        if resp.stop_reason == "max_tokens" and attempt == 0:
            kw["max_tokens"] = 32000
            continue
        try:
            return extract_json(text), usage
        except Exception as e:  # malformed JSON: ask once more, quoting the error
            last_err = e
            messages = messages + [{"role": "assistant", "content": resp.content},
                                   {"role": "user", "content": f"Your previous reply was not valid JSON ({e}). Reply with ONLY the JSON object."}]
    raise RuntimeError(f"Model {model} did not return valid JSON: {last_err}")


def chat_json(system: str, user_text: str, model: str, images=None, max_tokens: int = 4000, temperature: float = 0.1):
    if config.PROVIDER == "anthropic":
        return _anthropic_json(system, user_text, model, images, max_tokens)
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
