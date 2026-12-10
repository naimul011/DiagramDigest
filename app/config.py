import os
from pathlib import Path
from dotenv import load_dotenv

import sys

if getattr(sys, "frozen", False):
    # Packaged desktop build (PyInstaller): read-only resources live in the bundle,
    # user files (.env, saved runs) live next to the executable.
    ROOT = Path(sys._MEIPASS)
    HOME = Path(sys.executable).resolve().parent
else:
    ROOT = HOME = Path(__file__).resolve().parent.parent
load_dotenv(HOME / ".env")

# LLM providers, in order of preference: the first one whose key is set is used.
# Anthropic goes through the official `anthropic` SDK; Groq and OpenRouter through the OpenAI-compatible API.
PROVIDERS = {
    "anthropic": {
        "name": "Anthropic", "base_url": "https://api.anthropic.com", "key_env": "ANTHROPIC_API_KEY",
        "check_path": None, "keys_url": "https://platform.claude.com/settings/keys", "key_prefix": "sk-ant-",
        "vision": "claude-opus-5-5", "text": "claude-opus-5-5", "max_out": 16000,
        "vision_choices": ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"],
    },
    "groq": {
        "name": "Groq", "base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY",
        "check_path": "/models", "keys_url": "https://console.groq.com/keys", "key_prefix": "gsk_",
        "vision": "qwen/qwen3.8-27b", "text": "openai/gpt-oss-120b", "max_out": 16384,
        "vision_choices": ["qwen/qwen3.8-27b"],
    },
    "openrouter": {
        "name": "OpenRouter", "base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY",
        "check_path": "/key", "keys_url": "https://openrouter.ai/keys", "key_prefix": "sk-or-",
        "vision": "anthropic/claude-sonnet-5.5", "text": "anthropic/claude-haiku-5.5", "max_out": 32000,
        "vision_choices": ["anthropic/claude-sonnet-5.5", "anthropic/claude-opus-5.5", "google/gemini-3.8-flash",
                           "openai/gpt-5.6-terra", "qwen/qwen3.8-max-0902"],
    },
}
KEYS = {pid: os.getenv(p["key_env"], "") for pid, p in PROVIDERS.items()}
PROVIDER = os.getenv("DD_PROVIDER") or next((pid for pid in PROVIDERS if KEYS[pid]), "anthropic")


def provider() -> dict:
    """The active provider's settings, with its key and the (env-overridable) default models."""
    p = dict(PROVIDERS[PROVIDER], id=PROVIDER, key=KEYS[PROVIDER])
    p["vision"] = os.getenv("DD_VISION_MODEL") or p["vision"]
    p["text"] = os.getenv("DD_TEXT_MODEL") or p["text"]
    if p["vision"] not in p["vision_choices"]:
        p["vision_choices"] = [p["vision"]] + p["vision_choices"]
    return p


# Measured count accuracy (mean absolute error per plan, 15 CubiCasa5K test plans,
# training/eval_counts.py). The reconciler may not move a count away from the more accurate source.
COUNT_MAE = {
    "detector": {"doors": 0.93, "windows": 1.6, "toilets": 0.47, "sinks": 0.4, "rooms": 1.33},
    "claude-opus-5-5": None,  # not measured yet: run training/eval_counts.py and fill in
    "anthropic/claude-sonnet-5.5": {"doors": 1.4, "windows": 3.2, "toilets": 0.47, "sinks": 0.27, "rooms": 1.2},
    "qwen/qwen3.8-27b": {"doors": 2.8, "windows": 3.6, "toilets": 0.47, "sinks": 0.8, "rooms": 2.53},
}

DETECTOR_WEIGHTS = Path(os.getenv("DD_DETECTOR_WEIGHTS", ROOT / "models" / "floorplan_yolo.pt"))
KB_DIR = ROOT / "app" / "kb"
SAMPLES_DIR = ROOT / "samples"
RUNS_DIR = HOME / "runs_app"
RUNS_DIR.mkdir(exist_ok=True)
