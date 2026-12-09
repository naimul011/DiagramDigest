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

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Vision model that reads the drawing, and a cheaper model for text-only agents.
VISION_MODEL = os.getenv("DD_VISION_MODEL", "anthropic/claude-sonnet-5.5")
TEXT_MODEL = os.getenv("DD_TEXT_MODEL", "anthropic/claude-haiku-5.5")
VISION_MODEL_CHOICES = [
    "anthropic/claude-sonnet-5.5",
    "anthropic/claude-opus-5.5",
    "google/gemini-3.8-flash",
    "openai/gpt-5.6-terra",
    "qwen/qwen3.8-max-0902",
]

DETECTOR_WEIGHTS = Path(os.getenv("DD_DETECTOR_WEIGHTS", ROOT / "models" / "floorplan_yolo.pt"))
KB_DIR = ROOT / "app" / "kb"
SAMPLES_DIR = ROOT / "samples"
RUNS_DIR = HOME / "runs_app"
RUNS_DIR.mkdir(exist_ok=True)
