# PyInstaller spec: pyinstaller DiagramDigest.spec  ->  dist/DiagramDigest(.exe)
from PyInstaller.utils.hooks import collect_submodules

datas = [
    ("web", "web"),
    ("samples", "samples"),
    ("app/kb/materials.json", "app/kb"),
    ("app/kb/knowledge.md", "app/kb"),
    ("models/floorplan_yolo.onnx", "models"),
]
hidden = collect_submodules("uvicorn") + ["app.server", "app.agents", "rank_bm25", "json_repair", "fitz", "pymupdf", "anthropic"]
excludes = ["torch", "torchvision", "ultralytics", "cv2", "matplotlib", "scipy", "pandas", "tensorflow",
            "IPython", "jupyter", "notebook", "polars", "sympy", "triton", "lxml", "tkinter"]

a = Analysis(["desktop_main.py"], pathex=["."], datas=datas, hiddenimports=hidden, excludes=excludes)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, a.binaries, a.datas, name="DiagramDigest", console=True, upx=False)
