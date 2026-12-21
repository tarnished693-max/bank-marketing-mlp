"""Hugging Face Spaces entry point for the Bank Marketing Term Deposit Predictor.

Loads ``build_demo`` from ``app/demo.py`` using ``importlib`` so it works
cleanly even when deployed as ``app.py`` at the root of a Hugging Face Space
(avoiding any Python module-name collision with the ``app/`` directory).
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not (ROOT / "app" / "demo.py").exists():
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("bank_marketing_demo", ROOT / "app" / "demo.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

from src.predict import Predictor  # noqa: E402

demo = _mod.build_demo(Predictor())

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
    )
