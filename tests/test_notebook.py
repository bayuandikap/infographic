"""Smoke test: run the notebook's mock-mode cells outside Colab."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def _cell(nb, cell_id: str) -> str:
    for cell in nb.cells:
        if cell.get("id") == cell_id:
            return cell.source
    raise AssertionError(f"notebook cell {cell_id!r} not found")


def test_notebook_mock_run_creates_and_downloads_png(tmp_path):
    nb = nbformat.read(ROOT / "claymaker.ipynb", as_version=4)
    nbformat.validate(nb)

    inputs = _cell(nb, "input")
    assert "TOPIC = \"Siklus Air\"" in inputs
    inputs = inputs.replace("MOCK = False", "MOCK = True").replace(
        "USE_GEMINI = True", "USE_GEMINI = False"
    )
    drive = _cell(nb, "drive-cache")
    generate = _cell(nb, "generate")
    download = _cell(nb, "download")

    harness = f"""
import os
import sys
import types

os.chdir({str(ROOT)!r})
os.environ.pop("GEMINI_API_KEY", None)
os.environ.pop("CLAYMAKER_LAST_PNG", None)

ip = types.ModuleType("IPython")
disp = types.ModuleType("IPython.display")
disp.Image = lambda **kwargs: kwargs
disp.display = lambda *args, **kwargs: None
ip.display = disp
sys.modules["IPython"] = ip
sys.modules["IPython.display"] = disp

google = types.ModuleType("google")
colab = types.ModuleType("google.colab")
files_mod = types.ModuleType("google.colab.files")
files_mod.download = lambda path: print("DOWNLOAD", path)
colab.files = files_mod
google.colab = colab
sys.modules["google"] = google
sys.modules["google.colab"] = colab
sys.modules["google.colab.files"] = files_mod

ns = {{}}
exec(compile({inputs!r}, "notebook-input", "exec"), ns)
exec(compile({drive!r}, "notebook-drive", "exec"), ns)
exec(compile({generate!r}, "notebook-generate", "exec"), ns)
exec(compile({download!r}, "notebook-download", "exec"), ns)

from PIL import Image
png = os.environ["CLAYMAKER_LAST_PNG"]
with Image.open(png) as image:
    print("PNG_SIZE", image.size)
    assert image.size == (1080, 1350)
assert os.path.getsize(png) > 100_000
print("NOTEBOOK_MOCK_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", harness],
        cwd=ROOT,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=150,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert "DOWNLOAD" in proc.stdout
    assert "PNG_SIZE (1080, 1350)" in proc.stdout
    assert "NOTEBOOK_MOCK_OK" in proc.stdout
