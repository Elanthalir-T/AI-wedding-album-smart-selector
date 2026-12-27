"""VS Code-la indha file-ah open panni Run button (▶) press pannunga."""
import os
import subprocess
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

if not PYTHON.exists():
    print("First time setup, konjam wait pannunga...")
    venv.create(ROOT / ".venv", with_pip=True)

subprocess.check_call([str(PYTHON), "-m", "pip", "install", "-q", "-r", "requirements.txt"], cwd=ROOT)
subprocess.call([str(PYTHON), "-m", "streamlit", "run", "app.py"], cwd=ROOT)
