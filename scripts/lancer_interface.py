"""Lance l'interface Streamlit (bouton Exécuter de VS Code) ; installe Streamlit s'il manque.

L'interface s'ouvre sur http://localhost:8501. Ctrl+C dans le terminal pour l'arrêter.
"""
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if importlib.util.find_spec("streamlit") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "streamlit>=1.40"], check=True)
subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
                "--server.headless", "true", "--server.port", "8501"], cwd=ROOT)
