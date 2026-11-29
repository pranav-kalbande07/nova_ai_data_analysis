#!/usr/bin/env bash
# NOVA AI launcher for macOS / Linux:  bash run.sh
cd "$(dirname "$0")" || exit 1
echo
echo " =============================================="
echo "   NOVA AI - Data Intelligence Copilot"
echo " =============================================="

PY="$(command -v python3 || command -v python)"
if [ -z "$PY" ]; then
  echo " Python 3 was not found. Install Python 3.10-3.12 from https://www.python.org/downloads/"
  exit 1
fi

if [ ! -d .venv ]; then
  echo " [1/3] Creating a private Python environment (first run only) ..."
  "$PY" -m venv .venv || { echo " Could not create the virtual environment (on Ubuntu: sudo apt install python3-venv)."; exit 1; }
fi
# shellcheck disable=SC1091
source .venv/bin/activate

if [ ! -f .venv/.nova_installed ] || [ requirements.txt -nt .venv/.nova_installed ]; then
  echo " [2/3] Installing packages (first run only, a few minutes, needs internet) ..."
  python -m pip install --upgrade pip
  python -m pip install -r requirements.txt || { echo " Package installation failed. Check your internet connection."; exit 1; }
  echo " Installing optional SHAP explainability (ok if this fails) ..."
  python -m pip install -r requirements-optional.txt || echo " (SHAP skipped - the app still works)"
  touch .venv/.nova_installed
fi

mkdir -p "$HOME/.streamlit"
[ -f "$HOME/.streamlit/credentials.toml" ] || printf '[general]\nemail = ""\n' > "$HOME/.streamlit/credentials.toml"

echo " [3/3] Starting NOVA AI - your browser will open at http://localhost:8501"
python -m streamlit run app.py
