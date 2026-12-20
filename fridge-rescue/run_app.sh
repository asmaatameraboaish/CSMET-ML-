#!/usr/bin/env bash
# Fridge Rescue - install (first run only) and open the app.
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install -q -r requirements.txt
streamlit run src/app.py
