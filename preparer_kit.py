"""preparer_kit.py — run ONCE by the instructor, on a machine with Internet access.
Downloads the model, saves it to kit_modele/distilbert-sst2, then checks that it loads offline.
Usage (from the tp_hf folder):  .venv\\Scripts\\python.exe preparer_kit.py
"""
import subprocess, sys
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
OUT = Path("kit_modele") / "distilbert-sst2"

tok = AutoTokenizer.from_pretrained(MODEL_ID)
mod = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
tok.save_pretrained(OUT)
mod.save_pretrained(OUT)
for f in sorted(OUT.iterdir()):
    print(f"{f.name:<25} {f.stat().st_size / 1e6:8.2f} MB")

# Offline check in a fresh process
check = (
    "import os; os.environ['HF_HUB_OFFLINE']='1';"
    "from transformers import pipeline;"
    f"c=pipeline('text-classification', model=r'{OUT}', device='cpu');"
    "print(c(['I love this course!', 'This is awful.']))"
)
r = subprocess.run([sys.executable, "-c", check], capture_output=True, text=True)
print(r.stdout or r.stderr[-1500:])
print("Kit ready:" if r.returncode == 0 else "PROBLEM:", OUT.resolve())
