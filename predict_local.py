import os, sys

# Must be set BEFORE importing transformers / huggingface_hub
os.environ["HF_HUB_OFFLINE"] = "1"

from transformers import pipeline

LOCAL_DIR = os.path.join("models", "distilbert-sst2")
clf = pipeline("text-classification", model=LOCAL_DIR, device="cpu")

textes = sys.argv[1:] or ["This lab works offline!"]
for t, r in zip(textes, clf(textes)):
    print(f"{r['label']:>8}  {r['score']:.3f}  |  {t}")
