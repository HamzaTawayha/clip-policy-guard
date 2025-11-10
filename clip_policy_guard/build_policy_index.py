#!/usr/bin/env python3
"""
build_policy_index.py

Embed policy documents and save a small index for RAG-style retrieval.
"""
from pathlib import Path
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer

POLICY_DIR = Path(__file__).parent / "policies"
OUT_PATH = Path(__file__).parent / "policy_index.joblib"
EMBEDDER_NAME = "all-mpnet-base-v2"

def load_policy_chunks():
    texts = []
    sources = []
    for md_path in POLICY_DIR.glob("*.md"):
        with open(md_path, "r", encoding="utf8") as f:
            content = f.read()
        # simple splitting: double newlines -> paragraph chunks
        raw_chunks = [c.strip() for c in content.split("\n\n") if c.strip()]
        for c in raw_chunks:
            texts.append(c)
            sources.append(str(md_path.name))
    return texts, sources

def build_index():
    texts, sources = load_policy_chunks()
    if not texts:
        raise RuntimeError("No policy chunks found in {}".format(POLICY_DIR))

    print("Loaded {} policy chunks from {}".format(len(texts), POLICY_DIR))
    model = SentenceTransformer(EMBEDDER_NAME)
    emb = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    print("Embeddings shape:", emb.shape)

    index = {
        "texts": texts,
        "sources": sources,
        "embeddings": emb,
        "embedder": EMBEDDER_NAME,
    }
    joblib.dump(index, OUT_PATH)
    print("Saved policy index to", OUT_PATH)

if __name__ == "__main__":
    build_index()
