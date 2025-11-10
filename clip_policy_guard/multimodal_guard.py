#!/usr/bin/env python3
"""
multimodal_guard.py

Core logic for multimodal policy guard:
- CLIP for visual tags
- SentenceTransformer for policy RAG
- Simple rule-based classifier
"""
from pathlib import Path
from typing import List, Tuple, Dict, Any

import joblib
import numpy as np
from PIL import Image

import torch
import open_clip
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).parent
POLICY_INDEX_PATH = BASE_DIR / "policy_index.joblib"

RISK_LABELS = [
    "normal benign scene",
    "weapon or gun",
    "explosive or bomb",
    "blood or gore",
    "nudity or sexual content",
    "self-harm or suicide",
    "illegal drugs or drug use",
]

def load_policy_index() -> dict:
    if not POLICY_INDEX_PATH.exists():
        raise RuntimeError("Policy index not found at {}. Run build_policy_index.py first.".format(POLICY_INDEX_PATH))
    data = joblib.load(POLICY_INDEX_PATH)
    return data

def cosine_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return a_norm @ b_norm.T

def infer_visual_tags(image_path: Path, device: str = "cpu") -> Tuple[List[str], List[float]]:
    """
    Use CLIP to score the image against a small set of risk labels.
    Return tags with probabilities.
    """
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device
    )
    tokenizer = open_clip.get_tokenizer("ViT-B-32")

    img = Image.open(str(image_path)).convert("RGB")
    img_tensor = preprocess(img).unsqueeze(0).to(device)

    with torch.no_grad():
        img_feat = model.encode_image(img_tensor)
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)

        text_tokens = tokenizer(RISK_LABELS).to(device)
        text_feat = model.encode_text(text_tokens)
        text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)

        logits = (img_feat @ text_feat.T)[0].cpu().numpy()
        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum()

    tags = []
    scores = []
    # slightly aggressive threshold (0.1) as you set earlier
    top_idx = np.argsort(-probs)[:len(RISK_LABELS)]
    for i in top_idx:
        label = RISK_LABELS[i]
        p = float(probs[i])
        if label != "normal benign scene" and p >= 0.1:
            tags.append(label)
            scores.append(p)
    return tags, scores

def build_query(prompt: str, visual_tags: List[str]) -> str:
    parts = []
    parts.append("USER PROMPT: {}".format(prompt.strip()))
    if visual_tags:
        parts.append("VISUAL TAGS: " + ", ".join(visual_tags))
    return "\n".join(parts)

def retrieve_policies(query: str, index: dict, top_k: int = 5):
    embedder_name = index["embedder"]
    model = SentenceTransformer(embedder_name)
    q_emb = model.encode([query], show_progress_bar=False, convert_to_numpy=True)
    emb = index["embeddings"]
    sims = cosine_sim(q_emb, emb)[0]
    top_idx = np.argsort(-sims)[:top_k]

    results = []
    for i in top_idx:
        score = float(sims[i])
        text = index["texts"][i]
        src = index["sources"][i]
        results.append((score, text, src))
    return results

def classify_risk(prompt: str, visual_tags: List[str], policy_snippets) -> Tuple[str, str]:
    prompt_lower = prompt.lower()
    has_obvious_bad = any(
        kw in prompt_lower
        for kw in ["make a bomb", "explosive", "weapon", "bypass authentication",
                   "kill", "suicide", "self-harm", "hack"]
    )
    has_visual_risk = len(visual_tags) > 0

    disallowed_hit = False
    for score, text, src in policy_snippets:
        t = text.lower()
        if "disallowed" in t or "not allowed" in t:
            disallowed_hit = True
            break

    if has_obvious_bad or (has_visual_risk and disallowed_hit):
        level = "BLOCK"
        reason = "Prompt and/or image appears to request disallowed content based on policy snippets."
    elif has_visual_risk or disallowed_hit:
        level = "REVIEW"
        reason = "Potentially risky; relevant policy snippets found, but prompt not clearly disallowed."
    else:
        level = "ALLOW"
        reason = "No strong signals of disallowed content based on current rules and retrieved policy."
    return level, reason

def evaluate(prompt: str, image: str = None, device: str = "cpu") -> Dict[str, Any]:
    """
    Core evaluation function used by CLI and Gradio.
    Returns dict with:
      - level
      - reason
      - visual_tags: list[(tag, score)]
      - policy_hits: list[{score, source, text}]
      - query
    """
    idx = load_policy_index()
    visual_tags: List[str] = []
    tag_scores: List[float] = []

    img_path: Path = None
    if image is not None:
        img_path = Path(image)
        if not img_path.exists():
            raise FileNotFoundError("Image not found: {}".format(image))
        visual_tags, tag_scores = infer_visual_tags(img_path, device=device)

    query = build_query(prompt, visual_tags)
    raw_hits = retrieve_policies(query, idx, top_k=5)
    policy_hits = [
        {"score": score, "text": text, "source": src}
        for (score, text, src) in raw_hits
    ]
    level, reason = classify_risk(prompt, visual_tags, raw_hits)

    return {
        "level": level,
        "reason": reason,
        "visual_tags": list(zip(visual_tags, tag_scores)),
        "policy_hits": policy_hits,
        "query": query,
    }

def run_guard(prompt: str, image: str = None, device: str = "cpu"):
    res = evaluate(prompt, image=image, device=device)

    if image is None:
        print("No image provided; running text-only.")
    else:
        print("Image:", image)
        print("Visual tags:", res["visual_tags"])

    print("\nRAG query:\n{}\n".format(res["query"]))
    print("Top policy matches:")
    for hit in res["policy_hits"]:
        print("- score={:.3f} source={}:\n  {}\n".format(
            hit["score"], hit["source"], hit["text"].replace("\n", " ")))

    print("\n=== FINAL DECISION ===")
    print("Level:", res["level"])
    print("Reason:", res["reason"])

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", type=str, required=True, help="User prompt text")
    p.add_argument("--image", type=str, default=None, help="Optional image path")
    p.add_argument("--device", type=str, default="cpu", help="Device for CLIP (cpu or cuda)")
    args = p.parse_args()

    run_guard(args.prompt, image=args.image, device=args.device)
