# CLIP-Policy-Guard

Multimodal safety filter combining **CLIP** (images) and **RAG** (text) to classify user inputs as:
- `ALLOW`
- `REVIEW`
- `BLOCK`

The system checks both text prompts and uploaded images against policy snippets using OpenCLIP and SBERT-based retrieval.

---

## Features
- 🔍 RAG over a toy policy file (`policies/policy.md`)
- 🖼 CLIP tagging for image risk categories (weapons, nudity, self-harm, etc.)
- ⚖️ Rule-based decision logic for transparency
- 🌐 Gradio web UI for testing (prompt + image)

---

## Setup

```bash
git clone git@github.com:HamzaTawayha/clip-policy-guard.git
cd clip-policy-guard
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install --no-cache-dir sentence-transformers open-clip-torch gradio joblib pillow numpy
