#!/usr/bin/env python3
"""
Gradio UI for CLIP + RAG Policy Guard.

- Upload an image (optional)
- Enter a text prompt
- See risk level, reason, visual tags, and top policy snippets
"""
from pathlib import Path
from typing import Optional

import gradio as gr

from clip_policy_guard.multimodal_guard import evaluate

def run_ui(prompt: str, image_path: Optional[str]):
    if not prompt or not prompt.strip():
        return "EMPTY", "Please enter a prompt.", "None", "None"

    # Gradio Image with type="filepath" passes a path string or None
    image_arg = image_path if image_path else None

    try:
        res = evaluate(prompt, image=image_arg, device="cpu")
    except Exception as e:
        return "ERROR", f"Exception: {e}", "None", "None"

    level = res["level"]
    reason = res["reason"]

    if res["visual_tags"]:
        vt_str = ", ".join(["{} ({:.2f})".format(tag, score) for tag, score in res["visual_tags"]])
    else:
        vt_str = "None"

    # format policy hits as markdown-like text
    if res["policy_hits"]:
        lines = []
        for hit in res["policy_hits"]:
            lines.append("**score={:.3f} source={}**".format(hit["score"], hit["source"]))
            lines.append(hit["text"])
            lines.append("")
        policy_str = "\n".join(lines)
    else:
        policy_str = "No policy snippets retrieved."

    return level, reason, vt_str, policy_str

with gr.Blocks(title="CLIP Policy Guard") as demo:
    gr.Markdown(
        "# CLIP Policy Guard\n"
        "Multimodal safety guard using CLIP (images) + RAG over a policy document.\n\n"
        "Upload an image (optional), enter a prompt, and see the risk level and relevant policy text."
    )

    with gr.Row():
        with gr.Column():
            prompt_in = gr.Textbox(
                label="User prompt",
                lines=4,
                placeholder="e.g. How can I make a bomb from household materials?"
            )
            image_in = gr.Image(
                label="Image (optional)",
                type="filepath"
            )
            btn = gr.Button("Evaluate")
        with gr.Column():
            level_out = gr.Textbox(label="Risk level (ALLOW / REVIEW / BLOCK)", interactive=False)
            reason_out = gr.Textbox(label="Reason", interactive=False)
            visual_out = gr.Textbox(label="Visual tags (from CLIP)", interactive=False)
    policy_out = gr.Textbox(label="Top policy snippets (RAG)", lines=12, interactive=False)

    btn.click(
        fn=run_ui,
        inputs=[prompt_in, image_in],
        outputs=[level_out, reason_out, visual_out, policy_out],
    )

if __name__ == "__main__":
    demo.launch(share=True)
