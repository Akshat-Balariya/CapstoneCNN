"""A simple web page for the leaf disease pipeline -- no technical knowledge needed.

    python app.py            # opens http://127.0.0.1:7860 in the browser

Upload a leaf photo, press "Check leaf", read the result. Under the hood this is
predict.LeafPipeline: Bit-Plane ViT features -> 12-qubit quantum kernel SVM.
"""

from __future__ import annotations

import os
from pathlib import Path

import gradio as gr

import prepare_data as pdata
from predict import LeafPipeline, pretty

pipe = LeafPipeline()
SPECIES = sorted({pretty(c)[0] for c in pipe.class_names})

# a few held-out test images (never seen in training) to try with one click
EXAMPLES = [str(p) for p in (
    Path("data/leafdata_320/Mango___diseased/0012_0001.jpg"),
    Path("data/leafdata_320/Guava___healthy/0004_0002.jpg"),
    Path("data/leafdata_320/Lemon___diseased/0021_0024.jpg"),
    Path("data/leafdata_320/Pomegranate___healthy/0009_0001.jpg"),
    Path("data/leafdata_320/Jamun___diseased/0017_0004.jpg"),
    Path("data/leafdata_320/Basil___healthy/0008_0008.jpg"),
) if p.exists()]

INK = "color:#1f2421;"
CARD = (
    '<div style="border-radius:14px;padding:22px 26px;background:{bg};">'
    f'<div style="{INK}font-size:15px;opacity:.75;margin-bottom:4px;">Plant</div>'
    f'<div style="{INK}font-size:30px;font-weight:700;margin-bottom:14px;">{{species}}</div>'
    f'<div style="{INK}font-size:15px;opacity:.75;margin-bottom:4px;">Leaf health</div>'
    '<div style="color:{fg};font-size:30px;font-weight:700;margin-bottom:14px;">{health}</div>'
    f'<div style="{INK}font-size:15px;opacity:.75;margin-bottom:4px;">How sure is it?</div>'
    f'<div style="{INK}font-size:18px;font-weight:600;">{{sure}}</div>'
    f'<div style="{INK}font-size:14px;margin-top:6px;">{{advice}}</div>'
    '</div>'
)


def check_leaf(image):
    if image is None:
        return "<p>Please upload a photo of a leaf first.</p>", None, ""
    r = pipe.predict(image)
    healthy = pdata.is_healthy(r["class"])

    if r["agree"] and r["vit_confidence"] >= 0.8:
        sure = "High - both models agree"
    elif r["agree"]:
        sure = "Medium - both models agree, but with lower confidence"
    else:
        sure = "Low - the two models disagree"

    if not r["agree"]:
        advice = "Try another photo of the leaf, flat and well lit, or ask an expert."
    elif healthy:
        advice = "No signs of disease were found on this leaf."
    else:
        advice = "Signs of disease found. Check nearby leaves and consider asking an agricultural expert."

    card = CARD.format(
        bg="#e6f4ea" if healthy else "#fdecea", fg="#1e7b34" if healthy else "#b3261e",
        species=r["species"], health="Healthy" if healthy else "Diseased", sure=sure, advice=advice)

    others = {" - ".join(pretty(c)): p for c, p in r["vit_top5"]}
    vs, vc = pretty(r["vit_class"])
    details = (
        f"**Final answer (quantum kernel SVM):** {r['species']} - {r['condition']}, "
        f"won {r['qsvm_votes']} of {r['qsvm_max_votes']} one-vs-one contests  \n"
        f"**Second opinion (Bit-Plane ViT head):** {vs} - {vc}, {r['vit_confidence']*100:.1f}%  \n"
        f"**Time:** ViT {r['seconds_vit']*1000:.0f} ms, quantum kernel SVM {r['seconds_qsvm']*1000:.0f} ms  \n"
        f"**Pipeline:** photo -> 24 bit planes -> ViT-B/16 -> 768 features -> PCA 12 -> "
        f"{pipe.qubits}-qubit ZZ feature map -> fidelity kernel vs {len(pipe.sv_idx)} support vectors -> SVM"
    )
    return card, others, details


with gr.Blocks(title="Leaf Health Checker") as demo:
    gr.Markdown(
        "# Leaf Health Checker\n"
        "Upload a photo of **one leaf** and press **Check leaf**. The tool tells you which plant it is "
        "and whether the leaf looks healthy or diseased.")
    with gr.Row():
        with gr.Column():
            img = gr.Image(type="pil", label="Leaf photo", sources=["upload", "webcam", "clipboard"], height=360)
            btn = gr.Button("Check leaf", variant="primary", size="lg")
            if EXAMPLES:
                gr.Examples(EXAMPLES, inputs=img, label="No photo? Try one of these")
        with gr.Column():
            result = gr.HTML("<p style='opacity:.6'>The result will appear here.</p>")
            others = gr.Label(num_top_classes=5, label="Other possibilities")
            with gr.Accordion("Technical details", open=False):
                details = gr.Markdown()
    gr.Markdown(
        "**Works for these plants only:** " + ", ".join(SPECIES) + ".  \n"
        "Best results: a single leaf on a plain, dark background, like the example photos. "
        "This is a student research project. It is not a replacement for an expert's diagnosis.")
    btn.click(check_leaf, inputs=img, outputs=[result, others, details])
    img.upload(check_leaf, inputs=img, outputs=[result, others, details])

if __name__ == "__main__":
    demo.launch(inbrowser=not os.environ.get("NO_BROWSER"))
