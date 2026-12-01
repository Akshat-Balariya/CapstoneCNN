"""Research inference page: run every trained model on any leaf image, side by side.

    python inference_app.py              # http://127.0.0.1:7861
    python inference_app.py --share      # temporary public link (Gradio tunnel)

Images can be uploaded / pasted / taken with the webcam, drawn at random from the
held-out test split (true label shown, never seen in training), or drawn at
random from any folder (true label read from the folder name when it matches a
class such as "Mango___diseased"). For each selected model it shows the
prediction, confidence, healthy/diseased call and a heatmap (Grad-CAM, attention rollout or Chefer et al.).

Background removal (leaf_segment.py) can be switched on before the models see the
image: GrabCut or SAM finds the leaf, the rest is painted the LeafData backdrop
colour, optionally re-centred. report/masked_inference_test.py measures what this
does to each model on the test split; the numbers are shown on the page.

app.py is the simple one-model page for non-technical users; this one is for
comparing models on new images (phone photos, web images, other datasets).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image

import model_zoo as Z
from leaf_segment import apply_mask, leaf_mask

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
BY_LOWER = {c.lower(): i for i, c in enumerate(Z.class_names)}
DEFAULT = [n for n in ["CNN", "CvT-13", "CvT-13 bg-rand", "ViT-B/16", "Bit-plane ViT", "ViT-Mamba",
                       "ViT-Mamba robust", "ViT-Mamba + QSVM", "ViT-Mamba robust + QSVM"]
           if n in Z.NETWORKS or n in Z.QSVMS]
BG_MODES = {"Keep original": None, "Remove background": "replace",
            "Remove background + centre on leaf": "centre"}
SEGMENTERS = {"GrabCut (fast, plain backdrops)": "grabcut",
              "SAM (real photos; ~375 MB download on first use)": "sam"}
HEATMAPS = {"Grad-CAM": "gradcam", "Attention rollout": "rollout", "Chefer et al.": "chefer", "Off": None}
MEASURED = Z.ROOT / "report" / "figures_eval" / "masked_inference.json"


def measured_table():
    if not MEASURED.exists():
        return "Not measured yet: run `python report/masked_inference_test.py`."
    r = json.loads(MEASURED.read_text(encoding="utf-8"))["class_acc"]
    conds = list(next(iter(r.values())))
    lines = ["| model | " + " | ".join(conds) + " |", "|---" * (len(conds) + 1) + "|"]
    for name, accs in r.items():
        lines.append(f"| {name} | " + " | ".join(f"{accs[c]*100:.1f}%" for c in conds) + " |")
    return ("22-class accuracy on the 677 held-out test images, per background setting:\n\n"
            + "\n".join(lines))


def prepare(img, bg, seg):
    """-> (image the models see, preview with the leaf outline, seconds spent segmenting)."""
    mode = BG_MODES[bg]
    if mode is None:
        return img, None, 0.0
    t = time.time()
    rgb = np.asarray(img)
    mask = leaf_mask(rgb, SEGMENTERS[seg])
    clean = Image.fromarray(apply_mask(rgb, mask, mode))
    outline = rgb.copy()
    cont, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(outline, cont, -1, (255, 255, 0), max(2, rgb.shape[1] // 150))
    preview = np.concatenate([np.asarray(Image.fromarray(outline).resize((224, 224))),
                              np.asarray(clean.resize((224, 224)))], 1)
    return clean, preview, time.time() - t


def analyse(img, truth, models, show_cam, bg, seg):
    empty = (pd.DataFrame(), [], None)
    if img is None:
        return *empty, "Upload an image or pick a random one first."
    if not models:
        return *empty, "Select at least one model."
    img = img.convert("RGB")
    try:
        img, preview, seg_secs = prepare(img, bg, seg)
    except Exception as e:                     # e.g. SAM download blocked: say so, don't crash
        return *empty, f"Background removal failed: {e}"
    img224 = np.asarray(img.resize((224, 224)))
    nets_needed = [m for m in models if m in Z.NETWORKS] + [Z.QSVMS[m][0] for m in models if m in Z.QSVMS]
    method = HEATMAPS[show_cam] or "gradcam"
    results = {}
    for name in dict.fromkeys(nets_needed):
        t = time.time()
        probs, feat, cam = Z.run_network(name, img, method)
        results[name] = (probs, feat, cam, time.time() - t)

    rows, gallery = [], []
    for name in models:
        if name in Z.NETWORKS:
            probs, _, cam, secs = results[name]
            top = np.argsort(probs)[::-1][:3]
            cls, conf = int(top[0]), f"{probs[top[0]]*100:.1f}%"
            runner_up = ", ".join(f"{Z.SHORT[c]} {probs[c]*100:.1f}%" for c in top[1:])
            p_dis = float(probs[~Z.HEALTHY].sum())
            health = f"{'diseased' if p_dis >= 0.5 else 'healthy'} ({max(p_dis, 1 - p_dis)*100:.0f}%)"
        else:
            _, feat, cam, secs = results[Z.QSVMS[name][0]]
            t = time.time()
            pred, scores, _ = Z.qsvm(name).predict(feat)
            secs += time.time() - t
            cls, s = int(pred[0]), scores[0]
            top = np.argsort(s)[::-1][:3]
            # sklearn's ovr score = one-vs-one votes won (of N-1) + a small tie-break term
            conf = f"{s[cls]:.1f}/{Z.N - 1} votes"
            runner_up = ", ".join(f"{Z.SHORT[c]} {s[c]:.1f}" for c in top if c != cls)
            health = "healthy" if Z.HEALTHY[cls] else "diseased"
        same_species = Z.SHORT[cls].split(" - ")[0] == Z.SHORT[truth].split(" - ")[0] if truth is not None else False
        verdict = "" if truth is None else ("✓" if cls == truth else
                                            "✗ (species right)" if same_species else "✗")
        rows.append({"model": name, "prediction": Z.SHORT[cls], "confidence": conf, "health": health,
                     "correct": verdict, "runners-up": runner_up, "ms": int(secs * 1000)})
        if HEATMAPS[show_cam] and name in Z.NETWORKS:
            fallback = "" if Z.explains(name, method) else " (Grad-CAM: method needs a ViT)"
            gallery.append((Z.overlay(img224, cam), f"{name}: {Z.SHORT[cls]}{fallback}"))

    note = []
    if truth is not None:
        n_ok = sum(r["correct"] == "✓" for r in rows)
        note.append(f"**True label:** {Z.SHORT[truth]} — {n_ok}/{len(rows)} models correct")
    if preview is not None:
        note.append(f"Background removed with {SEGMENTERS[seg]} in {seg_secs*1000:.0f} ms "
                    "(left: leaf outline, right: what the models see).")
    low = [r["model"] for r in rows if r["confidence"].endswith("%") and float(r["confidence"][:-1]) < 50]
    if low:
        note.append("⚠ Low confidence (< 50%) from: " + ", ".join(low) + ". The image may be outside "
                    "what the models were trained on (one leaf, dark backdrop, 12 species).")
    return pd.DataFrame(rows), gallery, preview, "\n\n".join(note)


def label_from_path(path: Path):
    for part in (path.parent.name, path.parent.parent.name):
        if part.lower() in BY_LOWER:
            return BY_LOWER[part.lower()]
    return None


def random_test(models, show_cam, bg, seg):
    i = random.choice(Z.TEST_IDX)
    path, y = Z.samples[i]
    img = Image.open(path).convert("RGB")
    return (img, y, f"{Path(path).parent.name}/{Path(path).name} (held-out test split)",
            *analyse(img, y, models, show_cam, bg, seg))


def random_folder(folder, models, show_cam, bg, seg):
    folder = Path(folder.strip().strip('"')) if folder else None
    if not folder or not folder.is_dir():
        return None, None, "Folder not found.", pd.DataFrame(), [], None, ""
    files = [p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT]
    if not files:
        return None, None, "No images in that folder.", pd.DataFrame(), [], None, ""
    p = random.choice(files)
    img, y = Image.open(p).convert("RGB"), label_from_path(p)
    src = f"{p}  ({len(files)} images in folder" + ("" if y is not None else ", label unknown") + ")"
    return (img, y, src, *analyse(img, y, models, show_cam, bg, seg))


# --------------------------------------------------------------------------- UI
with gr.Blocks(title="Leaf Model Inference") as demo:
    gr.Markdown("# Leaf disease models: inference on any image\n"
                "Upload a photo or draw a random one, then compare every model's prediction and heatmap. "
                f"Trained on LeafData: 12 species, 22 classes. Running on **{Z.DEVICE.type.upper()}**.")
    truth = gr.State(None)
    with gr.Row():
        with gr.Column(scale=2):
            img = gr.Image(type="pil", label="Image", sources=["upload", "clipboard", "webcam"], height=340)
            source = gr.Markdown("")
            with gr.Row():
                run_btn = gr.Button("Analyse", variant="primary")
                test_btn = gr.Button("Random test image")
            folder = gr.Textbox(label="Or a folder to sample from (searched recursively)",
                                placeholder=r"e.g. D:\my_leaf_photos", lines=1, max_lines=1)
            folder_btn = gr.Button("Random image from folder")
        with gr.Column(scale=3):
            models = gr.CheckboxGroup(list(Z.NETWORKS) + list(Z.QSVMS), value=DEFAULT, label="Models")
            with gr.Row():
                bg = gr.Radio(list(BG_MODES), value="Keep original", label="Background")
                seg = gr.Radio(list(SEGMENTERS), value=list(SEGMENTERS)[0], label="Leaf segmenter")
            show_cam = gr.Radio(list(HEATMAPS), value="Grad-CAM", label="Heatmap")
            with gr.Accordion("Measured effect of background removal", open=False):
                gr.Markdown(measured_table())
            note = gr.Markdown("")
            table = gr.Dataframe(label="Predictions", wrap=True)
    preview = gr.Image(label="Background removal: leaf outline | what the models see",
                       interactive=False, height=260)
    gallery = gr.Gallery(label="Heatmap (predicted class)", columns=4, height="auto")
    gr.Markdown("bg-rand = trained with randomised backgrounds (more robust to photos not on the dark "
                "LeafData backdrop). QSVM confidence is one-vs-one votes won out of 21, not a probability. "
                "Grad-CAM uses the input of the last block only. Attention rollout and Chefer et al. follow "
                "the token mixing through every layer back to the input patches (Mamba blocks through their "
                "hidden-attention matrices); they exist for the ViT family only, the CNN and CvT-13 fall back "
                "to Grad-CAM. Measured in report/attribution_compare.py.")

    inputs = [models, show_cam, bg, seg]
    outs = [table, gallery, preview, note]
    run_btn.click(analyse, [img, truth, *inputs], outs)
    # any user change (upload, paste, webcam, clear) drops the known label
    img.input(lambda: (None, "Your image (label unknown)"), None, [truth, source])
    test_btn.click(random_test, inputs, [img, truth, source, *outs])
    folder_btn.click(random_folder, [folder, *inputs], [img, truth, source, *outs])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    demo.queue(default_concurrency_limit=1).launch(server_port=a.port, share=a.share)
