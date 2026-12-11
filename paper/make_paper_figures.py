"""Build the figures for the IEEE paper from the CapstoneCNN results.

    python make_paper_figures.py
Reads the repo root (models/, report/, data/), writes ./figures/.
"""
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "leafdata_320"
OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8})

# 1. class distribution ------------------------------------------------------
classes = sorted(p.name for p in DATA.iterdir() if p.is_dir())
counts = [sum(1 for f in (DATA / c).rglob("*") if f.is_file()) for c in classes]
labels = [c.replace("___", " - ").replace("_", " ") for c in classes]
colors = ["#2e8b57" if c.endswith("healthy") else "#c0504d" for c in classes]
fig, ax = plt.subplots(figsize=(3.5, 3.3))
ax.barh(range(len(classes)), counts, color=colors)
ax.set_yticks(range(len(classes)), labels, fontsize=6)
ax.invert_yaxis()
for i, n in enumerate(counts):
    ax.text(n + 3, i, str(n), va="center", fontsize=5.5)
ax.set_xlabel("images")
ax.set_xlim(0, max(counts) * 1.12)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#2e8b57"),
                   plt.Rectangle((0, 0), 1, 1, color="#c0504d")],
          labels=["healthy", "diseased"], fontsize=6, loc="lower right")
ax.set_title(f"LeafData: {sum(counts):,} images, {len(classes)} classes", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "class_distribution.png", dpi=300)
print("counts", dict(zip(classes, counts)), "total", sum(counts))

# 2. sample leaves -----------------------------------------------------------
picks = ["Mango___diseased", "Mango___healthy", "Guava___diseased", "Lemon___healthy",
         "Pomegranate___diseased", "Jamun___healthy"]
fig, axes = plt.subplots(2, 3, figsize=(3.5, 2.5))
for ax, c in zip(axes.flat, picks):
    f = sorted(p for p in (DATA / c).rglob("*") if p.is_file())[5]
    ax.imshow(Image.open(f).convert("RGB"))
    ax.set_title(c.replace("___", " - "), fontsize=6)
    ax.axis("off")
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "samples.jpg", dpi=250, bbox_inches="tight", pad_inches=0.02)

# 3. cropped figures from the evaluation report --------------------------------
cm = Image.open(ROOT / "report/mamba_report/confusion.png")
w, h = cm.size
cm.crop((0, h // 2, w * 2 // 3, h)).save(OUT / "confusion_final.png")       # final model, clean + real photos
gc = Image.open(ROOT / "report/mamba_report/gradcam_examples.png")
w, h = gc.size
gc.crop((0, 0, w, h * 4 // 13)).save(OUT / "gradcam_examples.png")        # mango + guava rows
for name in ["training_curves.png", "roc.png", "umap_2d.png", "cluster_validity.png"]:
    shutil.copy(ROOT / "report/mamba_report" / name, OUT / name)
print("figures ->", OUT)
