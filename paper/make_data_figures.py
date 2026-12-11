"""Data-pipeline flow diagram, bit-plane split visualisation and MSB-experiment chart.

    <CapstoneCNN venv python> make_data_figures.py [--project <repo root>]

-> figures/data_pipeline.png, figures/bitplane_split.png, figures/msb_experiments.png
The bit-plane figure reads a real test leaf from data/bgrand_cache; the MSB chart reads
models/*_results.json, so every number comes from the saved runs.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

ap = argparse.ArgumentParser()
ap.add_argument("--project", default=str(Path(__file__).resolve().parents[1]))
ap.add_argument("--out", default=None, help="folder for the PNGs (default: ./figures)")
ap.add_argument("--leaf-class", default="Guava___diseased")
ap.add_argument("--leaf-index", type=int, default=3, help="n-th test image of that class")
ap.add_argument("--add-run", action="append", default=[], metavar="LABEL=results.json",
                help="extra bar in panel (a) of msb_experiments.png, e.g. the Colab notebook's "
                     "results.json: --add-run \"top 1 MSB (3 planes)=run_fast_bits7_s16/results.json\"")
a = ap.parse_args()
PROJ = Path(a.project)
OUT = Path(a.out) if a.out else Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif"})

INK, INK2 = "#191919", "#666666"
BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1 and 2

# same box styles as make_diagrams.py
STY = {"io": ("#eeeeee", "#555555"), "prep": ("#e3e9f7", "#2a4a9a"),
       "mod": ("#fdf0e2", "#b05a00"), "train": ("#e2f3e6", "#2a7a3a"),
       "eval": ("#f3e6f3", "#7a2a7a")}


U = 0.45          # inches per data unit, both axes
LINE = 0.31       # one text line in data units at FS
FS = 7.4


def box(ax, x, yt, w, text, kind, fs=FS):
    """Top-anchored box sized to its text; first line bold. Returns (x, y_center, w, h)."""
    head, *rest = text.split("\n")
    h = 0.32 + LINE * (1 + len(rest))
    fc, ec = STY[kind]
    ax.add_patch(FancyBboxPatch((x - w / 2, yt - h), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.0))
    ax.text(x, yt - 0.16 - LINE / 2, head, ha="center", va="center", fontsize=fs + 0.4, weight="bold")
    for i, line in enumerate(rest):
        ax.text(x, yt - 0.16 - LINE * (i + 1.5), line, ha="center", va="center", fontsize=fs)
    return (x, yt - h / 2, w, h)


def arrow(ax, p, q):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", lw=1.0, color=INK,
                                                    shrinkA=0, shrinkB=0))


def bot(b): return (b[0], b[1] - b[3] / 2)
def top(b): return (b[0], b[1] + b[3] / 2)


# ====================================================================== 1. data pipeline
fig = plt.figure()
ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
XW = 8.0                                     # x range is +-XW
W, GAP = 11.2, 0.42
y = 0.0
main = [
    ("1  Source: LeafData (Mendeley)\n12 species in nested folders  species / {healthy, diseased}\n"
     "Bael has diseased leaves only, Basil healthy only  ->  22 classes, 4,502 JPEGs, 6000x4000 px", "io"),
    ("2  Flatten labels\n'Mango (P0)/diseased'  ->  Mango___diseased\n"
     "(ImageFolder would merge healthy and diseased into one species class; 'Gauva' -> Guava)", "prep"),
    ("3  Resize cache (built once)\nshort side 320 px, Lanczos, JPEG quality 92, libjpeg draft decode\n"
     "6.81 GB -> 98 MB on disk, 141 ms -> 1.3 ms per image   (data/leafdata_320)", "prep"),
    ("4  Stratified split per class (seed 42)\n70 / 15 / 15 inside every class, one split shared by all models\n"
     "train 3,148     val 677     test 677", "prep"),
    ("5  224x224 arrays + leaf masks   (data/bgrand_cache/*.npy)\n"
     "candidates: GrabCut, SAM point prompt, SAM point + box prompt\n"
     "drop masks covering <2% or >90% of the frame, keep the smallest one", "prep"),
]
prev = None
for t, k in main:
    b = box(ax, 0, y, W, t, k)
    if prev: arrow(ax, bot(prev), top(b))
    prev, y = b, y - b[3] - GAP
mask = prev

# three branches
XL, XM, XR, BW, FSB = -5.35, 0.0, 5.35, 5.2, 6.6
yh = y - 0.15
for x, t, k in [(XL, "TRAIN  (3,148 leaves)", "train"), (XM, "VALIDATION  (677)", "eval"),
                (XR, "TEST  (677)", "eval")]:
    arrow(ax, (x * 0.6, bot(mask)[1]), (x, yh + 0.2))
    ax.text(x, yh, t, ha="center", va="center", fontsize=8.5, weight="bold", color=STY[k][1])
yb = yh - 0.4

col = {}
for x, items in [
    (XL, [("6  Sampler\nplain shuffle (one pass), or\nclass-balanced, with replacement:\n"
           r"$P(i) \propto 1/n_{c(i)}^{\,p}$,  $p = 1$ or $0.5$;  2N draws per epoch", "train"),
          ("7  Two backgrounds per leaf\nleaf cut out with its SAM mask\nview A: original, or random bg (p = 0.7)\n"
           "view B: random bg, or flat backdrop (p = 0.25)\n"
           "bg: solid, gradient, noise, speckle + patches", "train"),
          ("8  Shared augmentation\none draw applied to both views:\nRandomResizedCrop 0.8-1.0, H/V flip,\n"
           "rotate up to 15°, colour jitter", "train")]),
    (XM, [("Two fixed views per leaf\nclean image + same leaf on a\nseeded random background", "eval"),
          ("Checkpoint selection\nbest epoch on mean of\nval clean and val random-bg\n"
           "30 epochs, OneCycle, no early stop\ntest set never used here", "eval")]),
    (XR, [("Background conditions\nfrozen model, evaluated once:\noriginal lab backdrop\nflat dark backdrop (seen style)\n"
           "geometric patterns (unseen)\nreal-photo backgrounds (unseen)\n"
           "backdrop crop only, no leaf (~chance)", "eval")]),
]:
    yy, p = yb, None
    for t, k in items:
        b = box(ax, x, yy, BW, t, k, fs=FSB)
        if p: arrow(ax, bot(p), top(b))
        p, yy = b, yy - b[3] - GAP
    col[x] = p
ylow = min(bot(b)[1] for b in col.values())

bp = box(ax, 0, ylow - 0.75, W,
         "9  Bit-plane split (on GPU: uint8 in, no normalisation)\n"
         r"$b_{c,k}(x,y) = \lfloor v_c(x,y)/2^k \rfloor\ \mathrm{mod}\ 2$,   keep the MSBs $k = 7, 6, 5, 4$ of each channel"
         "\n3 channels x 4 bits = 12 binary planes   (all 8 bits = 24 planes in the baseline)", "mod")
for x, b in col.items():
    arrow(ax, bot(b), (x * 0.45, top(bp)[1]))
mdl = box(ax, 0, bot(bp)[1] - GAP, W,
          "10  Bit-plane ViT-Mamba\npatch embedding 12 -> 768 (RGB-folded init), 16 px patches at stride 8\n"
          "ViT-B/16 blocks interleaved with bidirectional Mamba blocks, 4 register tokens", "mod")
arrow(ax, bot(bp), top(mdl))
yl = bot(mdl)[1] - GAP - 0.1
loss = box(ax, -2.95, yl, 5.3,
           "Training loss (train only)\n"
           r"$\frac{1}{2}(\mathrm{CE}_A+\mathrm{CE}_B) + \lambda\,\mathrm{KL}_{\mathrm{sym}}(p_A, p_B)$"
           "\npenalises anything the background says", "train")
out = box(ax, 2.95, yl, 5.3,
          "Outputs\n22-class softmax (species + condition)\nCLS features -> RBF-SVM / QSVM", "io")
arrow(ax, (-1.6, bot(mdl)[1]), top(loss))
arrow(ax, (1.6, bot(mdl)[1]), top(out))
yend = bot(loss)[1] - 0.45
ax.text(0, yend, "Steps 1-5 run once and are shared by every model; steps 6-8 run per batch on "
        "training leaves only.", ha="center", va="center", fontsize=7.2, color=INK2, style="italic")
ax.set_xlim(-XW, XW); ax.set_ylim(yend - 0.35, 0.25)
fig.set_size_inches(2 * XW * U, (0.6 - yend) * U)
fig.savefig(OUT / "data_pipeline.png", dpi=300)
plt.close(fig)
print("wrote", OUT / "data_pipeline.png")


# ====================================================================== 2. bit-plane split
cache_dir = PROJ / "data/bgrand_cache"
names = sorted(p.name for p in (PROJ / "data/leafdata_320").iterdir() if p.is_dir())
cls = names.index(a.leaf_class)
labels = np.load(cache_dir / "test_labels.npy")
idx = np.where(labels == cls)[0][a.leaf_index]
img = np.array(np.load(cache_dir / "test_images.npy", mmap_mode="r")[idx])     # 224x224x3 uint8

planes = (img[..., :, None] >> np.arange(8)[None, None, None, :]) & 1          # H,W,C,8


def keep_top(k):
    return (img >> (8 - k)) << (8 - k)


def lsb_only(k=4):
    m = (1 << k) - 1
    x = (img & m).astype(np.float32)
    return np.uint8(x / m * 255)


FW, FH = 7.2, 4.85
fig = plt.figure(figsize=(FW, FH))


def place(x, ytop, w, h):
    """Axes from inch coordinates measured from the top-left corner."""
    return fig.add_axes([x / FW, (FH - ytop - h) / FH, w / FW, h / FH])


def frame(axx, on):
    axx.set_xticks([]); axx.set_yticks([])
    for sp in axx.spines.values():
        sp.set_edgecolor(ORANGE if on else "#bbbbbb"); sp.set_linewidth(1.8 if on else 0.6)


S, G, X0 = 0.6, 0.05, 1.86          # plane cell, gap, left edge of the plane grid
Y0 = 0.62                            # top of the first plane row
gx = lambda j: X0 + j * (S + G)
gy = lambda c: Y0 + c * (S + G)
grid_h = 3 * S + 2 * G

ax0 = place(0.12, Y0 + (grid_h - 1.4) / 2, 1.4, 1.4)
ax0.imshow(img); frame(ax0, False)
ax0.set_title(f"Input leaf (test set)\n{a.leaf_class.replace('___', ', ').replace('_', ' ')}\n224x224, uint8", fontsize=7.5)
for c, name in enumerate("RGB"):
    fig.text((X0 - 0.14) / FW, 1 - (gy(c) + S / 2) / FH, name, ha="center", va="center",
             fontsize=9, weight="bold")
    for j, k in enumerate(range(7, -1, -1)):
        axp = place(gx(j), gy(c), S, S)
        axp.imshow(planes[:, :, c, k], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        if k < 4:                        # grey veil over the dropped planes
            axp.imshow(np.ones((1, 1)), extent=(-0.5, 223.5, 223.5, -0.5), cmap="gray",
                       vmin=0, vmax=1, alpha=0.45)
        frame(axp, k >= 4)
        if c == 0:
            axp.set_title(f"bit {k}" + (" MSB" if k == 7 else " LSB" if k == 0 else ""),
                          fontsize=7, pad=3)
yt = 1 - 0.17 / FH
fig.text((gx(0) + gx(3) + S) / 2 / FW, yt, "kept: top 4 bits (MSBs) -> 12 planes into the model",
         ha="center", va="center", fontsize=8, weight="bold", color=ORANGE)
fig.text((gx(4) + gx(7) + S) / 2 / FW, yt, "dropped: 4 LSBs (read as zero)",
         ha="center", va="center", fontsize=8, weight="bold", color=INK2)

recon = [("all 8 bits (original)", keep_top(8)), ("top 4 bits = model input", keep_top(4)),
         ("top 2 bits", keep_top(2)), ("top 1 bit (MSB only)", keep_top(1)),
         ("4 LSBs only (stretched)", lsb_only(4))]
yr_text = Y0 + grid_h + 0.27
fig.text(0.5, 1 - yr_text / FH,
         r"Image rebuilt from a subset $K$ of the planes:  $\hat v_c = \sum_{k\in K} 2^k\, b_{c,k}$",
         ha="center", va="center", fontsize=8.5)
R, RG = 1.3, (FW - 0.16 - 5 * 1.3) / 4
for i, (t, im) in enumerate(recon):
    axr = place(0.08 + i * (R + RG), yr_text + 0.42, R, R)
    axr.imshow(im); frame(axr, t.startswith("top 4"))
    axr.set_title(t, fontsize=6.8, pad=3)
fig.savefig(OUT / "bitplane_split.png", dpi=300)
plt.close(fig)
print("wrote", OUT / "bitplane_split.png", f"(test index {idx})")


# ====================================================================== 3. MSB experiments
def load(stem):
    return json.loads((PROJ / f"models/{stem}_results.json").read_text())["test_backgrounds"]


p8, p4 = load("bitplane_vit_mamba_robust"), load("bitplane_vit_mamba_robust_p4")
conds = [("original", "clean test\n(lab backdrop)"), ("patterns (unseen)", "unseen\npatterns"),
         ("real photos (unseen)", "unseen real-\nphoto bgs")]

ladder = [("top-4, 16 px patches", "bitplane_vit_mamba_robust_p4"),
          ("+ kernel 24", "bitplane_vit_mamba_robust_p4_k24"),
          ("+ stride 8", "bitplane_vit_mamba_robust_p4_s8"),
          ("stride 8 + balanced x2", "bitplane_vit_mamba_robust_p4_s8_bal_r2"),
          ("  ... balance power 0.5", "bitplane_vit_mamba_robust_p4_s8_bal0.5_r2"),
          ("  ... + dropout 0.1", "bitplane_vit_mamba_robust_p4_s8_bal_r2_do0.1")]
lad = [(n, load(s)) for n, s in ladder]

series = [("all 8 bits (24 planes)", p8), ("top 4 MSBs (12 planes)", p4)]
for spec in a.add_run:                                  # e.g. the Colab notebook's 1-bit run
    label, path = spec.split("=", 1)
    series.append((label.strip() + "*", json.loads(Path(path).read_text())["test_backgrounds"]))
COLORS = [BLUE, ORANGE, "#00b894", "#f2a600", "#6a4ce2"]     # categorical slots 1-5, fixed order

fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [1, 1.25]})
x = np.arange(len(conds)); n_s = len(series); bw = 0.78 / n_s
for i, ((name, res), col) in enumerate(zip(series, COLORS)):
    off = (i - (n_s - 1) / 2) * bw
    vals = [res[k] * 100 for k, _ in conds]
    axa.bar(x + off, vals, bw * 0.94, color=col, label=name, zorder=3)
    for xi, v in zip(x + off, vals):
        axa.text(xi, v + 1.2, f"{v:.1f}", ha="center", fontsize=7 if n_s == 2 else 6, color=INK)
if n_s == 2:                                            # the 8 -> 4 gain; with more bars the values speak
    for xi, (k, _) in zip(x, conds):
        d = (p4[k] - p8[k]) * 100
        axa.text(xi, max(p4[k], p8[k]) * 100 + 9, f"+{d:.1f} pts", ha="center", fontsize=7.5,
                 weight="bold", color=INK)
axa.set_xticks(x, [t for _, t in conds], fontsize=7.5)
axa.set_ylim(0, 128 if n_s == 2 else 136); axa.set_yticks(range(0, 101, 20))
axa.set_ylabel("test accuracy (%)", fontsize=8)
axa.set_title("(a) Same robust ViT-Mamba recipe,\nonly the number of bit planes changes", fontsize=8.5)
axa.legend(fontsize=6.8, frameon=False, loc="upper left", ncol=2, handlelength=1.0,
           columnspacing=0.8, bbox_to_anchor=(-0.02, 1.0))

y = np.arange(len(lad))[::-1]; bh = 0.36
clean = [r["original"] * 100 for _, r in lad]
real = [r["real photos (unseen)"] * 100 for _, r in lad]
axb.barh(y + bh / 2 + 0.01, clean, bh, color="#9c9c9c", label="clean test", zorder=3)
axb.barh(y - bh / 2 - 0.01, real, bh, color=ORANGE, label="real-photo backgrounds", zorder=3)
for yi, c, r in zip(y, clean, real):
    axb.text(c + 0.8, yi + bh / 2, f"{c:.1f}", va="center", fontsize=6.8, color=INK)
    axb.text(r + 0.8, yi - bh / 2, f"{r:.1f}", va="center", fontsize=6.8, color=INK,
             weight="bold" if r == max(real) else None)
axb.set_yticks(y, [n for n, _ in lad], fontsize=7.3)
axb.set_xlim(0, 106); axb.set_xlabel("test accuracy (%)", fontsize=8)
axb.set_title("(b) Later runs, all on the top-4 MSB input\n(one change per step)", fontsize=8.5)
axb.legend(fontsize=6.8, frameon=False, loc="upper center", ncol=2, handlelength=1.0,
           bbox_to_anchor=(0.45, -0.17))
for axx in (axa, axb):
    axx.tick_params(labelsize=7)
    for s in ("top", "right"):
        axx.spines[s].set_visible(False)
    axx.grid(axis="y" if axx is axa else "x", color="#e5e5e5", lw=0.6, zorder=0)
note = ("Test split: 677 leaves. Backgrounds are pasted behind the SAM-masked leaf; "
        "'unseen' kinds never appear in training.")
if a.add_run:
    note += "\n* trained with the Colab notebook (same recipe and split, SAM masks rebuilt, different GPU)."
fig.text(0.01, 0.005, note, fontsize=6.6, color=INK2, va="bottom")
fig.tight_layout(rect=(0, 0.06 if a.add_run else 0.03, 1, 1))
fig.savefig(OUT / "msb_experiments.png", dpi=300)
plt.close(fig)
print("wrote", OUT / "msb_experiments.png")
