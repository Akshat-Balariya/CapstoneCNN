"""PNG versions of the two TikZ diagrams (for the Google Doc).

    python make_diagrams.py   ->  figures/flow_diagram.png, figures/mamba_block.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif"})

STY = {"io": ("#eeeeee", "#555555"), "vit": ("#e3e9f7", "#2a4a9a"),
       "mod": ("#fdf0e2", "#b05a00"), "mamba": ("#f8c48a", "#b05a00"),
       "head": ("#e2f3e6", "#2a7a3a"), "blk": ("#e3e9f7", "#2a4a9a"),
       "scan": ("#f8d2a8", "#b05a00")}


def box(ax, x, y, w, h, text, kind, fs=8, lw=1.0):
    fc, ec = STY[kind]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=lw * (2 if kind == "mamba" else 1)))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs)
    return (x, y, w, h)


def arrow(ax, p, q):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", lw=1.1, color="black",
                                                    shrinkA=0, shrinkB=0))


def down(ax, a, b):
    arrow(ax, (a[0], a[1] - a[3] / 2), (b[0], b[1] + b[3] / 2))


# ------------------------------------------------------------------ flow diagram
fig, ax = plt.subplots(figsize=(7.2, 9.6))
ax.set_xlim(-3.3, 11.6); ax.set_ylim(-19.6, 0.8); ax.axis("off")
W, H, G = 6.0, 0.78, 1.05
ax.text(0, 0.3, "(a) Original ViT-B/16", ha="center", fontsize=10, weight="bold")
left = [("RGB leaf image 224×224×3", "io", H), ("Normalise (ImageNet mean / std)", "io", H),
        ("Patch embedding: Conv2d 3→768\nkernel 16, stride 16", "vit", 1.0),
        ("14×14 = 196 patch tokens\n+ [CLS] token + position embedding", "vit", 1.0),
        ("Transformer encoder block ×12\nX ← X + MHSA(LN(X))\nX ← X + MLP(LN(X))", "vit", 1.6),
        ("LayerNorm → [CLS] token (768-d)", "io", H), ("Linear head 768→22 → softmax", "head", H)]
y, prev = -0.6, None
for t, k, h in left:
    y -= h / 2
    b = box(ax, 0, y, W, h, t, k)
    if prev: down(ax, prev, b)
    prev, y = b, y - h / 2 - 0.32

ax.text(7.4, 0.3, "(b) Modified: bit-plane ViT-Mamba", ha="center", fontsize=10, weight="bold")
right = [("RGB leaf image 224×224×3 (uint8)", "io", H),
         ("Bit-plane split, top 4 bits per channel\n" r"$b_{c,k}=\lfloor v_c/2^k\rfloor$ mod 2  ⇒  12 binary planes", "mod", 1.0),
         ("Patch embedding: Conv2d 12→768\nkernel 16, stride 8, RGB-folded init", "mod", 1.0),
         ("27×27 = 729 patch tokens + [CLS]\n+ position embedding (bicubic 14²→27²)", "mod", 1.0),
         ("+ 4 register tokens; dropout 0.1", "mod", H),
         ("ViT encoder blocks 1–9 (pretrained)", "vit", H), ("BiMamba-2 block #1", "mamba", H),
         ("ViT encoder block 10", "vit", H), ("BiMamba-2 block #2", "mamba", H),
         ("ViT encoder block 11", "vit", H), ("BiMamba-2 block #3", "mamba", H),
         ("ViT encoder block 12", "vit", H), ("BiMamba-2 block #4", "mamba", H),
         ("LayerNorm → [CLS] feature f ∈ ℝ⁷⁶⁸", "io", H)]
y, prev, boxes = -0.6, None, []
for t, k, h in right:
    y -= h / 2
    b = box(ax, 7.4, y, W, h, t, k, fs=7.6)
    if prev: down(ax, prev, b)
    boxes.append(b); prev, y = b, y - h / 2 - 0.32
hy = y - 0.55
ha = box(ax, 5.85, hy, 2.9, 1.0, "Dropout + Linear\n768→22, softmax", "head", fs=7.6)
hb = box(ax, 8.95, hy, 2.9, 1.0, "Standardise, PCA-12\n→ RBF-SVM / QSVM", "head", fs=7.6)
last = boxes[-1]
for h_ in (ha, hb):
    ax.plot([last[0], last[0], h_[0]], [last[1] - last[3] / 2, last[1] - last[3] / 2 - 0.25,
                                         last[1] - last[3] / 2 - 0.25], color="black", lw=1.1)
    arrow(ax, (h_[0], last[1] - last[3] / 2 - 0.25), (h_[0], h_[1] + h_[3] / 2))
top, bot = boxes[5][1] + H / 2, boxes[12][1] - H / 2
ax.plot([10.5, 10.65, 10.65, 10.5], [top, top, bot, bot], color="black", lw=1.1)
ax.text(10.75, (top + bot) / 2, "16-block\nhybrid\nencoder", fontsize=7.5, va="center")
for i, (k, lab) in enumerate([("vit", "pretrained ViT"), ("mod", "modified input / tokens"),
                              ("mamba", "inserted Mamba block (new)"), ("head", "classifier")]):
    box(ax, -2.2, -13.6 - i * 0.65, 0.9, 0.42, "", k)
    ax.text(-1.6, -13.6 - i * 0.65, lab, va="center", fontsize=8)
fig.savefig(OUT / "flow_diagram.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ Mamba block
fig, ax = plt.subplots(figsize=(7.2, 6.6))
ax.set_xlim(-6.4, 6.4); ax.set_ylim(-12.0, 0.6); ax.axis("off")
WW, BW = 7.6, 4.6
b0 = box(ax, 0, 0, WW, 0.7, r"Input tokens $U\in\mathbb{R}^{L\times768}$", "io")
b1 = box(ax, 0, -0.95, WW, 0.6, "LayerNorm", "blk")
b2 = box(ax, 0, -2.0, WW, 0.95, "Linear in_proj: 768→3224\n" r"split → $Z$ (1536), $XBC$ (1664), $\tilde\Delta$ (24 heads)", "blk")
ax.text(-5.0, -3.0, "forward scan", ha="left", fontsize=8, weight="bold")
ax.text(5.0, -3.0, "backward scan", ha="right", fontsize=8, weight="bold")
fw = [("Depthwise Conv1d (k=4) + SiLU", "blk", 0.6),
      (r"split $X,B,C$;  $\Delta=\mathrm{softplus}(\tilde\Delta+b_\Delta)$", "blk", 0.6),
      ("SSD selective scan (Mamba-2)\n" r"$h_t=e^{-\Delta_t a}h_{t-1}+\Delta_t x_t B_t^\top$", "scan", 0.95),
      (r"$y_t=h_tC_t+D\,x_t$", "blk", 0.6)]
bw = [("Flip → Conv1d (k=4) + SiLU", "blk", 0.6),
      (r"split $X,B,C$;  $\Delta=\mathrm{softplus}(\tilde\Delta+b'_\Delta)$", "blk", 0.6),
      ("SSD selective scan (Mamba-2)\n" r"$h_t=e^{-\Delta_t a'}h_{t-1}+\Delta_t x_t B_t^\top$", "scan", 0.95),
      (r"$y_t=h_tC_t+D'x_t$, flip back", "blk", 0.6)]
ys = [-3.6, -4.55, -5.65, -6.75]
F = [box(ax, -2.75, yy, BW, h, t, k, fs=7.5) for (t, k, h), yy in zip(fw, ys)]
B = [box(ax, 2.75, yy, BW, h, t, k, fs=7.5) for (t, k, h), yy in zip(bw, ys)]
down(ax, b0, b1); down(ax, b1, b2)
for col in (F, B):
    ax.plot([0, 0, col[0][0]], [-2.475, -2.75, -2.75], color="black", lw=1.1)
    arrow(ax, (col[0][0], -2.75), (col[0][0], col[0][1] + 0.3))
    for a_, b_ in zip(col, col[1:]):
        down(ax, a_, b_)
ax.add_patch(plt.Circle((0, -7.75), 0.25, fc="white", ec="black")); ax.text(0, -7.75, "+", ha="center", va="center")
for col, sx in ((F, -0.25), (B, 0.25)):
    ax.plot([col[-1][0], col[-1][0]], [col[-1][1] - 0.3, -7.75], color="black", lw=1.1)
    arrow(ax, (col[-1][0], -7.75), (sx, -7.75))
n1 = box(ax, 0, -8.7, WW, 0.6, r"Gated RMSNorm: RMSNorm$(Y\odot\mathrm{SiLU}(Z))$", "blk")
o1 = box(ax, 0, -9.65, WW, 0.6, "Linear out_proj 1536→768 (zero-init) + Dropout", "blk")
arrow(ax, (0, -8.0), (0, -8.4)); down(ax, n1, o1)
ax.add_patch(plt.Circle((0, -10.6), 0.25, fc="white", ec="black")); ax.text(0, -10.6, "+", ha="center", va="center")
arrow(ax, (0, -9.95), (0, -10.35))
out = box(ax, 0, -11.5, WW, 0.7, r"Output tokens $\in\mathbb{R}^{L\times768}$", "io")
arrow(ax, (0, -10.85), (0, -11.15))
ax.plot([-3.8, -5.9, -5.9], [-2.0, -2.0, -8.7], color="black", lw=1.1)
arrow(ax, (-5.9, -8.7), (-3.8, -8.7)); ax.text(-6.05, -5.3, "Z", fontsize=9, ha="right")
ax.plot([3.8, 5.9, 5.9], [0, 0, -10.6], color="black", lw=1.1)
arrow(ax, (5.9, -10.6), (0.25, -10.6)); ax.text(6.0, -5.3, "residual", fontsize=8, rotation=90, va="center")
fig.savefig(OUT / "mamba_block.png", dpi=220, bbox_inches="tight")
print("diagrams ->", OUT)
