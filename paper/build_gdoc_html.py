"""Build paper_gdoc.html (IEEE-styled, figures embedded) for upload as a Google Doc.

    python build_gdoc_html.py
"""
import base64
import io
from pathlib import Path

from PIL import Image

HERE = Path(__file__).parent
FIG = HERE / "figures"
FONT = "font-family:'Times New Roman',Times,serif;"
P = f'style="{FONT}font-size:10pt;text-align:justify;margin:0 0 6pt 0;"'


def img(name, width_px, max_side=1800, quality=82):
    """Embed a figure as a base64 JPEG data URI."""
    im = Image.open(FIG / name).convert("RGB")
    s = max_side / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality, optimize=True)
    h = round(width_px * im.height / im.width)
    return (f'<p style="text-align:center;margin:6pt 0 2pt 0;"><img src="data:image/jpeg;base64,'
            f'{base64.b64encode(buf.getvalue()).decode()}" width="{width_px}" height="{h}"></p>')


def p(text):
    return f"<p {P}>{text}</p>"


def h1(text):
    return (f'<h1 style="{FONT}font-size:10pt;font-weight:normal;font-variant:small-caps;'
            f'text-align:center;margin:12pt 0 6pt 0;">{text}</h1>')


def h2(text):
    return f'<h2 style="{FONT}font-size:10pt;font-weight:normal;font-style:italic;margin:8pt 0 4pt 0;">{text}</h2>'


def cap(text):
    return f'<p style="{FONT}font-size:8pt;text-align:center;margin:2pt 0 10pt 0;">{text}</p>'


def tcap(text):
    return (f'<p style="{FONT}font-size:8pt;text-align:center;font-variant:small-caps;'
            f'margin:10pt 0 3pt 0;">{text}</p>')


def table(rows, widths=None, bold_last=False):
    th = f'style="{FONT}font-size:8pt;border-top:1px solid #000;border-bottom:1px solid #000;padding:2pt 4pt;text-align:left;"'
    out = ['<table style="border-collapse:collapse;width:100%;">', "<tr>"]
    for i, c in enumerate(rows[0]):
        w = f' width="{widths[i]}%"' if widths else ""
        out.append(f"<th{w} {th}>{c}</th>")
    out.append("</tr>")
    for r, row in enumerate(rows[1:], 1):
        last = r == len(rows) - 1
        td = (f'style="{FONT}font-size:8pt;padding:2pt 4pt;vertical-align:top;'
              f'{"border-bottom:1px solid #000;" if last else ""}"')
        out.append("<tr>" + "".join(f"<td {td}>{c}</td>" for c in row) + "</tr>")
    out.append("</table>")
    return "".join(out)


def algorithm(title, lines):
    st = f'style="{FONT}font-size:9pt;border-top:1.5px solid #000;border-bottom:1px solid #000;padding:3pt 6pt;"'
    body = "<br>".join(lines)
    return (f'<table style="border-collapse:collapse;width:100%;margin:8pt 0;"><tr><td {st}>'
            f"<b>{title}</b></td></tr><tr><td {st}>{body}</td></tr></table>")


IND = "&nbsp;&nbsp;&nbsp;&nbsp;"
S = []
S.append(f'<p style="{FONT}font-size:24pt;text-align:center;margin:0 0 10pt 0;">Bit-Plane Vision Transformer '
         "with Bidirectional Mamba-2 Blocks for Background-Robust Leaf Disease Classification</p>")
S.append(f'<p style="{FONT}font-size:11pt;text-align:center;margin:0;">Akshat Balariya</p>')
S.append(f'<p style="{FONT}font-size:10pt;font-style:italic;text-align:center;margin:0 0 14pt 0;">'
         "Department and institution<br>City, Country</p>")

S.append(f'<p style="{FONT}font-size:9pt;font-weight:bold;text-align:justify;margin:0 0 6pt 0;">'
         "<i>Abstract</i>—Leaf disease classifiers trained on laboratory photographs reach high accuracy on "
         "their own test split but often rely on the background of the image rather than on the leaf. We present "
         "a hybrid network for 22-class leaf disease classification over 12 plant species. A pretrained ViT-B/16 "
         "reads the top four bit planes of each colour channel instead of RGB pixels, and four bidirectional "
         "Mamba-2 selective state-space blocks are inserted after its last four encoder layers. The inserted "
         "blocks are residual with a zero-initialised output projection, so training starts from the pretrained "
         "network. The model is trained with random backgrounds pasted behind segmented leaves, a two-view "
         "consistency loss, register tokens, a class-balanced sampler and dropout. On the 677-image test split the "
         "final model reaches 94.68% class accuracy, 98.08% species accuracy and a macro ROC-AUC of 0.998. When "
         "the test leaves are placed on unseen real-photograph backgrounds, its accuracy is 69.1%, against 10.0% "
         "for the same hybrid trained without the robustness scheme. An RBF-kernel SVM and a quantum-kernel SVM on "
         "the network's 768-dimensional features reach 94.53% and 94.68%, the same level as the network's own "
         "linear head.</p>")
S.append(f'<p style="{FONT}font-size:9pt;font-weight:bold;text-align:justify;margin:0 0 10pt 0;">'
         "<i>Index Terms</i>—plant disease detection, vision transformer, Mamba, state-space model, bit planes, "
         "RBF-SVM, domain robustness</p>")

# ---------------------------------------------------------------- I
S.append(h1("I. Introduction"))
S.append(p("Plant diseases reduce crop yield and quality, and early detection still depends largely on inspection "
           "by experts, which is slow and not available on every farm. Deep convolutional networks reach above 99% "
           "accuracy on curated leaf datasets [1], [2], but the same models lose much of that accuracy when the "
           "photograph comes from another source or has a different background [1], [3], [4]. Vision Transformers "
           "(ViT) [5] model global context with self-attention, whose cost grows quadratically with the number of "
           "image patches. Selective state-space models such as Mamba [6] and Mamba-2 [7] process a sequence in "
           "linear time, have been adapted to images [8], [9], and hybrids of attention and Mamba layers are now "
           "competitive vision backbones [10]."))
S.append(p("This paper studies such a hybrid for leaf disease classification on a 22-class dataset of 12 plant "
           "species [11]. Our contributions are:"))
S.append(f'<ul style="{FONT}font-size:10pt;">'
         "<li>a bit-plane ViT-B/16 with bidirectional Mamba-2 blocks inserted after its last four encoder layers, "
         "initialised so that the hybrid starts as the pretrained network;</li>"
         "<li>a training scheme that reduces reliance on the background, combining random backgrounds, a two-view "
         "consistency loss, register tokens, class-balanced sampling and dropout;</li>"
         "<li>a comparison of the network's linear head with an RBF-kernel SVM and a quantum-kernel SVM on the "
         "same features.</li></ul>")
S.append(p("The final model reaches 94.68% test accuracy and 69.1% on unseen real-photograph backgrounds, compared "
           "with 10.0% for the hybrid trained without the robustness scheme."))

# ---------------------------------------------------------------- II
S.append(h1("II. Literature Survey"))
S.append(p("Table I summarises the work this paper builds on. Early studies applied transfer learning with "
           "convolutional networks to the PlantVillage collection [12] and reported near-perfect accuracy [1], [2], "
           "[13]. The same studies, and later surveys, showed that these numbers drop sharply on field images or new "
           "backgrounds, because laboratory datasets have uniform lighting and backdrops [1], [3], [4]. Transformer "
           "models [5] and state-space models [6]–[10] offer alternative ways of mixing information between "
           "patches. Register tokens [14], [15] reduce artefacts in which a network stores global information on "
           "background patches, which is relevant when the background should be ignored. Quantum-kernel SVMs [16] "
           "provide a second-stage classifier that we compare against the classical RBF kernel [17]."))
S.append(tcap("Table I<br>Literature Survey"))
S.append(table([
    ["Ref.", "Author(s), year", "Method", "Outcome"],
    ["[12]", "Hughes and Salathé, 2015", "Open repository of expert-curated leaf images (PlantVillage)", "Over 50,000 images of healthy and diseased crop leaves; became the standard benchmark"],
    ["[1]", "Mohanty <i>et al.</i>, 2016", "Transfer learning with AlexNet and GoogLeNet on 54,306 PlantVillage images (14 crops, 26 diseases)", "99.35% on a held-out split; accuracy fell to 31.4% on images taken from other sources"],
    ["[2]", "Ferentinos, 2018", "Several CNN architectures trained on 87,848 images of 25 plants in 58 classes", "Best model (VGG) reached a 99.53% success rate"],
    ["[3]", "Barbedo, 2018", "Study of the factors that limit deep learning for plant disease recognition", "Small and unrepresentative datasets, backgrounds and capture conditions are the main limits on generalisation"],
    ["[13]", "Too <i>et al.</i>, 2019", "Fine-tuned VGG16, Inception-v4, ResNet and DenseNet-121 on 38 PlantVillage classes", "DenseNet-121 performed best, with 99.75% accuracy"],
    ["[11]", "Chouhan <i>et al.</i>, 2019", "Leaf image database of 12 plants, healthy and diseased, captured under controlled conditions", "4,503 images in 22 categories; the dataset used in this paper"],
    ["[4]", "Singh <i>et al.</i>, 2020", "PlantDoc: 2,598 in-field images of 13 species in 27 classes", "Field images are much harder than laboratory images; in-field training data improves classification"],
    ["[5]", "Dosovitskiy <i>et al.</i>, 2021", "Vision Transformer: a standard Transformer over 16×16 image patches", "Matches or exceeds state-of-the-art CNNs when pretrained on large datasets"],
    ["[6]", "Gu and Dao, 2023", "Mamba: selective state-space model with input-dependent parameters and a hardware-aware scan", "Linear time in sequence length, about 5× the inference throughput of Transformers; matches Transformers twice its size in language modelling"],
    ["[7]", "Dao and Gu, 2024", "Mamba-2: state-space duality (SSD) linking SSMs and attention", "Core layer 2–8× faster than Mamba while remaining competitive with Transformers"],
    ["[8]", "Zhu <i>et al.</i>, 2024", "Vision Mamba (Vim): bidirectional SSM blocks with position embeddings", "Higher accuracy than DeiT on ImageNet, COCO and ADE20K; 2.8× faster with 86.8% less GPU memory at 1248×1248"],
    ["[9]", "Liu <i>et al.</i>, 2024", "VMamba: 2-D selective scan over four directions", "Competitive accuracy on classification, detection and segmentation at linear complexity"],
    ["[10]", "Hatamizadeh and Kautz, 2025", "MambaVision: hybrid backbone with self-attention blocks in the final layers of each stage", "New accuracy–throughput Pareto front on ImageNet-1K; shows that mixing attention and Mamba layers helps"],
    ["[14]", "Darcet <i>et al.</i>, 2024", "Extra learnable register tokens in ViTs", "Removes high-norm artefact tokens on background patches and gives cleaner attention maps"],
    ["[16]", "Havlíček <i>et al.</i>, 2019", "Quantum feature maps and quantum-kernel SVM on a superconducting processor", "Demonstrated quantum-kernel classification; an advantage needs kernels that are hard to compute classically"],
], widths=[7, 19, 35, 39]))

# ---------------------------------------------------------------- III
S.append(h1("III. Dataset"))
S.append(h2("A. Source and classes"))
S.append(p("We use the leaf database of Chouhan <i>et al.</i> [11]: 4,502 usable images of 12 species photographed "
           "one leaf at a time on a dark backdrop at 6000×4000 pixels. Each species is split into healthy and "
           "diseased, giving 22 classes, because Bael has only diseased leaves and Basil only healthy ones (Fig. 1)."))
S.append(img("samples.jpg", 420))
S.append(cap("Fig. 1. Sample images from the dataset: one leaf per photograph on a dark backdrop."))
S.append(h2("B. Is the dataset balanced?"))
S.append(p("At the healthy/diseased level the data are balanced: 2,277 healthy and 2,225 diseased images. At the "
           "class level they are not (Fig. 2): class sizes range from 77 (Lemon diseased) to 345 (Jamun diseased), "
           "a ratio of 4.5 to 1. We therefore report macro-averaged metrics next to accuracy, and the final model "
           "draws training images with probability inversely proportional to their class size."))
S.append(img("class_distribution.png", 420))
S.append(cap("Fig. 2. Images per class. Healthy and diseased totals are balanced (2,277 vs 2,225), but class sizes "
             "range from 77 to 345."))
S.append(h2("C. Pre-processing"))
S.append(p("Images are resized once so that the short side is 320 pixels and cached, which reduces the dataset from "
           "6.81 GB to 98 MB. The cache is split once, stratified by class with a fixed seed, into 3,148 training, "
           "677 validation and 677 test images (70/15/15); every model in this paper uses the same split, and the "
           "test split is used only once, after training. For training and evaluation each image is resized to "
           "224×224 and kept as 8-bit integers, since the bit planes are computed on the GPU inside the model. A "
           "Segment Anything [18] mask is computed for every image so that the leaf can be separated from its "
           "backdrop."))
S.append(h2("D. Processing during training"))
S.append(p("Each training leaf is augmented with a random resized crop (scale 0.8–1.0), horizontal and vertical "
           "flips, rotation of up to 15° and colour jitter (brightness, contrast and saturation 0.15, hue 0.03). "
           "With probability 0.7 the leaf is cut out with its mask and pasted on a procedurally generated "
           "background. The background tests in Section V use the same masks to place test leaves on flat, "
           "patterned and real-photograph backgrounds that the model never saw."))

# ---------------------------------------------------------------- IV
S.append(h1("IV. Methodology"))
S.append(h2("A. Bit-plane input"))
S.append(p("An 8-bit channel value <i>v<sub>c</sub></i> is the weighted sum of its bits, <i>v<sub>c</sub></i> = "
           "Σ<sub><i>k</i>=0</sub><sup>7</sup> 2<sup><i>k</i></sup> <i>b<sub>c,k</sub></i> with <i>b<sub>c,k</sub></i> = "
           "⌊<i>v<sub>c</sub></i> / 2<sup><i>k</i></sup>⌋ mod 2. We keep the four most significant bits of each "
           "channel (<i>k</i> = 4, …, 7), giving 12 binary planes. The low bits carry mostly sensor noise and "
           "compression artefacts, and dropping them raised accuracy on unseen backgrounds (Table III). The ViT "
           "patch embedding is widened from 3 to 12 input channels and initialised by folding "
           "2<sup><i>k</i></sup>/(255 σ<sub><i>c</i></sub>) and the ImageNet mean into the pretrained RGB "
           "convolution, so at the start of training it computes the pretrained embedding of the posterised image."))
S.append(h2("B. ViT-Mamba architecture"))
S.append(p("Fig. 3 compares the original ViT-B/16 with the modified network. The patch embedding uses a 16×16 kernel "
           "at stride 8, which gives 27×27 = 729 overlapping patch tokens; the position embedding is resized "
           "bicubically from 14×14 to 27×27. Four learnable register tokens [14], [15] are spread evenly through the "
           "sequence, because a Mamba block reads tokens in order. A bidirectional Mamba-2 block is inserted after "
           "ViT encoder layers 9, 10, 11 and 12, giving a 16-block encoder with 102.7 M parameters. The [CLS] token "
           "after the final LayerNorm is the 768-dimensional feature <i>f</i> used by both classifiers."))
S.append(img("flow_diagram.png", 560, max_side=2200))
S.append(cap("Fig. 3. Layer flow of (a) the original ViT-B/16 and (b) the proposed bit-plane ViT-Mamba. Every "
             "inserted block is residual with a zero-initialised output projection, so (b) starts as the pretrained "
             "bit-plane ViT."))
S.append(h2("C. Bidirectional Mamba-2 block"))
S.append(p("Each inserted block (Fig. 4) applies LayerNorm and a linear projection that produces a gate <i>Z</i>, the "
           "scan inputs <i>X</i>, <i>B</i>, <i>C</i> and a step size Δ̃. A causal depthwise convolution and SiLU "
           "precede the selective scan of Mamba-2 [7]. For head <i>j</i> with state "
           "<i>h<sub>t</sub><sup>j</sup></i> ∈ ℝ<sup>64×64</sup>,"))
S.append(f'<p style="{FONT}font-size:10pt;text-align:center;margin:4pt 0;"><i>h<sub>t</sub><sup>j</sup></i> = '
         "exp(−Δ<sub><i>t</i></sub><sup><i>j</i></sup> <i>a<sup>j</sup></i>) <i>h<sub>t−1</sub><sup>j</sup></i> + "
         "Δ<sub><i>t</i></sub><sup><i>j</i></sup> <i>x<sub>t</sub><sup>j</sup> B<sub>t</sub></i><sup>T</sup>,&nbsp;&nbsp;&nbsp; "
         "<i>y<sub>t</sub><sup>j</sup></i> = <i>h<sub>t</sub><sup>j</sup> C<sub>t</sub></i> + <i>D<sub>j</sub> "
         "x<sub>t</sub><sup>j</sup></i>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;(1)</p>")
S.append(p("with Δ = softplus(Δ̃ + <i>b</i><sub>Δ</sub>) and <i>a</i> = exp(<i>A</i><sub>log</sub>) &gt; 0. Because Δ, "
           "<i>B</i> and <i>C</i> depend on the input, the scan decides per token how much of the state to keep. "
           "The block runs one scan forward and one over the reversed sequence, each with its own parameters [8], "
           "adds them, applies a SiLU-gated RMSNorm and projects back to 768 dimensions. The output projection is "
           "initialised to zero, so each block starts as the identity and the hybrid starts as the pretrained "
           "bit-plane ViT. The scan uses the chunked SSD form (chunks of 32 tokens), written in plain PyTorch and "
           "run in 32-bit floating point."))
S.append(img("mamba_block.png", 520, max_side=2000))
S.append(cap("Fig. 4. Inserted bidirectional Mamba-2 block: model width 768, inner width 1536, 24 heads of size 64, "
             "state size 64, scan chunk 32. The backward scan has its own convolution, Δ bias, decay and skip."))
S.append(h2("D. Background-robust training"))
S.append(p("Each training step shows every leaf twice with the same geometric and colour augmentation but different "
           "backgrounds: view <i>A</i> is the original or a random background, and view <i>B</i> is another random "
           "background or, with probability 0.25, the flat backdrop that background removal produces at inference. "
           "With logits <i>z<sub>A</sub></i>, <i>z<sub>B</sub></i> and predictions <i>p<sub>A</sub></i>, "
           "<i>p<sub>B</sub></i>, the loss is"))
S.append(f'<p style="{FONT}font-size:10pt;text-align:center;margin:4pt 0;">ℒ = ½[CE(<i>z<sub>A</sub></i>, <i>y</i>) + '
         "CE(<i>z<sub>B</sub></i>, <i>y</i>)] + (λ/2)[KL(<i>p<sub>A</sub></i> ‖ <i>p<sub>B</sub></i>) + "
         "KL(<i>p<sub>B</sub></i> ‖ <i>p<sub>A</sub></i>)]&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;(2)</p>")
S.append(p("with label smoothing 0.1 and λ = 1, so any information the background carries about the class is "
           "penalised directly, in the spirit of consistency training [19]. We use AdamW with weight decay 0.05 and "
           "a OneCycle schedule for 30 epochs, peak learning rates of 2×10<sup>−5</sup> for the pretrained encoder "
           "and the new Mamba blocks and 2×10<sup>−4</sup> for the patch embedding and the head, 8 leaves (16 views) "
           "per step with gradient accumulation over 2 steps, gradient clipping at 1, a class-balanced sampler "
           "drawing 2<i>N</i> leaves per epoch, and dropout 0.1. The checkpoint is chosen on the mean of clean and "
           "random-background validation accuracy."))
S.append(h2("E. RBF-SVM and quantum-kernel SVM"))
S.append(p("After training, the feature <i>f</i> is extracted for every image. Standardisation, PCA to 12 dimensions "
           "and min–max scaling are fitted on the training split only. An SVM with the RBF kernel [17], "
           "<i>K</i>(<i>x</i>, <i>x′</i>) = exp(−γ‖<i>x</i> − <i>x′</i>‖<sup>2</sup>), is tuned over "
           "<i>C</i> ∈ {0.1, 1, 10, 100} and γ ∈ {scale, 0.01, 0.1, 1} on the validation split. As a comparison, a "
           "quantum-kernel SVM uses <i>K</i>(<i>x</i>, <i>x′</i>) = |⟨φ(<i>x</i>)|φ(<i>x′</i>)⟩|<sup>2</sup> with "
           "a 12-qubit ZZ feature map [16], evaluated exactly on a statevector simulator."))
S.append(h2("F. Implementation"))
S.append(p("The model is implemented in PyTorch. The Mamba code is in <i>hybrid_mamba.py</i> (SSD scan, "
           "<i>BiMamba2Block</i>, and <i>BitPlaneHybrid</i>, which inserts the blocks and registers), the bit-plane "
           "ViT in <i>train_bitplane_vit.py</i>, the robust training in <i>train_hybrid_robust.py</i> and the RBF "
           "and quantum SVMs in <i>qsvm.py</i>. Training the final model took 98 minutes on one cloud GPU. "
           "Algorithms 1–4 give the full procedure."))

S.append(algorithm("Algorithm 1: Bit-plane ViT-Mamba forward pass", [
    "<b>Input:</b> image <i>I</i> ∈ {0..255}<sup>3×224×224</sup>; insertion set 𝓘 = {9, 10, 11, 12}",
    "<b>Output:</b> logits <i>z</i> ∈ ℝ<sup>22</sup>, feature <i>f</i> ∈ ℝ<sup>768</sup>",
    "1: <i>B<sub>c,k</sub></i> ← ⌊<i>I<sub>c</sub></i>/2<sup><i>k</i></sup>⌋ mod 2, <i>k</i> = 4..7 &nbsp;▷ 12 planes",
    "2: <i>X</i> ← Conv<sub>16, s=8</sub>(<i>B</i>) &nbsp;▷ <i>X</i> ∈ ℝ<sup>729×768</sup>",
    "3: <i>X</i> ← [<i>x</i><sub>cls</sub>; <i>X</i>] + <i>E</i><sub>pos</sub>",
    "4: insert 4 register tokens evenly; <i>X</i> ← Dropout(<i>X</i>)",
    "5: <b>for</b> ℓ = 1 <b>to</b> 12 <b>do</b>",
    f"6: {IND}<i>X</i> ← <i>X</i> + MHSA<sub>ℓ</sub>(LN(<i>X</i>))",
    f"7: {IND}<i>X</i> ← <i>X</i> + MLP<sub>ℓ</sub>(LN(<i>X</i>))",
    f"8: {IND}<b>if</b> ℓ ∈ 𝓘 <b>then</b> <i>X</i> ← BiMamba2<sub>ℓ</sub>(<i>X</i>) &nbsp;▷ Algorithm 2",
    "9: <i>f</i> ← LN(<i>X</i>)<sub>cls</sub>; &nbsp;<i>z</i> ← <i>W<sub>h</sub></i> Dropout(<i>f</i>) + <i>b<sub>h</sub></i>",
    "10: <b>return</b> <i>z</i>, <i>f</i>"]))
S.append(algorithm("Algorithm 2: Bidirectional Mamba-2 block", [
    "1: <b>function</b> BiMamba2(<i>U</i>)",
    f"2: {IND}[<i>Z</i>, <i>XBC</i>, Δ̃] ← <i>W</i><sub>in</sub> LN(<i>U</i>)",
    f"3: {IND}<i>Y</i> ← Scan(<i>XBC</i>, Δ̃, fwd) + Flip(Scan(Flip(<i>XBC</i>), Flip(Δ̃), bwd))",
    f"4: {IND}<i>Y</i> ← RMSNorm(<i>Y</i> ⊙ SiLU(<i>Z</i>))",
    f"5: {IND}<b>return</b> <i>U</i> + Dropout(<i>W</i><sub>out</sub> <i>Y</i>) &nbsp;▷ <i>W</i><sub>out</sub> = 0 at init",
    "6: <b>function</b> Scan(<i>XBC</i>, Δ̃, <i>d</i>)",
    f"7: {IND}<i>XBC</i> ← SiLU(Conv1d<sup>(<i>d</i>)</sup><sub>k=4</sub>(<i>XBC</i>)); split <i>X</i>, <i>B</i>, <i>C</i>",
    f"8: {IND}Δ ← softplus(Δ̃ + <i>b</i><sub>Δ</sub><sup>(<i>d</i>)</sup>); &nbsp;<i>a</i> ← exp(<i>A</i><sub>log</sub><sup>(<i>d</i>)</sup>)",
    f"9: {IND}<b>for</b> each head <i>j</i>, with <i>h</i><sub>0</sub><sup><i>j</i></sup> ← 0 <b>do</b>",
    f"10: {IND}{IND}<b>for</b> <i>t</i> = 1 <b>to</b> <i>L</i> <b>do</b>",
    f"11: {IND}{IND}{IND}<i>h<sub>t</sub><sup>j</sup></i> ← exp(−Δ<sub><i>t</i></sub><sup><i>j</i></sup><i>a<sup>j</sup></i>) <i>h<sub>t−1</sub><sup>j</sup></i> + Δ<sub><i>t</i></sub><sup><i>j</i></sup> <i>x<sub>t</sub><sup>j</sup> B<sub>t</sub></i><sup>T</sup>",
    f"12: {IND}{IND}{IND}<i>y<sub>t</sub><sup>j</sup></i> ← <i>h<sub>t</sub><sup>j</sup> C<sub>t</sub></i> + <i>D<sub>j</sub></i><sup>(<i>d</i>)</sup> <i>x<sub>t</sub><sup>j</sup></i>",
    f"13: {IND}<b>return</b> <i>Y</i> &nbsp;▷ computed in chunked SSD form"]))
S.append(algorithm("Algorithm 3: Background-robust training", [
    "<b>Input:</b> leaves (<i>I</i>, <i>M</i>, <i>y</i>) with SAM masks <i>M</i>; <i>E</i> = 30; λ = 1",
    "<b>Output:</b> parameters θ*",
    "1: load ImageNet ViT-B/16; fold RGB weights into the bit-plane conv; new Mamba blocks with <i>W</i><sub>out</sub> = 0",
    "2: <b>for</b> epoch = 1 <b>to</b> <i>E</i> <b>do</b>",
    f"3: {IND}<b>for</b> each batch of 8 leaves from the class-balanced sampler <b>do</b>",
    f"4: {IND}{IND}<i>A</i> ← leaf on a random background (prob. 0.7) or original",
    f"5: {IND}{IND}<i>B</i> ← leaf on flat backdrop (prob. 0.25) or another random background",
    f"6: {IND}{IND}apply the same crop, flip, rotation and jitter to <i>A</i> and <i>B</i>",
    f"7: {IND}{IND}<i>z<sub>A</sub></i>, <i>z<sub>B</sub></i> ← forward passes (Algorithm 1)",
    f"8: {IND}{IND}compute ℒ by (2); backpropagate",
    f"9: {IND}{IND}every 2 batches: clip ‖∇‖ ≤ 1, AdamW step, OneCycle step",
    f"10: {IND}<i>v</i> ← ½[acc(val) + acc(val, random bg)]",
    f"11: {IND}<b>if</b> <i>v</i> is the best so far <b>then</b> θ* ← θ",
    "12: <b>return</b> θ*"]))
S.append(algorithm("Algorithm 4: RBF-SVM on ViT-Mamba features", [
    "<b>Input:</b> θ*; train, validation and test images",
    "<b>Output:</b> test predictions",
    "1: <i>F</i> ← <i>f</i>(θ*, <i>I</i>) for every image (Algorithm 1)",
    "2: fit standardise → PCA-12 → min–max on train; apply to all splits",
    "3: <b>for</b> <i>C</i> ∈ {0.1, 1, 10, 100}, γ ∈ {scale, 0.01, 0.1, 1} <b>do</b>",
    f"4: {IND}fit SVC with <i>K</i>(<i>x</i>, <i>x′</i>) = exp(−γ‖<i>x</i> − <i>x′</i>‖<sup>2</sup>) on train; record validation accuracy",
    "5: refit with the best (<i>C</i>*, γ*); predict the test split once"]))

# ---------------------------------------------------------------- V
S.append(h1("V. Results"))
S.append(h2("A. Test accuracy and background shift"))
S.append(p("Table II compares the final model with its two predecessors and the RGB ViT-B/16. The RGB ViT has the "
           "highest clean accuracy, 96.90%, and the bit-plane input costs 1.3 to 2.5 points on clean images. "
           "Without the robustness scheme both bit-plane models collapse when the background changes: the ViT-Mamba "
           "hybrid scores 95.57% on the original images but 14.6% on patterned and 10.0% on real-photograph "
           "backgrounds. The final model keeps 92.9% on patterned and 69.1% on real-photograph backgrounds while "
           "losing 0.9 points on clean images. Its macro one-vs-rest ROC-AUC is 0.998 and it misses 19 of 335 "
           "diseased test leaves while raising 6 false alarms among 342 healthy ones."))
S.append(tcap("Table II<br>Test Accuracy (%) on Original Images and on Unseen Backgrounds"))
S.append(table([["Model", "Original", "Species", "Patterns", "Real photos"],
                ["ViT-B/16 (RGB)", "96.90", "99.26", "–", "–"],
                ["Bit-plane ViT (8 bits)", "94.39", "98.38", "17.3", "11.2"],
                ["ViT-Mamba (8 bits)", "95.57", "99.11", "14.6", "10.0"],
                ["<b>ViT-Mamba robust (final)</b>", "94.68", "98.08", "<b>92.9</b>", "<b>69.1</b>"]]))
S.append(h2("B. Ablation of the robust ViT-Mamba"))
S.append(p("Table III changes one factor at a time. Random backgrounds, the consistency loss and registers alone raise "
           "real-photo accuracy from 10.0% to 40.2%. Keeping only the top four bit planes is the largest single gain "
           "(to 62.8%). Stride-8 patches raise clean accuracy to 95.42%. A fully class-balanced sampler then "
           "overfits to the training backgrounds (48.4%), and dropout 0.1 on that model gives the best real-photo "
           "result, 69.1%."))
S.append(tcap("Table III<br>Ablation: Test Accuracy (%) of Robust ViT-Mamba Variants"))
S.append(table([["Variant", "Original", "Patterns", "Real photos"],
                ["Robust, 8 bit planes, stride 16", "89.66", "86.0", "40.2"],
                ["+ top 4 bit planes", "93.50", "91.3", "62.8"],
                [f"{IND}+ 24×24 overlapping kernel", "89.81", "86.0", "64.5"],
                [f"{IND}+ stride 8", "95.42", "94.4", "62.3"],
                [f"{IND}{IND}+ balanced sampler ×2", "94.53", "93.1", "48.4"],
                [f"{IND}{IND}+ balance power 0.5 ×2", "95.13", "92.6", "47.1"],
                [f"{IND}{IND}+ balanced ×2 + dropout 0.1", "94.68", "92.9", "<b>69.1</b>"]]))
S.append(h2("C. RBF-SVM and quantum-kernel SVM"))
S.append(p("Table IV applies the three classifiers to the final model's features. The RBF-SVM (selected <i>C</i> = 1, "
           "γ = scale) and the quantum-kernel SVM reach the same level as the linear head; neither kernel adds "
           "accuracy once the features are learned. The same holds for the earlier bit-plane ViT, where the RBF-SVM "
           "scored 93.65% and the quantum-kernel SVM 93.35%, so we find no quantum advantage at this scale."))
S.append(tcap("Table IV<br>Classifiers on the Final ViT-Mamba Features (Test Split)"))
S.append(table([["Classifier", "Class", "Species", "Healthy/dis.", "Missed"],
                ["Linear head", "94.68", "98.08", "96.31", "19/335"],
                ["RBF-SVM", "94.53", "97.93", "96.31", "20/335"],
                ["Quantum-kernel SVM", "94.68", "98.08", "96.16", "21/335"]]))
S.append(h2("D. Feature quality"))
S.append(p("Table V reports cluster-validity indices of the test features. Raw pixels hardly separate the classes "
           "(silhouette −0.07); the 768-dimensional ViT-Mamba features reach a silhouette of 0.49, and <i>k</i>-means "
           "on them recovers the classes with an adjusted Rand index of 0.91. A linear classifier on the features "
           "scores 94.7 ± 1.5% in 5-fold cross-validation."))
S.append(tcap("Table V<br>Cluster Validity of Test-Split Representations"))
S.append(table([["Index", "Raw pixels", "ViT-Mamba features"],
                ["Silhouette (true labels) ↑", "−0.069", "0.494"],
                ["Calinski–Harabasz ↑", "34.6", "119.1"],
                ["Davies–Bouldin ↓", "3.62", "0.92"],
                ["<i>k</i>-means ARI ↑", "0.206", "0.907"],
                ["<i>k</i>-means NMI ↑", "0.474", "0.937"],
                ["<i>k</i>-means purity ↑", "0.424", "0.945"],
                ["5-fold CV accuracy ↑", "72.7%", "94.7%"]]))
S.append(h2("E. Training behaviour and errors"))
S.append(p("Fig. 5 shows the training curves: validation accuracy on random backgrounds follows clean validation "
           "accuracy, and the consistency term stays below 0.15 throughout. The confusion matrices in Fig. 6 show "
           "that most clean errors are between the healthy and diseased leaves of the same species (Lemon, Jatropha, "
           "Jamun). On real-photograph backgrounds the errors concentrate in one column: many leaves are predicted "
           "as Guava diseased, so the remaining background reliance takes the form of a single default class. "
           "Fig. 7 shows Grad-CAM [20] and Chefer <i>et al.</i> [21] maps, with Mamba blocks handled through their "
           "hidden attention matrices [22]. The Chefer maps of the final model fall mostly on lesions on the leaf, "
           "on both backgrounds; the Grad-CAM maps are noisier, and on the real-photo background the final model "
           "mistakes the guava leaf for diseased Jamun."))
S.append(img("training_curves.png", 620))
S.append(cap("Fig. 5. Training curves of the two final ViT-Mamba runs (best validation accuracy and best real-photo "
             "accuracy, the latter being the final model)."))
S.append(img("confusion_final.png", 620))
S.append(cap("Fig. 6. Confusion matrices of the final model on the original test images (left, 94.7%) and on the "
             "same leaves with unseen real-photograph backgrounds (right, 69.1%)."))
S.append(img("gradcam_examples.png", 600))
S.append(cap("Fig. 7. Grad-CAM and Chefer <i>et al.</i> relevance maps for two diseased leaves, on the original "
             "backdrop and on a real-photograph background. Columns 2–3: best-validation model; columns 4–5: "
             "final model."))
S.append(img("roc.png", 560))
S.append(cap("Fig. 8. ROC curves of the final model on the test split (macro AUC 0.998)."))

# ---------------------------------------------------------------- VI
S.append(h1("VI. Conclusion"))
S.append(p("Inserting four bidirectional Mamba-2 blocks into a pretrained bit-plane ViT-B/16 gives a hybrid that "
           "starts from the pretrained network and reaches 94.68% on a 22-class leaf disease task. Training it with "
           "random backgrounds, a two-view consistency loss, registers, class-balanced sampling and dropout, and "
           "keeping only the four most significant bit planes, raised accuracy on unseen real-photograph backgrounds "
           "from 10.0% to 69.1%. RBF and quantum-kernel SVMs on its features match but do not exceed its linear "
           "head. The background test still uses laboratory leaves pasted onto photographs, so accuracy on true "
           "field images remains to be measured; in-field images for the same 12 species are the next step."))

S.append(h1("References"))
REFS = [
    "S. P. Mohanty, D. P. Hughes, and M. Salathé, “Using deep learning for image-based plant disease detection,” <i>Frontiers in Plant Science</i>, vol. 7, p. 1419, 2016.",
    "K. P. Ferentinos, “Deep learning models for plant disease detection and diagnosis,” <i>Computers and Electronics in Agriculture</i>, vol. 145, pp. 311–318, 2018.",
    "J. G. A. Barbedo, “Factors influencing the use of deep learning for plant disease recognition,” <i>Biosystems Engineering</i>, vol. 172, pp. 84–91, 2018.",
    "D. Singh, N. Jain, P. Jain, P. Kayal, S. Kumawat, and N. Batra, “PlantDoc: A dataset for visual plant disease detection,” in <i>Proc. ACM IKDD CoDS and COMAD</i>, 2020, pp. 249–253.",
    "A. Dosovitskiy <i>et al.</i>, “An image is worth 16x16 words: Transformers for image recognition at scale,” in <i>Proc. ICLR</i>, 2021.",
    "A. Gu and T. Dao, “Mamba: Linear-time sequence modeling with selective state spaces,” arXiv:2312.00752, 2023.",
    "T. Dao and A. Gu, “Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality,” in <i>Proc. ICML</i>, 2024.",
    "L. Zhu, B. Liao, Q. Zhang, X. Wang, W. Liu, and X. Wang, “Vision Mamba: Efficient visual representation learning with bidirectional state space model,” in <i>Proc. ICML</i>, 2024.",
    "Y. Liu <i>et al.</i>, “VMamba: Visual state space model,” in <i>Proc. NeurIPS</i>, 2024.",
    "A. Hatamizadeh and J. Kautz, “MambaVision: A hybrid Mamba-Transformer vision backbone,” in <i>Proc. CVPR</i>, 2025.",
    "S. S. Chouhan, U. P. Singh, A. Kaul, and S. Jain, “A database of leaf images: Practice towards plant conservation with plant pathology,” Mendeley Data, v1, 2019.",
    "D. P. Hughes and M. Salathé, “An open access repository of images on plant health to enable the development of mobile disease diagnostics,” arXiv:1511.08060, 2015.",
    "E. C. Too, L. Yujian, S. Njuki, and L. Yingchun, “A comparative study of fine-tuning deep learning models for plant disease identification,” <i>Computers and Electronics in Agriculture</i>, vol. 161, pp. 272–279, 2019.",
    "T. Darcet, M. Oquab, J. Mairal, and P. Bojanowski, “Vision transformers need registers,” in <i>Proc. ICLR</i>, 2024.",
    "F. Wang <i>et al.</i>, “Mamba-R: Vision Mamba also needs registers,” arXiv preprint, 2024.",
    "V. Havlíček <i>et al.</i>, “Supervised learning with quantum-enhanced feature spaces,” <i>Nature</i>, vol. 567, pp. 209–212, 2019.",
    "C. Cortes and V. Vapnik, “Support-vector networks,” <i>Machine Learning</i>, vol. 20, no. 3, pp. 273–297, 1995.",
    "A. Kirillov <i>et al.</i>, “Segment anything,” in <i>Proc. ICCV</i>, 2023.",
    "D. Hendrycks, N. Mu, E. D. Cubuk, B. Zoph, J. Gilmer, and B. Lakshminarayanan, “AugMix: A simple data processing method to improve robustness and uncertainty,” in <i>Proc. ICLR</i>, 2020.",
    "R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, “Grad-CAM: Visual explanations from deep networks via gradient-based localization,” in <i>Proc. ICCV</i>, 2017.",
    "H. Chefer, S. Gur, and L. Wolf, “Transformer interpretability beyond attention visualization,” in <i>Proc. CVPR</i>, 2021.",
    "A. Ali, I. Zimerman, and L. Wolf, “The hidden attention of Mamba models,” arXiv:2403.01590, 2024.",
]
for i, r in enumerate(REFS, 1):
    S.append(f'<p style="{FONT}font-size:8pt;text-align:justify;margin:0 0 2pt 0;">[{i}] {r}</p>')

html = ('<!DOCTYPE html><html><head><meta charset="utf-8"><title>ViT-Mamba leaf disease paper</title></head>'
        f'<body style="{FONT}">' + "\n".join(S) + "</body></html>")
out = HERE / "paper_gdoc.html"
out.write_text(html, encoding="utf-8")
print(out, f"{out.stat().st_size / 1e6:.2f} MB")
