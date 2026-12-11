// Build the IEEE-format paper as a Word file with native (editable) Word equations.
//   node build_docx.js  ->  ViT_Mamba_IEEE_paper.docx
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, BorderStyle,
  AlignmentType, HeadingLevel, SectionType, TabStopType, LevelFormat, VerticalAlign,
  Math: OMath, MathRun, MathFraction, MathSum, MathSubScript, MathSuperScript, MathSubSuperScript,
  MathRoundBrackets, MathSquareBrackets, MathCurlyBrackets,
} = require("docx");

const FIG = path.join(__dirname, "figures");
const DIMS = JSON.parse(fs.readFileSync(path.join(FIG, "dims.json"), "utf8"));
const FONT = "Times New Roman";

// ---- page geometry (IEEE conference, US Letter) -------------------------------------------
const PAGE = { size: { width: 12240, height: 15840 },
               margin: { top: 1080, bottom: 1440, left: 900, right: 900 } };
const FULL_W = 12240 - 1800;            // 10440 DXA = 7.25 in
const COL_SPACE = 360;
const COL_W = (FULL_W - COL_SPACE) / 2; // 5040 DXA = 3.5 in

// ---- text helpers -------------------------------------------------------------------------
const t = (text, o = {}) => new TextRun({ text, font: FONT, size: 20, ...o });
const it = (text, o = {}) => t(text, { italics: true, ...o });
const bd = (text, o = {}) => t(text, { bold: true, ...o });

function P(children, o = {}) {
  return new Paragraph({ children, alignment: AlignmentType.JUSTIFIED,
    indent: { firstLine: 200 }, spacing: { after: 0, line: 240 }, ...o });
}
const H1 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [t(text, { smallCaps: true })] });
const H2 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [it(text)] });

// ---- math helpers (native Word equations, LaTeX-style typesetting) ------------------------
const r = (s) => new MathRun(s);
const rs = (s) => s.split(/([A-Za-z]{2,}|Δ̃)/).filter((x) => x.length).map((x) => new MathRun(x));
const sub = (b, s) => new MathSubScript({ children: arr(b), subScript: arr(s) });
const sup = (b, s) => new MathSuperScript({ children: arr(b), superScript: arr(s) });
const ss = (b, s, p) => new MathSubSuperScript({ children: arr(b), subScript: arr(s), superScript: arr(p) });
const frac = (n, d) => new MathFraction({ numerator: arr(n), denominator: arr(d) });
const rb = (...c) => new MathRoundBrackets({ children: arr(c.flat()) });
const sb = (...c) => new MathSquareBrackets({ children: arr(c.flat()) });
const cb = (...c) => new MathCurlyBrackets({ children: arr(c.flat()) });
function arr(x) { return (Array.isArray(x) ? x : [x]).flat().flatMap((e) => (typeof e === "string" ? rs(e) : [e])); }
const M = (...c) => new OMath({ children: arr(c.flat()) });

// display equation: centred in the column, number at the right margin
function EQ(math, num, width = COL_W) {
  return new Paragraph({
    tabStops: [{ type: TabStopType.CENTER, position: width / 2 }, { type: TabStopType.RIGHT, position: width }],
    spacing: { before: 80, after: 80 },
    children: [t("\t"), math, ...(num ? [t(`\t(${num})`)] : [])],
  });
}

// ---- figures, tables ----------------------------------------------------------------------
function IMG(name, widthIn) {
  const [w, h] = DIMS[name];
  const px = Math.round(widthIn * 96);
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 40 }, keepNext: true,
    children: [new ImageRun({ type: name.endsWith(".jpg") ? "jpg" : "png", data: fs.readFileSync(path.join(FIG, name)),
      transformation: { width: px, height: Math.round(px * h / w) },
      altText: { title: name, description: name, name } })] });
}
const FIGCAP = (label, text) => new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 160 },
  children: [t(label + " ", { size: 16 }), ...(Array.isArray(text) ? text : [t(text, { size: 16 })])] });
function TABCAP(num, title) {
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 160, after: 0 }, keepNext: true,
      children: [t(`TABLE ${num}`, { size: 16, smallCaps: true })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, keepNext: true,
      children: [t(title, { size: 16, smallCaps: true })] }),
  ];
}
const NONE = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const LINE = { style: BorderStyle.SINGLE, size: 6, color: "000000" };
function TABLE(rows, widths, o = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const n = rows.length;
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    borders: { top: NONE, bottom: NONE, left: NONE, right: NONE, insideHorizontal: NONE, insideVertical: NONE },
    rows: rows.map((row, i) => new TableRow({ tableHeader: i === 0, cantSplit: true,
      children: row.map((c, j) => new TableCell({
        width: { size: widths[j], type: WidthType.DXA },
        margins: { top: 30, bottom: 30, left: 70, right: 70 },
        verticalAlign: VerticalAlign.TOP,
        borders: { top: i === 0 ? LINE : NONE, bottom: i === 0 || i === n - 1 ? LINE : NONE, left: NONE, right: NONE },
        children: [new Paragraph({ alignment: j === 0 || o.leftAll ? AlignmentType.LEFT : AlignmentType.CENTER, keepNext: !o.leftAll && i < n - 1,
          children: (Array.isArray(c) ? c : [c]).map((x) => (typeof x === "string" ? t(x, { size: 16 }) : x)) })],
      })) })),
  });
}
const s8 = (x, o = {}) => t(x, { size: 16, ...o });

// algorithm box: rule above title, rule below title, rule at the end
function ALG(title, lines) {
  const W = COL_W;
  const line = (segs, indent = 0) => new Paragraph({ indent: { left: indent * 240 }, spacing: { after: 0 }, keepNext: true, keepLines: true,
    children: segs.map((s) => (typeof s === "string" ? t(s, { size: 18 }) : s)) });
  return new Table({
    width: { size: W, type: WidthType.DXA }, columnWidths: [W],
    borders: { top: NONE, bottom: NONE, left: NONE, right: NONE, insideHorizontal: NONE, insideVertical: NONE },
    rows: [
      new TableRow({ cantSplit: true, children: [new TableCell({ width: { size: W, type: WidthType.DXA },
        borders: { top: { style: BorderStyle.SINGLE, size: 12, color: "000000" }, bottom: LINE, left: NONE, right: NONE },
        margins: { top: 40, bottom: 40, left: 60, right: 60 },
        children: [new Paragraph({ keepNext: true, keepLines: true, children: [t(title.split(":")[0] + ":", { bold: true, size: 18 }), t(title.split(":")[1], { size: 18 })] })] })] }),
      new TableRow({ cantSplit: true, children: [new TableCell({ width: { size: W, type: WidthType.DXA },
        borders: { top: NONE, bottom: LINE, left: NONE, right: NONE },
        margins: { top: 40, bottom: 60, left: 60, right: 60 },
        children: lines.map(([segs, ind]) => line(segs, ind)) })] }),
    ],
  });
}
const kb = (s) => t(s, { bold: true, size: 18 });
const a9 = (s) => t(s, { size: 18 });
const SP = () => new Paragraph({ spacing: { after: 0 }, children: [] });

// ---- recurring math pieces ----------------------------------------------------------------
const Dt = "Δ̃";
const htj = ss("h", "t", "j");
const xtj = ss("x", "t", "j");
const Dtj = ss("Δ", "t", "j");
const softplus = (...c) => [r("softplus"), rb(...c)];
const norm = (...c) => [r("‖"), ...arr(c.flat()), r("‖")];

// ================================================================== content
const C = []; // body after the title block, two-column
const W1 = []; // per wide section

// ---- title block (single column)
const title = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
    children: [t("Bit-Plane Vision Transformer with Bidirectional Mamba-2 Blocks for Background-Robust Leaf Disease Classification", { size: 48 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0 }, children: [t("Akshat Balariya", { size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0 }, children: [it("Department and institution")] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 300 }, children: [it("City, Country")] }),
];

// ---- section A (two columns): abstract .. literature text
const A = [];
A.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 120 }, children: [
  t("Abstract", { bold: true, italics: true, size: 18 }), t("—Leaf disease classifiers trained on laboratory photographs reach high accuracy on their own test split but often rely on the background of the image rather than on the leaf. We present a hybrid network for 22-class leaf disease classification over 12 plant species. A pretrained ViT-B/16 reads the top four bit planes of each colour channel instead of RGB pixels, and four bidirectional Mamba-2 selective state-space blocks are inserted after its last four encoder layers. The inserted blocks are residual with a zero-initialised output projection, so training starts from the pretrained network. The model is trained with random backgrounds pasted behind segmented leaves, a two-view consistency loss, register tokens, a class-balanced sampler and dropout. On the 677-image test split the final model reaches 94.68% class accuracy, 98.08% species accuracy and a macro ROC-AUC of 0.998. When the test leaves are placed on unseen real-photograph backgrounds, its accuracy is 69.1%, against 10.0% for the same hybrid trained without the robustness scheme. An RBF-kernel SVM and a quantum-kernel SVM on the network's 768-dimensional features reach 94.53% and 94.68%, the same level as the network's own linear head.", { bold: true, size: 18 })] }));
A.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 120 }, children: [
  t("Index Terms", { bold: true, italics: true, size: 18 }), t("—plant disease detection, vision transformer, Mamba, state-space model, bit planes, RBF-SVM, domain robustness", { bold: true, size: 18 })] }));

A.push(H1("I. Introduction"));
A.push(P([t("Plant diseases reduce crop yield and quality, and early detection still depends largely on inspection by experts, which is slow and not available on every farm. Deep convolutional networks reach above 99% accuracy on curated leaf datasets [1], [2], but the same models lose much of that accuracy when the photograph comes from another source or has a different background [1], [3], [4]. Vision Transformers (ViT) [5] model global context with self-attention, whose cost grows quadratically with the number of image patches. Selective state-space models such as Mamba [6] and Mamba-2 [7] process a sequence in linear time, have been adapted to images [8], [9], and hybrids of attention and Mamba layers are now competitive vision backbones [10].")]));
A.push(P([t("This paper studies such a hybrid for leaf disease classification on a 22-class dataset of 12 plant species [11]. Our contributions are:")]));
for (const b of [
  "a bit-plane ViT-B/16 with bidirectional Mamba-2 blocks inserted after its last four encoder layers, initialised so that the hybrid starts as the pretrained network;",
  "a training scheme that reduces reliance on the background, combining random backgrounds, a two-view consistency loss, register tokens, class-balanced sampling and dropout;",
  "a comparison of the network's linear head with an RBF-kernel SVM and a quantum-kernel SVM on the same features."])
  A.push(new Paragraph({ numbering: { reference: "bullets", level: 0 }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 0 }, children: [t(b)] }));
A.push(P([t("The final model reaches 94.68% test accuracy and 69.1% on unseen real-photograph backgrounds, compared with 10.0% for the hybrid trained without the robustness scheme.")]));

A.push(H1("II. Literature Survey"));
A.push(P([t("Table I summarises the work this paper builds on. Early studies applied transfer learning with convolutional networks to the PlantVillage collection [12] and reported near-perfect accuracy [1], [2], [13]. The same studies, and later surveys, showed that these numbers drop sharply on field images or new backgrounds, because laboratory datasets have uniform lighting and backdrops [1], [3], [4]. Transformer models [5] and state-space models [6]–[10] offer alternative ways of mixing information between patches. Register tokens [14], [15] reduce artefacts in which a network stores global information on background patches, which is relevant when the background should be ignored. Quantum-kernel SVMs [16] provide a second-stage classifier that we compare against the classical RBF kernel [17].")]));

// ---- wide section: Table I
const LIT = [
  ["Ref.", "Author(s), year", "Method", "Outcome"],
  ["[12]", "Hughes and Salathé, 2015", "Open repository of expert-curated leaf images (PlantVillage)", "Over 50,000 images of healthy and diseased crop leaves; became the standard benchmark"],
  ["[1]", "Mohanty et al., 2016", "Transfer learning with AlexNet and GoogLeNet on 54,306 PlantVillage images (14 crops, 26 diseases)", "99.35% on a held-out split; accuracy fell to 31.4% on images taken from other sources"],
  ["[2]", "Ferentinos, 2018", "Several CNN architectures trained on 87,848 images of 25 plants in 58 classes", "Best model (VGG) reached a 99.53% success rate"],
  ["[3]", "Barbedo, 2018", "Study of the factors that limit deep learning for plant disease recognition", "Small and unrepresentative datasets, backgrounds and capture conditions are the main limits on generalisation"],
  ["[13]", "Too et al., 2019", "Fine-tuned VGG16, Inception-v4, ResNet and DenseNet-121 on 38 PlantVillage classes", "DenseNet-121 performed best, with 99.75% accuracy"],
  ["[11]", "Chouhan et al., 2019", "Leaf image database of 12 plants, healthy and diseased, captured under controlled conditions", "4,503 images in 22 categories; the dataset used in this paper"],
  ["[4]", "Singh et al., 2020", "PlantDoc: 2,598 in-field images of 13 species in 27 classes", "Field images are much harder than laboratory images; in-field training data improves classification"],
  ["[5]", "Dosovitskiy et al., 2021", "Vision Transformer: a standard Transformer over 16×16 image patches", "Matches or exceeds state-of-the-art CNNs when pretrained on large datasets"],
  ["[6]", "Gu and Dao, 2023", "Mamba: selective state-space model with input-dependent parameters and a hardware-aware scan", "Linear time in sequence length, about 5× the inference throughput of Transformers; matches Transformers twice its size in language modelling"],
  ["[7]", "Dao and Gu, 2024", "Mamba-2: state-space duality (SSD) linking SSMs and attention", "Core layer 2–8× faster than Mamba while remaining competitive with Transformers"],
  ["[8]", "Zhu et al., 2024", "Vision Mamba (Vim): bidirectional SSM blocks with position embeddings", "Higher accuracy than DeiT on ImageNet, COCO and ADE20K; 2.8× faster with 86.8% less GPU memory at 1248×1248"],
  ["[9]", "Liu et al., 2024", "VMamba: 2-D selective scan over four directions", "Competitive accuracy on classification, detection and segmentation at linear complexity"],
  ["[10]", "Hatamizadeh and Kautz, 2025", "MambaVision: hybrid backbone with self-attention blocks in the final layers of each stage", "New accuracy–throughput Pareto front on ImageNet-1K; shows that mixing attention and Mamba layers helps"],
  ["[14]", "Darcet et al., 2024", "Extra learnable register tokens in ViTs", "Removes high-norm artefact tokens on background patches and gives cleaner attention maps"],
  ["[16]", "Havlíček et al., 2019", "Quantum feature maps and quantum-kernel SVM on a superconducting processor", "Demonstrated quantum-kernel classification; an advantage needs kernels that are hard to compute classically"],
];
const WIDE1 = [...TABCAP("I", "Literature Survey"), TABLE(LIT, [700, 2240, 3500, 4000], { leftAll: true }), SP()];

// ---- section B (two columns): dataset .. methodology B
const B = [];
B.push(H1("III. Dataset"));
B.push(H2("A. Source and classes"));
B.push(P([t("We use the leaf database of Chouhan et al. [11]: 4,502 usable images of 12 species photographed one leaf at a time on a dark backdrop at 6000×4000 pixels. Each species is split into healthy and diseased, giving 22 classes, because Bael has only diseased leaves and Basil only healthy ones (Fig. 1).")]));
B.push(IMG("samples.jpg", 3.4), FIGCAP("Fig. 1.", "Sample images from the dataset: one leaf per photograph on a dark backdrop."));
B.push(H2("B. Is the dataset balanced?"));
B.push(P([t("At the healthy/diseased level the data are balanced: 2,277 healthy and 2,225 diseased images. At the class level they are not (Fig. 2): class sizes range from 77 (Lemon diseased) to 345 (Jamun diseased), a ratio of 4.5 to 1. We therefore report macro-averaged metrics next to accuracy, and the final model draws training images with probability inversely proportional to their class size.")]));
B.push(IMG("class_distribution.png", 3.3), FIGCAP("Fig. 2.", "Images per class. Healthy and diseased totals are balanced (2,277 vs 2,225), but class sizes range from 77 to 345."));
B.push(H2("C. Pre-processing"));
B.push(P([t("Images are resized once so that the short side is 320 pixels and cached, which reduces the dataset from 6.81 GB to 98 MB. The cache is split once, stratified by class with a fixed seed, into 3,148 training, 677 validation and 677 test images (70/15/15); every model in this paper uses the same split, and the test split is used only once, after training. For training and evaluation each image is resized to 224×224 and kept as 8-bit integers, since the bit planes are computed on the GPU inside the model. A Segment Anything [18] mask is computed for every image so that the leaf can be separated from its backdrop.")]));
B.push(H2("D. Processing during training"));
B.push(P([t("Each training leaf is augmented with a random resized crop (scale 0.8–1.0), horizontal and vertical flips, rotation of up to 15° and colour jitter (brightness, contrast and saturation 0.15, hue 0.03). With probability 0.7 the leaf is cut out with its mask and pasted on a procedurally generated background. The background tests in Section V use the same masks to place test leaves on flat, patterned and real-photograph backgrounds that the model never saw.")]));

B.push(H1("IV. Methodology"));
B.push(H2("A. Bit-plane input"));
B.push(P([t("An 8-bit channel value "), M(sub("v", "c")), t(" is the weighted sum of its bits:")]));
B.push(EQ(M(sub("v", "c"), "=", new MathSum({ children: [sup("2", "k"), sub("b", "c,k")], subScript: [r("k=0")], superScript: [r("7")] }),
  ",  ", sub("b", "c,k"), "=", "⌊", sub("v", "c"), "/", sup("2", "k"), "⌋", " mod ", "2"), "1"));
B.push(P([t("We keep the four most significant bits of each channel ("), M("k=4,…,7"), t("), giving 12 binary planes. The low bits carry mostly sensor noise and compression artefacts, and dropping them raised accuracy on unseen backgrounds (Table III). The ViT patch embedding is widened from 3 to 12 input channels and initialised by folding "), M(sup("2", "k"), "/", rb("255", sub("σ", "c"))), t(" and the ImageNet mean into the pretrained RGB convolution, so at the start of training it computes the pretrained embedding of the posterised image.")], { indent: { firstLine: 0 } }));
B.push(H2("B. ViT-Mamba architecture"));
B.push(P([t("Fig. 3 compares the original ViT-B/16 with the modified network. The patch embedding uses a 16×16 kernel at stride 8, which gives 27×27 = 729 overlapping patch tokens; the position embedding is resized bicubically from 14×14 to 27×27. Four learnable register tokens [14], [15] are spread evenly through the sequence, because a Mamba block reads tokens in order. A bidirectional Mamba-2 block is inserted after ViT encoder layers 9, 10, 11 and 12, giving a 16-block encoder with 102.7 M parameters. The [CLS] token after the final LayerNorm is the 768-dimensional feature "), M("f"), t(" used by both classifiers.")]));

const WIDE2 = [IMG("flow_diagram.png", 4.2), FIGCAP("Fig. 3.", "Layer flow of (a) the original ViT-B/16 and (b) the proposed bit-plane ViT-Mamba. Every inserted block is residual with a zero-initialised output projection, so (b) starts as the pretrained bit-plane ViT.")];

// ---- section C (two columns): methodology C .. results text
const Cc = [];
Cc.push(H2("C. Bidirectional Mamba-2 block"));
Cc.push(P([t("Each inserted block (Fig. 4) applies LayerNorm and a linear projection that produces a gate "), M("Z"), t(", the scan inputs "), M("X,B,C"), t(" and a step size "), M(Dt), t(". A causal depthwise convolution and SiLU precede the selective scan of Mamba-2 [7]. For head "), M("j"), t(" with state "), M(htj, "∈", sup("ℝ", "64×64")), t(",")]));
Cc.push(EQ(M(htj, "=", sup("e", ["−", Dtj, sup("a", "j")]), ss("h", "t−1", "j"), "+", Dtj, xtj, sup(sub("B", "t"), "⊤"),
  ",  ", ss("y", "t", "j"), "=", htj, sub("C", "t"), "+", sub("D", "j"), xtj), "2"));
Cc.push(P([t("with "), M("Δ=", ...softplus(Dt, "+", sub("b", "Δ"))), t(" and "), M("a=", sup("e", sub("A", "log")), ">0"), t(". Because "), M("Δ"), t(", "), M("B"), t(" and "), M("C"), t(" depend on the input, the scan decides per token how much of the state to keep. The block runs one scan forward and one over the reversed sequence, each with its own parameters [8], adds them, applies a SiLU-gated RMSNorm and projects back to 768 dimensions. The output projection is initialised to zero, so each block starts as the identity and the hybrid starts as the pretrained bit-plane ViT. The scan uses the chunked SSD form (chunks of 32 tokens), written in plain PyTorch and run in 32-bit floating point.")], { indent: { firstLine: 0 } }));
Cc.push(IMG("mamba_block.png", 3.4), FIGCAP("Fig. 4.", "Inserted bidirectional Mamba-2 block: model width 768, inner width 1536, 24 heads of size 64, state size 64, scan chunk 32. The backward scan has its own convolution, Δ bias, decay and skip."));
Cc.push(H2("D. Background-robust training"));
Cc.push(P([t("Each training step shows every leaf twice with the same geometric and colour augmentation but different backgrounds: view "), M("A"), t(" is the original or a random background, and view "), M("B"), t(" is another random background or, with probability 0.25, the flat backdrop that background removal produces at inference. With logits "), M(sub("z", "A"), ",", sub("z", "B")), t(" and predictions "), M(sub("p", "A"), ",", sub("p", "B")), t(", the loss is")]));
Cc.push(EQ(M("ℒ=", frac("1", "2"), sb("CE", rb(sub("z", "A"), ",y"), "+CE", rb(sub("z", "B"), ",y")))));
Cc.push(EQ(M("+", frac("λ", "2"), sb("KL", rb(sub("p", "A"), "‖", sub("p", "B")), "+KL", rb(sub("p", "B"), "‖", sub("p", "A")))), "3"));
Cc.push(P([t("with label smoothing 0.1 and "), M("λ=1"), t(", so any information the background carries about the class is penalised directly, in the spirit of consistency training [19]. We use AdamW with weight decay 0.05 and a OneCycle schedule for 30 epochs, peak learning rates of "), M("2×", sup("10", "−5")), t(" for the pretrained encoder and the new Mamba blocks and "), M("2×", sup("10", "−4")), t(" for the patch embedding and the head, 8 leaves (16 views) per step with gradient accumulation over 2 steps, gradient clipping at 1, a class-balanced sampler drawing "), M("2N"), t(" leaves per epoch, and dropout 0.1. The checkpoint is chosen on the mean of clean and random-background validation accuracy.")], { indent: { firstLine: 0 } }));
Cc.push(H2("E. RBF-SVM and quantum-kernel SVM"));
Cc.push(P([t("After training, the feature "), M("f"), t(" is extracted for every image. Standardisation, PCA to 12 dimensions and min–max scaling are fitted on the training split only. An SVM with the RBF kernel [17]")]));
Cc.push(EQ(M("K", rb("x,x′"), "=exp", rb("−γ", sup(norm("x−x′"), "2"))), "4"));
Cc.push(P([t("is tuned over "), M("C∈", cb("0.1, 1, 10, 100")), t(" and "), M("γ∈", cb("scale, 0.01, 0.1, 1")), t(" on the validation split. As a comparison, a quantum-kernel SVM uses")], { indent: { firstLine: 0 } }));
Cc.push(EQ(M("K", rb("x,x′"), "=", sup(["|⟨φ", rb("x"), "|φ", rb("x′"), "⟩|"], "2")), "5"));
Cc.push(P([t("with a 12-qubit ZZ feature map [16], evaluated exactly on a statevector simulator.")], { indent: { firstLine: 0 } }));
Cc.push(H2("F. Implementation"));
Cc.push(P([t("The model is implemented in PyTorch. The Mamba code is in "), it("hybrid_mamba.py"), t(" (SSD scan, "), it("BiMamba2Block"), t(", and "), it("BitPlaneHybrid"), t(", which inserts the blocks and registers), the bit-plane ViT in "), it("train_bitplane_vit.py"), t(", the robust training in "), it("train_hybrid_robust.py"), t(" and the RBF and quantum SVMs in "), it("qsvm.py"), t(". Training the final model took 98 minutes on one cloud GPU. Algorithms 1–4 give the full procedure.")]));

const m9 = (...c) => M(...c); // inline math in algorithm lines
Cc.push(SP(), ALG("Algorithm 1: Bit-plane ViT-Mamba forward pass", [
  [[kb("Input: "), a9("image "), m9("I∈", sup(cb("0..255"), "3×224×224")), a9("; insertion set "), m9("ℐ=", cb("9,10,11,12"))]],
  [[kb("Output: "), a9("logits "), m9("z∈", sup("ℝ", "22")), a9(", feature "), m9("f∈", sup("ℝ", "768"))]],
  [[a9("1: "), m9(sub("B", "c,k"), "←⌊", sub("I", "c"), "/", sup("2", "k"), "⌋ mod 2,  k=4..7"), a9("   ▷ 12 planes")]],
  [[a9("2: "), m9("X←", sub("Conv", "16, s=8"), rb("B")), a9("   ▷ "), m9("X∈", sup("ℝ", "729×768"))]],
  [[a9("3: "), m9("X←", sb(sub("x", "cls"), ";X"), "+", sub("E", "pos"))]],
  [[a9("4: insert 4 register tokens evenly; "), m9("X←Dropout", rb("X"))]],
  [[a9("5: "), kb("for "), m9("ℓ=1"), kb(" to "), a9("12 "), kb("do")]],
  [[a9("6: "), m9("X←X+", sub("MHSA", "ℓ"), rb("LN", rb("X")))], 1],
  [[a9("7: "), m9("X←X+", sub("MLP", "ℓ"), rb("LN", rb("X")))], 1],
  [[a9("8: "), kb("if "), m9("ℓ∈ℐ"), kb(" then "), m9("X←", sub("BiMamba2", "ℓ"), rb("X")), a9("   ▷ Alg. 2")], 1],
  [[a9("9: "), m9("f←", sub("LN", "cls"), rb("X"), ";  z←", sub("W", "h"), "Dropout", rb("f"), "+", sub("b", "h"))]],
  [[a9("10: "), kb("return "), m9("z,f")]],
]), SP());
Cc.push(ALG("Algorithm 2: Bidirectional Mamba-2 block", [
  [[a9("1: "), kb("function "), a9("BiMamba2("), m9("U"), a9(")")]],
  [[a9("2: "), m9(sb("Z,XBC,", Dt), "←", sub("W", "in"), "LN", rb("U"))], 1],
  [[a9("3: "), m9("Y←Scan", rb("XBC,", Dt, ",fwd"), "+Flip", rb("Scan", rb("Flip", rb("XBC"), ",Flip", rb(Dt), ",bwd")))], 1],
  [[a9("4: "), m9("Y←RMSNorm", rb("Y⊙SiLU", rb("Z")))], 1],
  [[a9("5: "), kb("return "), m9("U+Dropout", rb(sub("W", "out"), "Y")), a9("   ▷ "), m9(sub("W", "out"), "=0"), a9(" at init")], 1],
  [[a9("6: "), kb("function "), a9("Scan("), m9("XBC,", Dt, ",d"), a9(")")]],
  [[a9("7: "), m9("XBC←SiLU", rb(ss("Conv1d", "k=4", "(d)"), rb("XBC"))), a9("; split "), m9("X,B,C")], 1],
  [[a9("8: "), m9("Δ←softplus", rb(Dt, "+", ss("b", "Δ", "(d)")), ";  a←", sup("e", ss("A", "log", "(d)")))], 1],
  [[a9("9: "), kb("for "), a9("each head "), m9("j"), a9(", with "), m9(ss("h", "0", "j"), "←0"), kb(" do")], 1],
  [[a9("10: "), kb("for "), m9("t=1"), kb(" to "), m9("L"), kb(" do")], 2],
  [[a9("11: "), m9(htj, "←", sup("e", ["−", Dtj, sup("a", "j")]), ss("h", "t−1", "j"), "+", Dtj, xtj, sup(sub("B", "t"), "⊤"))], 3],
  [[a9("12: "), m9(ss("y", "t", "j"), "←", htj, sub("C", "t"), "+", ss("D", "j", "(d)"), xtj)], 3],
  [[a9("13: "), kb("return "), m9("Y"), a9("   ▷ computed in chunked SSD form")], 1],
]), SP());
Cc.push(ALG("Algorithm 3: Background-robust training", [
  [[kb("Input: "), a9("leaves "), m9(rb("I,M,y")), a9(" with SAM masks "), m9("M"), a9("; "), m9("E=30, λ=1")]],
  [[kb("Output: "), a9("parameters "), m9(sup("θ", "*"))]],
  [[a9("1: load ImageNet ViT-B/16; fold RGB weights into the bit-plane conv; new Mamba blocks with "), m9(sub("W", "out"), "=0")]],
  [[a9("2: "), kb("for "), a9("epoch "), m9("=1"), kb(" to "), m9("E"), kb(" do")]],
  [[a9("3: "), kb("for "), a9("each batch of 8 leaves from the class-balanced sampler "), kb("do")], 1],
  [[a9("4: "), m9("A←"), a9(" leaf on a random background (prob. 0.7) or original")], 2],
  [[a9("5: "), m9("B←"), a9(" leaf on flat backdrop (prob. 0.25) or another random background")], 2],
  [[a9("6: apply the same crop, flip, rotation and jitter to "), m9("A"), a9(" and "), m9("B")], 2],
  [[a9("7: "), m9(sub("z", "A"), ",", sub("z", "B"), "←"), a9(" forward passes (Alg. 1)")], 2],
  [[a9("8: compute "), m9("ℒ"), a9(" by (3); backpropagate")], 2],
  [[a9("9: every 2 batches: clip "), m9("‖∇‖≤1"), a9(", AdamW step, OneCycle step")], 2],
  [[a9("10: "), m9("v←", frac("1", "2"), sb("acc", rb("val"), "+acc", rb("val, random bg")))], 1],
  [[a9("11: "), kb("if "), m9("v"), a9(" is the best so far "), kb("then "), m9(sup("θ", "*"), "←θ")], 1],
  [[a9("12: "), kb("return "), m9(sup("θ", "*"))]],
]), SP());
Cc.push(ALG("Algorithm 4: RBF-SVM on ViT-Mamba features", [
  [[kb("Input: "), m9(sup("θ", "*")), a9("; train, validation and test images")]],
  [[kb("Output: "), a9("test predictions")]],
  [[a9("1: "), m9("F←f", rb(sup("θ", "*"), ",I")), a9(" for every image (Alg. 1)")]],
  [[a9("2: fit standardise → PCA-12 → min–max on train; apply to all splits")]],
  [[a9("3: "), kb("for "), m9("C∈", cb("0.1,1,10,100"), ", γ∈", cb("scale,0.01,0.1,1")), kb(" do")]],
  [[a9("4: fit SVC with "), m9("K", rb("x,x′"), "=exp", rb("−γ", sup(norm("x−x′"), "2"))), a9(" on train; record validation accuracy")], 1],
  [[a9("5: refit with the best "), m9(rb(sup("C", "*"), ",", sup("γ", "*"))), a9("; predict the test split once")]],
]), SP());

Cc.push(H1("V. Results"));
Cc.push(H2("A. Test accuracy and background shift"));
Cc.push(P([t("Table II compares the final model with its two predecessors and the RGB ViT-B/16. The RGB ViT has the highest clean accuracy, 96.90%, and the bit-plane input costs 1.3 to 2.5 points on clean images. Without the robustness scheme both bit-plane models collapse when the background changes: the ViT-Mamba hybrid scores 95.57% on the original images but 14.6% on patterned and 10.0% on real-photograph backgrounds. The final model keeps 92.9% on patterned and 69.1% on real-photograph backgrounds while losing 0.9 points on clean images. Its macro one-vs-rest ROC-AUC is 0.998 and it misses 19 of 335 diseased test leaves while raising 6 false alarms among 342 healthy ones.")]));
Cc.push(...TABCAP("II", "Test Accuracy (%) on Original Images and on Unseen Backgrounds"), TABLE([
  ["Model", "Original", "Species", "Patterns", "Real photos"],
  ["ViT-B/16 (RGB)", "96.90", "99.26", "–", "–"],
  ["Bit-plane ViT (8 bits)", "94.39", "98.38", "17.3", "11.2"],
  ["ViT-Mamba (8 bits)", "95.57", "99.11", "14.6", "10.0"],
  [[s8("ViT-Mamba robust (final)", { bold: true })], "94.68", "98.08", [s8("92.9", { bold: true })], [s8("69.1", { bold: true })]],
], [1840, 800, 800, 800, 800]), SP());
Cc.push(H2("B. Ablation of the robust ViT-Mamba"));
Cc.push(P([t("Table III changes one factor at a time. Random backgrounds, the consistency loss and registers alone raise real-photo accuracy from 10.0% to 40.2%. Keeping only the top four bit planes is the largest single gain (to 62.8%). Stride-8 patches raise clean accuracy to 95.42%. A fully class-balanced sampler then overfits to the training backgrounds (48.4%), and dropout 0.1 on that model gives the best real-photo result, 69.1%.")]));
Cc.push(...TABCAP("III", "Ablation: Test Accuracy (%) of Robust ViT-Mamba Variants"), TABLE([
  ["Variant", "Original", "Patterns", "Real photos"],
  ["Robust, 8 bit planes, stride 16", "89.66", "86.0", "40.2"],
  ["+ top 4 bit planes", "93.50", "91.3", "62.8"],
  ["    + 24×24 overlapping kernel", "89.81", "86.0", "64.5"],
  ["    + stride 8", "95.42", "94.4", "62.3"],
  ["        + balanced sampler ×2", "94.53", "93.1", "48.4"],
  ["        + balance power 0.5 ×2", "95.13", "92.6", "47.1"],
  ["        + balanced ×2 + dropout 0.1", "94.68", "92.9", [s8("69.1", { bold: true })]],
], [2640, 800, 800, 800]), SP());
Cc.push(H2("C. RBF-SVM and quantum-kernel SVM"));
Cc.push(P([t("Table IV applies the three classifiers to the final model's features. The RBF-SVM (selected "), M("C=1"), t(", "), M("γ="), t("scale) and the quantum-kernel SVM reach the same level as the linear head; neither kernel adds accuracy once the features are learned. The same holds for the earlier bit-plane ViT, where the RBF-SVM scored 93.65% and the quantum-kernel SVM 93.35%, so we find no quantum advantage at this scale.")]));
Cc.push(...TABCAP("IV", "Classifiers on the Final ViT-Mamba Features (Test Split)"), TABLE([
  ["Classifier", "Class", "Species", "Healthy/dis.", "Missed"],
  ["Linear head", "94.68", "98.08", "96.31", "19/335"],
  ["RBF-SVM", "94.53", "97.93", "96.31", "20/335"],
  ["Quantum-kernel SVM", "94.68", "98.08", "96.16", "21/335"],
], [1640, 800, 800, 1000, 800]), SP());
Cc.push(H2("D. Feature quality"));
Cc.push(P([t("Table V reports cluster-validity indices of the test features. Raw pixels hardly separate the classes (silhouette −0.07); the 768-dimensional ViT-Mamba features reach a silhouette of 0.49, and k-means on them recovers the classes with an adjusted Rand index of 0.91. A linear classifier on the features scores 94.7 ± 1.5% in 5-fold cross-validation.")]));
Cc.push(...TABCAP("V", "Cluster Validity of Test-Split Representations"), TABLE([
  ["Index", "Raw pixels", "ViT-Mamba features"],
  ["Silhouette (true labels) ↑", "−0.069", "0.494"],
  ["Calinski–Harabasz ↑", "34.6", "119.1"],
  ["Davies–Bouldin ↓", "3.62", "0.92"],
  ["k-means ARI ↑", "0.206", "0.907"],
  ["k-means NMI ↑", "0.474", "0.937"],
  ["k-means purity ↑", "0.424", "0.945"],
  ["5-fold CV accuracy ↑", "72.7%", "94.7%"],
], [2240, 1200, 1600]), SP());
Cc.push(H2("E. Training behaviour and errors"));
Cc.push(P([t("Fig. 5 shows the training curves: validation accuracy on random backgrounds follows clean validation accuracy, and the consistency term stays below 0.15 throughout. The confusion matrices in Fig. 6 show that most clean errors are between the healthy and diseased leaves of the same species (Lemon, Jatropha, Jamun). On real-photograph backgrounds the errors concentrate in one column: many leaves are predicted as Guava diseased, so the remaining background reliance takes the form of a single default class. Fig. 7 shows Grad-CAM [20] and Chefer et al. [21] maps, with Mamba blocks handled through their hidden attention matrices [22]. The Chefer maps of the final model fall mostly on lesions on the leaf, on both backgrounds; the Grad-CAM maps are noisier, and on the real-photo background the final model mistakes the guava leaf for diseased Jamun.")]));

const WIDE3 = [
  IMG("training_curves.png", 6.2), FIGCAP("Fig. 5.", "Training curves of the two final ViT-Mamba runs (best validation accuracy and best real-photo accuracy, the latter being the final model)."),
  IMG("confusion_final.png", 4.8), FIGCAP("Fig. 6.", "Confusion matrices of the final model on the original test images (left, 94.7%) and on the same leaves with unseen real-photograph backgrounds (right, 69.1%)."),
];

// ---- section D (two columns): last figures, conclusion, references
const D = [];
D.push(IMG("gradcam_examples.png", 3.4), FIGCAP("Fig. 7.", "Grad-CAM and Chefer et al. relevance maps for two diseased leaves, on the original backdrop and on a real-photograph background. Columns 2–3: best-validation model; columns 4–5: final model."));
D.push(IMG("roc.png", 3.4), FIGCAP("Fig. 8.", "ROC curves of the final model on the test split (macro AUC 0.998)."));
D.push(H1("VI. Conclusion"));
D.push(P([t("Inserting four bidirectional Mamba-2 blocks into a pretrained bit-plane ViT-B/16 gives a hybrid that starts from the pretrained network and reaches 94.68% on a 22-class leaf disease task. Training it with random backgrounds, a two-view consistency loss, registers, class-balanced sampling and dropout, and keeping only the four most significant bit planes, raised accuracy on unseen real-photograph backgrounds from 10.0% to 69.1%. RBF and quantum-kernel SVMs on its features match but do not exceed its linear head. The background test still uses laboratory leaves pasted onto photographs, so accuracy on true field images remains to be measured; in-field images for the same 12 species are the next step.")]));
D.push(H1("References"));
const REFS = [
  ["S. P. Mohanty, D. P. Hughes, and M. Salathé, “Using deep learning for image-based plant disease detection,” ", "Frontiers in Plant Science", ", vol. 7, p. 1419, 2016."],
  ["K. P. Ferentinos, “Deep learning models for plant disease detection and diagnosis,” ", "Computers and Electronics in Agriculture", ", vol. 145, pp. 311–318, 2018."],
  ["J. G. A. Barbedo, “Factors influencing the use of deep learning for plant disease recognition,” ", "Biosystems Engineering", ", vol. 172, pp. 84–91, 2018."],
  ["D. Singh, N. Jain, P. Jain, P. Kayal, S. Kumawat, and N. Batra, “PlantDoc: A dataset for visual plant disease detection,” in ", "Proc. ACM IKDD CoDS and COMAD", ", 2020, pp. 249–253."],
  ["A. Dosovitskiy et al., “An image is worth 16x16 words: Transformers for image recognition at scale,” in ", "Proc. ICLR", ", 2021."],
  ["A. Gu and T. Dao, “Mamba: Linear-time sequence modeling with selective state spaces,” arXiv:2312.00752, 2023.", "", ""],
  ["T. Dao and A. Gu, “Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality,” in ", "Proc. ICML", ", 2024."],
  ["L. Zhu, B. Liao, Q. Zhang, X. Wang, W. Liu, and X. Wang, “Vision Mamba: Efficient visual representation learning with bidirectional state space model,” in ", "Proc. ICML", ", 2024."],
  ["Y. Liu et al., “VMamba: Visual state space model,” in ", "Proc. NeurIPS", ", 2024."],
  ["A. Hatamizadeh and J. Kautz, “MambaVision: A hybrid Mamba-Transformer vision backbone,” in ", "Proc. CVPR", ", 2025."],
  ["S. S. Chouhan, U. P. Singh, A. Kaul, and S. Jain, “A database of leaf images: Practice towards plant conservation with plant pathology,” Mendeley Data, v1, 2019.", "", ""],
  ["D. P. Hughes and M. Salathé, “An open access repository of images on plant health to enable the development of mobile disease diagnostics,” arXiv:1511.08060, 2015.", "", ""],
  ["E. C. Too, L. Yujian, S. Njuki, and L. Yingchun, “A comparative study of fine-tuning deep learning models for plant disease identification,” ", "Computers and Electronics in Agriculture", ", vol. 161, pp. 272–279, 2019."],
  ["T. Darcet, M. Oquab, J. Mairal, and P. Bojanowski, “Vision transformers need registers,” in ", "Proc. ICLR", ", 2024."],
  ["F. Wang et al., “Mamba-R: Vision Mamba also needs registers,” arXiv preprint, 2024.", "", ""],
  ["V. Havlíček et al., “Supervised learning with quantum-enhanced feature spaces,” ", "Nature", ", vol. 567, pp. 209–212, 2019."],
  ["C. Cortes and V. Vapnik, “Support-vector networks,” ", "Machine Learning", ", vol. 20, no. 3, pp. 273–297, 1995."],
  ["A. Kirillov et al., “Segment anything,” in ", "Proc. ICCV", ", 2023."],
  ["D. Hendrycks, N. Mu, E. D. Cubuk, B. Zoph, J. Gilmer, and B. Lakshminarayanan, “AugMix: A simple data processing method to improve robustness and uncertainty,” in ", "Proc. ICLR", ", 2020."],
  ["R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, “Grad-CAM: Visual explanations from deep networks via gradient-based localization,” in ", "Proc. ICCV", ", 2017."],
  ["H. Chefer, S. Gur, and L. Wolf, “Transformer interpretability beyond attention visualization,” in ", "Proc. CVPR", ", 2021."],
  ["A. Ali, I. Zimerman, and L. Wolf, “The hidden attention of Mamba models,” arXiv:2403.01590, 2024.", "", ""],
];
REFS.forEach(([a, b, c], i) => D.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, indent: { left: 400, hanging: 400 },
  tabStops: [{ type: TabStopType.LEFT, position: 400 }], spacing: { after: 20 },
  children: [t(`[${i + 1}]\t`, { size: 16 }), t(a, { size: 16 }), ...(b ? [t(b, { size: 16, italics: true })] : []), ...(c ? [t(c, { size: 16 })] : [])] })));

// ================================================================== assemble
const one = (children, first = false) => ({ properties: { page: PAGE, ...(first ? {} : { type: SectionType.CONTINUOUS }),
  column: { count: 1 } }, children });
const two = (children) => ({ properties: { page: PAGE, type: SectionType.CONTINUOUS, column: { count: 2, space: COL_SPACE } }, children });

const doc = new Document({
  creator: "Akshat Balariya",
  title: "Bit-Plane Vision Transformer with Bidirectional Mamba-2 Blocks for Background-Robust Leaf Disease Classification",
  styles: {
    default: { document: { run: { font: FONT, size: 20 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 20, bold: false, color: "000000" },
        paragraph: { alignment: AlignmentType.CENTER, spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 20, bold: false, italics: true, color: "000000" },
        paragraph: { spacing: { before: 120, after: 60 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
    alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 360, hanging: 200 } } } }] }] },
  sections: [one(title, true), two(A), one(WIDE1), two(B), one(WIDE2), two(Cc), one(WIDE3), two(D)],
});

Packer.toBuffer(doc).then((buf) => {
  const out = path.join(__dirname, "ViT_Mamba_IEEE_paper.docx");
  fs.writeFileSync(out, buf);
  console.log("wrote", out, (buf.length / 1e6).toFixed(2), "MB");
});
