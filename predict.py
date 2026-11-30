"""Run the full hybrid pipeline on new leaf photos.

    photo --resize 224, uint8--> Bit-Plane ViT --768-d CLS--> standardise -> PCA-12
          --> 12-qubit ZZ fidelity kernel vs the training set --> SVC --> class

The Bit-Plane ViT's own linear head is also evaluated on the same features and
reported as a second opinion, with softmax confidences.

    python predict.py leaf.jpg                      # one or more images
    python predict.py --check 40                    # reproduce saved test predictions

Preprocessing is exactly the evaluation transform used in training (Resize to
224 x 224, kept as uint8 for the bit-plane split), so a test-split image gets the
same prediction here as it did in the reported results -- `--check` verifies that.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector
from qiskit_machine_learning.kernels import FidelityStatevectorKernel

import prepare_data as pdata
from qsvm import apply_reducer
from train_bitplane_vit import BitPlaneViT, build_transforms

VIT_CKPT = Path("models/bitplane_vit_p8_fold_e30.pt")
QSVM_MODEL = Path("models/qsvm_pca12_r2_e30_model.joblib")


def pretty(class_name: str) -> tuple[str, str]:
    species, cond = pdata.split_label(class_name)
    return species.replace("_", " "), cond


class LeafPipeline:
    def __init__(self, vit_ckpt=VIT_CKPT, qsvm_model=QSVM_MODEL, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.use_amp = self.device.type == "cuda"
        self.amp_dtype = (torch.bfloat16 if self.use_amp and torch.cuda.is_bf16_supported()
                          else torch.float16)

        ck = torch.load(vit_ckpt, map_location="cpu", weights_only=False)
        self.class_names = ck["class_names"]
        # pretrained=False: every weight comes from the checkpoint, no ImageNet download
        self.vit = BitPlaneViT(len(self.class_names), ck["planes"], ck["plane_init"], pretrained=False)
        self.vit.load_state_dict(ck["model_state"])
        self.vit.to(self.device).eval()
        self.transform = build_transforms(ck["img_size"], train=False)

        q = joblib.load(qsvm_model)
        assert list(q["class_names"]) == list(self.class_names), "ViT and QSVM disagree on classes"
        self.reducer, self.svc, self.bandwidth = q["reducer"], q["svc"], q["bandwidth"]
        self.svc.decision_function_shape = "ovo"     # raw pairwise scores, for vote counts
        self.n_train = len(q["X_train_reduced"])
        # A precomputed-kernel SVC only ever reads the kernel at its support vectors
        # (every other dual coefficient is zero), so only those 632 states are needed.
        self.sv_idx = self.svc.support_
        self.sv_scaled = q["X_train_reduced"][self.sv_idx] * self.bandwidth * np.pi
        fmap = zz_feature_map(q["qubits"], reps=q["reps"], entanglement=q["entanglement"])
        self.fmap, self.qubits = fmap, q["qubits"]
        # |phi(x_sv)> for every support vector, built once (632 x 4,096 amplitudes).
        # K(x, x_sv) = |<phi(x_sv)|phi(x)>|^2 -- the same fidelity Qiskit's
        # FidelityStatevectorKernel computes; check_kernel() confirms they match.
        self.sv_states = np.stack([self._state(v) for v in self.sv_scaled])

    # ------------------------------------------------------------------ steps --
    @torch.no_grad()
    def vit_forward(self, images: list[Image.Image]):
        x = torch.stack([self.transform(im.convert("RGB")) for im in images]).to(self.device)
        with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
            feats = self.vit.features(x)
            logits = self.vit.vit.heads(feats)
        return feats.float().cpu().numpy(), torch.softmax(logits.float(), 1).cpu().numpy()

    def _state(self, x):
        return Statevector(self.fmap.assign_parameters(x)).data

    def quantum_kernel(self, z):
        """Fidelity kernel between scaled reduced features z and the support vectors."""
        psi = np.stack([self._state(v) for v in z])
        return np.abs(psi.conj() @ self.sv_states.T) ** 2

    def check_kernel(self, z):
        ref = FidelityStatevectorKernel(feature_map=self.fmap).evaluate(z, self.sv_scaled)
        return float(np.abs(ref - self.quantum_kernel(z)).max())

    def qsvm_predict(self, feats: np.ndarray):
        z = apply_reducer(self.reducer, feats) * self.bandwidth * np.pi
        K = np.zeros((len(z), self.n_train))
        K[:, self.sv_idx] = self.quantum_kernel(z)
        pred = self.svc.predict(K)
        # one-vs-one votes: with 22 classes the winner can take at most 21
        votes = self._ovo_votes(self.svc.decision_function(K))
        return pred, votes

    def _ovo_votes(self, dec):
        """dec: (n, k(k-1)/2) one-vs-one scores, pairs ordered (0,1), (0,2), ... ;
        a positive score is a vote for the first class of the pair."""
        n_cls = len(self.svc.classes_)
        votes = np.zeros((len(dec), n_cls), int)
        rows, k = np.arange(len(dec)), 0
        for i in range(n_cls):
            for j in range(i + 1, n_cls):
                votes[rows, np.where(dec[:, k] > 0, i, j)] += 1
                k += 1
        return votes

    # ---------------------------------------------------------------- public --
    def predict(self, images):
        single = isinstance(images, Image.Image)
        images = [images] if single else list(images)
        t0 = time.time()
        feats, probs = self.vit_forward(images)
        t1 = time.time()
        q_pred, votes = self.qsvm_predict(feats)
        t2 = time.time()

        out = []
        for i in range(len(images)):
            c = self.class_names[int(q_pred[i])]
            species, cond = pretty(c)
            top = np.argsort(probs[i])[::-1][:5]
            h = int(np.argmax(probs[i]))
            out.append({
                "class": c, "species": species, "condition": cond,
                "qsvm_votes": int(votes[i, q_pred[i]]), "qsvm_max_votes": len(self.class_names) - 1,
                "vit_class": self.class_names[h], "vit_confidence": float(probs[i, h]),
                "vit_top5": [(self.class_names[j], float(probs[i, j])) for j in top],
                "agree": self.class_names[h] == c,
                "seconds_vit": (t1 - t0) / len(images), "seconds_qsvm": (t2 - t1) / len(images),
            })
        return out[0] if single else out


def describe(r: dict) -> str:
    vs, vc = pretty(r["vit_class"])
    lines = [
        f"  QSVM (final)   : {r['species']} - {r['condition']}   "
        f"({r['qsvm_votes']}/{r['qsvm_max_votes']} pairwise votes)",
        f"  ViT head       : {vs} - {vc}   ({r['vit_confidence']*100:.1f}% confidence)",
        f"  models agree   : {'yes' if r['agree'] else 'NO - treat with caution'}",
        f"  time           : ViT {r['seconds_vit']*1000:.0f} ms, QSVM {r['seconds_qsvm']*1000:.0f} ms",
    ]
    return "\n".join(lines)


def check(pipe: LeafPipeline, n: int):
    """Re-run n test-split images from scratch and compare with the saved predictions."""
    samples, class_names, _ = pdata.load_sources("data/leafdata_320")
    assert class_names == list(pipe.class_names)
    _, _, te_i = pdata.stratified_indices([y for _, y in samples], 0.15, 0.15, seed=42)
    saved_q = np.load("models/qsvm_pca12_r2_e30_preds.npz")["y_pred"]
    saved_v = np.load("models/bitplane_vit_p8_fold_e30_preds.npz")["y_pred"]
    pick = np.linspace(0, len(te_i) - 1, n).astype(int)
    imgs = [Image.open(samples[te_i[k]][0]) for k in pick]
    res = pipe.predict(imgs)
    name_to_id = {c: i for i, c in enumerate(class_names)}
    q_ok = sum(name_to_id[r["class"]] == saved_q[k] for r, k in zip(res, pick))
    v_ok = sum(name_to_id[r["vit_class"]] == saved_v[k] for r, k in zip(res, pick))
    true_ok = sum(name_to_id[r["class"]] == samples[te_i[k]][1] for r, k in zip(res, pick))
    print(f"reproduced saved QSVM predictions : {q_ok}/{n}")
    print(f"reproduced saved ViT predictions  : {v_ok}/{n}")
    print(f"QSVM correct on these images      : {true_ok}/{n}")
    z = apply_reducer(pipe.reducer, pipe.vit_forward(imgs[:5])[0]) * pipe.bandwidth * np.pi
    print(f"max |kernel - Qiskit kernel|      : {pipe.check_kernel(z):.2e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", help="leaf photos to classify")
    ap.add_argument("--check", type=int, default=0, help="verify against N saved test predictions")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if not a.images and not a.check:
        ap.error("give at least one image, or --check N")

    t = time.time()
    pipe = LeafPipeline(device="cpu" if a.cpu else None)
    print(f"loaded pipeline on {pipe.device} in {time.time() - t:.1f}s "
          f"({pipe.qubits} qubits, {len(pipe.sv_idx)} support vectors)\n")
    if a.check:
        check(pipe, a.check)
    for p in a.images:
        print(Path(p).name)
        print(describe(pipe.predict(Image.open(p))))
        print()


if __name__ == "__main__":
    main()
