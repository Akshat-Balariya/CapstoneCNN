"""Stage 2 of the hybrid pipeline: a quantum-kernel SVM on bit-plane ViT features.

    768-d CLS embedding  --standardise-->  --PCA/LDA-->  n_qubits dims
        --scale to [0, bandwidth*pi]-->  ZZ feature map |phi(x)>
        --> K(x, x') = |<phi(x)|phi(x')>|^2  --> SVC(kernel="precomputed")

The kernel is the fidelity between two data-encoded quantum states, emulated
exactly on Qiskit's statevector simulator (FidelityStatevectorKernel) -- no
shot noise, so the numbers reflect the kernel itself, not sampling error.

Why the dimensionality reduction: statevector cost is 2^n per sample, and ZZ
kernels over many qubits suffer exponential concentration (every off-diagonal
entry -> 0, the Gram matrix -> identity, and the SVM memorises). 8-12 qubits is
the practical range. LDA is the default because, unlike PCA, it keeps the
directions that separate classes rather than the ones with the most variance.

Why the bandwidth sweep: it is the single knob that decides whether the kernel
is useful or concentrated. It and C are chosen on the validation split only;
the test split is touched once, at the end.

A classical RBF-SVM on the *same* reduced features is fit alongside, so any
quantum/classical difference is down to the kernel and nothing else.

    python qsvm.py                                  # 10 qubits, LDA
    python qsvm.py --qubits 8 --reduce pca --reps 1
    python qsvm.py --qubits 12 --reduce pca --bandwidths 0.05 --Cs 10   # refit chosen setting, no sweep

Also saves models/<stem>_model.joblib (scalers, PCA/LDA, fitted SVC, reduced
training set) so new images can be classified later.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
from qiskit.circuit.library import zz_feature_map
from qiskit_machine_learning.kernels import FidelityStatevectorKernel
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

import prepare_data as pdata

BANDWIDTHS = (0.05, 0.1, 0.2, 0.4, 0.7, 1.0)
CS = (0.1, 1.0, 10.0, 100.0)
GAMMAS = ("scale", 0.01, 0.1, 1.0)


def fit_reducer(Xtr, ytr, method, n):
    """standardise -> PCA/LDA -> [0, 1], all fitted on training features only."""
    std = StandardScaler().fit(Xtr)
    red = (LinearDiscriminantAnalysis(n_components=n) if method == "lda"
           else PCA(n_components=n, random_state=42))
    red.fit(std.transform(Xtr), ytr)
    mm = MinMaxScaler((0.0, 1.0), clip=True).fit(red.transform(std.transform(Xtr)))
    return std, red, mm


def apply_reducer(reducer, X):
    std, red, mm = reducer
    return mm.transform(red.transform(std.transform(X)))


def reduce(Xtr, ytr, others, method, n):
    reducer = fit_reducer(Xtr, ytr, method, n)
    return apply_reducer(reducer, Xtr), [apply_reducer(reducer, X) for X in others]


def metrics(y_pred, y_true, class_names):
    species = np.array([pdata.split_label(c)[0] for c in class_names])
    healthy = np.array([pdata.is_healthy(c) for c in class_names])
    th, ph = healthy[y_true], healthy[y_pred]
    return {"class_acc": float((y_pred == y_true).mean()),
            "species_acc": float((species[y_pred] == species[y_true]).mean()),
            "binary_acc": float((th == ph).mean()),
            "missed": int((~th & ph).sum()), "n_diseased": int((~th).sum()),
            "alarms": int((th & ~ph).sum()), "n_healthy": int(th.sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="models/bitplane_vit_p8_fold_features.npz")
    ap.add_argument("--qubits", type=int, default=10)
    ap.add_argument("--reduce", default="lda", choices=["lda", "pca"])
    ap.add_argument("--reps", type=int, default=2, help="ZZ feature-map repetitions")
    ap.add_argument("--entanglement", default="linear", choices=["linear", "full", "circular"])
    ap.add_argument("--tag", default=None, help="file name suffix, e.g. 'e30'")
    ap.add_argument("--bandwidths", type=float, nargs="+", default=list(BANDWIDTHS),
                    help="bandwidths to sweep; pass one value to skip the sweep")
    ap.add_argument("--Cs", type=float, nargs="+", default=list(CS), help="SVC C values to sweep")
    a = ap.parse_args()

    d = np.load(a.features, allow_pickle=True)
    class_names = [str(c) for c in d["class_names"]]
    ytr, yva, yte = d["y_train"], d["y_val"], d["y_test"]
    n = min(a.qubits, len(class_names) - 1) if a.reduce == "lda" else a.qubits
    reducer = fit_reducer(d["X_train"], ytr, a.reduce, n)
    Xtr, Xva, Xte = (apply_reducer(reducer, d[k]) for k in ("X_train", "X_val", "X_test"))
    print(f"features  {d['X_train'].shape[1]}-d -> {n} ({a.reduce.upper()})  | "
          f"train {len(ytr):,} val {len(yva):,} test {len(yte):,}")

    fmap = zz_feature_map(n, reps=a.reps, entanglement=a.entanglement)
    print(f"circuit   ZZ feature map, {n} qubits, reps={a.reps}, {a.entanglement} entanglement, "
          f"depth {fmap.decompose().depth()}, statevector dim 2^{n} = {2**n:,}\n")
    kernel = FidelityStatevectorKernel(feature_map=fmap)

    # ------------------------------------------------ quantum kernel sweep --
    print(f"{'bandwidth':>9s} {'off-diag mean':>14s} {'best C':>7s} {'val acc':>8s} {'secs':>6s}")
    best = {"acc": -1}
    t_all = time.time()
    for bw in a.bandwidths:
        t0 = time.time()
        s = bw * np.pi
        Ktr = kernel.evaluate(Xtr * s)
        Kva = kernel.evaluate(Xva * s, Xtr * s)
        off = (Ktr.sum() - np.trace(Ktr)) / (Ktr.size - len(Ktr))
        accs = {C: SVC(kernel="precomputed", C=C).fit(Ktr, ytr).score(Kva, yva) for C in a.Cs}
        C = max(accs, key=accs.get)
        print(f"{bw:9.2f} {off:14.4f} {C:7g} {accs[C]*100:7.2f}% {time.time()-t0:6.1f}")
        if accs[C] > best["acc"]:
            best = {"acc": accs[C], "bw": bw, "C": C, "Ktr": Ktr}
    q_mins = (time.time() - t_all) / 60

    s = best["bw"] * np.pi
    Kte = kernel.evaluate(Xte * s, Xtr * s)
    qsvm = SVC(kernel="precomputed", C=best["C"]).fit(best["Ktr"], ytr)
    q_pred = qsvm.predict(Kte)
    q = metrics(q_pred, yte, class_names)

    # --------------------------------------------- classical RBF reference --
    rbf_best = max(((C, g, SVC(kernel="rbf", C=C, gamma=g).fit(Xtr, ytr).score(Xva, yva))
                    for C in CS for g in GAMMAS), key=lambda t: t[2])
    rbf = SVC(kernel="rbf", C=rbf_best[0], gamma=rbf_best[1]).fit(Xtr, ytr)
    r_pred = rbf.predict(Xte)
    r = metrics(r_pred, yte, class_names)

    # --------------------------------------------------------------- report --
    head_json = Path(a.features.replace("_features.npz", "_results.json"))
    head = json.loads(head_json.read_text())["test"] if head_json.exists() else None

    print(f"\nselected  bandwidth {best['bw']} (x pi), C {best['C']}   "
          f"| val {best['acc']*100:.2f}% | {len(qsvm.support_):,} support vectors")
    print(f"\n{'='*72}\nTEST ({len(yte)} images, {len(class_names)} classes)")
    print(f"{'model':32s} {'class':>7s} {'species':>8s} {'binary':>7s} {'missed':>8s} {'alarms':>8s}")
    print("-" * 72)
    rows = [("QSVM (ZZ fidelity kernel)", q), ("classical RBF-SVM, same feats", r)]
    if head:
        rows.append(("bit-plane ViT linear head", head))
    for name, m in rows:
        print(f"{name:32s} {m['class_acc']*100:6.2f}% {m['species_acc']*100:7.2f}% "
              f"{m['binary_acc']*100:6.2f}% {m['missed']:4d}/{m['n_diseased']:<3d} "
              f"{m['alarms']:4d}/{m['n_healthy']:<3d}")
    print("=" * 72)

    out = Path("models")
    stem = f"qsvm_{a.reduce}{n}_r{a.reps}" + (f"_{a.tag}" if a.tag else "")
    np.savez(out / f"{stem}_preds.npz", y_pred=q_pred, y_true=yte,
             class_names=np.array(class_names))
    (out / f"{stem}_results.json").write_text(json.dumps({
        "arch": "bitplane_vit + qsvm", "features": a.features, "qubits": n,
        "reduce": a.reduce, "reps": a.reps, "entanglement": a.entanglement,
        "bandwidth": best["bw"], "C": best["C"], "val_acc": best["acc"],
        "n_support": int(len(qsvm.support_)), "sweep_minutes": q_mins,
        "test": q, "rbf_reference": {"C": rbf_best[0], "gamma": rbf_best[1], "test": r},
    }, indent=2), encoding="utf-8")
    print(f"results -> {out / f'{stem}_results.json'}")

    # Everything needed to classify a new image's 768-d CLS feature. A precomputed-
    # kernel SVC scores a new point against *every* training point, so the reduced
    # training set is saved too (3,148 x 12 floats -- small).
    joblib.dump({"reducer": reducer, "svc": qsvm, "X_train_reduced": Xtr,
                 "bandwidth": best["bw"], "qubits": n, "reps": a.reps,
                 "entanglement": a.entanglement, "class_names": class_names,
                 "features": a.features}, out / f"{stem}_model.joblib")
    print(f"model   -> {out / f'{stem}_model.joblib'}")


if __name__ == "__main__":
    main()
