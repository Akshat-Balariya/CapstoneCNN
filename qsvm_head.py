"""Apply a saved quantum-kernel SVM (qsvm.py *_model.joblib) to new feature vectors.

Same computation as predict.LeafPipeline, but independent of which network made
the features, so it works for the plain bit-plane ViT and the hybrids alike.
K(x, sv) = |<phi(sv)|phi(x)>|^2 on the exact statevector, support vectors only
(every other training point has a zero dual coefficient).
"""

from __future__ import annotations

import joblib
import numpy as np
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector

from qsvm import apply_reducer


class QSVMHead:
    def __init__(self, path):
        q = joblib.load(path)
        self.reducer, self.svc, self.bandwidth = q["reducer"], q["svc"], q["bandwidth"]
        self.svc.decision_function_shape = "ovr"
        self.n_train, self.sv_idx = len(q["X_train_reduced"]), self.svc.support_
        self.fmap = zz_feature_map(q["qubits"], reps=q["reps"], entanglement=q["entanglement"])
        sv = q["X_train_reduced"][self.sv_idx] * self.bandwidth * np.pi
        self.sv_states = np.stack([self._state(v) for v in sv])

    def _state(self, x):
        return Statevector(self.fmap.assign_parameters(x)).data

    def kernel(self, feats):
        """(n, n_support) fidelity kernel between new features and the support vectors."""
        z = apply_reducer(self.reducer, feats) * self.bandwidth * np.pi
        psi = np.stack([self._state(v) for v in z])
        return np.abs(psi.conj() @ self.sv_states.T) ** 2

    def predict(self, feats):
        """-> (predicted class, one-vs-rest decision scores, kernel rows)."""
        k = self.kernel(feats)
        full = np.zeros((len(k), self.n_train))
        full[:, self.sv_idx] = k
        return self.svc.predict(full), self.svc.decision_function(full), k
