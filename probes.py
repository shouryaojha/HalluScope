"""Numerical inference for fitted HalluScope probes. Bundles contain no pickle data."""
import json
from pathlib import Path

import numpy as np


APP_DIR = Path(__file__).resolve().parent
DEFAULT_BUNDLE = APP_DIR / "artifacts" / "probes.npz"
SCHEMA = 1
N_LAYERS, HIDDEN_SIZE = 28, 1536


class ProbeBank:
    """A distinct standardized logistic regression for every (prefix, layer)."""

    def __init__(self, coefficients, intercepts, metadata):
        self.metadata = metadata
        self.prefixes = tuple(metadata["prefixes"])
        self._coefficients = coefficients
        self._intercepts = intercepts
        if (metadata["schema"] != SCHEMA or not self.prefixes or self.prefixes[0] != 1
                or self.prefixes != tuple(sorted(set(self.prefixes)))
                or metadata["layers"] != list(range(1, N_LAYERS + 1))
                or metadata["labels"] != {"0": "hallucinated", "1": "true"}):
            raise ValueError("Unsupported probe bundle metadata; train a new bundle.")
        if (coefficients.shape != (len(self.prefixes), N_LAYERS, HIDDEN_SIZE)
                or intercepts.shape != (len(self.prefixes), N_LAYERS)
                or not np.isfinite(coefficients).all() or not np.isfinite(intercepts).all()):
            raise ValueError("Probe dimensions or coefficients are invalid.")
        for k in self.prefixes:
            if self.selected_layer(k) not in metadata["layers"]:
                raise ValueError(f"Selected layer outside fitted range at prefix {k}.")

    @classmethod
    def load(cls, path=DEFAULT_BUNDLE):
        with np.load(path, allow_pickle=False) as bundle:
            return cls(bundle["coefficients"], bundle["intercepts"],
                       json.loads(bundle["metadata"].item()))

    def selected_layer(self, k):
        """One-based layer with highest validation AUROC (ties go to lowest layer)."""
        return int(self.metadata["metrics"][str(k)]["selected_layer"])

    def score(self, k, features):
        """Return 28 class-0 sigmoid scores for an exact trained checkpoint."""
        if k not in self.prefixes:
            raise ValueError(f"No probe was trained for k={k}. Available: {self.prefixes}")
        x = np.asarray(features)
        if x.shape != (N_LAYERS, HIDDEN_SIZE) or not np.isfinite(x).all():
            raise ValueError(f"Expected finite hidden states shaped ({N_LAYERS}, {HIDDEN_SIZE}).")
        # The research prefix-feature cache stores pooled vectors at float16 precision.
        x = x.astype(np.float16, copy=False)
        if not np.isfinite(x).all():
            raise ValueError("Hidden states exceed the training cache's numerical range.")
        i = self.prefixes.index(k)
        logits_true = np.einsum("lh,lh->l", self._coefficients[i], x) + self._intercepts[i]
        return np.exp(-np.logaddexp(0.0, logits_true))
