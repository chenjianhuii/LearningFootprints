"""Shared affine full-profile ridge and held-out metrics."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor, cho_solve


@dataclass
class ProfileRidge:
    bank: np.ndarray
    mean: np.ndarray
    scales: np.ndarray
    cholesky: tuple
    penalty: float

    @classmethod
    def fit(cls, observed: np.ndarray, *, center_before_rms=False):
        x = np.asarray(observed, dtype=np.float64)
        if x.ndim != 2 or not x.size or not np.isfinite(x).all():
            raise ValueError("The reference bank must be finite and nonempty")
        center = x.mean(axis=0)
        rms_input = x - center if center_before_rms else x
        rms = np.sqrt(np.mean(rms_input**2, axis=0))
        positive = rms[rms > 0]
        floor = np.median(positive) / 5 if positive.size else 1.0
        scales = np.maximum(rms, floor)
        bank = (x - center) / scales
        gram = bank @ bank.T
        penalty = float(0.01 * max(np.diag(gram).mean(), 1e-12))
        gram.flat[:: len(gram) + 1] += penalty
        return cls(bank, center, scales, cho_factor(gram, check_finite=False), penalty)

    def encode(self, observed):
        if isinstance(observed, np.ndarray):
            cross = ((observed - self.mean) / self.scales) @ self.bank.T
        else:
            # Offload only the large cross-product, keeping the same FP64
            # fitted bank, Cholesky factor and SciPy solve on both backends.
            import torch
            mean, scale, bank = (torch.as_tensor(a, device=observed.device)
                                 for a in (self.mean, self.scales, self.bank))
            cross = (((observed - mean) / scale) @ bank.T).cpu().numpy()
        return cho_solve(self.cholesky, cross.T, check_finite=False).T

    @staticmethod
    def decode(coefficients, reference_targets):
        target = np.asarray(reference_targets, dtype=np.float64)
        mean = target.mean(axis=0)
        return coefficients @ (target - mean) + mean


class Scores:
    """Compute exact row-wise cosine and pooled errors in target-column chunks."""

    def __init__(self, n: int):
        self.y = np.zeros(n, dtype=np.float64)
        self.x = np.zeros(n, dtype=np.float64)
        self.xy = np.zeros(n, dtype=np.float64)
        self.error = np.zeros(n, dtype=np.float64)
        self.sign = np.zeros(n, dtype=np.int64)
        self.count = np.zeros(n, dtype=np.int64)

    def add(self, truth, prediction, rows=None):
        y, x = (
            np.asarray(truth, dtype=np.float64),
            np.asarray(prediction, dtype=np.float64),
        )
        if x.shape != y.shape or not np.isfinite(y).all() or not np.isfinite(x).all():
            raise ValueError("Prediction and ground truth must be finite and aligned")
        key = slice(None) if rows is None else rows
        self.y[key] += np.einsum("ij,ij->i", y, y)
        self.x[key] += np.einsum("ij,ij->i", x, x)
        self.xy[key] += np.einsum("ij,ij->i", x, y)
        err = x - y
        self.error[key] += np.einsum("ij,ij->i", err, err)
        self.sign[key] += (np.sign(x) == np.sign(y)).sum(axis=1)
        self.count[key] += y.shape[1]

    def add_tensor(self, truth, prediction):
        """Copy five sufficient statistics per row instead of a full target grid."""
        import torch

        if truth.shape != prediction.shape or truth.ndim != 2 or len(truth) != len(self.count):
            raise ValueError("Prediction and ground truth must be aligned")
        y, x = truth.double(), prediction.double()
        stats = torch.stack((y.square().sum(1), x.square().sum(1), (x*y).sum(1),
                             (x-y).square().sum(1), (x.sign() == y.sign()).sum(1))).cpu().numpy()
        if not np.isfinite(stats).all():
            raise ValueError("Nonfinite profile scores")
        self.y += stats[0]
        self.x += stats[1]
        self.xy += stats[2]
        self.error += stats[3]
        self.sign += stats[4].astype(np.int64)
        self.count += y.shape[1]

    def summary(self, rows=None):
        key = slice(None) if rows is None else rows
        y, x, xy = self.y[key], self.x[key], self.xy[key]
        if not len(y) or self.count[key].sum() == 0:
            raise ValueError("Cannot score an empty held-out test set")
        cos_den = np.sqrt(x * y)
        cosine = np.divide(xy, cos_den, out=np.zeros_like(xy), where=cos_den > 0)
        return dict(
            median_cosine=float(np.median(cosine)),
            relative_l2=float(np.sqrt(self.error[key].sum() / y.sum()))
            if y.sum()
            else None,
            sign_agreement=float(self.sign[key].sum() / self.count[key].sum()),
            tested_sources=len(y),
            scored_cells=int(self.count[key].sum()),
            nonzero_cosine_sources=int((cos_den > 0).sum()),
        )


def score(truth, prediction):
    accum = Scores(len(truth))
    accum.add(truth, prediction)
    return accum.summary()
