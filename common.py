"""Shared constants, metrics and JSON helper for the BRISC axial pipeline."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

CLASSES = ["glioma", "meningioma", "pituitary", "no_tumor"]
K = len(CLASSES)
PCOLS = [f"p{k}" for k in range(K)]


def metrics(y, proba):
    """y: int labels (n,). proba: (n, K) class probabilities.

    accuracy = sample-weighted accuracy (plain accuracy).
    auroc_ovr_macro = mean of one-vs-rest binary AUROCs.
    """
    y = np.asarray(y)
    proba = np.asarray(proba, dtype=float)
    pred = proba.argmax(1)
    auc_pc = [roc_auc_score((y == k).astype(int), proba[:, k]) for k in range(K)]
    return {
        "macro_f1": float(f1_score(y, pred, average="macro", labels=range(K), zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_acc": float(balanced_accuracy_score(y, pred)),
        "auroc_ovr_macro": float(np.mean(auc_pc)),
        "auroc_ovr_per_class": [float(a) for a in auc_pc],
    }


def hard_metrics(y, pred):
    """For hard (label-only) voting, where AUROC is not defined."""
    y, pred = np.asarray(y), np.asarray(pred)
    return {
        "macro_f1": float(f1_score(y, pred, average="macro", labels=range(K), zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_acc": float(balanced_accuracy_score(y, pred)),
        "auroc_ovr_macro": float("nan"),
    }


def jdump(obj, path):
    Path(path).write_text(
        json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
        encoding="utf-8",
    )
