"""Task 2 (WANG Ziyao): unweighted soft-voting ensemble, ablations, error analysis.

Default (no arguments, e.g. Run in PyCharm): auto-pick the best run per architecture
by CV macro-F1 from runs/, then evaluate.

Step A, tuning ranking (CV only):
  python 03_ensemble_eval.py --summarize_tuning runs

Step B, final comparison with the chosen (tuned) run per architecture:
  python 03_ensemble_eval.py --runs mnv3=runs/mnv3_best eff=runs/eff_best shuf=runs/shuf_best --out results

Outputs in --out:
  results_table.csv            single models, soft vote, hard majority vote (CV OOF and holdout)
  q1_bootstrap.json            holdout macro-F1 difference, ensemble minus best single (95% CI)
  confusion_oof.csv / confusion_holdout.csv   aggregated confusion matrices (for Q.2)
  class_pairs_*.csv            off-diagonal confusions ranked by count (for Q.2)
  per_class_ensemble_*.csv     precision / recall / F1 / AUROC per class
  ensemble_oof_probs.csv, ensemble_holdout_probs.csv   per-slice predictions (handoff to Grad-CAM / error analysis)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score

BASE = Path(__file__).resolve().parent

from common import CLASSES, K, PCOLS, hard_metrics, jdump, metrics


def align(frames):
    """Align predictions of several runs on the same slice paths. Returns base df and list of (n,K) arrays."""
    base = frames[0][["path", "label"]].reset_index(drop=True)
    out = []
    for d in frames:
        m = base.merge(d[["path"] + PCOLS], on="path", how="left", validate="one_to_one")
        assert m[PCOLS].notna().all().all(), "some slices have no prediction in one run"
        out.append(m[PCOLS].to_numpy())
    return base, out


def majority_vote(prob_list):
    """Hard vote over the three argmax labels. Ties (all three different) fall back to the soft-vote argmax."""
    votes = np.stack([p.argmax(1) for p in prob_list], 1)
    out = np.mean(prob_list, axis=0).argmax(1)
    for i, row in enumerate(votes):
        vals, cnt = np.unique(row, return_counts=True)
        if cnt.max() >= 2:
            out[i] = vals[cnt.argmax()]
    return out


def flat(name, cvm, hom):
    keys = ["macro_f1", "accuracy", "balanced_acc", "auroc_ovr_macro"]
    r = {"model": name}
    r.update({f"cv_{k}": cvm[k] for k in keys})
    r.update({f"ho_{k}": hom[k] for k in keys})
    return r


def boot_f1_diff(y, pred_a, pred_b, n=2000, seed=42):
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        fa = f1_score(y[i], pred_a[i], average="macro", labels=range(K), zero_division=0)
        fb = f1_score(y[i], pred_b[i], average="macro", labels=range(K), zero_division=0)
        diffs.append(fa - fb)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"mean_diff": float(np.mean(diffs)), "ci95": [float(lo), float(hi)]}


def per_class(y, proba):
    pred = proba.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(K), zero_division=0)
    auc = [roc_auc_score((y == k).astype(int), proba[:, k]) for k in range(K)]
    return pd.DataFrame({"class": CLASSES, "precision": p, "recall": r, "f1": f,
                         "support": s, "auroc_ovr": auc})


def class_pairs(cm):
    rows = []
    for i in range(K):
        for j in range(K):
            if i != j and cm[i, j] > 0:
                rows.append({"true": CLASSES[i], "pred": CLASSES[j], "count": int(cm[i, j]),
                             "rate_of_true_class": round(cm[i, j] / cm[i].sum(), 4)})
    return pd.DataFrame(rows).sort_values("count", ascending=False)


def save_probs(base, probs, path):
    d = base[["path", "label"]].copy()
    d["pred"] = probs.argmax(1)
    d["pred_name"] = [CLASSES[i] for i in d["pred"]]
    for k in range(K):
        d[f"p{k}"] = probs[:, k]
    d.to_csv(path, index=False)


def summarize_tuning(root):
    rows = []
    for m in Path(root).glob("*/metrics.json"):
        j = json.loads(m.read_text(encoding="utf-8"))
        c = j["config"]
        rows.append({"tag": m.parent.name, "arch": c["arch"], "lr": c["lr"], "aug": c["aug"],
                     "img": c["img_size"], "cv_macro_f1": round(j["cv_oof"]["macro_f1"], 4),
                     "cv_auroc": round(j["cv_oof"]["auroc_ovr_macro"], 4)})
    if not rows:
        raise SystemExit(f"no metrics.json under {root}")
    df = pd.DataFrame(rows).sort_values(["arch", "cv_macro_f1"], ascending=[True, False])
    print(df.to_string(index=False))
    best = df[~df["tag"].str.endswith("_quick")].groupby("arch").head(1)
    print("\nBest per architecture by CV macro-F1 (quick runs excluded):")
    print(best.to_string(index=False))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", help="name=run_dir, one per architecture (tuned config)")
    ap.add_argument("--summarize_tuning", default=None, help="dir containing run folders")
    ap.add_argument("--runs_dir", default=str(BASE / "runs"))
    ap.add_argument("--out", default=str(BASE / "results"))
    a = ap.parse_args()

    if a.summarize_tuning:
        summarize_tuning(a.summarize_tuning)
        return

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.runs:
        names, dirs = zip(*[r.split("=", 1) for r in a.runs])
    else:  # default: pick the best config per architecture by CV macro-F1
        best = summarize_tuning(a.runs_dir)
        if len(best) < 3:
            raise SystemExit("need finished full runs for all 3 architectures (run run_grid.py first)")
        names = tuple(best["arch"])
        dirs = tuple(str(Path(a.runs_dir) / t) for t in best["tag"])
        print("\nUsing:", dict(zip(names, dirs)), "\n")

    base_cv, cv_p = align([pd.read_csv(Path(d) / "oof.csv") for d in dirs])
    base_ho, ho_p = align([pd.read_csv(Path(d) / "holdout.csv") for d in dirs])
    y_cv, y_ho = base_cv["label"].to_numpy(), base_ho["label"].to_numpy()

    rows = []
    for n, pc, ph in zip(names, cv_p, ho_p):
        rows.append(flat(n, metrics(y_cv, pc), metrics(y_ho, ph)))

    soft_cv, soft_ho = np.mean(cv_p, 0), np.mean(ho_p, 0)
    hard_cv, hard_ho = majority_vote(cv_p), majority_vote(ho_p)
    rows.append(flat("soft-vote ensemble (main)", metrics(y_cv, soft_cv), metrics(y_ho, soft_ho)))
    rows.append(flat("hard majority vote (ablation)", hard_metrics(y_cv, hard_cv), hard_metrics(y_ho, hard_ho)))
    table = pd.DataFrame(rows)
    table.to_csv(out / "results_table.csv", index=False)
    print(table.round(4).to_string(index=False))

    # Q.1: ensemble vs best single model. The best single is chosen on CV, not on holdout.
    cv_f1 = {n: metrics(y_cv, p)["macro_f1"] for n, p in zip(names, cv_p)}
    best = max(cv_f1, key=cv_f1.get)
    bi = names.index(best)
    boot = boot_f1_diff(y_ho, soft_ho.argmax(1), ho_p[bi].argmax(1))
    boot["compared_with"] = best
    jdump(boot, out / "q1_bootstrap.json")
    print(f"\nQ.1 holdout macro-F1 diff (ensemble - {best}): {boot['mean_diff']:+.4f} "
          f"95% CI [{boot['ci95'][0]:+.4f}, {boot['ci95'][1]:+.4f}]")

    # Q.2: aggregated confusion matrices and class-pair errors
    for tag, y, pr in [("oof", y_cv, soft_cv), ("holdout", y_ho, soft_ho)]:
        cm = confusion_matrix(y, pr.argmax(1), labels=range(K))
        pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(out / f"confusion_{tag}.csv")
        class_pairs(cm).to_csv(out / f"class_pairs_{tag}.csv", index=False)
        per_class(y, pr).to_csv(out / f"per_class_ensemble_{tag}.csv", index=False)
        print(f"\nEnsemble confusion ({tag}):\n", pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_string())

    save_probs(base_cv, soft_cv, out / "ensemble_oof_probs.csv")
    save_probs(base_ho, soft_ho, out / "ensemble_holdout_probs.csv")
    print(f"\nwritten to {out.resolve()}")


if __name__ == "__main__":
    main()
