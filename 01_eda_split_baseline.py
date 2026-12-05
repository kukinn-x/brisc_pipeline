r"""Task 1 (ZHANG Hanlin): EDA, split, majority-class baseline for BRISC 2025 axial slices.

Usage (Windows PowerShell, after unzipping archive.zip):
  python 01_eda_split_baseline.py --data_dir "C:\Users\wzy\Downloads\archive" --out outputs
  # use the dataset's own test split as holdout instead of a random 20%:
  python 01_eda_split_baseline.py --data_dir "..." --holdout official

Outputs in --out:
  splits.csv            path,label,orig_split,mask_path,md5,split(cv|holdout),fold(0-4; -1 = holdout)
  class_counts.csv, eda_class_balance.png, eda_samples.png, eda_image_stats.csv
  dummy_metrics.json    majority-class baseline (CV out-of-fold + holdout)
"""
import argparse
import hashlib
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split  # noqa: E402

from common import CLASSES, K, jdump, metrics  # noqa: E402

SEED = 42
BASE = Path(__file__).resolve().parent
DEFAULT_DATA = r"C:\Users\wzy\Downloads\archive"  # unzipped archive.zip
IMG_EXT = {".jpg", ".jpeg", ".png"}


def label_from_path(rel):
    s = rel.lower()
    if "glioma" in s:
        return 0
    if "meningioma" in s:
        return 1
    if "pituitary" in s:
        return 2
    if any(k in s for k in ("no_tumor", "no tumor", "notumor", "no-tumor")):
        return 3
    return None


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


# BRISC naming: brisc2025_<split>_<index>_<tumor>_<view>_<seq>.jpg, e.g. brisc2025_test_00010_gl_ax_t1.jpg
NAME_RE = re.compile(r"brisc2025_(train|test)_(\d+)_(gl|me|pi|nt|no)_(ax|co|sa)_(\w+)$", re.I)
TUMOR_CODE = {"gl": 0, "me": 1, "pi": 2, "nt": 3, "no": 3}  # files use "no", README says "nt"


def find_cls_root(root):
    """Accepts the unzipped folder at any level (archive/, brisc2025/ or classification_task/)."""
    root = Path(root)
    for cand in [root, root / "classification_task", root / "brisc2025" / "classification_task"]:
        if cand.is_dir() and cand.name == "classification_task":
            return cand
    hits = list(root.rglob("classification_task"))
    if hits:
        return hits[0]
    raise SystemExit(f"classification_task not found under {root}")


def build_index(root, plane, pat_re):
    """Index classification_task images of one plane. Labels come from the filename code,
    cross-checked against the class folder name."""
    cls_root = find_cls_root(root)
    seg_root = cls_root.parent / "segmentation_task"
    rows, bad, mismatch, n_other_plane = [], [], 0, 0
    for p in sorted(cls_root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMG_EXT:
            continue
        m = NAME_RE.search(p.stem)
        if not m:
            bad.append(p.name)
            continue
        orig_split, _, tcode, view, _ = m.groups()
        if view.lower() != plane:
            n_other_plane += 1
            continue
        y = TUMOR_CODE[tcode.lower()]
        y_dir = label_from_path(p.parent.name)
        if y_dir is not None and y_dir != y:
            mismatch += 1
        pid = None
        if pat_re:
            mm = re.search(pat_re, p.name)
            pid = mm.group(1) if mm else None
        mask = seg_root / orig_split / "masks" / (p.stem + ".png")
        rows.append({"path": str(p), "label": y, "orig_split": orig_split.lower(), "patient_id": pid,
                     "mask_path": str(mask) if mask.exists() else "", "md5": md5(p)})
    print(f"classification root: {cls_root}")
    print(f"{plane} images: {len(rows)} | other planes skipped: {n_other_plane} | "
          f"unparsed names: {len(bad)} | folder/filename label mismatch: {mismatch}")
    if bad:
        print("  unparsed examples:", bad[:3])
    if not rows:
        raise SystemExit("No images found for this plane: check --data_dir.")
    df = pd.DataFrame(rows)
    missing = [CLASSES[k] for k in range(K) if k not in set(df["label"])]
    if missing:
        raise SystemExit(f"classes with no images: {missing} -> check filename codes")
    print(f"with tumor mask (for Grad-CAM, Q.3): {(df['mask_path'] != '').sum()} / {len(df)}")
    return df


def eda(df, out):
    counts = df["label"].value_counts().sort_index()
    counts.index = [CLASSES[i] for i in counts.index]
    counts.rename("n_slices").to_csv(out / "class_counts.csv")
    print("\nClass counts:\n", counts.to_string())

    fig, ax = plt.subplots(figsize=(6, 4))
    counts.plot.bar(ax=ax)
    ax.set_ylabel("n slices")
    fig.tight_layout()
    fig.savefig(out / "eda_class_balance.png", dpi=150)
    plt.close(fig)

    stats = []
    for p in df["path"]:
        g = np.asarray(Image.open(p).convert("L"), dtype=np.float32)
        stats.append((g.shape[1], g.shape[0], g.mean(), g.std(), (g < 10).mean()))
    st = pd.DataFrame(stats, columns=["w", "h", "mean_int", "std_int", "frac_black"])
    st.describe().to_csv(out / "eda_image_stats.csv")
    print("\nImage stats:\n", st.describe().round(3).to_string())

    fig, axes = plt.subplots(K, 4, figsize=(8, 8.5))
    for c in range(K):
        pick = df[df["label"] == c].sample(min(4, (df["label"] == c).sum()), random_state=SEED)["path"].tolist()
        for j in range(4):
            ax = axes[c, j]
            ax.axis("off")
            if j < len(pick):
                ax.imshow(Image.open(pick[j]).convert("L"), cmap="gray")
            if j == 0:
                ax.set_title(CLASSES[c], loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "eda_samples.png", dpi=150)
    plt.close(fig)


def make_splits(df, holdout="random"):
    """Adds split ('cv' / 'holdout') and fold (0-4; -1 for holdout).

    holdout="random":   stratified 20% holdout (as in the proposal).
    holdout="official": the dataset's own test split is the holdout; CV runs on its train split.
    If patient_id exists, splits are grouped by patient. BRISC has no patient ID,
    so the split is slice-level and may leak (reported as a limitation).
    """
    y = df["label"].to_numpy()
    idx = np.arange(len(df))
    fold = np.full(len(df), -1)
    use_groups = "patient_id" in df and df["patient_id"].notna().all()
    if holdout == "official":
        print("NOTE: holdout = official BRISC test split; slice-level (no patient ID).")
        pool = idx[df["orig_split"].to_numpy() == "train"]
        for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(pool, y[pool])):
            fold[pool[va]] = f
    elif use_groups:
        g = df["patient_id"].to_numpy()
        pool_pos, _ = next(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(idx, y, g))
        pool = idx[pool_pos]
        for f, (_, va) in enumerate(
            StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(pool, y[pool], g[pool])
        ):
            fold[pool[va]] = f
    else:
        print("WARNING: no patient_id -> slice-level split. Slices from one patient can sit in train and test.")
        pool, _ = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
        for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(pool, y[pool])):
            fold[pool[va]] = f
    split = np.where(fold >= 0, "cv", "holdout")
    out = df.assign(split=split, fold=fold)
    if use_groups:
        cv_p = set(out.loc[out["split"] == "cv", "patient_id"])
        ho_p = set(out.loc[out["split"] == "holdout", "patient_id"])
        print("patient overlap holdout vs CV (must be 0):", len(cv_p & ho_p))
        assert not (cv_p & ho_p)
    return out


def dummy_probs(train_labels, n):
    prior = np.bincount(train_labels, minlength=K) / len(train_labels)
    return np.tile(prior, (n, 1))


def dummy_baseline(df):
    """Majority-class classifier. Probabilities are class priors, so AUROC = 0.5 by construction."""
    cv, ho = df[df["split"] == "cv"], df[df["split"] == "holdout"]
    ys, ps = [], []
    for f in range(5):
        tr, va = cv[cv["fold"] != f], cv[cv["fold"] == f]
        ys.append(va["label"].to_numpy())
        ps.append(dummy_probs(tr["label"].to_numpy(), len(va)))
    return {
        "cv_oof": metrics(np.concatenate(ys), np.concatenate(ps)),
        "holdout": metrics(ho["label"].to_numpy(), dummy_probs(cv["label"].to_numpy(), len(ho))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=DEFAULT_DATA)
    ap.add_argument("--plane", default="ax", choices=["ax", "co", "sa"])
    ap.add_argument("--holdout", default="random", choices=["random", "official"],
                    help="random = stratified 20%% (proposal); official = BRISC test split")
    ap.add_argument("--patient_regex", default=None, help="regex, group 1 = patient ID (BRISC has none)")
    ap.add_argument("--out", default=str(BASE / "outputs"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = build_index(a.data_dir, a.plane, a.patient_regex)
    n0 = len(df)
    df = df.drop_duplicates("md5", keep="first").reset_index(drop=True)
    print(f"exact duplicate files removed: {n0 - len(df)}")

    eda(df, out)
    df = make_splits(df, a.holdout)
    df.to_csv(out / "splits.csv", index=False)
    print("\nSplit x class counts:")
    print(pd.crosstab((df["split"] + "_" + df["fold"].astype(str)).rename("split_fold"), df["label"].map(dict(enumerate(CLASSES)))))

    res = dummy_baseline(df)
    jdump(res, out / "dummy_metrics.json")
    print("\nDummy baseline: CV macro-F1 %.4f | holdout macro-F1 %.4f"
          % (res["cv_oof"]["macro_f1"], res["holdout"]["macro_f1"]))


if __name__ == "__main__":
    main()