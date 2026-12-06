
import os, sys, subprocess
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "scikit-learn"], check=False)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import roc_curve, auc

print("numpy", np.__version__, "| pandas", pd.__version__, "| matplotlib", matplotlib.__version__)

from google.colab import files
up = files.upload()
import os, shutil
os.makedirs('/content/results', exist_ok=True)
os.makedirs('/content/outputs', exist_ok=True)
for name in up:
    dst = '/content/outputs' if name == 'splits.csv' else '/content/results'
    shutil.move(name, os.path.join(dst, name))
!ls /content/results /content/outputs

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import roc_curve, auc  # noqa: E402

CLASSES = ["glioma", "meningioma", "pituitary", "no_tumor"]
K = 4
PCOLS = [f"p{k}" for k in range(K)]

BLUE, ORANGE, GREEN, RED, GRAY = "#3b6ea5", "#e08a3c", "#4a9b6e", "#c0504d", "#888888"


def resolve_image(p: str, err_dir: Path) -> Path:
    """Windows absolute path -> try as-is, then err_slices/<basename>."""
    path = Path(p)
    if path.exists():
        return path
    alt = err_dir / path.name
    return alt


def load(results: Path, split: str) -> pd.DataFrame:
    return pd.read_csv(results / f"ensemble_{split}_probs.csv")


def confusion(df):
    y = df["label"].to_numpy()
    p = df[PCOLS].to_numpy().argmax(1)
    cm = np.zeros((K, K), dtype=int)
    for t, q in zip(y, p):
        cm[t, q] += 1
    return cm


def row_norm(cm):
    rs = cm.sum(1, keepdims=True).astype(float)
    rs[rs == 0] = 1.0
    return cm / rs


def draw_cm(ax, cm, title, fmt="d", cmap="Blues", vmin=None, vmax=None):
    im = ax.imshow(cm, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(K)); ax.set_yticks(range(K))
    ax.set_xticklabels(CLASSES, rotation=30, ha="right", fontsize=8)
    ax.set_yticklabels(CLASSES, fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(title, fontsize=9)
    thresh = (cm.max() + cm.min()) / 2.0
    for i in range(K):
        for j in range(K):
            ax.text(j, i, format(cm[i, j], fmt), ha="center", va="center",
                    fontsize=8, color="white" if cm[i, j] > thresh else "black")
    return im


def fig_class_balance(splits: Path, out: Path):
    df = pd.read_csv(splits)
    df["cname"] = df["label"].map(dict(enumerate(CLASSES)))
    ct = pd.crosstab(df["cname"], df["split"]).reindex(CLASSES).fillna(0)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ct.plot.bar(ax=ax, color=[BLUE, ORANGE])
    ax.set_ylabel("n slices"); ax.set_xlabel("")
    ax.set_title("Class counts per split (deduped)", fontsize=10)
    ax.legend(title="split", fontsize=8)
    for c in ax.containers:
        ax.bar_label(c, fontsize=7, padding=1)
    fig.tight_layout(); fig.savefig(out / "fig01_class_balance.png", dpi=160); plt.close(fig)


def fig_confusion(df, out, tag):
    cm = confusion(df)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    draw_cm(axes[0], cm, f"{tag} — counts")
    rn = row_norm(cm)
    draw_cm(axes[1], rn, f"{tag} — row-normalized (recall)", fmt=".2f",
            cmap="Greens", vmin=0, vmax=1)
    fig.tight_layout()
    num = "02" if tag == "CV OOF" else "03"
    fig.savefig(out / f"fig{num}_confusion_{'oof' if tag == 'CV OOF' else 'holdout'}.png", dpi=160)
    plt.close(fig)


def fig_per_class(results: Path, out: Path):
    oof = pd.read_csv(results / "per_class_ensemble_oof.csv")
    ho = pd.read_csv(results / "per_class_ensemble_holdout.csv")
    metrics = ["precision", "recall", "f1"]
    x = np.arange(len(CLASSES)); w = 0.13
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, m in enumerate(metrics):
        ax.bar(x + (i - 2) * w - w / 2, oof[m], w, label=f"OOF {m}",
               color=[BLUE, ORANGE, GREEN][i], alpha=0.55)
        ax.bar(x + (i + 1) * w + w / 2, ho[m], w, label=f"HO {m}",
               color=[BLUE, ORANGE, GREEN][i])
    ax.set_xticks(x); ax.set_xticklabels(CLASSES, rotation=20, ha="right")
    ax.set_ylim(0.9, 1.005); ax.set_ylabel("score")
    ax.set_title("Per-class metrics (CV OOF vs holdout)", fontsize=10)
    ax.legend(fontsize=7, ncol=3, loc="lower right"); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "fig04_per_class_f1.png", dpi=160); plt.close(fig)


def fig_class_pairs(results: Path, out: Path):
    oof = pd.read_csv(results / "class_pairs_oof.csv")
    ho = pd.read_csv(results / "class_pairs_holdout.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, d, title, color in [(axes[0], oof, "CV OOF", BLUE), (axes[1], ho, "Holdout", ORANGE)]:
        if d.empty:
            ax.text(0.5, 0.5, "no errors", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title, fontsize=9); ax.axis("off"); continue
        d = d.sort_values("count", ascending=True).tail(8)
        labels = [f"{r.true} → {r.pred}" for r in d.itertuples()]
        ax.barh(range(len(d)), d["count"], color=color)
        ax.set_yticks(range(len(d))); ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("count"); ax.set_title(title, fontsize=9)
    fig.suptitle("Off-diagonal confusions (most frequent class pairs)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "fig05_class_pairs.png", dpi=160); plt.close(fig)


def fig_model_comparison(results: Path, out: Path):
    tbl = pd.read_csv(results / "results_table.csv")
    metrics = ["cv_macro_f1", "ho_macro_f1", "cv_auroc_ovr_macro", "ho_auroc_ovr_macro"]
    titles = ["CV macro-F1", "Holdout macro-F1", "CV AUROC", "Holdout AUROC"]
    short = {"mobilenet_v3_small": "MNv3", "efficientnet_b0": "EffNet",
             "shufflenet_v2_x1_0": "ShuffleNet",
             "soft-vote ensemble (main)": "Soft vote", "hard majority vote (ablation)": "Hard vote"}
    colors = [GRAY, GRAY, GRAY, BLUE, ORANGE]
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.5), sharey="row")
    for ax, col, title in zip(axes.ravel(), metrics, titles):
        vals = tbl[col].to_numpy(dtype=float)
        names = [short.get(m, m) for m in tbl["model"]]
        ax.bar(range(len(tbl)), np.nan_to_num(vals, nan=0.0), color=colors)
        ax.set_xticks(range(len(tbl))); ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
        ax.set_title(title, fontsize=9); ax.grid(axis="y", alpha=0.3)
        finite = vals[np.isfinite(vals)]
        if finite.size:
            lo, hi = finite.min(), finite.max()
            floor = 0.9 if "auroc" in col.lower() else max(0.0, lo - 0.03)
            ax.set_ylim(max(floor, lo - 0.02), min(1.0, hi + 0.01))
    fig.suptitle("Single backbones vs ensemble", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "fig06_model_comparison.png", dpi=160); plt.close(fig)


def fig_confidence(df, out, tag):
    p = df[PCOLS].to_numpy()
    conf, pred = p.max(1), p.argmax(1); y = df["label"].to_numpy()
    correct = pred == y
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bins = np.linspace(0.3, 1.0, 36)
    ax.hist(conf[correct], bins=bins, color=GREEN, alpha=0.6, label=f"correct (n={correct.sum()})")
    ax.hist(conf[~correct], bins=bins, color=RED, alpha=0.7, label=f"wrong (n={(~correct).sum()})")
    ax.set_xlabel("max soft-vote probability"); ax.set_ylabel("n slices")
    ax.set_title(f"{tag} confidence distribution", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig07_confidence_hist.png", dpi=160); plt.close(fig)


def fig_error_gallery(df, out, tag, err_dir: Path, n=12):
    p = df[PCOLS].to_numpy(); conf, pred = p.max(1), p.argmax(1); y = df["label"].to_numpy()
    wrong = df[pred != y].copy()
    if wrong.empty:
        print(f"[{tag}] no errors to show."); return
    wrong["conf"] = conf[pred != y]
    wrong = wrong.sort_values("conf", ascending=False).head(n)
    ncol = 4; nrow = int(np.ceil(len(wrong) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(8, 2.3 * nrow))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    shown = 0
    for ax, (_, r) in zip(axes.ravel(), wrong.iterrows()):
        ip = resolve_image(r["path"], err_dir)
        try:
            ax.imshow(Image.open(ip).convert("L"), cmap="gray")
            shown += 1
        except Exception as e:  # noqa: BLE001
            ax.text(0.5, 0.5, f"image not found\n({ip.name})", ha="center",
                    va="center", transform=ax.transAxes, fontsize=7, color=RED)
            print(f"missing: {ip} ({e})")
        ax.set_title(f"true={CLASSES[int(r['label'])]}\npred={CLASSES[int(r['pred'])]} ({r['conf']:.2f})",
                     fontsize=7)
    fig.suptitle(f"{tag} — most confident errors ({shown}/{len(wrong)} images loaded)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "fig08_error_gallery.png", dpi=160); plt.close(fig)


def fig_roc(df, out, tag):
    y = df["label"].to_numpy(); p = df[PCOLS].to_numpy()
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    colors = [BLUE, ORANGE, GREEN, RED]
    for k, c in enumerate(CLASSES):
        yk = (y == k).astype(int)
        fpr, tpr, _ = roc_curve(yk, p[:, k])
        ax.plot(fpr, tpr, color=colors[k], lw=1.5, label=f"{c} (AUC {auc(fpr, tpr):.4f})")
    ax.plot([0, 1], [0, 1], ls="--", color=GRAY, lw=0.8)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title(f"{tag} — one-vs-rest ROC", fontsize=10)
    ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "fig09_roc_ovr.png", dpi=160); plt.close(fig)


def fig_prob_scatter(df, out, tag):
    p = df[PCOLS].to_numpy(); y = df["label"].to_numpy()
    fig, ax = plt.subplots(figsize=(5, 4.2))
    for cls, color, name in [(1, ORANGE, "true meningioma"), (2, GREEN, "true pituitary")]:
        m = y == cls
        ax.scatter(p[m, 2], p[m, 1], s=10, alpha=0.5, color=color, label=name)
    ax.axhline(0.5, ls=":", color=GRAY, lw=0.7); ax.axvline(0.5, ls=":", color=GRAY, lw=0.7)
    ax.set_xlabel("p(pituitary)"); ax.set_ylabel("p(meningioma)")
    ax.set_title(f"{tag} — soft-vote probs on the confusable pair", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "fig10_prob_scatter.png", dpi=160); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="/content/results")
    ap.add_argument("--splits", default="/content/outputs/splits.csv")
    ap.add_argument("--out", default="/content/figures")
    ap.add_argument("--err_slices", default="/content/err_slices",
                    help="folder with JPGs by basename for the error gallery")
    ap.add_argument("--split", default="holdout", choices=["oof", "holdout"])
    a = ap.parse_args()

    results, out, err_dir = Path(a.results), Path(a.out), Path(a.err_slices)
    out.mkdir(parents=True, exist_ok=True)

    df_oof, df_ho = load(results, "oof"), load(results, "holdout")
    df_sel = df_ho if a.split == "holdout" else df_oof
    tag = "CV OOF" if a.split == "oof" else "Holdout"

    if Path(a.splits).exists():
        fig_class_balance(Path(a.splits), out)
    else:
        print(f"(skipping class-balance: {a.splits} not found)")

    fig_confusion(df_oof, out, "CV OOF")
    fig_confusion(df_ho, out, "Holdout")
    fig_per_class(results, out)
    fig_class_pairs(results, out)
    fig_model_comparison(results, out)
    fig_confidence(df_sel, out, tag)
    fig_error_gallery(df_sel, out, tag, err_dir)
    fig_roc(df_sel, out, tag)
    fig_prob_scatter(df_sel, out, tag)

    y = df_sel["label"].to_numpy(); pred = df_sel[PCOLS].to_numpy().argmax(1)
    print(f"[{tag}] n={len(y)} | errors={(pred != y).sum()} | "
          f"mean confidence={df_sel[PCOLS].to_numpy().max(1).mean():.4f}")
    print(f"written to {out.resolve()}")


if __name__ == "__main__":
    main()

import os, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import roc_curve, auc


RESULTS = Path("/content/results")
OUT     = Path("/content/figures"); OUT.mkdir(parents=True, exist_ok=True)


SPLITS = next((p for p in [Path("/content/outputs/splits.csv"),
                           Path("/content/splits.csv"),
                           RESULTS.parent / "outputs" / "splits.csv",
                           RESULTS / "splits.csv"] if p.exists()), None)

assert (RESULTS / "ensemble_holdout_probs.csv").exists(), \
    f"missing ensemble_holdout_probs.csv under {RESULTS}"

print("results :", RESULTS)
print("splits  :", SPLITS or "(none — fig01 skipped)")
print("figures :", OUT)


CLASSES = ["glioma", "meningioma", "pituitary", "no_tumor"]
K = 4; PCOLS = [f"p{k}" for k in range(K)]
BLUE, ORANGE, GREEN, RED, GRAY = "#3b6ea5", "#e08a3c", "#4a9b6e", "#c0504d", "#888888"


def load(split): return pd.read_csv(RESULTS / f"ensemble_{split}_probs.csv")

def confusion(df):
    y = df["label"].to_numpy(); p = df[PCOLS].to_numpy().argmax(1)
    cm = np.zeros((K, K), dtype=int)
    for t, q in zip(y, p): cm[t, q] += 1
    return cm

def row_norm(cm):
    rs = cm.sum(1, keepdims=True).astype(float); rs[rs == 0] = 1.0
    return cm / rs

def draw_cm(ax, cm, title, fmt="d", cmap="Blues", vmin=None, vmax=None):
    ax.imshow(cm, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(K)); ax.set_yticks(range(K))
    ax.set_xticklabels(CLASSES, rotation=30, ha="right", fontsize=8)
    ax.set_yticklabels(CLASSES, fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=9)
    thr = (cm.max() + cm.min()) / 2.0
    for i in range(K):
        for j in range(K):
            ax.text(j, i, format(cm[i, j], fmt), ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > thr else "black")

def show(fig, name):
    fig.tight_layout(); fig.savefig(OUT / name, dpi=160, bbox_inches="tight")
    plt.show(); plt.close(fig)
    print("  saved", name)

def _resolve_image(raw_path):
    """CSV stores Windows paths; try as-is, then basename under /content/images, then under /content."""
    p = Path(str(raw_path))
    if p.exists(): return p
    base = p.name
    for cand in [Path("/content/images") / base, Path("/content") / base,
                 Path("/content/archive") / base]:
        if cand.exists(): return cand
    return None


def fig01():
    if SPLITS is None: print("fig01 skipped (no splits.csv)"); return
    df = pd.read_csv(SPLITS); df["cname"] = df["label"].map(dict(enumerate(CLASSES)))
    ct = pd.crosstab(df["cname"], df["split"]).reindex(CLASSES).fillna(0)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ct.plot.bar(ax=ax, color=[BLUE, ORANGE])
    ax.set_ylabel("n slices"); ax.set_xlabel("")
    ax.set_title("Class counts per split (deduped)", fontsize=10)
    ax.legend(title="split", fontsize=8)
    for c in ax.containers: ax.bar_label(c, fontsize=7, padding=1)
    show(fig, "fig01_class_balance.png")

def fig_confusion(df, tag, num):
    cm = confusion(df)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    draw_cm(axes[0], cm, f"{tag} — counts")
    draw_cm(axes[1], row_norm(cm), f"{tag} — row-normalized (recall)", fmt=".2f",
            cmap="Greens", vmin=0, vmax=1)
    show(fig, f"fig{num:02d}_confusion_{tag.split()[0].lower()}.png")

def fig04_per_class():
    oof = pd.read_csv(RESULTS / "per_class_ensemble_oof.csv")
    ho  = pd.read_csv(RESULTS / "per_class_ensemble_holdout.csv")
    metrics = ["precision", "recall", "f1"]
    x = np.arange(len(CLASSES)); w = 0.13
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, m in enumerate(metrics):
        ax.bar(x + (i - 2)*w - w/2, oof[m], w, label=f"OOF {m}",
               color=[BLUE, ORANGE, GREEN][i], alpha=0.55)
        ax.bar(x + (i + 1)*w + w/2, ho[m], w, label=f"HO {m}",
               color=[BLUE, ORANGE, GREEN][i])
    ax.set_xticks(x); ax.set_xticklabels(CLASSES, rotation=20, ha="right")
    ax.set_ylim(0.9, 1.005); ax.set_ylabel("score")
    ax.set_title("Per-class metrics (CV OOF vs holdout)", fontsize=10)
    ax.legend(fontsize=7, ncol=3, loc="lower right"); ax.grid(axis="y", alpha=0.3)
    show(fig, "fig04_per_class_f1.png")

def fig05_merged_pairs():
    oof = pd.read_csv(RESULTS / "class_pairs_oof.csv")
    ho  = pd.read_csv(RESULTS / "class_pairs_holdout.csv")

    oof["pair"] = oof["true"] + " → " + oof["pred"]
    ho["pair"]  = ho["true"]  + " → " + ho["pred"]

    pairs = pd.merge(
        oof.groupby("pair")["count"].sum(),
        ho.groupby("pair")["count"].sum(),
        on="pair", how="outer", suffixes=("_oof", "_ho")
    ).fillna(0)

    pairs["total"] = pairs["count_oof"] + pairs["count_ho"]
    pairs = pairs.sort_values("total", ascending=True).tail(10)

    fig, ax = plt.subplots(figsize=(7.5, 4))
    y = np.arange(len(pairs))

    ax.barh(y, pairs["count_oof"], color=BLUE, label="CV OOF")
    ax.barh(y, pairs["count_ho"], left=pairs["count_oof"], color=ORANGE, label="Holdout")

    for i, (idx, row) in enumerate(pairs.iterrows()):
        total = row["count_oof"] + row["count_ho"]
        ax.text(total + 0.2, i, f"{int(total)}", va="center", fontsize=9, color="#333333")

    ax.set_yticks(y)
    ax.set_yticklabels(pairs.index, fontsize=9)
    ax.set_xlabel("count")
    ax.set_title("Off-diagonal confusions (CV OOF + Holdout combined)", fontsize=11)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    ax.set_xlim(0, pairs["total"].max() + 1.5)

    show(fig, "fig05_class_pairs.png")

def fig06_fixed_comparison():
    tbl = pd.read_csv(RESULTS / "results_table.csv")
    cols = ["cv_macro_f1", "ho_macro_f1", "cv_auroc_ovr_macro", "ho_auroc_ovr_macro"]
    titles = ["CV macro-F1", "Holdout macro-F1", "CV AUROC", "Holdout AUROC"]
    short = {"mobilenet_v3_small": "MNv3", "efficientnet_b0": "EffNet",
             "shufflenet_v2_x1_0": "ShuffleNet",
             "soft-vote ensemble (main)": "Soft vote",
             "hard majority vote (ablation)": "Hard vote"}
    colors = [GRAY, GRAY, GRAY, BLUE, ORANGE]

    fig, axes = plt.subplots(2, 2, figsize=(9, 5.5))
    for ax, col, title in zip(axes.ravel(), cols, titles):

        if "auroc" in col:
            plot_data = tbl[tbl["model"] != "hard majority vote (ablation)"]
            plot_colors = colors[:4]
        else:
            plot_data = tbl
            plot_colors = colors

        vals = plot_data[col].fillna(np.nan).to_numpy()
        ax.bar(range(len(plot_data)), vals, color=plot_colors)
        ax.set_xticks(range(len(plot_data)))
        ax.set_xticklabels([short.get(m, m) for m in plot_data["model"]],
                           rotation=25, ha="right", fontsize=8)
        ax.set_title(title, fontsize=9); ax.grid(axis="y", alpha=0.3)

        lo, hi = np.nanmin(vals), np.nanmax(vals)
        ax.set_ylim(max(0.9 if "auroc" in col else 0.0, lo - 0.03), min(1.0, hi + 0.01))

    fig.suptitle("Single backbones vs ensemble", fontsize=11)
    show(fig, "fig06_model_comparison.png")

def fig07_confidence(df, tag):
    p = df[PCOLS].to_numpy(); conf = p.max(1); pred = p.argmax(1); y = df["label"].to_numpy()
    correct = pred == y
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bins = np.linspace(0.3, 1.0, 36)
    ax.hist(conf[correct],  bins=bins, color=GREEN, alpha=0.6, label=f"correct (n={correct.sum()})")
    ax.hist(conf[~correct], bins=bins, color=RED,   alpha=0.7, label=f"wrong (n={(~correct).sum()})")
    ax.set_xlabel("max soft-vote probability"); ax.set_ylabel("n slices")
    ax.set_title(f"{tag} confidence distribution", fontsize=10); ax.legend(fontsize=8)
    show(fig, "fig07_confidence_hist.png")

def fig08_error_gallery(df, tag, n=12, ncol=4):
    p = df[PCOLS].to_numpy(); conf = p.max(1); pred = p.argmax(1); y = df["label"].to_numpy()
    wrong = df[pred != y].copy()
    if wrong.empty: print(f"  fig08 skipped — no errors on {tag}"); return
    wrong["conf"] = conf[pred != y]
    wrong = wrong.sort_values("conf", ascending=False).head(n)
    nrow = int(np.ceil(len(wrong) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(8, 2.3 * nrow))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel(): ax.axis("off")
    n_loaded = 0
    for ax, (_, r) in zip(axes.ravel(), wrong.iterrows()):
        img_path = _resolve_image(r["path"])
        if img_path is not None:
            try:
                ax.imshow(Image.open(img_path).convert("L"), cmap="gray"); n_loaded += 1
            except Exception as e:
                ax.text(0.5, 0.5, f"open failed\n{e}", ha="center", va="center",
                        transform=ax.transAxes, fontsize=7)
        else:
            ax.text(0.5, 0.5, "image not found", ha="center", va="center",
                    transform=ax.transAxes, fontsize=8, color=GRAY)
        ax.set_title(f"true={CLASSES[int(r['label'])]}\n"
                     f"pred={CLASSES[int(r['pred'])]} ({r['conf']:.2f})", fontsize=7)
    fig.suptitle(f"{tag} — most confident errors ({n_loaded}/{len(wrong)} images loaded)", fontsize=10)
    show(fig, "fig08_error_gallery.png")

def fig09_roc(df, tag):
    y = df["label"].to_numpy(); p = df[PCOLS].to_numpy()
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    for k, c in enumerate([BLUE, ORANGE, GREEN, RED]):
        fpr, tpr, _ = roc_curve((y == k).astype(int), p[:, k])
        ax.plot(fpr, tpr, color=c, lw=1.5, label=f"{CLASSES[k]} (AUC {auc(fpr, tpr):.4f})")
    ax.plot([0, 1], [0, 1], ls="--", color=GRAY, lw=0.8)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title(f"{tag} — one-vs-rest ROC", fontsize=10)
    ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=0.3)
    show(fig, "fig09_roc_ovr.png")

def fig10_prob_scatter(df, tag):
    p = df[PCOLS].to_numpy(); y = df["label"].to_numpy()
    fig, ax = plt.subplots(figsize=(5, 4.2))
    for cls, color, name in [(1, ORANGE, "true meningioma"), (2, GREEN, "true pituitary")]:
        m = y == cls
        ax.scatter(p[m, 2], p[m, 1], s=10, alpha=0.5, color=color, label=name)
    ax.axhline(0.5, ls=":", color=GRAY, lw=0.7); ax.axvline(0.5, ls=":", color=GRAY, lw=0.7)
    ax.set_xlabel("p(pituitary)"); ax.set_ylabel("p(meningioma)")
    ax.set_title(f"{tag} — soft-vote probs on the confusable pair", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    show(fig, "fig10_prob_scatter.png")


df_oof, df_ho = load("oof"), load("holdout")
print(f"oof rows={len(df_oof)}  holdout rows={len(df_ho)}\n")

fig01()
fig_confusion(df_oof, "CV OOF", 2)
fig_confusion(df_ho,  "Holdout", 3)
fig04_per_class()
fig05_merged_pairs()
fig06_fixed_comparison()


DIAG, TAG = df_ho, "Holdout"
fig07_confidence(DIAG, TAG)
fig08_error_gallery(DIAG, TAG)
fig09_roc(DIAG, TAG)
fig10_prob_scatter(DIAG, TAG)

y = DIAG["label"].to_numpy(); pred = DIAG[PCOLS].to_numpy().argmax(1)
print(f"\n[{TAG}] n={len(y)} | errors={(pred != y).sum()} | "
      f"mean conf={DIAG[PCOLS].to_numpy().max(1).mean():.4f}")

zip_path = "/content/figures.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.glob("fig*.png")):
        z.write(p, arcname=p.name)
print(f"\nzip → {zip_path}  ({len(list(OUT.glob('fig*.png')))} files)")
try:
    from google.colab import files
    files.download(zip_path)
except Exception as e:
    print("auto-download skipped:", e)