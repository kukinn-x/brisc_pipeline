r"""
Outputs in --out (default gradcam/):
  tables/cam_per_slice_<split>.csv          one row per slice x model
  tables/cam_by_model_class_<split>.csv     mean metrics per model and true class
  tables/cam_overall_by_model_<split>.csv   mean metrics per model on tumour slices
                                             (+ no_tumor artefact means as *_no_tumor columns)
  tables/cam_correct_vs_error_<split>.csv   correct vs misclassified slices
  tables/cam_artifact_<split>.csv           background / border focus per model and class
  summary.json                              mean metrics and verdict thresholds
  figures/*.png
"""
import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

BASE = Path(__file__).resolve().parent
CLASSES = ["glioma", "meningioma", "pituitary", "no_tumor"]
K = len(CLASSES)
CNAMES = ["glioma", "meningioma", "pituitary", "no tumor"]
MODEL_COLORS = {"mobilenet_v3_small": "#4C78A8", "efficientnet_b0": "#F58518",
                "shufflenet_v2_x1_0": "#54A24B", "soft_vote": "#B279A2"}
PRETTY = {"mobilenet_v3_small": "MobileNetV3-S", "efficientnet_b0": "EfficientNet-B0",
          "shufflenet_v2_x1_0": "ShuffleNetV2", "soft_vote": "Soft-vote (3 CAMs)"}


def load_train_module():
    spec = importlib.util.spec_from_file_location("train_cv", BASE / "02_train_cv.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def target_layer(model, arch):
    """Last convolutional block, as documented at the top of 04_train_final.py."""
    if arch == "shufflenet_v2_x1_0":
        return model.conv5
    return model.features[-1]


class GradCAM:
    """Single-layer Grad-CAM. Activations are kept with retain_grad so it also works
    for modules that do not accept full backward hooks."""

    def __init__(self, model, layer):
        self.model, self.acts = model, None
        layer.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self.acts = out
        if out.requires_grad:
            out.retain_grad()

    def __call__(self, x, cls):
        """x: (n,3,S,S); cls: (n,) class index. Returns CAM (n,S,S) and softmax (n,K)."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        logits.gather(1, cls[:, None]).sum().backward()
        w = self.acts.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1))
        cam = F.interpolate(cam[:, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        return cam.detach(), torch.softmax(logits.detach(), 1)


def otsu(gray_u8):
    hist = np.bincount(gray_u8.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 0
    omega = np.cumsum(hist) / total
    mu = np.cumsum(hist * np.arange(256)) / total
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    denom[denom <= 0] = np.nan
    sigma_b = (mu_t * omega - mu) ** 2 / denom
    return int(np.nanargmax(sigma_b))


def border_ring(h, w, frac=0.10):
    ring = np.ones((h, w), dtype=bool)
    dh, dw = max(1, int(round(h * frac))), max(1, int(round(w * frac)))
    ring[dh:h - dh, dw:w - dw] = False
    return ring


def read_mask(mask_path, size):
    arr = np.asarray(Image.open(mask_path).convert("L").resize((size, size), Image.NEAREST))
    return arr > 127


def resolve(path, data_root):
    p = Path(path)
    if p.exists():
        return p
    if data_root:
        rel = str(path).replace("\\", "/")
        i = rel.lower().find("brisc2025")
        if i >= 0:
            q = Path(data_root) / rel[i:]
            if q.exists():
                return q
    return None


def data_relative(path):
    """Path relative to the dataset root, i.e. from the 'brisc2025' segment on."""
    parts = Path(path).parts
    for i, part in enumerate(parts):
        if part.lower() == "brisc2025":
            return "/".join(parts[i:])
    return Path(path).name


def cam_metrics(cam, mask, brain, ring):
    """cam: (S,S) non-negative upsampled CAM; mask: bool (S,S) or None.

    mask_lift = mass_in_mask / mask_area, so 1 means no enrichment over chance.
    """
    keys = ["mass_in_mask", "mask_area", "mask_lift", "top_area_precision", "pointing",
            "iou", "dice", "cam_area", "bg_mass", "border_mass", "bg_area"]
    c = cam.astype(np.float64)
    tot = c.sum()
    out = {"mask_area": float(mask.mean()) if mask is not None else np.nan,
           "bg_area": float(1.0 - brain.mean())}
    if not np.isfinite(tot) or tot <= 0:
        return {**out, **{k: np.nan for k in keys if k not in ("mask_area", "bg_area")}}
    norm = (c - c.min()) / (c.max() - c.min() + 1e-12)
    out["cam_area"] = float((norm >= 0.5).mean())
    out["bg_mass"] = float(c[~brain].sum() / tot)
    out["border_mass"] = float(c[ring].sum() / tot)
    yy, xx = np.unravel_index(int(np.argmax(c)), c.shape)
    if mask is not None and mask.any():
        area = float(mask.mean())
        out["mass_in_mask"] = float(c[mask].sum() / tot)
        out["mask_lift"] = out["mass_in_mask"] / area
        k = int(mask.sum())
        top = np.argpartition(-c.ravel(), k - 1)[:k]
        out["top_area_precision"] = float(mask.ravel()[top].mean())
        out["pointing"] = float(mask[yy, xx])
        hot = norm >= 0.5
        inter = float((hot & mask).sum())
        out["iou"] = inter / float((hot | mask).sum() + 1e-12)
        out["dice"] = 2 * inter / float(hot.sum() + mask.sum() + 1e-12)
    else:
        for k in ["mass_in_mask", "mask_lift", "top_area_precision", "pointing", "iou", "dice"]:
            out[k] = np.nan
    return out


def boot_ci(v, n=2000, seed=42):
    v = np.asarray([x for x in v if np.isfinite(x)])
    if len(v) < 3:
        return [np.nan, np.nan]
    rng = np.random.default_rng(seed)
    means = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def panel(ax, img, title=None, cmap="gray", vmin=None, vmax=None):
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)


def overlay(ax, img, cam, mask=None, title=None):
    ax.imshow(img, cmap="gray")
    ax.imshow(np.ma.masked_where(cam < 0.2, cam), cmap="jet", alpha=0.55, vmin=0, vmax=1)
    if mask is not None and mask.any():
        ax.contour(mask.astype(float), levels=[0.5], colors="lime", linewidths=1.2)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default=str(BASE / "outputs" / "splits.csv"))
    ap.add_argument("--models_dir", default=str(BASE / "final_models"))
    ap.add_argument("--data_root", default=None,
                    help="unzipped archive root; splits.csv paths are re-rooted at 'brisc2025/...'")
    ap.add_argument("--split", default="holdout", choices=["holdout", "cv"])
    ap.add_argument("--out", default=str(BASE / "gradcam"))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="only N slices (smoke test)")
    ap.add_argument("--probs_table", default=str(BASE / "results" / "ensemble_holdout_probs.csv"),
                    help="optional sanity cross-check against results/ (never modified)")
    a = ap.parse_args()

    T = load_train_module()
    out = Path(a.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    sel = json.loads((Path(a.models_dir) / "selected.json").read_text(encoding="utf-8"))

    df = pd.read_csv(a.splits)
    df = df[df["split"] == a.split].reset_index(drop=True)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)  # fixed shuffle so --limit draws a mixed subset
    if a.limit:
        df = df.head(a.limit).reset_index(drop=True)

    rows = []
    missing_img, missing_mask = [], []
    for _, r in df.iterrows():
        ip = resolve(r["path"], a.data_root)
        if ip is None:
            missing_img.append(r["path"])
            continue
        mp = resolve(r["mask_path"], a.data_root) if isinstance(r["mask_path"], str) and r["mask_path"] else None
        if r["label"] != 3 and mp is None:
            missing_mask.append(r["path"])
        rows.append({"path": str(ip), "mask_path": str(mp) if mp else "", "label": int(r["label"])})
    if missing_img:
        raise SystemExit(
            f"{len(missing_img)} image files not found (first: {missing_img[0]}).\n"
            "Pass --data_root <folder containing brisc2025/> or unzip the BRISC archive.")
    print(f"slices: {len(rows)} | missing masks: {len(missing_mask)} | split: {a.split}")
    man = pd.DataFrame(rows)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    size = int(sel["efficientnet_b0"].get("img_size", 224))
    tf = T.make_tf(size, aug=False)
    print("device:", device, "| cam size:", size)

    models, cams = {}, {}
    for arch in ["mobilenet_v3_small", "efficientnet_b0", "shufflenet_v2_x1_0"]:
        m = T.build_model(arch, pretrained=False)
        m.load_state_dict(torch.load(Path(a.models_dir) / f"{arch}.pt", map_location="cpu"))
        m.to(device).eval()
        models[arch] = m
        cams[arch] = GradCAM(m, target_layer(m, arch))
        print(f"loaded {arch}")

    ring = border_ring(size, size)
    recs, cam_store = [], []
    for s in range(0, len(man), a.batch):
        chunk = man.iloc[s:s + a.batch]
        tens, grays, masks = [], [], []
        for _, r in chunk.iterrows():
            img = Image.open(r["path"]).convert("RGB")
            tens.append(tf(img))
            g = np.asarray(img.convert("L").resize((size, size), Image.BILINEAR))
            grays.append(g)
            masks.append(read_mask(r["mask_path"], size) if r["mask_path"] else None)
        x = torch.stack(tens).to(device)
        gray = np.stack(grays)
        brain = np.stack([g > otsu(g) for g in gray])

        with torch.no_grad():
            probs = {arch: torch.softmax(model(x), 1) for arch, model in models.items()}
        probs["soft_vote"] = torch.mean(torch.stack(list(probs.values())), 0)

        batch_cams = {}
        for arch, model in models.items():
            cam, _ = cams[arch](x, probs[arch].argmax(1))
            cam = cam.clamp_min(0).cpu().numpy()
            lo = cam.reshape(len(chunk), -1).min(1).reshape(-1, 1, 1)
            hi = cam.reshape(len(chunk), -1).max(1).reshape(-1, 1, 1)
            batch_cams[arch] = (cam - lo) / (hi - lo + 1e-12)
        batch_cams["soft_vote"] = np.mean([batch_cams[k] for k in models], axis=0)

        for j in range(len(chunk)):
            r = chunk.iloc[j]
            y = int(r["label"])
            mask = masks[j] if y != 3 else None
            cams_j = {name: batch_cams[name][j] for name in batch_cams}
            for name, cm in cams_j.items():
                pr = int(probs[name][j].argmax())
                recs.append({"path": data_relative(r["path"]), "label": y, "true_name": CLASSES[y],
                             "model": name, "pred": pr, "pred_name": CLASSES[pr],
                             "prob": float(probs[name][j].max()), "correct": int(pr == y),
                             "mask_available": bool(mask is not None),
                             **cam_metrics(cm, mask, brain[j], ring)})
            cam_store.append({"path": data_relative(r["path"]), "label": y, "cam": cams_j,
                              "gray": gray[j], "mask": mask})
        print(f"  {s + len(chunk)}/{len(man)} slices", flush=True)

    per = pd.DataFrame(recs)
    per.to_csv(out / "tables" / f"cam_per_slice_{a.split}.csv", index=False)

    def agg(g):
        d = {"n": len(g)}
        for c in ["mass_in_mask", "mask_area", "mask_lift", "top_area_precision", "pointing",
                  "iou", "dice", "cam_area", "bg_mass", "border_mass", "bg_area"]:
            d[c] = float(g[c].mean())
        return pd.Series(d)

    tumor = per[per["label"] != 3]
    by_mc = tumor.groupby(["model", "label"]).apply(agg, include_groups=False).reset_index()
    by_mc["class"] = by_mc["label"].map(dict(enumerate(CLASSES)))
    by_mc.to_csv(out / "tables" / f"cam_by_model_class_{a.split}.csv", index=False)

    # mask metrics on tumour slices only; no_tumor means are separate columns
    overall = tumor.groupby("model").apply(agg, include_groups=False).reset_index()
    overall.insert(1, "n_tumour", overall["model"].map(tumor.groupby("model").size()).astype(int))
    nt = per[per["label"] == 3].groupby("model")[["bg_mass", "border_mass", "cam_area"]].mean()
    for c in ["bg_mass", "border_mass", "cam_area"]:
        overall[f"{c}_no_tumor"] = overall["model"].map(nt[c])
    overall.to_csv(out / "tables" / f"cam_overall_by_model_{a.split}.csv", index=False)

    # correct vs misclassified (tumour slices; mask overlap metrics)
    ce = tumor.groupby(["model", "correct"]).agg(
        n=("path", "size"),
        **{c: (c, "mean") for c in ["mass_in_mask", "mask_lift", "top_area_precision",
                                    "pointing", "iou", "dice", "bg_mass", "bg_area", "border_mass"]},
    ).reset_index()
    ce.to_csv(out / "tables" / f"cam_correct_vs_error_{a.split}.csv", index=False)

    art = per.groupby(["model", "label"])[["bg_mass", "bg_area", "border_mass", "cam_area"]].mean().reset_index()
    art["class"] = art["label"].map(dict(enumerate(CLASSES)))
    art.to_csv(out / "tables" / f"cam_artifact_{a.split}.csv", index=False)

    # ---- summary ----
    summary = {"split": a.split, "n_slices": int(len(man)), "img_size": size,
               "models": list(models), "metric_means": {}}
    for mname in ["mobilenet_v3_small", "efficientnet_b0", "shufflenet_v2_x1_0", "soft_vote"]:
        g = per[(per["model"] == mname) & (per["label"] != 3)]      # tumour slices: mask metrics
        nt = per[(per["model"] == mname) & (per["label"] == 3)]     # no_tumor: artefact reference
        summary["metric_means"][mname] = {
            "n_tumour": int(len(g)),
            "mass_in_mask": float(g["mass_in_mask"].mean()),
            "mass_in_mask_ci95": boot_ci(g["mass_in_mask"]),
            "chance_mass": float(g["mask_area"].mean()),
            "mask_lift": float(g["mask_lift"].mean()),
            "mask_lift_ci95": boot_ci(g["mask_lift"]),
            "top_area_precision": float(g["top_area_precision"].mean()),
            "pointing": float(g["pointing"].mean()),
            "iou": float(g["iou"].mean()),
            "dice": float(g["dice"].mean()),
            "bg_mass": float(g["bg_mass"].mean()),
            "bg_area": float(g["bg_area"].mean()),
            "border_mass": float(g["border_mass"].mean()),
            "cam_area": float(g["cam_area"].mean()),
            "bg_mass_no_tumor": float(nt["bg_mass"].mean()),
            "bg_area_no_tumor": float(nt["bg_area"].mean()),
            "border_mass_no_tumor": float(nt["border_mass"].mean()),
            "accuracy": float(per[per["model"] == mname]["correct"].mean()),
        }

    def level(pointing, lift):
        if pointing >= 0.6 and lift >= 3:
            return "strong"
        if pointing >= 0.2 and lift >= 2:
            return "partial"
        return "weak"

    sv = by_mc[by_mc["model"] == "soft_vote"].set_index("class")
    e = summary["metric_means"]["soft_vote"]
    summary["verdict"] = {
        "overall": level(e["pointing"], e["mask_lift"]),
        "by_class": {c: level(float(r["pointing"]), float(r["mask_lift"]))
                     for c, r in sv.iterrows()},
        "artefact_low_for_best_model": bool(
            summary["metric_means"]["efficientnet_b0"]["border_mass"] <= 0.10),
        "n_errors_scored": int(len(per[(per["model"] == "soft_vote") & (per["correct"] == 0)])),
    }
    # unique slices, not per-model rows: count them on one model only
    summary["mask_metric_slices"] = int(
        tumor.loc[tumor["model"] == "soft_vote", "mask_available"].sum())
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # cross-check predictions against results/ (match by filename)
    if a.probs_table and Path(a.probs_table).exists() and a.split == "holdout":
        pt = pd.read_csv(a.probs_table)
        pt["fname"] = pt["path"].map(lambda p: Path(str(p)).name)
        mine = per[per["model"] == "soft_vote"].copy()
        mine["fname"] = mine["path"].map(lambda p: Path(str(p)).name)
        mg = mine.merge(pt[["fname", "pred"]], on="fname", suffixes=("", "_q2"))
        if len(mg):
            summary["agreement_with_q2_table"] = float((mg["pred"] == mg["pred_q2"]).mean())
            print(f"prediction agreement with {Path(a.probs_table).name}: "
                  f"{summary['agreement_with_q2_table']:.3f} (n={len(mg)})")
            (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # ---- figures ----
    make_figures(out, cam_store, per, by_mc, a.split)
    print(f"\nwritten to {out.resolve()}")


def pick(per, model, label, correct=1, order="desc"):
    g = per[(per["model"] == model) & (per["label"] == label) & (per["correct"] == correct)]
    if g.empty:
        return None
    g = g.sort_values("prob", ascending=(order == "asc"))
    return g.iloc[0]["path"]


def pick_median_iou(per, model, label):
    """Correct slice with prob >= 0.80 whose mask IoU is closest to the class median.

    no_tumor has no mask, so it falls back to the most confident correct slice.
    """
    g = per[(per["model"] == model) & (per["label"] == label) & (per["correct"] == 1)]
    g = g[g["prob"] >= 0.80].dropna(subset=["iou"])
    if g.empty:
        return pick(per, model, label)
    med = g["iou"].median()
    return g.iloc[(g["iou"] - med).abs().argsort().iloc[0]]["path"]


def make_figures(out, cam_store, per, by_mc, split):
    idx = {c["path"]: c for c in cam_store}
    models = ["mobilenet_v3_small", "efficientnet_b0", "shufflenet_v2_x1_0", "soft_vote"]

    # Fig 1: median-IoU correct slice per class, all models + mask contour
    fig, axes = plt.subplots(K, 6, figsize=(16, 11))
    for c in range(K):
        p = pick_median_iou(per, "soft_vote", c)
        if p is None:
            continue
        rec = idx[p]
        panel(axes[c, 0], rec["gray"], f"{CNAMES[c]}\ninput", vmin=0, vmax=255)
        if rec["mask"] is not None and rec["mask"].any():
            axes[c, 1].imshow(rec["gray"], cmap="gray")
            axes[c, 1].contour(rec["mask"].astype(float), levels=[0.5], colors="lime")
            axes[c, 1].set_xticks([]); axes[c, 1].set_yticks([])
            axes[c, 1].set_title("ground-truth mask", fontsize=9)
        else:
            panel(axes[c, 1], np.zeros_like(rec["gray"]), "no mask (no_tumor)")
        for j, mname in enumerate(models):
            overlay(axes[c, 2 + j], rec["gray"], rec["cam"][mname],
                    rec["mask"], PRETTY[mname])
    fig.suptitle(f"Predicted-class Grad-CAM, median-IoU slice per class ({split})", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "figures" / "fig1_cam_grid_by_class.png", dpi=150)
    plt.close(fig)

    # Fig 2: localisation metrics per class and model
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6))
    panels = [("mass_in_mask", "CAM mass inside tumour mask", (0, 0.25)),
              ("mask_lift", "mass in mask / mask area (chance = 1)", None),
              ("pointing", "pointing-game accuracy", (0, 1.0)),
              ("iou", "IoU (CAM>=0.5max vs mask)", (0, 0.5))]
    order = ["mobilenet_v3_small", "efficientnet_b0", "shufflenet_v2_x1_0", "soft_vote"]
    for ax, (metric, label, ylim) in zip(axes, panels):
        piv = by_mc.pivot(index="class", columns="model", values=metric).reindex(CLASSES[:-1])[order]
        piv.columns = [PRETTY[c] for c in piv.columns]
        piv.plot.bar(ax=ax, color=[MODEL_COLORS[c] for c in order], width=0.8)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("")
        if ylim:
            ax.set_ylim(*ylim)
        else:
            ax.axhline(1.0, ls="--", c="grey", lw=1)
            ax.set_ylim(0, max(1.2, float(piv.max().max()) * 1.15))
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7, loc="upper right")
        ax.tick_params(axis="x", labelsize=8, rotation=15)
    fig.suptitle("CAM-mask overlap by class (tumour classes)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "figures" / "fig2_localisation_metrics.png", dpi=150)
    plt.close(fig)

    # Fig 3: distributions + artefact focus
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    ens_t = per[(per["model"] == "soft_vote") & (per["label"] != 3)]
    data = [ens_t[ens_t["label"] == c]["mass_in_mask"].dropna().values for c in range(3)]
    axes[0].boxplot(data)
    axes[0].set_xticks([1, 2, 3])
    axes[0].set_xticklabels(CNAMES[:-1])
    axes[0].set_title("Soft-vote: CAM mass inside mask per class", fontsize=10)
    axes[0].set_ylim(0, 0.6)
    axes[0].grid(axis="y", alpha=0.3)

    per[per["label"] != 3].boxplot(column="mass_in_mask", by="model", ax=axes[1], rot=15)
    axes[1].set_title("CAM mass inside mask by model (tumour slices)", fontsize=10)
    axes[1].set_xlabel("")
    axes[1].set_ylim(0, 0.6)
    axes[1].grid(axis="y", alpha=0.3)

    art = per[per["label"] != 3].groupby("model")[["bg_mass", "border_mass"]].mean().reindex(models)
    art.index = [PRETTY[m] for m in models]
    art.columns = ["CAM mass outside head", "CAM mass in border ring"]
    art.plot.bar(ax=axes[2], color=["#E45756", "#F2A900"], width=0.8)
    axes[2].axhline(0.36, ls="--", c="grey", lw=1, label="border area share (0.36)")
    axes[2].set_title("Artefact focus on tumour slices", fontsize=10)
    axes[2].set_xlabel("")
    axes[2].set_ylim(0, 0.5)
    axes[2].legend(fontsize=8)
    axes[2].tick_params(axis="x", labelsize=8, rotation=15)
    axes[2].grid(axis="y", alpha=0.3)
    fig.suptitle("Localisation spread and artefact focus", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "figures" / "fig3_distributions_artefacts.png", dpi=150)
    plt.close(fig)

    # Fig 4: best vs worst IoU (soft vote)
    ens = per[per["model"] == "soft_vote"].dropna(subset=["iou"])
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 8.6))
    picks = []
    if not ens.empty:
        best = ens.sort_values("iou", ascending=False).head(2)
        worst = ens.sort_values("iou").head(2)
        picks = list(best.itertuples()) + list(worst.itertuples())
    for ax, rec_p in zip(axes.ravel(), picks):
        rec = idx[rec_p.path]
        overlay(ax, rec["gray"], rec["cam"]["soft_vote"], rec["mask"],
                f"{CLASSES[rec_p.label]} IoU={rec_p.iou:.2f}")
    for ax in axes.ravel()[len(picks):]:
        ax.axis("off")
    fig.suptitle("Soft-vote CAM: highest (top) vs lowest (bottom) mask IoU", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "figures" / "fig4_best_worst_iou.png", dpi=150)
    plt.close(fig)

    # Fig 5: errors, incl. meningioma <-> pituitary confusions
    errs = per[(per["model"] == "soft_vote") & (per["correct"] == 0)]
    pairs = [((1, 2), "meningioma -> pituitary"), ((2, 1), "pituitary -> meningioma")]
    ordered, seen = [], set()
    for (t, pr), ttl in pairs:
        sub = errs[(errs["label"] == t) & (errs["pred"] == pr)].sort_values("prob", ascending=False)
        for _, r in sub.head(2).iterrows():
            if r["path"] not in seen:
                ordered.append((r, ttl))
                seen.add(r["path"])
    for _, r in errs.sort_values("prob", ascending=False).iterrows():
        if r["path"] not in seen:
            ordered.append((r, f"{CLASSES[r['label']]} -> {CLASSES[r['pred']]}"))
            seen.add(r["path"])
    n = max(1, min(len(ordered), 6))
    ncol = min(n, 3)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.8 * ncol, 4.1 * nrow), squeeze=False)
    axes = axes.ravel()
    for ax, (r, ttl) in zip(axes, ordered):
        rec = idx[r["path"]]
        overlay(ax, rec["gray"], rec["cam"]["soft_vote"], rec["mask"], ttl)
    for ax in axes[len(ordered):]:
        ax.axis("off")
    fig.suptitle("Soft-vote CAM on misclassified slices", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "figures" / "fig5_error_cases.png", dpi=150)
    plt.close(fig)

    # Fig 6: no_tumor slices
    nt = per[(per["model"] == "soft_vote") & (per["label"] == 3)].sort_values("prob", ascending=False).head(3)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax, (_, r) in zip(axes, nt.iterrows()):
        rec = idx[r["path"]]
        overlay(ax, rec["gray"], rec["cam"]["soft_vote"], None,
                f"no tumor (p={r['prob']:.2f}) bg={r['bg_mass']:.2f}")
    fig.suptitle("no_tumor: soft-vote CAM distribution", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "figures" / "fig6_no_tumor.png", dpi=150)
    plt.close(fig)

if __name__ == "__main__":
    main()
