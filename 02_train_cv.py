"""Task 2 (WANG Ziyao): train one backbone with 5-fold CV and holdout inference.

For fold f: train on the other 4 CV folds (a 10% inner split is used for early stopping),
predict the held-out fold f (out-of-fold, OOF) and the 20% holdout.
Holdout probabilities = mean over the 5 fold models.

Tuning rule: choose hyperparameters by cv_oof macro-F1 ONLY. Holdout is for final reporting.

Example:
  python 02_train_cv.py --splits outputs/splits.csv --arch mobilenet_v3_small --lr 1e-3 --aug 1 --tag mnv3_lr1e-3_aug1
"""
import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from common import K, PCOLS, jdump, metrics

SEED = 42
BASE = Path(__file__).resolve().parent
ARCHS = ["mobilenet_v3_small", "efficientnet_b0", "shufflenet_v2_x1_0"]


class SliceDS(Dataset):
    def __init__(self, paths, labels, tf):
        self.paths = list(paths)
        self.labels = np.asarray(labels)
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), int(self.labels[i])


def make_tf(size, aug):
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    if aug:
        # No vertical flip or large rotation: keep anatomy plausible.
        ops = [
            transforms.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
        ]
    else:
        ops = [transforms.Resize((size, size))]
    return transforms.Compose(ops + [transforms.ToTensor(), norm])


def build_model(arch, pretrained):
    if arch == "mobilenet_v3_small":
        w = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        m = models.mobilenet_v3_small(weights=w)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, K)
    elif arch == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        m = models.efficientnet_b0(weights=w)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, K)
    elif arch == "shufflenet_v2_x1_0":
        w = models.ShuffleNet_V2_X1_0_Weights.DEFAULT if pretrained else None
        m = models.shufflenet_v2_x1_0(weights=w)
        m.fc = nn.Linear(m.fc.in_features, K)
    else:
        raise ValueError(arch)
    return m


def inner_split(df, seed):
    """~10% of the training folds, used only for early stopping. Grouped if patient_id exists."""
    if "patient_id" in df and df["patient_id"].notna().all():
        tr_pos, va_pos = next(
            StratifiedGroupKFold(10, shuffle=True, random_state=seed).split(
                np.zeros(len(df)), df["label"], df["patient_id"]
            )
        )
    else:
        tr_pos, va_pos = train_test_split(
            np.arange(len(df)), test_size=0.1, stratify=df["label"], random_state=seed
        )
    return df.iloc[tr_pos], df.iloc[va_pos]


@torch.no_grad()
def predict(model, loader, device, crit=None):
    model.eval()
    probs, ys, tot = [], [], 0.0
    for x, y in loader:
        logits = model(x.to(device))
        if crit is not None:
            tot += crit(logits, y.to(device)).item() * len(y)
        probs.append(torch.softmax(logits, 1).cpu().numpy())
        ys.append(y.numpy())
    ys = np.concatenate(ys)
    return np.concatenate(probs), ys, (tot / len(ys) if crit is not None else None)


def fit(model, dl_fit, dl_es, crit, args, device):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    best, best_state, bad, ep = float("inf"), None, 0, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        for x, y in dl_fit:
            x, y = x.to(device), y.to(device)
            loss = crit(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        _, _, vloss = predict(model, dl_es, device, crit)
        if vloss < best - 1e-4:
            best, bad = vloss, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    return model, best, ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default=str(BASE / "outputs" / "splits.csv"))
    ap.add_argument("--arch", required=True, choices=ARCHS)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--aug", type=int, default=1, help="1 = augmentation on, 0 = off")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--no_pretrained", action="store_true", help="ablation: train from scratch")
    ap.add_argument("--workers", type=int, default=0, help="DataLoader workers (0 is safest on Windows)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=str(BASE / "runs"))
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    df = pd.read_csv(args.splits)
    cv = df[df["split"] == "cv"].reset_index(drop=True)
    ho = df[df["split"] == "holdout"].reset_index(drop=True)
    run = Path(args.out) / args.tag
    run.mkdir(parents=True, exist_ok=True)

    tf_tr, tf_ev = make_tf(args.img_size, bool(args.aug)), make_tf(args.img_size, False)
    crit = nn.CrossEntropyLoss()
    kw = dict(batch_size=args.batch, num_workers=args.workers)

    oof_parts, ho_probs, fold_log = [], [], []
    for f in range(5):
        tr_all = cv[cv["fold"] != f]
        va = cv[cv["fold"] == f]
        fit_df, es_df = inner_split(tr_all, SEED + f)
        dl_fit = DataLoader(SliceDS(fit_df["path"], fit_df["label"], tf_tr), shuffle=True, **kw)
        dl_es = DataLoader(SliceDS(es_df["path"], es_df["label"], tf_ev), **kw)
        dl_va = DataLoader(SliceDS(va["path"], va["label"], tf_ev), **kw)
        dl_ho = DataLoader(SliceDS(ho["path"], ho["label"], tf_ev), **kw)

        torch.manual_seed(SEED + f)
        model = build_model(args.arch, pretrained=not args.no_pretrained).to(device)
        t0 = time.time()
        model, best_loss, n_ep = fit(model, dl_fit, dl_es, crit, args, device)
        p_va, y_va, _ = predict(model, dl_va, device)
        p_ho, _, _ = predict(model, dl_ho, device)

        fm = metrics(y_va, p_va)
        fold_log.append({"fold": f, "epochs_run": n_ep, "best_es_loss": round(best_loss, 4),
                         "macro_f1": round(fm["macro_f1"], 4), "accuracy": round(fm["accuracy"], 4),
                         "auroc": round(fm["auroc_ovr_macro"], 4), "sec": round(time.time() - t0)})
        print(fold_log[-1], flush=True)

        part = va[["path", "label", "fold"]].copy()
        for k in range(K):
            part[f"p{k}"] = p_va[:, k]
        oof_parts.append(part)
        ho_probs.append(p_ho)

    oof = pd.concat(oof_parts).reset_index(drop=True)
    ho_mean = np.mean(ho_probs, axis=0)
    hold_out = ho[["path", "label"]].copy()
    for k in range(K):
        hold_out[f"p{k}"] = ho_mean[:, k]
    oof.to_csv(run / "oof.csv", index=False)
    hold_out.to_csv(run / "holdout.csv", index=False)

    summary = {
        "config": vars(args),
        "folds": fold_log,
        "cv_oof": metrics(oof["label"], oof[PCOLS].to_numpy()),
        "holdout": metrics(hold_out["label"], ho_mean),
        "note": "Select hyperparameters on cv_oof only. holdout is for final reporting.",
    }
    jdump(summary, run / "metrics.json")
    c = summary["cv_oof"]
    print(f"\n[{args.tag}] CV OOF: macro-F1 {c['macro_f1']:.4f} | acc {c['accuracy']:.4f} "
          f"| AUROC {c['auroc_ovr_macro']:.4f}")


if __name__ == "__main__":
    main()
