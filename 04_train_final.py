"""Task 2 handoff (WANG Ziyao -> XU Yiran): retrain the selected config of each backbone
on all CV data and save the weights for Grad-CAM (Q.3).

Run in PyCharm without arguments, after run_grid.py has finished.
Outputs in final_models/:
  mobilenet_v3_small.pt, efficientnet_b0.pt, shufflenet_v2_x1_0.pt   (state_dict)
  selected.json   chosen config per model + holdout check

Loading a model (for Grad-CAM):
  import importlib.util, torch
  spec = importlib.util.spec_from_file_location("train_cv", "02_train_cv.py")
  T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
  m = T.build_model("efficientnet_b0", pretrained=False)
  m.load_state_dict(torch.load("final_models/efficientnet_b0.pt", map_location="cpu")); m.eval()
  preprocessing = T.make_tf(224, aug=False)   # same resize + ImageNet normalisation as training

Suggested Grad-CAM target layers (last conv block):
  mobilenet_v3_small -> m.features[-1]
  efficientnet_b0    -> m.features[-1]
  shufflenet_v2_x1_0 -> m.conv5
Class index order: 0 glioma, 1 meningioma, 2 pituitary, 3 no_tumor
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from common import jdump, metrics

BASE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("train_cv", BASE / "02_train_cv.py")
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)


def best_configs(runs_dir):
    """Best config per architecture by CV OOF macro-F1 (quick runs excluded)."""
    best = {}
    for m in Path(runs_dir).glob("*/metrics.json"):
        if m.parent.name.endswith("_quick"):
            continue
        j = json.loads(m.read_text(encoding="utf-8"))
        arch, f1 = j["config"]["arch"], j["cv_oof"]["macro_f1"]
        if arch not in best or f1 > best[arch][1]:
            best[arch] = (j["config"], f1, m.parent.name)
    if len(best) < 3:
        raise SystemExit("need finished runs for all 3 architectures (run run_grid.py first)")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default=str(BASE / "outputs" / "splits.csv"))
    ap.add_argument("--runs_dir", default=str(BASE / "runs"))
    ap.add_argument("--out", default=str(BASE / "final_models"))
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    df = pd.read_csv(a.splits)
    cv = df[df["split"] == "cv"].reset_index(drop=True)
    ho = df[df["split"] == "holdout"].reset_index(drop=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    selected, ho_probs, y_ho = {}, [], None
    for arch, (cfg, cv_f1, tag) in sorted(best_configs(a.runs_dir).items()):
        print(f"\n>>> {arch}: using {tag} (CV macro-F1 {cv_f1:.4f})", flush=True)
        args = argparse.Namespace(**cfg)  # lr, wd, epochs, patience, batch, ...
        fit_df, es_df = T.inner_split(cv, T.SEED)
        tf_tr, tf_ev = T.make_tf(cfg["img_size"], bool(cfg["aug"])), T.make_tf(cfg["img_size"], False)
        kw = dict(batch_size=cfg["batch"], num_workers=a.workers)
        dl_fit = DataLoader(T.SliceDS(fit_df["path"], fit_df["label"], tf_tr), shuffle=True, **kw)
        dl_es = DataLoader(T.SliceDS(es_df["path"], es_df["label"], tf_ev), **kw)
        dl_ho = DataLoader(T.SliceDS(ho["path"], ho["label"], tf_ev), **kw)

        torch.manual_seed(T.SEED)
        model = T.build_model(arch, pretrained=not cfg.get("no_pretrained", False)).to(device)
        model, best_loss, n_ep = T.fit(model, dl_fit, dl_es, nn.CrossEntropyLoss(), args, device)
        p_ho, y_ho, _ = T.predict(model, dl_ho, device)
        m = metrics(y_ho, p_ho)
        torch.save(model.state_dict(), out / f"{arch}.pt")
        ho_probs.append(p_ho)
        selected[arch] = {"from_run": tag, "cv_macro_f1": cv_f1, "lr": cfg["lr"], "aug": cfg["aug"],
                          "img_size": cfg["img_size"], "epochs_run": n_ep,
                          "holdout_macro_f1": m["macro_f1"], "weights": f"{arch}.pt"}
        print(f"saved {arch}.pt | epochs {n_ep} | holdout macro-F1 {m['macro_f1']:.4f}")

    ens = metrics(y_ho, np.mean(ho_probs, axis=0))
    selected["soft_vote_holdout_macro_f1"] = ens["macro_f1"]
    jdump(selected, out / "selected.json")
    print(f"\nsoft-vote (final models) holdout macro-F1 {ens['macro_f1']:.4f}")
    print(f"written to {out.resolve()}")


if __name__ == "__main__":
    main()
