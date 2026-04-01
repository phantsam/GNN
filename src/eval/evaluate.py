# src/eval/evaluate.py

import os, sys, argparse, json
sys.path.insert(0, ".")

import torch
import numpy as np
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from torch_geometric.data import Batch

from src.data.dataset import TEDataset
from src.models.pi_hmgnn import PI_HMGNN
from train import te_collate


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/stage3_best.pt")
    p.add_argument("--root",       default="data")
    p.add_argument("--batch_size", type=int, default=32)
    return p.parse_args()


@torch.no_grad()
def collect(model, loader, device):
    model.eval()
    out = {k: [] for k in ["S_p","S_t","sig_p","sig_t",
                             "kL_p","kL_t","ZT_p","ZT_t","T"]}

    for batch in loader:
        batch = batch.to(device)
        max_T = int(batch.num_T.max().item())

        for t_idx in range(max_T):
            valid_mask = batch.num_T > t_idx
            if not valid_mask.any():
                continue

            T_col = batch.T_points[valid_mask, t_idx]
            n_col = batch.n_points[valid_mask, t_idx]
            if T_col.isnan().all():
                continue

            valid_idx = valid_mask.nonzero(as_tuple=True)[0]
            sub = Batch.from_data_list(batch.index_select(valid_idx))

            sub.T_points    = batch.T_points[valid_mask]
            sub.S_targets   = batch.S_targets[valid_mask]
            sub.sig_targets = batch.sig_targets[valid_mask]
            sub.kL_targets  = batch.kL_targets[valid_mask]
            sub.ZT_targets  = batch.ZT_targets[valid_mask]
            sub.n_points    = batch.n_points[valid_mask]

            preds = model(sub, T=T_col, n=n_col)
            nan_mask = ~T_col.isnan()

            def add(pk, tk, pc, tc):
                p = preds[pk][nan_mask].cpu().numpy()
                t = getattr(sub, tk)[nan_mask, t_idx].cpu().numpy()
                m = ~np.isnan(t)
                out[pc].extend(p[m].tolist())
                out[tc].extend(t[m].tolist())

            add("S",       "S_targets",   "S_p",   "S_t")
            add("sigma",   "sig_targets", "sig_p", "sig_t")
            add("kappa_L", "kL_targets",  "kL_p",  "kL_t")
            add("ZT",      "ZT_targets",  "ZT_p",  "ZT_t")
            out["T"].extend(T_col[nan_mask].cpu().numpy().tolist())

    return out


def metrics(pred, true, name, unit=""):
    p, t = np.array(pred), np.array(true)
    if len(p) == 0:
        print(f"  {name}: no data")
        return {}
    r2   = r2_score(t, p)
    mae  = mean_absolute_error(t, p)
    rmse = np.sqrt(mean_squared_error(t, p))
    print(f"  {name:12s}: R²={r2:+.4f}  MAE={mae:.3e}{unit}  "
          f"RMSE={rmse:.3e}{unit}  (n={len(p)})")
    return {"r2": r2, "mae": mae, "rmse": rmse, "n": len(p)}


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = PI_HMGNN(hidden=128, num_conv_layers=4).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=False,
                                     weights_only=False))

    ds_full  = TEDataset(args.root, stage="finetune_te")
    test_idx = torch.load("data/splits/te_test_idx.pt", weights_only=False)
    loader   = DataLoader(Subset(ds_full, test_idx.tolist()),
                          batch_size=args.batch_size, shuffle=False,
                          collate_fn=te_collate)

    data = collect(model, loader, device)

    print("\n" + "─"*60)
    print("TEST SET METRICS")
    print("─"*60)
    all_m = {}
    all_m["S"]     = metrics(data["S_p"],   data["S_t"],   "Seebeck",  " V/K")
    all_m["sigma"] = metrics(data["sig_p"], data["sig_t"], "Conduct.", " S/m")
    all_m["kL"]    = metrics(data["kL_p"],  data["kL_t"],  "kappa_L",  " W/mK")
    all_m["ZT"]    = metrics(data["ZT_p"],  data["ZT_t"],  "ZT",       "")

    r2s = [v["r2"] for v in all_m.values() if "r2" in v]
    if r2s:
        print(f"\n  Mean R²: {np.mean(r2s):.4f}")

    T_arr = np.array(data["T"])
    ZT_p  = np.array(data["ZT_p"])
    ZT_t  = np.array(data["ZT_t"])
    print("\n  ZT R² by temperature band:")
    for lo, hi in [(200,400),(400,600),(600,800),(800,1200)]:
        m = (T_arr >= lo) & (T_arr < hi)
        if m.sum() > 10:
            print(f"    T=[{lo},{hi})K: R²={r2_score(ZT_t[m],ZT_p[m]):.4f}  "
                  f"(n={m.sum()})")

    os.makedirs("checkpoints", exist_ok=True)
    with open("checkpoints/test_metrics.json", "w") as f:
        json.dump(all_m, f, indent=2)
    print("\n  Saved → checkpoints/test_metrics.json")


if __name__ == "__main__":
    main()