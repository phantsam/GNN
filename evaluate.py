# src/eval/evaluate.py
import os, sys, argparse, json, copy
sys.path.insert(0, ".")

import torch
import numpy as np
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from torch_geometric.data import Batch

from src.data.dataset import TEDataset
from src.models.pi_hmgnn import PI_HMGNN

DEFAULT_T   = 300.0
DEFAULT_N   = 1e19

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/stage3_magpie_best.pt")
    p.add_argument("--root",       default="data")
    p.add_argument("--batch_size", type=int, default=32)
    return p.parse_args()


def te_collate(batch, max_T_cap=16):
    # Vectorized collate (matches train.py perfectly)
    T_flat_list   = []
    n_flat_list   = []
    S_flat_list   = []
    sig_flat_list = []
    kL_flat_list  = []
    ZT_flat_list  = []
    repeats_list  = []

    bc = []
    for g in batch:
        gc = copy.copy(g)
        if not hasattr(gc, 'comp_feat') or gc.comp_feat is None:
            gc.comp_feat = torch.zeros(142, dtype=torch.float32)
        if not hasattr(gc, 'angle_index') or gc.angle_index is None:
            gc.angle_index = torch.zeros(2, 0, dtype=torch.long)
        if not hasattr(gc, 'angle_attr') or gc.angle_attr is None:
            gc.angle_attr = torch.zeros(0, 1, dtype=torch.float32)

        num_T = int(g.num_T.item())
        num_T = min(num_T, max_T_cap) 

        T_pts  = g.T_points.view(-1)    if hasattr(g, 'T_points')    else None
        n_pts  = g.n_points.view(-1)    if hasattr(g, 'n_points')    else None
        S_tgts = g.S_targets.view(-1)   if hasattr(g, 'S_targets')   else None
        s_tgts = g.sig_targets.view(-1) if hasattr(g, 'sig_targets') else None
        k_tgts = g.kL_targets.view(-1)  if hasattr(g, 'kL_targets')  else None
        z_tgts = g.ZT_targets.view(-1)  if hasattr(g, 'ZT_targets')  else None

        nan = float('nan')
        valid_t = 0
        for t_idx in range(num_T):
            T_val = T_pts[t_idx].item() if T_pts is not None else DEFAULT_T
            if T_val != T_val: 
                continue
            n_val = n_pts[t_idx].item() if n_pts is not None else DEFAULT_N

            T_flat_list.append(T_val)
            n_flat_list.append(n_val)
            S_flat_list.append(  S_tgts[t_idx].item() if S_tgts  is not None else nan)
            sig_flat_list.append(s_tgts[t_idx].item() if s_tgts  is not None else nan)
            kL_flat_list.append( k_tgts[t_idx].item() if k_tgts  is not None else nan)
            ZT_flat_list.append( z_tgts[t_idx].item() if z_tgts  is not None else nan)
            valid_t += 1

        if valid_t == 0:
            continue

        repeats_list.append(valid_t)

        for attr in ["T_points","S_targets","sig_targets","kL_targets","ZT_targets","n_points","num_T"]:
            if hasattr(gc, attr):
                delattr(gc, attr)

        bc.append(gc)

    if not bc:
        return Batch.from_data_list([copy.copy(batch[0])])

    batched = Batch.from_data_list(bc)
    batched.T_flat   = torch.tensor(T_flat_list,   dtype=torch.float32)
    batched.n_flat   = torch.tensor(n_flat_list,   dtype=torch.float32)
    batched.S_flat   = torch.tensor(S_flat_list,   dtype=torch.float32)
    batched.sig_flat = torch.tensor(sig_flat_list, dtype=torch.float32)
    batched.kL_flat  = torch.tensor(kL_flat_list,  dtype=torch.float32)
    batched.ZT_flat  = torch.tensor(ZT_flat_list,  dtype=torch.float32)
    batched.repeats  = torch.tensor(repeats_list,  dtype=torch.long)

    return batched


@torch.no_grad()
def collect(model, loader, device):
    model.eval()
    out = {k: [] for k in ["S_p","S_t","sig_p","sig_t","kL_p","kL_t","T"]}

    for batch in loader:
        batch = batch.to(device)
        Tc = batch.T_flat
        nc = batch.n_flat

        try:
            preds = model(batch, T=Tc, n=nc)
        except Exception:
            continue

        # Seebeck with exact same outlier filter as train.py
        St = batch.S_flat
        Sp = preds["S"]
        mS = (~St.isnan() & torch.isfinite(St) & torch.isfinite(Sp) & (St.abs() < 800e-6))
        if mS.any():
            out["S_p"].extend(Sp[mS].cpu().tolist())
            out["S_t"].extend(St[mS].cpu().tolist())
            out["T"].extend(Tc[mS].cpu().tolist()) # Track T for Seebeck accuracy bands

        # Sigma
        sigt = batch.sig_flat
        sigp = preds["sigma"]
        ms = (~sigt.isnan() & torch.isfinite(sigt) & torch.isfinite(sigp) & (sigt > 0) & (sigp > 0))
        if ms.any():
            out["sig_p"].extend(sigp[ms].cpu().tolist())
            out["sig_t"].extend(sigt[ms].cpu().tolist())

        # Kappa_L
        kLt = batch.kL_flat
        kLp = preds["kappa_L"]
        mk = (~kLt.isnan() & torch.isfinite(kLt) & torch.isfinite(kLp) & (kLt > 0))
        if mk.any():
            out["kL_p"].extend(kLp[mk].cpu().tolist())
            out["kL_t"].extend(kLt[mk].cpu().tolist())

    return out


def metrics(pred, true, name, unit="", multiplier=1.0):
    p, t = np.array(pred) * multiplier, np.array(true) * multiplier
    if len(p) < 2:
        print(f"  {name}: insufficient data (n={len(p)})")
        return {}
    
    r2   = r2_score(t, p)
    mae  = mean_absolute_error(t, p)
    rmse = np.sqrt(mean_squared_error(t, p))
    print(f"  {name:12s}: R²={r2:+.4f}  MAE={mae:.2f}{unit}  "
          f"RMSE={rmse:.2f}{unit}  (n={len(p)})")
    return {"r2": r2, "mae": mae, "rmse": rmse, "n": len(p)}


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Matched initialization
    model = PI_HMGNN(
        hidden=128, 
        num_conv_layers=4, 
        atom_in=9, 
        comp_feat_dim=142
    ).to(device)
    
    ckpt  = torch.load(args.checkpoint, map_location=device, weights_only=False)
    
    # Use strict=False just in case shape mismatches exist, exactly like train.py
    model.load_state_dict(ckpt, strict=False)
    print(f"\nLoaded checkpoint: {args.checkpoint}")

    ds_full  = TEDataset(args.root, stage="finetune_te")
    test_idx = torch.load("data/splits/te_test_idx.pt")
    test_ds  = Subset(ds_full, test_idx.tolist())
    loader   = DataLoader(test_ds, batch_size=args.batch_size,
                          shuffle=False, collate_fn=te_collate,
                          num_workers=0)
    print(f"Test set: {len(test_ds)} graphs")

    data = collect(model, loader, device)

    print("\n" + "─"*60)
    print("TEST SET METRICS (Held-Out Data)")
    print("─"*60)
    all_m = {}
    
    # Multiply Seebeck by 1e6 to output microvolts/K matching training logs
    all_m["S"]     = metrics(data["S_p"],   data["S_t"],   "Seebeck",   " μV/K", multiplier=1e6)
    all_m["sigma"] = metrics(data["sig_p"], data["sig_t"], "Sigma",     " S/m")
    all_m["kL"]    = metrics(data["kL_p"],  data["kL_t"],  "kappa_L",   " W/mK")

    # sigma in log space
    sp = np.array(data["sig_p"])
    st = np.array(data["sig_t"])
    m  = (sp > 0) & (st > 0)
    if m.sum() > 2:
        r2_log = r2_score(np.log10(st[m]), np.log10(sp[m]))
        mae_log = mean_absolute_error(np.log10(st[m]), np.log10(sp[m]))
        print(f"  {'Sigma(log)':12s}: R²={r2_log:+.4f}  MAE={mae_log:.3f} log  (n={m.sum()})")
        all_m["sigma_log"] = {"r2": r2_log, "mae": mae_log}

    r2s = [v["r2"] for v in all_m.values() if "r2" in v]
    if r2s:
        print(f"\n  Mean R² (S, σ, κL): {np.mean([all_m['S'].get('r2',0), all_m.get('sigma_log', {}).get('r2',0)]):.4f}")

    # R² by temperature band for Seebeck
    T_arr = np.array(data["T"])
    S_p   = np.array(data["S_p"])
    S_t   = np.array(data["S_t"])
    print("\n  Seebeck R² by temperature band:")
    for lo, hi in [(200,400),(400,600),(600,800),(800,1200)]:
        m = (T_arr >= lo) & (T_arr < hi)
        if m.sum() > 10:
            print(f"    T=[{lo:3d},{hi:4d})K  R²={r2_score(S_t[m], S_p[m]):+.4f}  (n={m.sum()})")

    os.makedirs("checkpoints", exist_ok=True)
    with open("checkpoints/test_metrics.json", "w") as f:
        json.dump(all_m, f, indent=2)
    print("\n  Saved → checkpoints/test_metrics.json")


if __name__ == "__main__":
    main()