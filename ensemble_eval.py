#!/usr/bin/env python3
"""
ensemble_eval.py  —  PI-HMGNN v2
=================================
Mirrors run_val_te() from train.py exactly.
The only difference: averages predictions across N seed models.

Run:  python ensemble_eval.py
"""

import os, sys, torch, numpy as np
sys.path.insert(0, ".")

from torch.utils.data import DataLoader, Subset
from sklearn.metrics import r2_score

from src.data.dataset import TEDataset
from src.models.pi_hmgnn import PI_HMGNN, load_checkpoint_filtered

import importlib.util
spec = importlib.util.spec_from_file_location("train_module", "train.py")
train_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_mod)
te_collate = train_mod.te_collate

SEEDS   = [0, 1, 2, 3, 4]
DATASET = "finetune_zt"

VAL_SPLIT = f"data/splits/{DATASET}_val_comp_idx.pt"
if not os.path.exists(VAL_SPLIT):
    VAL_SPLIT = f"data/splits/{DATASET}_val_idx.pt"
if not os.path.exists(VAL_SPLIT):
    print(f"ERROR: no val split at {VAL_SPLIT}"); sys.exit(1)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nDevice: {device}")
print(f"Seeds:  {SEEDS}")
print(f"Split:  {VAL_SPLIT}")


def make_model():
    return PI_HMGNN(
        hidden=128, num_conv_layers=4, alignn_layers=4,
        atom_in=9, comp_feat_dim=142, t_enc_dim=64, ft_d_token=64,
    ).to(device)


@torch.no_grad()
def collect_predictions(model, loader):
    """
    Collect parallel arrays of pred/true for ZT, S, sigma.
    Arrays are same length (total T-points in val set).
    Errors fill NaN to maintain alignment.
    """
    model.eval()
    ZTp, ZTt, Sp, St, sip, sit = [], [], [], [], [], []

    for batch in loader:
        batch = batch.to(device)
        N = int(batch.T_flat.shape[0])
        try:
            preds = model(batch, T=batch.T_flat, n=batch.n_flat)
            ZTp.extend(preds["ZT"].cpu().tolist())
            Sp.extend( preds["S"].cpu().tolist())
            sip.extend(preds["sigma"].cpu().tolist())
        except Exception as e:
            print(f"  [warn] {e}")
            ZTp.extend([float('nan')] * N)
            Sp.extend( [float('nan')] * N)
            sip.extend([float('nan')] * N)

        ZTt.extend(batch.ZT_flat.cpu().tolist())
        St.extend( batch.S_flat.cpu().tolist())
        sit.extend(batch.sig_flat.cpu().tolist())

    return {
        "ZT_pred":  np.array(ZTp,  dtype=np.float32),
        "ZT_true":  np.array(ZTt,  dtype=np.float32),
        "S_pred":   np.array(Sp,   dtype=np.float32),
        "S_true":   np.array(St,   dtype=np.float32),
        "sig_pred": np.array(sip,  dtype=np.float32),
        "sig_true": np.array(sit,  dtype=np.float32),
    }


def score(d, label=""):
    ZTp, ZTt = d["ZT_pred"], d["ZT_true"]
    Sp,  St  = d["S_pred"],  d["S_true"]
    sip, sit = d["sig_pred"], d["sig_true"]

    m_zt  = np.isfinite(ZTt) & (ZTt >= 0) & (ZTt <= 4.0) & np.isfinite(ZTp) & (ZTp >= 0)
    m_s   = np.isfinite(St)  & (np.abs(St) < 800e-6)      & np.isfinite(Sp)
    m_sig = np.isfinite(sit) & (sit > 0) & np.isfinite(sip) & (sip > 0)

    r2_zt  = r2_score(ZTt[m_zt],           ZTp[m_zt])           if m_zt.sum()  > 1 else float('nan')
    r2_s   = r2_score(St[m_s],             Sp[m_s])             if m_s.sum()   > 1 else float('nan')
    r2_sig = r2_score(np.log10(sit[m_sig]),np.log10(sip[m_sig]))if m_sig.sum() > 1 else float('nan')
    mae_zt = float(np.mean(np.abs(ZTp[m_zt]-ZTt[m_zt])))       if m_zt.sum()  > 0 else float('nan')
    mae_s  = float(np.mean(np.abs(Sp[m_s] -St[m_s]))*1e6)      if m_s.sum()   > 0 else float('nan')
    comb   = float(np.nanmean([r2_zt, r2_zt, r2_s, r2_sig]))

    tag = f"[{label}]" if label else ""
    print(f"  {tag:12s} R²(ZT)={r2_zt:.4f}  R²(S)={r2_s:.4f}  R²(σ)={r2_sig:.4f}  "
          f"R²(comb)={comb:.4f}  ZT_MAE={mae_zt:.4f}  S_MAE={mae_s:.1f}µV/K  "
          f"n_ZT={m_zt.sum()}  n_S={m_s.sum()}")
    return r2_zt, r2_s, r2_sig, comb, mae_zt


def main():
    ds_full    = TEDataset("data", stage=DATASET)
    val_idx    = torch.load(VAL_SPLIT, weights_only=False)
    val_ds     = Subset(ds_full, val_idx.tolist())
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False,
                            collate_fn=te_collate, num_workers=0)
    print(f"Val set: {len(val_ds)} materials\n")

    all_preds  = []
    seed_combs = []

    for seed in SEEDS:
        ckpt = f"checkpoints/stage3_zt_seed{seed}_best.pt"
        if not os.path.exists(ckpt):
            print(f"  Seed {seed}: not found — skipping"); continue

        print(f"  Loading seed {seed} from {ckpt}")
        model = make_model()
        load_checkpoint_filtered(model, ckpt, device, verbose=False)
        p = collect_predictions(model, val_loader)
        all_preds.append(p)
        _, _, _, comb, _ = score(p, label=f"seed {seed}")
        seed_combs.append(comb)
        del model; torch.cuda.empty_cache()

    if not all_preds:
        print("No checkpoints found."); return

    # Ensemble: NaN-safe mean across seeds (arrays are all same length)
    ens = {
        "ZT_pred":  np.nanmean([p["ZT_pred"]  for p in all_preds], axis=0),
        "ZT_true":  all_preds[0]["ZT_true"],
        "S_pred":   np.nanmean([p["S_pred"]    for p in all_preds], axis=0),
        "S_true":   all_preds[0]["S_true"],
        "sig_pred": np.nanmean([p["sig_pred"]  for p in all_preds], axis=0),
        "sig_true": all_preds[0]["sig_true"],
    }
    zt_std = float(np.nanmean(np.std([p["ZT_pred"] for p in all_preds], axis=0)))

    print(f"\n{'─'*70}")
    print(f"  ENSEMBLE ({len(all_preds)} models, seeds {SEEDS[:len(all_preds)]})")
    print(f"{'─'*70}")
    _, _, _, ens_comb, _ = score(ens, label="ensemble")
    best = max(seed_combs)
    print(f"\n  ZT diversity (mean std across seeds): {zt_std:.4f}")
    print(f"  Best single seed R²(comb):  {best:.4f}")
    print(f"  Ensemble R²(comb):          {ens_comb:.4f}  (gain: {ens_comb-best:+.4f})")


if __name__ == "__main__":
    main()