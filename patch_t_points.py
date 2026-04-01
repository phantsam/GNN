#!/usr/bin/env python3
"""
patch_t_points_zt.py — fixes NaN T_points in finetune_zt.pt
============================================================
The finetune_zt dataset was built without populating T_points,
leaving all temperature entries as NaN. This causes te_collate
to skip every material (valid_t=0) → batches_ok=0 → no training.

This script reads the real measured temperatures from the CSV
and patches them into each graph's T_points tensor.

Run from ~/pi_hmgnn:
    python patch_t_points_zt.py

Saves patched dataset back to data/processed/finetune_zt.pt.
Drops graphs whose formula isn't found in the CSV (~1-2%).
"""
import torch
import pandas as pd
import sys
sys.path.insert(0, ".")

CSV_PATH = "data/raw/thermoelectric_merged.csv"
PT_PATH  = "data/processed/finetune_zt.pt"

# ── Load CSV ──────────────────────────────────────────────────────────────────
print(f"Loading {CSV_PATH} ...")
df = pd.read_csv(CSV_PATH, encoding="utf-8", low_memory=False)

# T is in the 'T' column (not 'temperature_K' which is all NaN)
df["T"] = pd.to_numeric(df["T"], errors="coerce")
df = df.dropna(subset=["T"])
print(f"  {len(df)} rows with valid T")

# ── Build formula → sorted T list mapping ────────────────────────────────────
print("Building formula → T mapping ...")
formula_T = {}
for formula, grp in df.groupby("formula"):
    T_vals = sorted(grp["T"].dropna().unique().tolist())
    formula_T[formula] = T_vals
print(f"  {len(formula_T)} unique formulae with T data")

# ── Load .pt dataset ──────────────────────────────────────────────────────────
print(f"\nLoading {PT_PATH} ...")
graphs = torch.load(PT_PATH, weights_only=False)
print(f"  {len(graphs)} graphs loaded")

# Verify the problem exists before patching
nan_before = sum(1 for g in graphs if g.T_points.isnan().all())
print(f"  Graphs with all-NaN T_points (before patch): {nan_before}/{len(graphs)}")

# ── Patch ─────────────────────────────────────────────────────────────────────
print("\nPatching T_points ...")
patched = []
skipped = 0

for g in graphs:
    formula = getattr(g, "formula", None)
    T_vals  = formula_T.get(formula) if formula else None

    if T_vals is None:
        skipped += 1
        continue   # drop — formula not in CSV

    n_T = int(g.num_T.item())

    if len(T_vals) >= n_T:
        T_tensor = torch.tensor(T_vals[:n_T], dtype=torch.float32)
    else:
        # More T-points in graph than CSV — pad by repeating last value
        T_tensor = torch.tensor(T_vals, dtype=torch.float32)
        while T_tensor.shape[0] < n_T:
            T_tensor = torch.cat([T_tensor, T_tensor[-1:]])

    g.T_points = T_tensor
    patched.append(g)

# ── Report ────────────────────────────────────────────────────────────────────
print(f"\nKept   : {len(patched)} graphs")
print(f"Dropped: {skipped} graphs ({100*skipped/len(graphs):.1f}% — formula not in CSV)")

# Verify no NaN T remaining
nan_after = sum(1 for g in patched if g.T_points.isnan().all())
print(f"Graphs with all-NaN T_points (after patch): {nan_after}  (should be 0)")

# Spot check
print(f"\nSpot check first 5:")
for g in patched[:5]:
    print(f"  {g.formula}: num_T={g.num_T.item()}  T={g.T_points.tolist()[:4]}...")

# Quick ZT target check
zt_coverage = sum(1 for g in patched
                  if hasattr(g, 'ZT_targets') and not g.ZT_targets.isnan().all())
print(f"\nZT coverage after patch: {zt_coverage}/{len(patched)} graphs "
      f"({100*zt_coverage/len(patched):.1f}%)")

# ── Save ──────────────────────────────────────────────────────────────────────
torch.save(patched, PT_PATH)
print(f"\nSaved {len(patched)} graphs → {PT_PATH}")
print("\nNext steps:")
print("  1. Delete old composition split files so they get regenerated:")
print("     rm -f data/splits/finetune_zt_train_comp_idx.pt")
print("     rm -f data/splits/finetune_zt_val_comp_idx.pt")
print("  2. python train.py")