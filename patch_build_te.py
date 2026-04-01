#!/usr/bin/env python3
"""
patch_t_points.py
Run from D:\\pi_hmgnn: python patch_t_points.py

Fixes T_points=NaN in existing finetune_te.pt by reading temperature
directly from the CSV and patching each graph in-place.
"""
import torch
import pandas as pd
import os

CSV_PATH = "data/raw/thermoelectric_dataset_clean.csv"
PT_PATH  = "data/processed/finetune_te.pt"
OUT_PATH = "data/processed/finetune_te.pt"

print("Loading dataset...")
graphs = torch.load(PT_PATH, weights_only=False)
print(f"Loaded {len(graphs)} graphs")

print("Loading CSV...")
df = pd.read_csv(CSV_PATH, encoding="utf-8", on_bad_lines="skip")

# Find the temperature column regardless of exact name
T_col = None
for col in df.columns:
    if "temp" in col.lower() or col.strip().lower() in ("t", "t [k]", "t(k)"):
        T_col = col
        break
if T_col is None:
    raise RuntimeError(f"No temperature column found. Columns: {df.columns.tolist()}")
print(f"Temperature column: '{T_col}'")

# Build formula -> sorted list of T values
from collections import defaultdict
formula_T = defaultdict(list)
for _, row in df.iterrows():
    f = str(row.get("formula", "")).strip()
    t = row.get(T_col)
    try:
        formula_T[f].append(float(t))
    except (TypeError, ValueError):
        pass

# Sort each formula's T list
for f in formula_T:
    formula_T[f] = sorted(formula_T[f])

# Patch each graph
patched = 0
skipped = 0
for g in graphs:
    formula = getattr(g, "formula", None)
    if formula is None or formula not in formula_T:
        skipped += 1
        continue
    
    T_list = formula_T[formula]
    n_T    = g.num_T.item()
    
    # Slice to match exactly how many T points the graph has
    T_vals = T_list[:n_T]
    
    # Pad with NaN if fewer T values in CSV than stored in graph
    while len(T_vals) < n_T:
        T_vals.append(float("nan"))
    
    g.T_points = torch.tensor(T_vals, dtype=torch.float32)
    patched += 1

print(f"Patched : {patched}")
print(f"Skipped : {skipped}")

# Verify
sample = graphs[0]
print(f"\nSample T_points: {sample.T_points}")
print(f"NaN count in sample: {sample.T_points.isnan().sum().item()}")

torch.save(graphs, OUT_PATH)
print(f"\nSaved -> {OUT_PATH}")