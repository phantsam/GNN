#!/usr/bin/env python3
"""
fix_t_points.py — diagnose and fix NaN T_points in finetune_te.pt

Run from D:\\pi_hmgnn:
    python fix_t_points.py
"""
import torch, sys, os
sys.path.insert(0, ".")

path = "data/processed/finetune_te.pt"
graphs = torch.load(path, weights_only=False)
print(f"Loaded {len(graphs)} graphs")

# Diagnose first 5
print("\n--- First 5 graphs T_points ---")
for i, g in enumerate(graphs[:5]):
    tp = g.T_points
    print(f"  graph {i}: T_points={tp.tolist()}")
    # Show all attributes
    print(f"    attrs: {[k for k in g.keys()]}")

# Check if S_targets has values (proxy for T ordering)
g0 = graphs[0]
print(f"\nGraph 0 S_targets: {g0.S_targets.tolist()}")
print(f"Graph 0 n_points:  {g0.n_points.tolist()}")

# Count how many graphs have all-NaN T_points
nan_T = sum(1 for g in graphs if g.T_points.isnan().all())
print(f"\nGraphs with all-NaN T_points: {nan_T} / {len(graphs)}")

# If all NaN, T was never saved — check if there's a workaround
# The rows were sorted by T before building, so we can't recover exact T
# BUT: StarryData2 uses fixed T grid [100,150,200,...] 
# Check n_points to infer num_T and whether T grid is recoverable
print("\nCannot recover T values — need to rebuild dataset with T column fix")
print("Run: python src/data/build_te_dataset.py --csv data/raw/thermoelectric_merged.csv --api_key YOUR_KEY")
print("(Will use MP cache — much faster than first run, ~minutes not hours)")