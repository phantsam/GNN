#!/usr/bin/env python3
"""
Run from D:\\pi_hmgnn: python fix_inf_sigma.py
Removes inf/nan sigma values from finetune_te.pt in-place.
"""
import torch

PT_PATH = "data/processed/finetune_te.pt"
print(f"Loading {PT_PATH} ...")
graphs = torch.load(PT_PATH, weights_only=False)

fixed = 0
for g in graphs:
    sig = g.sig_targets
    bad = ~torch.isfinite(sig)   # catches both inf and nan
    if bad.any():
        sig = sig.clone()
        sig[bad] = float("nan")  # replace inf with nan (skipped in loss)
        g.sig_targets = sig
        fixed += 1

print(f"Fixed {fixed} graphs with inf/nan sigma")
torch.save(graphs, PT_PATH)
print("Saved. No need to re-split.")