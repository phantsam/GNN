# evaluate.py — PI-HMGNN v2 test-set evaluation
# Usage: python3 evaluate.py [--checkpoint path] [--seed 0]
#
# IMPORTANT: Uses run_val_te() from train.py — identical logic to what was used
# during training. Guarantees apples-to-apples comparison vs val R²(ZT)=0.704.
#
# Test split: reconstructed from make_comp_splits using same seed as training.
# If data/splits/finetune_zt_test_comp_idx.pt exists on disk it is loaded
# directly; otherwise the 3-way split is recomputed from scratch (same seed).

import os, sys, argparse, json, torch, numpy as np
sys.path.insert(0, ".")

from collections import defaultdict
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import r2_score

from src.data.dataset import TEDataset
from src.models.pi_hmgnn import PI_HMGNN, load_checkpoint_filtered
from train import run_val_te, te_collate


def make_comp_splits_3way(ds, train_frac=0.80, val_frac=0.10, seed=42):
    """
    Reconstruct the SAME 3-way split used during training.
    train.py only saved train+val — test is the remainder.
    seed=42 is hardcoded in train.py's make_comp_splits.
    """
    formula_to_indices = defaultdict(list)
    for idx in range(len(ds)):
        mat_id = getattr(ds[idx], 'formula', str(idx))
        formula_to_indices[str(mat_id)].append(idx)

    unique_mats = list(formula_to_indices.keys())
    g    = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(unique_mats), generator=g).tolist()

    n_train = int(len(unique_mats) * train_frac)
    n_val   = int(len(unique_mats) * val_frac)
    # test = everything after train+val in the permutation

    train_idx, val_idx, test_idx = [], [], []
    for i, mat_idx in enumerate(perm):
        mat_id = unique_mats[mat_idx]
        if i < n_train:
            train_idx.extend(formula_to_indices[mat_id])
        elif i < n_train + n_val:
            val_idx.extend(formula_to_indices[mat_id])
        else:
            test_idx.extend(formula_to_indices[mat_id])

    n_test = len(perm) - n_train - n_val
    print(f"  3-way composition split (seed={seed}):")
    print(f"    train: {n_train} mats → {len(train_idx)} graphs")
    print(f"    val:   {n_val} mats   → {len(val_idx)} graphs")
    print(f"    test:  {n_test} mats  → {len(test_idx)} graphs")

    return (torch.tensor(train_idx, dtype=torch.long),
            torch.tensor(val_idx,   dtype=torch.long),
            torch.tensor(test_idx,  dtype=torch.long))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/stage3_zt_seed0_best.pt")
    p.add_argument("--seed",       type=int, default=0,
                   help="Training seed (only affects checkpoint name default)")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--split",      default="test",
                   choices=["test", "val", "train"],
                   help="Which split to evaluate on")
    args = p.parse_args()

    # Auto-name checkpoint by seed if default
    if args.seed != 0 and args.checkpoint == "checkpoints/stage3_zt_seed0_best.pt":
        args.checkpoint = f"checkpoints/stage3_zt_seed{args.seed}_best.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Split: {args.split}")

    # ── Load model ──────────────────────────────────────────────────────────
    model = PI_HMGNN().to(device)
    result = load_checkpoint_filtered(model, args.checkpoint, device)
    model.eval()

    # ── Load dataset ────────────────────────────────────────────────────────
    ds = TEDataset("data", stage="finetune_zt")

    # Try loading pre-saved test split first
    test_split_path = "data/splits/finetune_zt_test_comp_idx.pt"
    val_split_path  = "data/splits/finetune_zt_val_comp_idx.pt"
    train_split_path = "data/splits/finetune_zt_train_comp_idx.pt"

    if args.split == "test" and os.path.exists(test_split_path):
        print(f"  Loading pre-saved test split from {test_split_path}")
        idx = torch.load(test_split_path, weights_only=False)
    elif args.split == "val" and os.path.exists(val_split_path):
        print(f"  Loading pre-saved val split from {val_split_path}")
        idx = torch.load(val_split_path, weights_only=False)
    elif args.split == "train" and os.path.exists(train_split_path):
        print(f"  Loading pre-saved train split from {train_split_path}")
        idx = torch.load(train_split_path, weights_only=False)
    else:
        # Recompute 3-way split with same seed as train.py
        print(f"  Pre-saved split not found — recomputing 3-way split (seed=42)")
        train_idx, val_idx, test_idx = make_comp_splits_3way(ds, seed=42)
        os.makedirs("data/splits", exist_ok=True)
        torch.save(test_idx,  test_split_path)
        torch.save(val_idx,   val_split_path)
        torch.save(train_idx, train_split_path)
        print(f"  Saved splits to data/splits/")
        if args.split == "test":
            idx = test_idx
        elif args.split == "val":
            idx = val_idx
        else:
            idx = train_idx

    print(f"  {args.split} set: {len(idx)} graphs")

    # ── Run evaluation using IDENTICAL logic to training val ────────────────
    loader = DataLoader(
        Subset(ds, idx.tolist()),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=te_collate,
        num_workers=0,
    )

    r2 = run_val_te(model, loader, device)

    # ── Print results ────────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"  {args.split.upper()} SET METRICS  ({args.checkpoint})")
    print(f"{'─'*60}")
    print(f"  R²(ZT)  = {r2['ZT']:+.4f}    MAE = {r2['ZT_MAE']:.4f}")
    print(f"  R²(S)   = {r2['S']:+.4f}    MAE = {r2['S_MAE_uVK']:.1f} µV/K")
    print(f"  R²(σ)   = {r2['sigma']:+.4f}    MAE(log₁₀) = {r2['sigma_MAE_log']:.4f}")
    print(f"  R²(comb)= {r2['combined']:+.4f}")
    print(f"\n  Na & Chang 2022 SOTA: R²(ZT) = 0.71")
    delta = r2['ZT'] - 0.71
    if delta > 0:
        print(f"  ✓ BEATS SOTA by {delta:+.4f}")
    else:
        print(f"  ✗ Below SOTA by {delta:.4f}")

    # ── Save results ─────────────────────────────────────────────────────────
    out = {
        "checkpoint": args.checkpoint,
        "split": args.split,
        "r2_ZT":    r2["ZT"],
        "r2_S":     r2["S"],
        "r2_sigma": r2["sigma"],
        "r2_comb":  r2["combined"],
        "mae_ZT":   r2["ZT_MAE"],
        "mae_S_uVK": r2["S_MAE_uVK"],
    }
    out_path = f"checkpoints/eval_{args.split}_seed{args.seed}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Saved → {out_path}")


if __name__ == "__main__":
    main()