import torch
from src.data.dataset import TEDataset

ds = TEDataset("data", stage="finetune_te")

zt_vals = []
for g in ds:
    if hasattr(g, 'ZT_targets'):
        z = g.ZT_targets.view(-1)
        valid = z[~z.isnan() & (z >= 0) & (z <= 10)]
        zt_vals.append(valid)

zt = torch.cat(zt_vals)
print(f"Total valid ZT points: {len(zt)}")
print(f"Mean ZT:  {zt.mean():.4f}")
print(f"Median ZT: {zt.median():.4f}")
print(f"Max ZT:   {zt.max():.4f}")
print(f"ZT > 1.0: {(zt > 1.0).sum()} samples")
print(f"ZT > 2.0: {(zt > 2.0).sum()} samples")
print(f"ZT > 3.0: {(zt > 3.0).sum()} samples")