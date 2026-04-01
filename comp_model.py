#!/usr/bin/env python3
"""
comp_model.py — Composition-only ZT model for PI-HMGNN v2 ensemble
====================================================================
Trains an FT-Transformer on 142 Magpie features + sinusoidal T encoding
to predict S, sigma, ZT from chemical formula alone.

No crystal structure needed — runs on all 79k consistent rows.

Architecture:
    [Magpie(142), T_enc(64), n_norm(1)] → FTTransformer → ZT, S, sigma

Trains directly from the CSV — no .pt dataset needed.
Saves: checkpoints/comp_model_seed{N}_best.pt

Usage:
    python comp_model.py --seed 0
    python comp_model.py --seed 1   # run in parallel on second GPU
"""

import os, sys, math, copy, argparse, torch, numpy as np
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import r2_score
from collections import defaultdict

sys.path.insert(0, ".")

# ── Import Magpie feature builder from existing code ──────────────────────────
try:
    from src.data.composition import get_composition_features
    MAGPIE_AVAILABLE = True
except ImportError:
    MAGPIE_AVAILABLE = False
    print("WARNING: src.data.composition not found — will use precomputed features from GNN dataset")

DEFAULT_T = 300.0
DEFAULT_N = 1e19
S_NORM    = 2e-4
ZT_MAX    = 4.0


# ─── Sinusoidal T Encoding (same as film.py) ──────────────────────────────────

class SinusoidalTEncoding(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        half = dim // 2
        freqs = torch.exp(-torch.arange(half, dtype=torch.float32)
                          * math.log(10000.0) / (half - 1))
        self.register_buffer('freqs', freqs)

    def forward(self, T):
        T = T.float().view(-1)
        T_norm = (torch.log(T.clamp(min=1.0)) - math.log(200.0)) / math.log(7.0)
        args = T_norm.unsqueeze(-1) * self.freqs
        return torch.cat([args.sin(), args.cos()], dim=-1)


# ─── FT-Transformer (same as physics_heads.py) ────────────────────────────────

class FeatureTokenizer(nn.Module):
    def __init__(self, n_features=142, d_token=64):
        super().__init__()
        self.W   = nn.Parameter(torch.empty(n_features, d_token))
        self.b   = nn.Parameter(torch.zeros(n_features, d_token))
        self.cls = nn.Parameter(torch.empty(1, d_token))
        nn.init.normal_(self.W,   std=0.02)
        nn.init.normal_(self.cls, std=0.02)

    def forward(self, x):
        B = x.shape[0]
        tokens = x.unsqueeze(-1) * self.W + self.b
        cls    = self.cls.expand(B, -1, -1)
        return torch.cat([cls, tokens], dim=1)


class FTTransformer(nn.Module):
    def __init__(self, n_features=142, d_token=64, n_heads=4, n_layers=3, dropout=0.1):
        super().__init__()
        self.tokenizer = FeatureTokenizer(n_features, d_token)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_token, nhead=n_heads, dim_feedforward=d_token*4,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.out_norm    = nn.LayerNorm(d_token)

    def forward(self, x):
        tokens = self.tokenizer(x)
        tokens = self.transformer(tokens)
        return self.out_norm(tokens[:, 0, :])


# ─── Composition-only ZT Model ────────────────────────────────────────────────

class CompZTModel(nn.Module):
    """
    Inputs:  comp_feat [B, 142], T [B], n [B]
    Outputs: S [B], sigma [B], ZT [B]

    Architecture:
        FTTransformer(comp_feat) → ft_out [B, 64]
        SinusoidalT(T)           → T_enc  [B, 64]
        cat([ft_out, T_enc, n_norm]) → fused [B, 129]
        Separate trunks for S, sigma, ZT
    """
    def __init__(self, comp_dim=142, d_token=64, t_enc_dim=64):
        super().__init__()
        self.ft  = FTTransformer(n_features=comp_dim, d_token=d_token,
                                 n_heads=4, n_layers=3, dropout=0.1)
        self.t_enc = SinusoidalTEncoding(dim=t_enc_dim)

        in_dim = d_token + t_enc_dim + 1   # 64 + 64 + 1 = 129

        # S trunk — separate to prevent sigma dominating
        self.S_trunk = nn.Sequential(
            nn.Linear(in_dim, 256), nn.SiLU(),
            nn.Linear(256, 128),   nn.SiLU(),
            nn.Linear(128, 64),    nn.SiLU(),
        )
        self.S_head = nn.Linear(64, 1)

        # Sigma trunk
        self.sig_trunk = nn.Sequential(
            nn.Linear(in_dim, 256), nn.SiLU(),
            nn.Linear(256, 128),   nn.SiLU(),
            nn.Linear(128, 64),    nn.SiLU(),
        )
        self.sig_head = nn.Sequential(nn.Linear(64, 1), nn.Softplus())

        # ZT trunk — deepest, ZT is primary target
        self.ZT_trunk = nn.Sequential(
            nn.Linear(in_dim, 256), nn.SiLU(),
            nn.Linear(256, 128),   nn.SiLU(),
            nn.Linear(128, 64),    nn.SiLU(),
        )
        self.ZT_head = nn.Sequential(nn.Linear(64, 1), nn.Softplus())

        self.register_buffer('S_scale',   torch.tensor(2e-4))
        self.register_buffer('sig_scale', torch.tensor(1e5))
        self.register_buffer('ZT_scale',  torch.tensor(1.0))

    def forward(self, comp_feat, T, n):
        ft_out = self.ft(comp_feat)                                 # [B, 64]
        T_enc  = self.t_enc(T)                                      # [B, 64]
        n_norm = ((torch.log10(n.float().clamp(min=1e10)) - 18.0) / 3.0
                  ).unsqueeze(-1)                                    # [B, 1]
        fused  = torch.cat([ft_out, T_enc, n_norm], dim=-1)         # [B, 129]

        S     = self.S_head(self.S_trunk(fused)).squeeze(-1)   * self.S_scale
        sigma = self.sig_head(self.sig_trunk(fused)).squeeze(-1) * self.sig_scale
        ZT    = self.ZT_head(self.ZT_trunk(fused)).squeeze(-1)  * self.ZT_scale
        return S, sigma, ZT


# ─── Dataset ──────────────────────────────────────────────────────────────────

class CompTEDataset(Dataset):
    """
    Loads thermoelectric data from CSV.
    Each sample: (comp_feat[142], T, n, S_target, sigma_target, ZT_target)

    Magpie features are computed from formula using matminer if available,
    otherwise loaded from the GNN dataset's precomputed comp_feat tensors.
    """

    def __init__(self, csv_path, formula_to_compfeat=None,
                 min_T_points=3, ZT_max=4.0):
        df = pd.read_csv(csv_path, low_memory=False)

        df['T']        = pd.to_numeric(df['T'], errors='coerce')
        df['S_SI']     = pd.to_numeric(df['S_uVK'], errors='coerce') * 1e-6
        df['sigma_SI'] = pd.to_numeric(df['sigma_Scm'], errors='coerce') * 100
        df['kappa_SI'] = pd.to_numeric(df['kappa_WmK'], errors='coerce')
        df['ZT_rep']   = pd.to_numeric(df['ZT'], errors='coerce')

        # Compute ZT from measurements where possible
        has_all = df[
            df['S_SI'].notna() & df['sigma_SI'].notna() &
            df['kappa_SI'].notna() & df['T'].notna() &
            (df['sigma_SI'] > 0) & (df['kappa_SI'] > 0) & (df['T'] > 50)
        ].copy()
        has_all['ZT_comp'] = (has_all['S_SI']**2 * has_all['sigma_SI'] * has_all['T']
                              ) / has_all['kappa_SI']

        # Thermodynamic consistency filter
        has_zt = has_all[has_all['ZT_rep'].notna()].copy()
        has_zt['ratio'] = has_zt['ZT_comp'] / has_zt['ZT_rep'].clip(lower=1e-6)
        consistent = has_zt[(has_zt['ratio'] > 0.5) & (has_zt['ratio'] < 2.0)]

        no_zt_rep = has_all[
            has_all['ZT_rep'].isna() &
            (has_all['ZT_comp'] > 0) & (has_all['ZT_comp'] < ZT_max)
        ]

        usable = pd.concat([consistent, no_zt_rep], ignore_index=True)

        # Use reported ZT where available, else computed
        usable['ZT_use'] = usable['ZT_rep'].fillna(usable['ZT_comp'])
        usable = usable[usable['ZT_use'] <= ZT_max]

        # Keep only formulas with enough T-points
        tpts = usable.groupby('formula').size()
        good = tpts[tpts >= min_T_points].index
        usable = usable[usable['formula'].isin(good)].reset_index(drop=True)

        print(f"[CompTEDataset] {len(usable)} rows, {usable['formula'].nunique()} formulas")

        self.formula_to_compfeat = formula_to_compfeat or {}
        self.rows = usable
        self._build_samples()

    def _build_samples(self):
        self.samples = []
        missing_feat = set()

        for _, row in self.rows.iterrows():
            formula = row['formula']

            # Get comp_feat
            if formula in self.formula_to_compfeat:
                cf = self.formula_to_compfeat[formula]
            else:
                missing_feat.add(formula)
                continue

            T   = float(row['T'])
            n   = DEFAULT_N
            S   = float(row['S_SI'])
            sig = float(row['sigma_SI']) if pd.notna(row['sigma_SI']) else float('nan')
            ZT  = float(row['ZT_use'])   if pd.notna(row['ZT_use'])  else float('nan')

            self.samples.append((cf, T, n, S, sig, ZT))

        if missing_feat:
            print(f"  [CompTEDataset] {len(missing_feat)} formulas missing comp_feat — skipped")
        print(f"  Final samples: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        cf, T, n, S, sig, ZT = self.samples[idx]
        return (
            torch.tensor(cf,  dtype=torch.float32),
            torch.tensor(T,   dtype=torch.float32),
            torch.tensor(n,   dtype=torch.float32),
            torch.tensor(S,   dtype=torch.float32),
            torch.tensor(sig, dtype=torch.float32),
            torch.tensor(ZT,  dtype=torch.float32),
        )


def collate_fn(batch):
    cf, T, n, S, sig, ZT = zip(*batch)
    return (torch.stack(cf), torch.stack(T), torch.stack(n),
            torch.stack(S),  torch.stack(sig), torch.stack(ZT))


# ─── Training ─────────────────────────────────────────────────────────────────

def run_epoch(model, loader, optimizer, device, train=True):
    model.train() if train else model.eval()

    total_S, total_sig, total_ZT, n_ok = 0., 0., 0., 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for cf, T, n, S_t, sig_t, ZT_t in loader:
            cf, T, n = cf.to(device), T.to(device), n.to(device)
            S_t, sig_t, ZT_t = S_t.to(device), sig_t.to(device), ZT_t.to(device)

            if train:
                optimizer.zero_grad()

            S_p, sig_p, ZT_p = model(cf, T, n)

            # S loss
            mS = (~S_t.isnan() & torch.isfinite(S_t) & torch.isfinite(S_p)
                  & (S_t.abs() < 800e-6))
            lS = F.huber_loss(S_p[mS]/S_NORM, S_t[mS]/S_NORM,
                              delta=1.0, reduction='mean') if mS.any() else torch.tensor(0., device=device)

            # Sigma loss (log10 space)
            ms = (~sig_t.isnan() & torch.isfinite(sig_t) & torch.isfinite(sig_p)
                  & (sig_t > 0) & (sig_p > 0))
            if ms.any():
                lt = torch.log10(sig_t[ms]); lp = torch.log10(sig_p[ms].clamp(min=1e-10))
                ite = (lt >= 0) & (lt <= 8)
                lSig = F.mse_loss(lp[ite], lt[ite]) if ite.any() else torch.tensor(0., device=device)
            else:
                lSig = torch.tensor(0., device=device)

            # ZT loss
            mZT = (~ZT_t.isnan() & torch.isfinite(ZT_t) & torch.isfinite(ZT_p)
                   & (ZT_t >= 0) & (ZT_t <= ZT_MAX) & (ZT_p >= 0))
            lZT = F.huber_loss(ZT_p[mZT], ZT_t[mZT],
                               delta=0.5, reduction='mean') if mZT.any() else torch.tensor(0., device=device)

            loss = 0.6*lZT + 0.2*lS + 0.2*lSig
            if not torch.isfinite(loss) or loss.item() == 0.:
                continue

            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

            total_S   += lS.item()
            total_sig += lSig.item()
            total_ZT  += lZT.item()
            n_ok += 1

    n = max(n_ok, 1)
    return total_S/n, total_sig/n, total_ZT/n


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    Sp, St, sigp, sigt, ZTp, ZTt = [], [], [], [], [], []

    for cf, T, n, S_t, sig_t, ZT_t in loader:
        cf, T, n = cf.to(device), T.to(device), n.to(device)
        S_p, sig_p, ZT_p = model(cf, T, n)

        m = (~S_t.isnan() & (S_t.abs() < 800e-6))
        if m.any():
            Sp.append(S_p[m].cpu()); St.append(S_t[m])

        ms = (~sig_t.isnan() & (sig_t > 0) & (sig_p.cpu() > 0))
        if ms.any():
            sigp.append(torch.log10(sig_p[ms].cpu()))
            sigt.append(torch.log10(sig_t[ms]))

        mZT = (~ZT_t.isnan() & (ZT_t >= 0) & (ZT_t <= ZT_MAX) & (ZT_p.cpu() >= 0))
        if mZT.any():
            ZTp.append(ZT_p[mZT].cpu()); ZTt.append(ZT_t[mZT])

    def r2(p, t):
        if not p: return float('nan')
        p, t = torch.cat(p).numpy(), torch.cat(t).numpy()
        return float(r2_score(t, p))

    rS  = r2(Sp,   St)
    rSig = r2(sigp, sigt)
    rZT = r2(ZTp,  ZTt)
    return rS, rSig, rZT, float(np.nanmean([rZT, rZT, rS, rSig]))


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch_size", type=int, default=512)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nComp-only model  seed={args.seed}  device={device}")
    os.makedirs("checkpoints", exist_ok=True)

    # ── Load comp_feat lookup from existing GNN dataset ──────────────────────
    # The GNN dataset already has precomputed 142-dim Magpie features per formula.
    # Reuse them so we don't need matminer running.
    print("Building formula → comp_feat lookup from GNN dataset...")
    import torch as _t
    gnn_graphs = _t.load("data/processed/finetune_zt.pt", weights_only=False)
    formula_to_compfeat = {}
    for g in gnn_graphs:
        f = getattr(g, 'formula', None)
        if f and hasattr(g, 'comp_feat') and g.comp_feat is not None:
            formula_to_compfeat[f] = g.comp_feat.numpy()
    print(f"  {len(formula_to_compfeat)} formulas with comp_feat from GNN dataset")

    # ── Build dataset ─────────────────────────────────────────────────────────
    ds = CompTEDataset(
        csv_path             = "data/raw/thermoelectric_merged.csv",
        formula_to_compfeat  = formula_to_compfeat,
        min_T_points         = 3,
        ZT_max               = ZT_MAX,
    )

    # Composition-based split (same protocol as GNN)
    from collections import defaultdict
    formula_to_idx = defaultdict(list)
    for i, (cf, T, n, S, sig, ZT) in enumerate(ds.samples):
        # We need formula per sample — store it during build
        pass

    # Rebuild with formula tracking
    formulas = []
    for _, row in ds.rows.iterrows():
        if row['formula'] in formula_to_compfeat:
            formulas.append(row['formula'])

    unique_forms = list(set(formulas))
    g = torch.Generator().manual_seed(42)
    perm = torch.randperm(len(unique_forms), generator=g).tolist()
    n_train = int(len(unique_forms) * 0.80)
    n_val   = int(len(unique_forms) * 0.10)

    train_forms = set(unique_forms[i] for i in perm[:n_train])
    val_forms   = set(unique_forms[i] for i in perm[n_train:n_train+n_val])

    train_idx = [i for i, f in enumerate(formulas) if f in train_forms]
    val_idx   = [i for i, f in enumerate(formulas) if f in val_forms]

    from torch.utils.data import Subset
    ds_train = Subset(ds, train_idx)
    ds_val   = Subset(ds, val_idx)
    print(f"\nTrain: {len(ds_train)}  Val: {len(ds_val)}")

    train_loader = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=4)
    val_loader   = DataLoader(ds_val,   batch_size=args.batch_size, shuffle=False,
                              collate_fn=collate_fn, num_workers=4)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = CompZTModel(comp_dim=142, d_token=64, t_enc_dim=64).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    best_r2   = -float('inf')
    best_ckpt = f"checkpoints/comp_model_seed{args.seed}_best.pt"
    patience  = 20
    no_imp    = 0

    print(f"\n{'─'*60}")
    print(f"  Training {args.epochs} epochs  batch={args.batch_size}  lr={args.lr}")
    print(f"  Loss: 0.6×ZT + 0.2×S + 0.2×sigma  (same as GNN)")
    print(f"{'─'*60}")

    for epoch in range(args.epochs):
        lS, lSig, lZT = run_epoch(model, train_loader, optimizer, device, train=True)
        scheduler.step()

        if (epoch + 1) % 5 == 0 or epoch == 0:
            rS, rSig, rZT, rcomb = evaluate(model, val_loader, device)
            print(f"  Epoch {epoch+1:3d}/{args.epochs}  "
                  f"R²(S)={rS:.3f}  R²(σ)={rSig:.3f}  R²(ZT)={rZT:.3f}  "
                  f"R²(comb)={rcomb:.3f}  "
                  f"ZT_loss={lZT:.4f}  no_imp={no_imp}")

            if rcomb > best_r2:
                best_r2 = rcomb
                no_imp  = 0
                torch.save(model.state_dict(), best_ckpt)
                print(f"    ↑ best={best_r2:.3f} → {best_ckpt}")
            else:
                no_imp += 5
                if no_imp >= patience:
                    print(f"  Early stop @ epoch {epoch+1}")
                    break

    print(f"\n{'='*60}")
    print(f"  DONE. Best R²(comb) = {best_r2:.3f}  seed={args.seed}")
    print(f"  Checkpoint: {best_ckpt}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()