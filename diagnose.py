"""
diagnose.py  —  PI-HMGNN Hypothesis Testing Script
====================================================
Run this BEFORE training with the fixed code.
It answers every hypothesis we've been discussing with hard numbers from YOUR data.

Usage:
    cd D:\pi_hmgnn
    conda activate pi_hmgnn
    python diagnose.py

What it tests (in order):
    H1 — σ outlier contamination: how much of the training data is outside [1, 1e8] S/m?
    H2 — S outlier contamination: how much is outside |S| > 2e-3 V/K?
    H3 — Model output range compression: does the model underpredict extremes?
    H4 — S_scale bottleneck: does TransportHead.S_scale=5e-4 structurally cap |S|?
    H5 — FiLM conditioning is actually working (γ and β vary with T)
    H6 — lambda5 (Mott sign) is actually producing non-zero gradients
    H7 — lambda4 (Boltzmann) was causing gradient noise (verify with l4=0.1 vs 0.0)
    H8 — ZT targets are valid (non-NaN) and in physical range
    H9 — Wiedemann-Franz: does current κL=NaN make lambda5 degenerate?
    H10 — T injection: do predictions actually change with T? (FiLM sanity check)
    H11 — grad norms per head: which head dominates gradient signal?
    H12 — val loss vs R² disagreement: does lowest val loss = best R²?
"""

import sys
import os
import torch
import numpy as np
import warnings

sys.path.insert(0, ".")

from src.data.dataset import TEDataset
from src.models.pi_hmgnn import PI_HMGNN
from src.loss.physics_loss import PhysicsLoss
from torch_geometric.data import Batch
from torch.utils.data import Subset, DataLoader
from train import te_collate

# ──────────────────────────────────────────────────────────────────────────────
# Colour helpers for terminal output
# ──────────────────────────────────────────────────────────────────────────────
GRN  = "\033[92m"
RED  = "\033[91m"
YLW  = "\033[93m"
BLU  = "\033[94m"
BOLD = "\033[1m"
RST  = "\033[0m"

def ok(msg):   print(f"  {GRN}✓  {msg}{RST}")
def fail(msg): print(f"  {RED}✗  {msg}{RST}")
def warn(msg): print(f"  {YLW}⚠  {msg}{RST}")
def info(msg): print(f"  {BLU}→  {msg}{RST}")
def head(msg): print(f"\n{BOLD}{'─'*60}\n  {msg}\n{'─'*60}{RST}")

DEFAULT_N = 1e19

# ──────────────────────────────────────────────────────────────────────────────
# Setup
# ──────────────────────────────────────────────────────────────────────────────

def setup():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{BOLD}PI-HMGNN Hypothesis Testing Script{RST}")
    print(f"Device: {device}")

    model = PI_HMGNN(hidden=128, num_conv_layers=4).to(device)
    ckpt  = torch.load("checkpoints/stage2_jarvis.pt", map_location=device)
    missing, unexpected = model.load_state_dict(ckpt, strict=False)
    print(f"Loaded stage2_jarvis.pt  |  missing={len(missing)}  unexpected={len(unexpected)}")

    ds_full   = TEDataset("data", stage="finetune_te")
    train_idx = torch.load("data/splits/te_train_idx.pt")
    val_idx   = torch.load("data/splits/te_val_idx.pt")
    ds_train  = Subset(ds_full, train_idx.tolist())
    ds_val    = Subset(ds_full,   val_idx.tolist())

    train_loader = DataLoader(ds_train, batch_size=64, shuffle=False, collate_fn=te_collate)
    val_loader   = DataLoader(ds_val,   batch_size=64, shuffle=False, collate_fn=te_collate)

    return device, model, ds_full, ds_train, ds_val, train_loader, val_loader


# ──────────────────────────────────────────────────────────────────────────────
# H1 + H2 — Target Distribution Contamination
# ──────────────────────────────────────────────────────────────────────────────

def test_H1_H2_target_contamination(ds_train):
    head("H1 + H2 — Target Distribution Contamination")

    all_sigma = []
    all_S     = []
    all_ZT    = []
    all_kL    = []

    for g in ds_train:
        sig = g.sig_targets
        s   = g.S_targets
        zt  = g.ZT_targets
        kl  = g.kL_targets

        # sigma
        valid = ~sig.isnan() & (sig > 0)
        if valid.any():
            all_sigma.extend(torch.log10(sig[valid]).tolist())

        # S
        valid = ~s.isnan()
        if valid.any():
            all_S.extend(s[valid].tolist())

        # ZT
        valid = ~zt.isnan()
        if valid.any():
            all_ZT.extend(zt[valid].tolist())

        # kL
        valid = ~kl.isnan()
        if valid.any():
            all_kL.extend(kl[valid].tolist())

    # ── Sigma ──
    sig_arr = np.array(all_sigma)
    n_total = len(sig_arr)
    n_below = (sig_arr < 0).sum()       # σ < 1 S/m  — insulators
    n_above = (sig_arr > 8).sum()       # σ > 1e8 S/m — metals
    n_te    = n_total - n_below - n_above
    pct_bad = 100 * (n_below + n_above) / max(n_total, 1)
    pct_te  = 100 * n_te / max(n_total, 1)

    info(f"σ total T-points: {n_total:,}")
    info(f"σ range in dataset: log10 ∈ [{sig_arr.min():.2f}, {sig_arr.max():.2f}]  (span={sig_arr.max()-sig_arr.min():.1f} decades)")
    info(f"σ mean={sig_arr.mean():.2f}  std={sig_arr.std():.2f}  median={np.median(sig_arr):.2f}")

    if pct_bad > 5:
        fail(f"H1 CONFIRMED: {pct_bad:.1f}% of σ targets are OUTSIDE TE range [1, 1e8] S/m")
        fail(f"  → {n_below:,} insulator points (log10σ < 0)  +  {n_above:,} metal points (log10σ > 8)")
        fail(f"  → These {n_below+n_above:,} points corrupt gradient signal every batch")
    else:
        ok(f"H1 NOT confirmed: only {pct_bad:.1f}% of σ targets outside TE range")

    info(f"After Fix 1 masking: {n_te:,} / {n_total:,} ({pct_te:.1f}%) T-points remain")

    print()

    # ── S ──
    s_arr   = np.array(all_S)
    n_s     = len(s_arr)
    n_large = (np.abs(s_arr) > 2e-3).sum()
    pct_s   = 100 * n_large / max(n_s, 1)

    info(f"S total T-points: {n_s:,}")
    info(f"S range: [{s_arr.min():.3e}, {s_arr.max():.3e}] V/K")
    info(f"S mean={s_arr.mean():.3e}  std={s_arr.std():.3e}  median={np.median(s_arr):.3e}")

    if pct_s > 2:
        fail(f"H2 CONFIRMED: {pct_s:.1f}% of S targets have |S| > 2000 μV/K")
        fail(f"  → {n_large:,} points with extreme Seebeck causing mean-collapse")
    else:
        ok(f"H2 NOT confirmed: only {pct_s:.1f}% have |S| > 2000 μV/K")

    print()

    # ── ZT ──
    if all_ZT:
        zt_arr = np.array(all_ZT)
        n_zt   = len(zt_arr)
        n_zt_valid = ((zt_arr > 0) & (zt_arr < 10)).sum()
        pct_zt = 100 * n_zt_valid / n_zt
        info(f"ZT coverage: {n_zt:,} T-points  ({pct_zt:.1f}% in physical range [0, 10])")
        info(f"ZT range: [{zt_arr.min():.3f}, {zt_arr.max():.3f}]  mean={zt_arr.mean():.3f}")
        if pct_zt > 40:
            ok(f"H8 CONFIRMED: ZT has {pct_zt:.1f}% valid coverage → lambda_ZT will get real signal")
        else:
            warn(f"ZT physical coverage only {pct_zt:.1f}% — lambda_ZT signal will be weak")
    else:
        fail("ZT targets: ALL NaN — ZT auxiliary supervision has no data")

    # ── kL ──
    if all_kL:
        kL_arr = np.array(all_kL)
        info(f"κL non-NaN points: {len(kL_arr):,}")
    else:
        ok(f"κL is 100% NaN — kL_weight=0.0 is correct (no data)")


# ──────────────────────────────────────────────────────────────────────────────
# H3 — Model Output Range Compression
# ──────────────────────────────────────────────────────────────────────────────

def test_H3_output_compression(model, val_loader, device):
    head("H3 — Model Output Range Compression")

    model.eval()
    S_preds, S_tgts = [], []
    sig_preds, sig_tgts = [], []

    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if i >= 5: break   # sample first 5 batches — enough for diagnosis
            batch     = batch.to(device)
            data_list = batch.to_data_list()
            max_T     = int(batch.num_T.max().item())

            for t_idx in range(min(max_T, 3)):   # first 3 T-points per material
                valid_mask = batch.num_T > t_idx
                if not valid_mask.any(): continue

                T_col = batch.T_points[valid_mask, t_idx]
                n_col = batch.n_points[valid_mask, t_idx]
                if T_col.isnan().all(): continue

                n_col = torch.where(torch.isnan(n_col),
                                    torch.full_like(n_col, DEFAULT_N), n_col)

                valid_idx = valid_mask.nonzero(as_tuple=True)[0].tolist()
                sub  = Batch.from_data_list([data_list[i] for i in valid_idx]).to(device)
                pred = model(sub, T=T_col, n=n_col)

                S_preds.extend(pred["S"].cpu().tolist())
                sig_preds.extend(pred["sigma"].cpu().tolist())

                st = batch.S_targets[valid_mask,   t_idx].cpu()
                sg = batch.sig_targets[valid_mask, t_idx].cpu()
                S_tgts.extend(st[~st.isnan()].tolist())
                sig_tgts.extend(sg[~sg.isnan() & (sg > 0)].tolist())

    sp = np.array(S_preds)
    st = np.array(S_tgts)
    lp = np.log10(np.array(sig_preds).clip(1e-10))
    lt = np.log10(np.array(sig_tgts).clip(1e-10))

    info(f"S   pred: [{sp.min():.3e}, {sp.max():.3e}]  std={sp.std():.3e}")
    info(f"S   tgt:  [{st.min():.3e}, {st.max():.3e}]  std={st.std():.3e}")
    s_compression = st.std() / (sp.std() + 1e-15)
    if s_compression > 1.5:
        fail(f"H3 CONFIRMED (S): model std is {s_compression:.1f}× smaller than target std  → MEAN COLLAPSE")
    else:
        ok(f"H3 not critical (S): compression ratio = {s_compression:.2f}×")

    print()
    info(f"σ   pred log10: [{lp.min():.2f}, {lp.max():.2f}]  std={lp.std():.2f}")
    info(f"σ   tgt  log10: [{lt.min():.2f}, {lt.max():.2f}]  std={lt.std():.2f}")
    sig_compression = lt.std() / (lp.std() + 1e-15)
    if sig_compression > 1.5:
        fail(f"H3 CONFIRMED (σ): model spans {lp.max()-lp.min():.1f} decades but target spans {lt.max()-lt.min():.1f}  ({sig_compression:.1f}× compression)")
    else:
        ok(f"H3 not critical (σ): compression ratio = {sig_compression:.2f}×")


# ──────────────────────────────────────────────────────────────────────────────
# H4 — TransportHead S_scale Structural Cap
# ──────────────────────────────────────────────────────────────────────────────

def test_H4_S_scale_cap(model):
    head("H4 — TransportHead S_scale Structural Cap")

    th = model.transport_head
    S_scale = th.S_scale.item()
    info(f"TransportHead.S_scale = {S_scale:.2e} V/K")
    info(f"With Softplus output ∈ [0, ∞), S = Softplus(x) × S_scale")
    info(f"To reach S=4.26e-3 V/K (observed target max), need Softplus(x) = {4.26e-3/S_scale:.1f}")
    info(f"This means pre-activation x ≈ {np.log(np.exp(4.26e-3/S_scale - 1) + 1e-10):.1f}  (x>>0 saturates Softplus)")

    if S_scale < 1e-3:
        fail(f"H4 CONFIRMED: S_scale={S_scale:.1e} caps effective S range")
        fail(f"  To predict target max=4.26e-3 V/K, head output must be {4.26e-3/S_scale:.0f}×")
        fail(f"  Large activations before scale → gradient vanishes (saturated regime)")
        warn(f"  FIX: change S_scale to 2e-3 in physics_heads.py")
    else:
        ok(f"H4 not an issue: S_scale={S_scale:.1e} allows full target range")

    # Also check sigma head — Softplus(x) × sigma_scale
    sig_scale = th.sigma_scale.item()
    info(f"TransportHead.sigma_scale = {sig_scale:.2e}")
    info(f"σ max possible = Softplus(very large) × {sig_scale:.2e} ≈ {sig_scale * 10:.2e} S/m  (log10={np.log10(sig_scale*10):.1f})")
    info(f"Target σ max = 10^9.9 ≈ 7.9e9 S/m → need Softplus output = {7.9e9/sig_scale:.1f}")
    if sig_scale < 1e6:
        warn(f"sigma_scale={sig_scale:.1e}: model must predict Softplus={7.9e9/sig_scale:.0f} to reach max target — very large activations")


# ──────────────────────────────────────────────────────────────────────────────
# H5 — FiLM Conditioning is Actually Varying with T
# ──────────────────────────────────────────────────────────────────────────────

def test_H5_FiLM_varies_with_T(model, val_loader, device):
    head("H5 — FiLM Conditioning Varies with T")

    model.eval()
    T_values = [300.0, 500.0, 700.0, 900.0, 1100.0]

    # Get one real batch to provide crystal embeddings h
    batch = next(iter(val_loader))
    batch = batch.to(device)

    with torch.no_grad():
        # Get crystal embedding h before FiLM
        data_list = batch.to_data_list()
        valid_idx = list(range(min(4, len(data_list))))
        sub = Batch.from_data_list([data_list[i] for i in valid_idx]).to(device)

        h_crystal = model.crystal_encoder(sub)   # [4, 128] — same crystals
        info(f"Crystal embedding h: shape={list(h_crystal.shape)}  std={h_crystal.std().item():.4f}")

        S_at_T = []
        sig_at_T = []
        for T_val in T_values:
            T = torch.full((len(valid_idx),), T_val, device=device)
            n = torch.full((len(valid_idx),), DEFAULT_N, device=device)

            h_film = model.film(h_crystal, T, n)
            transport = model.transport_head(h_film)

            S_at_T.append(transport["S"].mean().item())
            sig_at_T.append(transport["sigma"].mean().item())

    S_range   = max(S_at_T) - min(S_at_T)
    sig_range = max(np.log10(np.array(sig_at_T).clip(1e-10))) - \
                min(np.log10(np.array(sig_at_T).clip(1e-10)))

    info("S(T) for fixed crystals across temperatures:")
    for t, s in zip(T_values, S_at_T):
        print(f"      T={t:.0f}K  →  S={s:.4e} V/K")

    info("σ(T) for fixed crystals across temperatures:")
    for t, s in zip(T_values, sig_at_T):
        print(f"      T={t:.0f}K  →  σ={s:.4e} S/m  (log10={np.log10(max(s,1e-10)):.2f})")

    if S_range < 1e-6:
        fail(f"H5 FAIL: S barely changes with T — range={S_range:.2e} V/K  → FiLM not working!")
        fail(f"  Check film.py forward() — T normalisation may be producing NaN/constant")
    elif S_range < 1e-4:
        warn(f"H5 WEAK: S changes with T but weakly — range={S_range:.2e} V/K")
        warn(f"  FiLM is working but γ/β are small — model not learning strong T-dependence")
    else:
        ok(f"H5 CONFIRMED: FiLM is working — S varies {S_range:.2e} V/K across T range")

    if sig_range < 0.1:
        fail(f"H5 FAIL: σ barely changes with T — log-range={sig_range:.2f} decades")
    else:
        ok(f"H5 CONFIRMED: σ varies {sig_range:.2f} log-decades across T range")


# ──────────────────────────────────────────────────────────────────────────────
# H6 + H7 — Lambda5 and Lambda4 Gradient Contributions
# ──────────────────────────────────────────────────────────────────────────────

def test_H6_H7_physics_gradients(model, val_loader, device):
    head("H6 + H7 — Lambda4/Lambda5 Gradient Contributions")

    batch = next(iter(val_loader))
    batch = batch.to(device)
    data_list = batch.to_data_list()

    t_idx      = 0
    valid_mask = batch.num_T > t_idx
    valid_idx  = valid_mask.nonzero(as_tuple=True)[0].tolist()
    sub        = Batch.from_data_list([data_list[i] for i in valid_idx]).to(device)

    T_col = batch.T_points[valid_mask, t_idx]
    n_col = batch.n_points[valid_mask, t_idx]
    n_col = torch.where(torch.isnan(n_col),
                        torch.full_like(n_col, DEFAULT_N), n_col)

    sub.T_points   = batch.T_points[valid_mask]
    sub.ZT_targets = batch.ZT_targets[valid_mask]
    sub.num_T      = batch.num_T[valid_mask]

    targets = {
        "S":       batch.S_targets[valid_mask,   t_idx],
        "sigma":   batch.sig_targets[valid_mask, t_idx],
        "kappa_L": batch.kL_targets[valid_mask,  t_idx],
        "ZT":      batch.ZT_targets[valid_mask,  t_idx],
        "Eg":      getattr(sub, "Eg",     None),
        "m_star":  getattr(sub, "m_star", None),
        "n":       n_col,
        "T":       T_col,
    }

    def get_grad_norm(lambda4, lambda5):
        model.zero_grad()
        loss_fn = PhysicsLoss(
            lambda3=0.1, lambda4=lambda4, lambda5=lambda5,
            lambda6=0.0, lambda8=0.0, kL_weight=0.0, lambda_ZT=0.0
        )
        preds = model(sub, T=T_col, n=n_col)
        total, losses = loss_fn(preds, targets, sub)
        if torch.isfinite(total) and total.item() != 0.0:
            total.backward()
            grad_norm = sum(
                p.grad.norm().item() ** 2
                for p in model.parameters() if p.grad is not None
            ) ** 0.5
            return grad_norm, losses
        return 0.0, losses

    # Baseline: only S + sigma loss
    gn_base, losses_base = get_grad_norm(0.0, 0.0)
    info(f"Baseline (only S+σ loss):  grad_norm={gn_base:.4f}")
    for k, v in losses_base.items():
        if v.item() != 0:
            print(f"      {k:12s}: {v.item():.6f}")

    print()

    # With lambda4=0.1 (old setting)
    gn_l4, losses_l4 = get_grad_norm(0.1, 0.0)
    delta_l4 = gn_l4 - gn_base
    info(f"With lambda4=0.1 (Boltzmann):  grad_norm={gn_l4:.4f}  Δ={delta_l4:+.4f}")
    l4_term = losses_l4.get("lambda4", torch.tensor(0.0))
    if l4_term.item() > 0.1:
        fail(f"H7 CONFIRMED: lambda4 adds {l4_term.item():.4f} loss  "
             f"→ large noisy gradient when n=default")
    else:
        ok(f"H7: lambda4 contribution small ({l4_term.item():.6f})")

    print()

    # With lambda5=0.05 (old setting)
    gn_l5, losses_l5 = get_grad_norm(0.0, 0.05)
    delta_l5 = gn_l5 - gn_base
    l5_term  = losses_l5.get("lambda5", torch.tensor(0.0))
    info(f"With lambda5=0.05 (Mott):  grad_norm={gn_l5:.4f}  Δ={delta_l5:+.4f}  loss={l5_term.item():.6f}")
    if delta_l5 > 0.05 * gn_base:
        warn(f"lambda5 increases grad_norm by {100*delta_l5/gn_base:.1f}%  — non-trivial Mott contribution")
        # Check if sign is correct
        if l5_term.item() < 1e-5:
            ok(f"H6: Mott constraint already satisfied (violation ≈ 0) — no harmful gradient")
        else:
            warn(f"H6: Mott violation = {l5_term.item():.4f}  — model predicting wrong S sign")
    else:
        ok(f"H6: lambda5 adds minimal gradient noise — safe to keep at 0.02")


# ──────────────────────────────────────────────────────────────────────────────
# H9 — Wiedemann-Franz Degeneracy: κL=NaN makes lambda5 one-sided
# ──────────────────────────────────────────────────────────────────────────────

def test_H9_WF_degeneracy(ds_train):
    head("H9 — Wiedemann-Franz: κL=NaN makes W-F constraint degenerate")

    kL_nan_count  = 0
    kL_real_count = 0
    for g in ds_train:
        n_nan  = g.kL_targets.isnan().sum().item()
        n_real = (~g.kL_targets.isnan()).sum().item()
        kL_nan_count  += n_nan
        kL_real_count += n_real

    total   = kL_nan_count + kL_real_count
    pct_nan = 100 * kL_nan_count / max(total, 1)

    info(f"κL total T-points: {total:,}")
    info(f"κL NaN:  {kL_nan_count:,}  ({pct_nan:.1f}%)")
    info(f"κL real: {kL_real_count:,}  ({100-pct_nan:.1f}%)")

    if pct_nan > 95:
        fail(f"H9 CONFIRMED: {pct_nan:.1f}% of κL targets are NaN")
        fail(f"  W-F constraint κ = κe + κL = LσT + NaN → undefined")
        fail(f"  → lambda5 W-F term would create one-sided constraint biasing σ down")
        ok(f"  FIX: kL_weight=0.0, lambda5→Mott sign only (no κL needed)")
    else:
        ok(f"H9 not an issue: {100-pct_nan:.1f}% of κL has real data")


# ──────────────────────────────────────────────────────────────────────────────
# H11 — Gradient Norms per Head
# ──────────────────────────────────────────────────────────────────────────────

def test_H11_grad_norms_per_head(model, val_loader, device):
    head("H11 — Gradient Norms per Head (which head dominates?)")

    batch = next(iter(val_loader))
    batch = batch.to(device)
    data_list = batch.to_data_list()

    t_idx      = 0
    valid_mask = batch.num_T > t_idx
    valid_idx  = valid_mask.nonzero(as_tuple=True)[0].tolist()
    sub        = Batch.from_data_list([data_list[i] for i in valid_idx]).to(device)

    T_col = batch.T_points[valid_mask, t_idx]
    n_col = batch.n_points[valid_mask, t_idx]
    n_col = torch.where(torch.isnan(n_col),
                        torch.full_like(n_col, DEFAULT_N), n_col)
    sub.T_points   = batch.T_points[valid_mask]
    sub.ZT_targets = batch.ZT_targets[valid_mask]
    sub.num_T      = batch.num_T[valid_mask]

    targets = {
        "S":       batch.S_targets[valid_mask,   t_idx],
        "sigma":   batch.sig_targets[valid_mask, t_idx],
        "kappa_L": batch.kL_targets[valid_mask,  t_idx],
        "ZT":      batch.ZT_targets[valid_mask,  t_idx],
        "Eg":      getattr(sub, "Eg",     None),
        "m_star":  getattr(sub, "m_star", None),
        "n":       n_col,
        "T":       T_col,
    }

    model.zero_grad()
    loss_fn = PhysicsLoss(
        lambda3=0.1, lambda4=0.0, lambda5=0.02,
        lambda6=0.0, lambda8=0.0, kL_weight=0.0, lambda_ZT=0.05
    )
    preds = model(sub, T=T_col, n=n_col)
    total, losses = loss_fn(preds, targets, sub)

    if not torch.isfinite(total) or total.item() == 0.0:
        warn("Could not compute gradients — total loss is zero or NaN")
        return

    total.backward()

    print(f"  Loss breakdown:")
    for k, v in losses.items():
        print(f"      {k:12s}: {v.item():.6f}")
    print(f"      {'TOTAL':12s}: {total.item():.6f}")
    print()

    # Grad norm per module group
    groups = {
        "crystal_encoder": model.crystal_encoder,
        "film":            model.film,
        "aux_head":        model.aux_head,
        "transport_head":  model.transport_head,
        "hard_physics":    model.hard_physics,
    }

    group_norms = {}
    for name, module in groups.items():
        norms = []
        for p in module.parameters():
            if p.grad is not None:
                norms.append(p.grad.norm().item() ** 2)
        gn = sum(norms) ** 0.5 if norms else 0.0
        group_norms[name] = gn

    total_gn = sum(v**2 for v in group_norms.values()) ** 0.5
    info(f"Total grad norm: {total_gn:.4f}")
    print()

    for name, gn in sorted(group_norms.items(), key=lambda x: -x[1]):
        pct = 100 * gn / (total_gn + 1e-10)
        bar = "█" * int(pct / 5)
        status = "⚠" if pct > 60 else "✓"
        print(f"      {status} {name:20s}: {gn:.4f}  ({pct:.1f}%)  {bar}")

    # Check if transport head is getting enough gradient
    th_gn = group_norms.get("transport_head", 0.0)
    enc_gn = group_norms.get("crystal_encoder", 0.0)
    if enc_gn > 5 * th_gn:
        warn(f"Crystal encoder gradient ({enc_gn:.4f}) >> transport head ({th_gn:.4f})")
        warn(f"  → Gradient signal for S/σ is being dominated by encoder layers")
        warn(f"  → Consider higher LR for transport_head or gradient clipping per-module")


# ──────────────────────────────────────────────────────────────────────────────
# H12 — Val Loss vs R² Disagreement
# ──────────────────────────────────────────────────────────────────────────────

def test_H12_loss_vs_r2(model, val_loader, device):
    head("H12 — Val Loss vs R²: does min-loss = best-R²?")

    # Compare val loss and R² computed two ways:
    # (a) on ALL data (current training setup)
    # (b) on PHYSICAL RANGE ONLY (proposed fix)

    model.eval()
    all_S_p, all_S_t           = [], []
    all_S_p_phys, all_S_t_phys = [], []
    all_sig_lp, all_sig_lt     = [], []
    all_sig_lp_phys, all_sig_lt_phys = [], []

    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if i >= 8: break
            batch     = batch.to(device)
            data_list = batch.to_data_list()
            max_T     = int(batch.num_T.max().item())

            for t_idx in range(max_T):
                valid_mask = batch.num_T > t_idx
                if not valid_mask.any(): continue
                T_col = batch.T_points[valid_mask, t_idx]
                n_col = batch.n_points[valid_mask, t_idx]
                if T_col.isnan().all(): continue
                n_col = torch.where(torch.isnan(n_col),
                                    torch.full_like(n_col, DEFAULT_N), n_col)
                valid_idx = valid_mask.nonzero(as_tuple=True)[0].tolist()
                sub  = Batch.from_data_list([data_list[i] for i in valid_idx]).to(device)
                pred = model(sub, T=T_col, n=n_col)

                sp = pred["S"].cpu()
                sgp = pred["sigma"].cpu()
                st  = batch.S_targets[valid_mask,   t_idx].cpu()
                sgt = batch.sig_targets[valid_mask, t_idx].cpu()

                # ALL data
                m_s  = ~st.isnan()
                m_sg = ~sgt.isnan() & (sgt > 0) & (sgp > 0)
                if m_s.any():
                    all_S_p.extend(sp[m_s].tolist())
                    all_S_t.extend(st[m_s].tolist())
                if m_sg.any():
                    all_sig_lp.extend(torch.log10(sgp[m_sg].clamp(1e-10)).tolist())
                    all_sig_lt.extend(torch.log10(sgt[m_sg]).tolist())

                # PHYSICAL RANGE ONLY
                m_s_phys = m_s & (st.abs() <= 2e-3)
                if m_s_phys.any():
                    all_S_p_phys.extend(sp[m_s_phys].tolist())
                    all_S_t_phys.extend(st[m_s_phys].tolist())
                if m_sg.any():
                    lt = torch.log10(sgt[m_sg])
                    pm = (lt >= 0.0) & (lt <= 8.0)
                    if pm.any():
                        all_sig_lp_phys.extend(torch.log10(sgp[m_sg][pm].clamp(1e-10)).tolist())
                        all_sig_lt_phys.extend(lt[pm].tolist())

    def r2(p, t):
        p, t = np.array(p), np.array(t)
        ss_res = ((p - t) ** 2).sum()
        ss_tot = ((t - t.mean()) ** 2).sum()
        return 1.0 - ss_res / (ss_tot + 1e-10)

    r2_S_all   = r2(all_S_p, all_S_t)
    r2_S_phys  = r2(all_S_p_phys, all_S_t_phys)
    r2_sg_all  = r2(all_sig_lp, all_sig_lt)
    r2_sg_phys = r2(all_sig_lp_phys, all_sig_lt_phys)

    info(f"S  R² on ALL data:            {r2_S_all:.4f}")
    info(f"S  R² on PHYSICAL RANGE only: {r2_S_phys:.4f}")
    delta_S = r2_S_phys - r2_S_all
    if abs(delta_S) > 0.02:
        warn(f"  → Δ = {delta_S:+.4f}  (val loss and physical R² DISAGREE by {delta_S:.4f})")
        warn(f"  → Early stopping on val loss was tracking the WRONG metric")
    else:
        ok(f"  → Δ = {delta_S:+.4f}  (all-data and physical-range R² agree closely)")

    print()
    info(f"σ  R² on ALL data:            {r2_sg_all:.4f}")
    info(f"σ  R² on PHYSICAL RANGE only: {r2_sg_phys:.4f}")
    delta_sg = r2_sg_phys - r2_sg_all
    if abs(delta_sg) > 0.02:
        warn(f"  → Δ = {delta_sg:+.4f}  (val loss was optimising for outliers, not TE-range σ)")
    else:
        ok(f"  → Δ = {delta_sg:+.4f}  (consistent)")

    print()
    info("Verdict:")
    if r2_S_phys > r2_S_all + 0.02 or r2_sg_phys > r2_sg_all + 0.02:
        fail("H12 CONFIRMED: val loss was tracking performance on outliers,")
        fail("  not on the physically meaningful TE range.")
        fail("  → FIX F (save on R², not val loss) is essential.")
    else:
        ok("H12: val loss and physical R² are consistent — early stopping was tracking correctly.")


# ──────────────────────────────────────────────────────────────────────────────
# SUMMARY REPORT
# ──────────────────────────────────────────────────────────────────────────────

def print_summary():
    head("SUMMARY — What to Fix and Why")

    print(f"""
  {BOLD}Hypothesis → Verdict → Fix{RST}

  H1  σ outlier contamination        → Run above to confirm
      FIX: mask_sig physical range [0, 8] log10 in physics_loss.py

  H2  S outlier contamination         → Run above to confirm
      FIX: mask_S |S| <= 2e-3 in physics_loss.py

  H3  Model output range compression  → Run above to confirm
      FIX: Huber loss (delta=1.5) instead of MSE

  H4  S_scale=5e-4 caps S range       → Run above to confirm
      FIX: change S_scale to 2e-3 in physics_heads.py
           (only 1 line, no rebuild needed)

  H5  FiLM not varying with T         → Run above to confirm
      FIX: if flat, check film.py T normalisation for NaN

  H6  Lambda5 Mott signal             → Run above to confirm
      FIX: keep at 0.02 (useful regulariser if non-trivial)

  H7  Lambda4 Boltzmann noise         → Run above to confirm
      FIX: set to 0.0 in train.py loss config

  H8  ZT targets available            → Run above to confirm
      FIX: add ZT to targets dict in run_epoch_te()

  H9  W-F degenerate (κL=NaN)         → Run above to confirm
      FIX: set kL_weight=0.0, lambda5→Mott only

  H11 Grad norm per head              → Run above to confirm
      FIX: if encoder >> transport, add per-module grad clip

  H12 Val loss ≠ physical R²          → Run above to confirm
      FIX: save checkpoint on R² not val loss (train.py)
""")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    device, model, ds_full, ds_train, ds_val, train_loader, val_loader = setup()

    test_H1_H2_target_contamination(ds_train)
    test_H3_output_compression(model, val_loader, device)
    test_H4_S_scale_cap(model)
    test_H5_FiLM_varies_with_T(model, val_loader, device)
    test_H6_H7_physics_gradients(model, val_loader, device)
    test_H9_WF_degeneracy(ds_train)
    test_H11_grad_norms_per_head(model, val_loader, device)
    test_H12_loss_vs_r2(model, val_loader, device)
    print_summary()

    print(f"\n{BOLD}{'═'*60}{RST}")
    print(f"{BOLD}  Run complete. Read every ✗ and ⚠ above.{RST}")
    print(f"{BOLD}  Then replace physics_loss.py and train.py with fixed versions.{RST}")
    print(f"{BOLD}{'═'*60}{RST}\n")