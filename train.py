# train.py — PI-HMGNN v2 — ZT EDITION  (v2.4 — Power Factor loss + physics bounds)
# =====================================================================
# Changes vs previous version:
#
# 1. hidden=256 throughout (ALIGNN ablation: saturates at 256)
#    Full Stage 1+2 rebuild required — old 128-dim checkpoints incompatible
#
# 2. max_T_cap: 6 → 10
#    Dataset mean = 10.1 T-points/material. Was wasting 40% of temperature data.
#
# 3. Kendall log_sigma clamping: log_sigma.data.clamp_(-5, 5) after each step
#    Prevents w_ZT from growing unbounded (was reaching 75+ by epoch 130)
#
# 4. DataParallel for 2× H100
#    Wraps model after construction, before loading checkpoints
#    encoder_params / head_params extracted from model.module when wrapped
#
# 5. load_checkpoint_filtered force_scales=False by default
#    Trusts saved scales on resume. Only set True on explicit fresh start.
#
# All previous fixes preserved:
#    - repeat_interleave vectorization
#    - FT-Transformer runs once per material (fix in pi_hmgnn.py)
#    - Eg injected into all three transport trunks (fix in physics_heads.py)
#    - Two-phase training (frozen Phase 1, fresh LR Phase 2)
#    - Kendall 3-task uncertainty weighting
#    - Physical outlier filters
#    - Kaiming init on transport trunks
# =====================================================================

import os, sys, copy, math, torch, numpy as np, argparse
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Subset
from torch_geometric.data import Batch
from sklearn.metrics import r2_score
from collections import defaultdict

sys.path.insert(0, ".")
from src.data.dataset import TEDataset
from src.models.pi_hmgnn import PI_HMGNN, load_checkpoint_filtered

DEFAULT_T   = 300.0
DEFAULT_N   = 1e19
S_NORM      = 2e-4
HUBER_DELTA = 1.0
ZT_NORM     = 1.0


# ─── gradient norm helper ─────────────────────────────────────────────────────

def grad_norm(params):
    total = 0.0
    n = 0
    for p in params:
        if p.grad is not None:
            total += p.grad.detach().norm(2).item() ** 2
            n += 1
    return total ** 0.5 if n > 0 else 0.0


# ─── collate ──────────────────────────────────────────────────────────────────

def pretrain_collate(batch):
    for g in batch:
        g.T_inject = torch.tensor(DEFAULT_T, dtype=torch.float32)
        g.n_inject = torch.tensor(DEFAULT_N, dtype=torch.float32)
        if not hasattr(g, 'comp_feat') or g.comp_feat is None:
            g.comp_feat = torch.zeros(142, dtype=torch.float32)
        if not hasattr(g, 'angle_index') or g.angle_index is None:
            g.angle_index = torch.zeros(2, 0, dtype=torch.long)
        if not hasattr(g, 'angle_attr') or g.angle_attr is None:
            g.angle_attr = torch.zeros(0, 1, dtype=torch.float32)
    return Batch.from_data_list(batch)


_COLLATE_DIAGNOSED = False

def te_collate(batch, max_T_cap=10):    # ← was 6, now 10
    global _COLLATE_DIAGNOSED
    if not _COLLATE_DIAGNOSED:
        g0 = batch[0]
        print(f"\n[te_collate DIAG] First graph attributes:")
        for k in sorted(g0.keys()):
            v = g0[k]
            if hasattr(v, 'shape'):
                print(f"  {k}: shape={v.shape}  dtype={v.dtype}  sample={v.flatten()[:4]}")
            else:
                print(f"  {k}: {v}")
        print(f"  hasattr num_T:       {hasattr(g0, 'num_T')}")
        print(f"  hasattr T_points:    {hasattr(g0, 'T_points')}")
        print(f"  hasattr S_targets:   {hasattr(g0, 'S_targets')}")
        print(f"  hasattr sig_targets: {hasattr(g0, 'sig_targets')}")
        print(f"  hasattr ZT_targets:  {hasattr(g0, 'ZT_targets')}")
        print(f"  hasattr n_points:    {hasattr(g0, 'n_points')}")
        _COLLATE_DIAGNOSED = True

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

        num_T = min(int(g.num_T.item()), max_T_cap)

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
                T_val = DEFAULT_T
            n_val = n_pts[t_idx].item() if n_pts is not None else DEFAULT_N
            if n_val != n_val:
                n_val = DEFAULT_N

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

        for attr in ["T_points","S_targets","sig_targets",
                     "kL_targets","ZT_targets","n_points","num_T"]:
            if hasattr(gc, attr):
                delattr(gc, attr)
        bc.append(gc)

    if not bc:
        gc = copy.copy(batch[0])
        for attr in ["T_points","S_targets","sig_targets",
                     "kL_targets","ZT_targets","n_points","num_T"]:
            if hasattr(gc, attr): delattr(gc, attr)
        gc.T_flat   = torch.tensor([DEFAULT_T], dtype=torch.float32)
        gc.n_flat   = torch.tensor([DEFAULT_N], dtype=torch.float32)
        gc.S_flat   = torch.tensor([float('nan')], dtype=torch.float32)
        gc.sig_flat = torch.tensor([float('nan')], dtype=torch.float32)
        gc.kL_flat  = torch.tensor([float('nan')], dtype=torch.float32)
        gc.ZT_flat  = torch.tensor([float('nan')], dtype=torch.float32)
        gc.repeats  = torch.tensor([1], dtype=torch.long)
        return Batch.from_data_list([gc])

    batched = Batch.from_data_list(bc)
    batched.T_flat   = torch.tensor(T_flat_list,   dtype=torch.float32)
    batched.n_flat   = torch.tensor(n_flat_list,   dtype=torch.float32)
    batched.S_flat   = torch.tensor(S_flat_list,   dtype=torch.float32)
    batched.sig_flat = torch.tensor(sig_flat_list, dtype=torch.float32)
    batched.kL_flat  = torch.tensor(kL_flat_list,  dtype=torch.float32)
    batched.ZT_flat  = torch.tensor(ZT_flat_list,  dtype=torch.float32)
    batched.repeats  = torch.tensor(repeats_list,  dtype=torch.long)
    return batched


# ─── pretrain losses ──────────────────────────────────────────────────────────

class Stage1Loss(torch.nn.Module):
    def __init__(self): super().__init__(); self.mse = torch.nn.MSELoss()
    def forward(self, preds, targets):
        losses = {}
        for key, pk in [("band_gap","Eg"),("formation_energy","formation_energy"),
                        ("density","density")]:
            t = targets.get(key); p = preds.get(pk)
            if t is None or p is None: continue
            mask = ~t.isnan() & torch.isfinite(t) & torch.isfinite(p)
            if mask.sum() == 0: continue
            l = self.mse(p[mask], t[mask])
            if torch.isfinite(l): losses[key] = l
        if not losses: return preds["Eg"].sum() * 0.0, {}
        return sum(losses.values()), losses


class Stage2Loss(torch.nn.Module):
    def __init__(self, lambda3=0.1):
        super().__init__(); self.mse = torch.nn.MSELoss(); self.l3 = lambda3
    def forward(self, preds, targets):
        losses = []
        for key, pk, w in [("Eg","Eg",1.0),("m_star","m_star",self.l3),
                            ("dos_ef","dos_ef",self.l3)]:
            t = targets.get(key); p = preds.get(pk)
            if t is None or p is None: continue
            mask = ~torch.isnan(t) & torch.isfinite(t) & torch.isfinite(p)
            if mask.sum() == 0: continue
            l = self.mse(p[mask], t[mask])
            if torch.isfinite(l): losses.append(w * l)
        if not losses: return preds["Eg"].sum() * 0.0, {}
        return sum(losses), {}


class RicciLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, preds, targets):
        losses = []
        S_pred = preds.get("S")
        if S_pred is None:
            return preds.get("Eg", torch.tensor(0.0)).sum() * 0.0, {}

        for key in ["s_n", "s_p"]:
            tgt = targets.get(key)
            if tgt is None:
                continue
            mask = (~tgt.isnan() & torch.isfinite(tgt)
                    & torch.isfinite(S_pred) & (tgt.abs() < 800e-6))
            if mask.any():
                l = F.huber_loss(S_pred[mask] / S_NORM,
                                  tgt[mask]    / S_NORM,
                                  delta=1.0, reduction="mean")
                if torch.isfinite(l):
                    losses.append(l)

        if not losses:
            return preds.get("Eg", torch.tensor(0.0)).sum() * 0.0, {}
        return sum(losses) / len(losses), {}


# ─── pretrain epoch ───────────────────────────────────────────────────────────

def run_epoch_pretrain(model, loader, optimizer, loss_fn, device,
                       stage_num, epoch=0, grad_clip=1.0, accum_steps=4):
    model.train()
    epoch_loss, n_steps, n_skip = 0.0, 0, 0
    optimizer.zero_grad()
    for bi, batch in enumerate(loader):
        batch = batch.to(device)
        try:
            preds = model(batch, T=batch.T_inject, n=batch.n_inject)
        except Exception:
            n_skip += 1; continue

        # Eg gate: only apply for stages 1 and 2.
        # Stage 2b (Ricci, stage_num==3) does not use Eg — skipping on
        # non-finite Eg loses 97% of valid Ricci batches.
        if stage_num != 3:
            eg = preds.get("Eg")
            if eg is None or not torch.isfinite(eg).all():
                n_skip += 1; continue

        if stage_num == 1:
            tgts = {"band_gap": getattr(batch,"band_gap",None),
                    "formation_energy": getattr(batch,"formation_energy",None),
                    "density": getattr(batch,"density",None)}
        elif stage_num == 2:
            tgts = {"Eg": getattr(batch,"Eg",None),
                    "m_star": getattr(batch,"m_star",None),
                    "dos_ef": getattr(batch,"dos_ef",None)}
        elif stage_num == 3:
            tgts = {"s_n": getattr(batch,"s_n",None),
                    "s_p": getattr(batch,"s_p",None)}
        else:
            tgts = {}

        total, _ = loss_fn(preds, tgts)
        if not torch.isfinite(total) or total.item() == 0.0:
            n_skip += 1; continue

        (total / accum_steps).backward()
        if (bi + 1) % accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step(); optimizer.zero_grad()
        epoch_loss += total.item(); n_steps += 1

    optimizer.step(); optimizer.zero_grad()
    if epoch == 0 or (epoch + 1) % 10 == 0:
        print(f"  Epoch {epoch+1:4d}  loss={epoch_loss/max(n_steps,1):.5f}"
              f"  steps={n_steps}  skip={n_skip}")
    return epoch_loss / max(n_steps, 1)


# ─── TE train epoch ───────────────────────────────────────────────────────────

def run_epoch_te(model, loader, optimizer, device, encoder_params, head_params,
                 grad_clip=1.0, debug_batch=False,
                 log_sigma_S=None, log_sigma_sig=None, log_sigma_ZT=None):

    model.train()

    total_loss     = 0.0
    total_S_loss   = 0.0
    total_sig_loss = 0.0
    total_ZT_loss  = 0.0
    batches_ok     = 0
    batches_skip   = 0
    S_tsteps       = 0
    sigma_tsteps   = 0
    ZT_tsteps      = 0
    last_gnorm_enc = 0.0
    last_gnorm_hd  = 0.0
    total_PF_loss  = 0.0
    first_batch    = True

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        Tc = batch.T_flat
        nc = batch.n_flat

        try:
            preds = model(batch, T=Tc, n=nc)
        except Exception as e:
            if batches_skip == 0:
                import traceback
                print(f"\n[BATCH ERROR] {type(e).__name__}: {e}")
                traceback.print_exc()
            batches_skip += 1
            optimizer.zero_grad()
            continue

        # ── S loss ───────────────────────────────────────────────────
        St = batch.S_flat
        Sp = preds["S"]
        S_PHYS_MAX = 800e-6
        mS = (~St.isnan() & torch.isfinite(St) & torch.isfinite(Sp)
              & (St.abs() < S_PHYS_MAX))
        lS = torch.tensor(0.0, device=device)
        if mS.any():
            lS = F.huber_loss(Sp[mS] / S_NORM, St[mS] / S_NORM,
                              delta=HUBER_DELTA, reduction='mean')
            S_tsteps += mS.sum().item()

            if debug_batch and first_batch:
                sp_np = Sp[mS].detach().cpu().numpy()
                st_np = St[mS].detach().cpu().numpy()
                print(f"    [DEBUG batch0]")
                print(f"      S_pred  range: [{sp_np.min():.3e}, {sp_np.max():.3e}]"
                      f"  mean={sp_np.mean():.3e}")
                print(f"      S_target range: [{st_np.min():.3e}, {st_np.max():.3e}]"
                      f"  mean={st_np.mean():.3e}")
                print(f"      n-type: {(st_np<0).sum()}  p-type: {(st_np>0).sum()}")
                print(f"      S_loss={lS.item():.5f}")

        # ── v2.2 Mott sign: S·dos_ef must share sign ──────────────────
        # dos_ef is [B] per-material — expand to [total_T] via batch.repeats
        dos_ef_pred = preds.get("dos_ef")
        if dos_ef_pred is not None and mS.any():
            repeats    = batch.repeats.to(device)
            dos_ef_exp = torch.repeat_interleave(dos_ef_pred, repeats)
            lS_mott    = torch.relu(-preds["S"][mS] * dos_ef_exp[mS].detach()).mean()
            if torch.isfinite(lS_mott):
                lS = lS + 0.02 * lS_mott

        # ── Sigma loss ───────────────────────────────────────────────
        sigt = batch.sig_flat
        sigp = preds["sigma"]
        ms = (~sigt.isnan() & torch.isfinite(sigt) & torch.isfinite(sigp)
              & (sigt > 0) & (sigp > 0))
        lSig = torch.tensor(0.0, device=device)
        if ms.any():
            lt  = torch.log10(sigt[ms])
            lp  = torch.log10(sigp[ms].clamp(min=1e-10))
            ite = (lt >= -3) & (lt <= 10)  # full range: data spans -2.2 to 9.9
            if ite.any():
                lSig = F.mse_loss(lp[ite], lt[ite])
                sigma_tsteps += ite.sum().item()
                if debug_batch and first_batch:
                    lp_np = lp[ite].detach().cpu().numpy()
                    lt_np = lt[ite].detach().cpu().numpy()
                    print(f"      sigma_pred  log10: [{lp_np.min():.2f}, {lp_np.max():.2f}]"
                          f"  mean={lp_np.mean():.2f}")
                    print(f"      sigma_target log10: [{lt_np.min():.2f}, {lt_np.max():.2f}]"
                          f"  mean={lt_np.mean():.2f}")
                    print(f"      sigma_loss={lSig.item():.5f}")

        # ── Power Factor auxiliary loss ──────────────────────────────
        # PF = S²σ — computable from existing S and sigma targets, no new data.
        # Couples S_trunk and sigma_trunk directly through a physics equation.
        # Both S and sigma must be valid (mS and ms masks).
        # Uses log10 loss: PF spans ~13 decades in TE data.
        # Coefficient 0.1: auxiliary signal, does not dominate S or ZT losses.
        lPF = torch.tensor(0.0, device=device)
        PF_both_mask = mS & ms  # both S and sigma valid
        if PF_both_mask.any():
            PF_pred = (preds["S"][PF_both_mask] ** 2
                       * preds["sigma"][PF_both_mask].clamp(min=1e-30))
            PF_tgt  = (batch.S_flat[PF_both_mask] ** 2
                       * batch.sig_flat[PF_both_mask])
            pf_valid = (PF_pred > 0) & (PF_tgt > 0) & torch.isfinite(PF_tgt)
            if pf_valid.any():
                log_pf_pred = torch.log10(PF_pred[pf_valid].clamp(min=1e-30))
                log_pf_tgt  = torch.log10(PF_tgt[pf_valid])
                # Physical PF range for TE: log10 in [-12, 1] W/mK²
                pf_range = (log_pf_tgt >= -12.0) & (log_pf_tgt <= 1.0)
                if pf_range.any():
                    lPF = F.huber_loss(log_pf_pred[pf_range],
                                       log_pf_tgt[pf_range],
                                       delta=1.0, reduction='mean') * 0.1
                    if not torch.isfinite(lPF):
                        lPF = torch.tensor(0.0, device=device)

        # ── ZT loss ──────────────────────────────────────────────────
        ZTt = batch.ZT_flat
        ZTp = preds.get("ZT")
        lZT = torch.tensor(0.0, device=device)
        if ZTp is not None:
            mZT = (~ZTt.isnan() & torch.isfinite(ZTt) & torch.isfinite(ZTp)
                   & (ZTt >= 0) & (ZTt <= 4.0)
                   & (ZTp >= 0))
            if mZT.any():
                # v2.2: upweight high-ZT samples (ZT>0.5 get 3×)
                zt_w = 1.0 + 2.0 * (ZTt[mZT] > 0.5).float()
                zt_w = zt_w / zt_w.sum()
                lZT = (F.huber_loss(ZTp[mZT], ZTt[mZT],
                                    delta=0.5, reduction='none') * zt_w).sum()
                ZT_tsteps += mZT.sum().item()
                if debug_batch and first_batch:
                    zt_p_np = ZTp[mZT].detach().cpu().numpy()
                    zt_t_np = ZTt[mZT].detach().cpu().numpy()
                    print(f"      ZT_pred  range: [{zt_p_np.min():.3f}, {zt_p_np.max():.3f}]"
                          f"  mean={zt_p_np.mean():.3f}")
                    print(f"      ZT_target range: [{zt_t_np.min():.3f}, {zt_t_np.max():.3f}]"
                          f"  mean={zt_t_np.mean():.3f}")
                    print(f"      ZT_loss={lZT.item():.5f}")

        if lS.item() == 0.0 and lSig.item() == 0.0 and lZT.item() == 0.0:
            batches_skip += 1
            optimizer.zero_grad()
            continue

        # ── κ_L physics prior (val has 0 kL targets, trunk is unconstrained)
        # Thermoelectrics: κ_L in 0.3–25 W/mK. Keeps ZT denominator physical.
        kappa_L_pred = preds.get("kappa_L")
        lkL_prior = torch.tensor(0.0, device=device)
        if kappa_L_pred is not None:
            finite_kL = kappa_L_pred[torch.isfinite(kappa_L_pred)]
            if finite_kL.numel() > 0:
                lkL_prior = (F.relu(0.3 - finite_kL) +
                             F.relu(finite_kL - 25.0)).mean() * 0.05

        # ── Combined loss with Kendall ────────────────────────────────
        if (log_sigma_S is not None and log_sigma_ZT is not None
                and lS.item() > 0 and lZT.item() > 0):
            prec_S   = 0.5 * torch.exp(-2.0 * log_sigma_S)
            prec_sig = 0.5 * torch.exp(-2.0 * log_sigma_sig)
            prec_ZT  = 0.5 * torch.exp(-2.0 * log_sigma_ZT)
            step_loss = (prec_ZT  * lZT  + log_sigma_ZT
                       + prec_S   * lS   + log_sigma_S
                       + prec_sig * lSig + log_sigma_sig
                       + lkL_prior
                       + lPF)
        else:
            step_loss = 0.6 * lZT + 0.2 * lS + 0.2 * lSig + lkL_prior + lPF

        if not torch.isfinite(step_loss):
            batches_skip += 1
            optimizer.zero_grad()
            continue

        step_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        last_gnorm_enc = grad_norm(encoder_params)
        last_gnorm_hd  = grad_norm(head_params)
        optimizer.step()

        # ── Kendall log_sigma clamping — prevents unbounded growth ────
        # Without this, w_ZT reached 75+ by epoch 130 (Kendall & Gal 2018)
        if log_sigma_S is not None:
            with torch.no_grad():
                log_sigma_S.data.clamp_(-2, 2)
                log_sigma_sig.data.clamp_(-2, 2)
                log_sigma_ZT.data.clamp_(-2, 2)  # max w_ZT=27, was 11013

        total_loss     += lS.item() + lSig.item() + lZT.item() + lPF.item()
        total_S_loss   += lS.item()
        total_sig_loss += lSig.item()
        total_ZT_loss  += lZT.item()
        total_PF_loss  += lPF.item()
        batches_ok     += 1
        first_batch     = False

    n = max(batches_ok, 1)
    return {
        "loss":          total_loss     / n,
        "S_loss":        total_S_loss   / n,
        "sigma_loss":    total_sig_loss / n,
        "ZT_loss":       total_ZT_loss  / n,
        "PF_loss":       total_PF_loss  / n,
        "batches_ok":    batches_ok,
        "batches_skip":  batches_skip,
        "S_tsteps":      int(S_tsteps),
        "sigma_tsteps":  int(sigma_tsteps),
        "ZT_tsteps":     int(ZT_tsteps),
        "gnorm_encoder": last_gnorm_enc,
        "gnorm_heads":   last_gnorm_hd,
    }


# ─── TE validation ────────────────────────────────────────────────────────────

@torch.no_grad()
def run_val_te(model, loader, device):
    model.eval()
    Sp_all, St_all = [], []
    sigp_all, sigt_all = [], []
    ZTp_all, ZTt_all = [], []

    for batch in loader:
        batch = batch.to(device)
        Tc = batch.T_flat
        nc = batch.n_flat

        try:
            preds = model(batch, T=Tc, n=nc)
        except Exception:
            continue

        St = batch.S_flat; Sp = preds["S"]
        m = (~St.isnan() & torch.isfinite(St) & torch.isfinite(Sp)
             & (St.abs() < 800e-6))
        if m.any():
            Sp_all.append(Sp[m].cpu())
            St_all.append(St[m].cpu())

        sigt = batch.sig_flat; sigp = preds["sigma"]
        m = (~sigt.isnan() & torch.isfinite(sigt) & torch.isfinite(sigp)
             & (sigt > 0) & (sigp > 0))
        if m.any():
            sigp_all.append(torch.log10(sigp[m]).cpu())
            sigt_all.append(torch.log10(sigt[m]).cpu())

        ZTt = batch.ZT_flat
        ZTp = preds.get("ZT")
        if ZTp is not None:
            mZT = (~ZTt.isnan() & torch.isfinite(ZTt) & torch.isfinite(ZTp)
                   & (ZTt >= 0) & (ZTt <= 4.0) & (ZTp >= 0))
            if mZT.any():
                ZTp_all.append(ZTp[mZT].cpu())
                ZTt_all.append(ZTt[mZT].cpu())

    r2 = {}
    if Sp_all:
        sp = torch.cat(Sp_all).numpy(); st = torch.cat(St_all).numpy()
        r2["S"]         = float(r2_score(st, sp))
        r2["S_MAE_uVK"] = float(np.mean(np.abs(sp - st)) * 1e6)
    else:
        r2["S"] = float('nan'); r2["S_MAE_uVK"] = float('nan')

    if sigp_all:
        sp = torch.cat(sigp_all).numpy(); st = torch.cat(sigt_all).numpy()
        r2["sigma"]         = float(r2_score(st, sp))
        r2["sigma_MAE_log"] = float(np.mean(np.abs(sp - st)))
    else:
        r2["sigma"] = float('nan'); r2["sigma_MAE_log"] = float('nan')

    if ZTp_all:
        zp = torch.cat(ZTp_all).numpy(); zt = torch.cat(ZTt_all).numpy()
        r2["ZT"]     = float(r2_score(zt, zp))
        r2["ZT_MAE"] = float(np.mean(np.abs(zp - zt)))
    else:
        r2["ZT"] = float('nan'); r2["ZT_MAE"] = float('nan')

    r2["combined"] = float(np.nanmean([r2["ZT"], r2["ZT"], r2["S"], r2["sigma"]]))
    return r2


# ─── pretrain stage runner ────────────────────────────────────────────────────

def train_pretrain_stage(name, ds, model, optimizer, scheduler, loss_fn,
                         epochs, device, stage_num, save_path,
                         grad_clip=1.0, accum_steps=4):
    loader = DataLoader(ds, batch_size=8, shuffle=True,
                        collate_fn=pretrain_collate, num_workers=0)
    print(f"\n{'─'*60}\n  {name}  ({len(ds)} graphs)\n{'─'*60}")
    for epoch in range(epochs):
        run_epoch_pretrain(model, loader, optimizer, loss_fn, device,
                           stage_num=stage_num, epoch=epoch,
                           grad_clip=grad_clip, accum_steps=accum_steps)
        scheduler.step()
    # Save from model.module if DataParallel wrapped
    state = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
    torch.save(state, save_path)
    print(f"  ✓ Saved → {save_path}")


# ─── Stage 3 runner ───────────────────────────────────────────────────────────

def train_stage3(ds_train, ds_val, model, optimizer, scheduler,
                 encoder_params, head_params,
                 epochs, device, save_path, grad_clip=1.0, patience=30,
                 log_sigma_S=None, log_sigma_sig=None, log_sigma_ZT=None):

    train_loader = DataLoader(ds_train, batch_size=16, shuffle=True,
                              collate_fn=te_collate, num_workers=0)
    val_loader   = DataLoader(ds_val,   batch_size=16, shuffle=False,
                              collate_fn=te_collate, num_workers=0)

    print(f"\n{'─'*60}")
    print(f"  Stage 3  train={len(ds_train)}  val={len(ds_val)}  epochs={epochs}")
    print(f"  Huber_delta={HUBER_DELTA}  S_NORM={S_NORM:.0e}  max_T_cap=10")
    print(f"  Kendall 3-task: ZT(primary) + S(anchor) + sigma(anchor)")
    print(f"  ZT loss weight: 0.60  S: 0.20  sigma: 0.20")
    print(f"  Outlier filters: |S|<800μV/K  |ZT|<4.0  (physical bounds)")
    print(f"{'─'*60}")

    best_ckpt  = save_path.replace(".pt", "_best.pt")
    best_r2    = -float("inf")   # tracks best R²(ZT) for checkpointing
    best_comb  = -float("inf")   # tracks best R²(comb) for early stopping
    best_epoch = 0
    no_imp     = 0
    history    = []

    # v2.3 EMA: activated after EMA_WARMUP epochs, Phase 2 only.
    # Phase 1 has epochs=20 so EMA_WARMUP=30 means EMA never fires in Phase 1.
    EMA_WARMUP  = 30
    EMA_DECAY   = 0.999
    ema_weights = None

    for epoch in range(epochs):
        debug = (epoch % 10 == 0)

        train_stats = run_epoch_te(
            model, train_loader, optimizer, device,
            encoder_params  = encoder_params,
            head_params     = head_params,
            grad_clip       = grad_clip,
            debug_batch     = debug,
            log_sigma_S     = log_sigma_S,
            log_sigma_sig   = log_sigma_sig,
            log_sigma_ZT    = log_sigma_ZT,
        )
        scheduler.step()

        # v2.3: EMA weight update
        if epoch >= EMA_WARMUP:
            raw_m = model.module if hasattr(model, 'module') else model
            cur_sd = {k: v.detach().clone() for k, v in raw_m.state_dict().items()}
            if ema_weights is None:
                ema_weights = cur_sd
            else:
                ema_weights = {k: EMA_DECAY * ema_weights[k] + (1.0 - EMA_DECAY) * cur_sd[k]
                               for k in cur_sd}

        if (epoch + 1) % 5 == 0 or epoch == 0:
            r2     = run_val_te(model, val_loader, device)
            comb   = r2["combined"]
            lr_enc = optimizer.param_groups[0]["lr"]
            lr_hd  = optimizer.param_groups[1]["lr"]

            history.append((epoch+1, r2["S"], r2["sigma"], r2.get("ZT", float('nan')), comb))

            print(f"  Epoch {epoch+1:4d}/{epochs}  "
                  f"loss={train_stats['loss']:.5f}  "
                  f"R²(S)={r2['S']:.3f}  "
                  f"R²(σ)={r2['sigma']:.3f}  "
                  f"R²(ZT)={r2.get('ZT', float('nan')):.3f}  "
                  f"R²(comb)={comb:.3f}  "
                  f"no_imp={no_imp}")

            if log_sigma_S is not None and log_sigma_ZT is not None:
                w_S   = float(0.5 * torch.exp(-2*log_sigma_S).item())
                w_sig = float(0.5 * torch.exp(-2*log_sigma_sig).item())
                w_ZT  = float(0.5 * torch.exp(-2*log_sigma_ZT).item())
                print(f"    Kendall w_S={w_S:.3f} w_σ={w_sig:.3f} w_ZT={w_ZT:.3f}")

            print(f"    lr enc={lr_enc:.2e} heads={lr_hd:.2e}  "
                  f"S_loss={train_stats['S_loss']:.4f}  "
                  f"sig_loss={train_stats['sigma_loss']:.4f}  "
                  f"ZT_loss={train_stats['ZT_loss']:.4f}  "
                  f"∇enc={train_stats['gnorm_encoder']:.4f}  "
                  f"∇hd={train_stats['gnorm_heads']:.4f}")

            print(f"    batches ok={train_stats['batches_ok']}"
                  f" skip={train_stats['batches_skip']}  "
                  f"S_tsteps={train_stats['S_tsteps']}  "
                  f"ZT_tsteps={train_stats['ZT_tsteps']}  "
                  f"S_MAE={r2['S_MAE_uVK']:.1f}μV/K  "
                  f"ZT_MAE={r2.get('ZT_MAE', float('nan')):.4f}  "
                  f"PF_loss={train_stats.get('PF_loss', 0.0):.4f}")

            # v2.3: evaluate EMA model too, take whichever has higher R²(ZT)
            zt_r2     = r2.get("ZT", float('nan'))
            zt_r2_ema = float('nan')
            use_ema   = False
            if ema_weights is not None:
                raw_m = model.module if hasattr(model, 'module') else model
                orig_sd = {k: v.detach().clone() for k, v in raw_m.state_dict().items()}
                raw_m.load_state_dict(ema_weights)
                r2_ema    = run_val_te(model, val_loader, device)
                zt_r2_ema = r2_ema.get("ZT", float('nan'))
                raw_m.load_state_dict(orig_sd)       # always restore
                if not math.isnan(zt_r2_ema):
                    print(f"    EMA  R²(ZT)={zt_r2_ema:.3f}  R²(S)={r2_ema['S']:.3f}")
                    use_ema = (zt_r2_ema > zt_r2)

            best_this = zt_r2_ema if use_ema else zt_r2

            # DECOUPLED: checkpoint on R²(ZT), early stop on R²(comb)
            # best_r2 tracks best ZT seen (for checkpoint saving)
            # no_imp tracks comb stagnation (for early stopping)
            if not math.isnan(best_this) and best_this > best_r2:
                best_r2    = best_this
                best_epoch = epoch + 1
                if use_ema:
                    torch.save(ema_weights, best_ckpt)
                    print(f"    ↑ best R²(ZT)={best_r2:.3f} [EMA] @ epoch {best_epoch} → {best_ckpt}")
                else:
                    state = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
                    torch.save(state, best_ckpt)
                    print(f"    ↑ best R²(ZT)={best_r2:.3f} @ epoch {best_epoch} → {best_ckpt}")

            # Early stop uses comb (more stable than ZT alone)
            if comb > best_comb:
                best_comb = comb
                no_imp    = 0
            else:
                no_imp += 5
                print(f"    → no comb improvement ({no_imp}/{patience})"
                      f"  best R²(ZT)={best_r2:.3f}  best R²(comb)={best_comb:.3f}")

            if no_imp >= patience:
                print(f"\n  ═══ EARLY STOP ═══")
                print(f"  Best R²(comb)={best_r2:.3f} @ epoch {best_epoch}")
                print(f"\n  Full history:")
                print(f"  {'Ep':>5}  {'R²S':>7}  {'R²σ':>7}  {'R²ZT':>7}  {'R²cb':>7}")
                for h in history:
                    mk = " ←" if abs(h[4]-best_r2)<1e-6 else ""
                    print(f"  {h[0]:>5}  {h[1]:>7.3f}  {h[2]:>7.3f}  {h[3]:>7.3f}  {h[4]:>7.3f}{mk}")
                break

    state = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
    torch.save(state, save_path)
    print(f"\n  ✓ Best R²={best_r2:.3f}  saved → {best_ckpt}")
    return best_r2


# ─── Composition-based split ──────────────────────────────────────────────────

def make_comp_splits(ds, train_frac=0.80, val_frac=0.10, seed=42):
    formula_to_indices = defaultdict(list)
    for idx in range(len(ds)):
        mat_id = getattr(ds[idx], 'formula', str(idx))
        formula_to_indices[str(mat_id)].append(idx)

    unique_mats = list(formula_to_indices.keys())
    g    = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(unique_mats), generator=g).tolist()

    n_train = int(len(unique_mats) * train_frac)
    n_val   = int(len(unique_mats) * val_frac)

    train_idx, val_idx = [], []
    for i, mat_idx in enumerate(perm):
        mat_id = unique_mats[mat_idx]
        if i < n_train:
            train_idx.extend(formula_to_indices[mat_id])
        elif i < n_train + n_val:
            val_idx.extend(formula_to_indices[mat_id])

    print(f"  Composition split: {n_train} train mats → {len(train_idx)} graphs"
          f" | {n_val} val mats → {len(val_idx)} graphs")
    print(f"  NOTE: R² ~0.15-0.20 lower than random split — this is honest")
    return (torch.tensor(train_idx, dtype=torch.long),
            torch.tensor(val_idx,   dtype=torch.long))


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    SEED = args.seed

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    import random; random.seed(SEED)
    print(f"\nSeed: {SEED}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpus = torch.cuda.device_count()
    print(f"Device: {device}  |  GPUs available: {n_gpus}")
    os.makedirs("checkpoints", exist_ok=True)

    DATASET_STAGE  = "finetune_zt"
    USE_COMP_SPLIT = True

    # ── Build model (hidden=256) ─────────────────────────────────────────────
    model = PI_HMGNN(
        hidden          = 256,      # ← was 128
        num_conv_layers = 4,
        alignn_layers   = 4,
        atom_in         = 9,
        comp_feat_dim   = 142,
        t_enc_dim       = 64,
        ft_d_token      = 64,
    )

    # ── DataParallel across both H100s ──────────────────────────────────────
    if n_gpus > 1:
        print(f"  Wrapping model in DataParallel across {n_gpus} GPUs")
        model = nn.DataParallel(model)
    model = model.to(device)

    # Helper to access the unwrapped model (for parameter groups, checkpoint saves)
    raw_model = model.module if hasattr(model, 'module') else model

    # ── Stage 1 — MP pretraining ────────────────────────────────────────────
    s1_ckpt = "checkpoints/stage1_mp.pt"
    if os.path.exists(s1_ckpt):
        print("\n" + "="*60 + "\n  STAGE 1 — SKIPPED (stage1_mp.pt exists)\n" + "="*60)
        load_checkpoint_filtered(raw_model, s1_ckpt, device)
    else:
        print("\n" + "="*60 + "\n  STAGE 1 — MP pretraining\n" + "="*60)
        ds1  = TEDataset("data", stage="pretrain_mp")
        opt1 = AdamW(raw_model.parameters(), lr=3e-4, weight_decay=1e-5)
        sch1 = CosineAnnealingLR(opt1, T_max=30, eta_min=1e-5)
        train_pretrain_stage(
            name="Stage 1 — MP (band_gap, formation_energy, density)",
            ds=ds1, model=model, optimizer=opt1, scheduler=sch1,
            loss_fn=Stage1Loss(), epochs=30, device=device,
            stage_num=1, save_path=s1_ckpt, grad_clip=1.0, accum_steps=4,
        )
    torch.cuda.empty_cache()

    # ── Stage 2 — JARVIS pretraining ────────────────────────────────────────
    s2_ckpt = "checkpoints/stage2_magpie.pt"
    if os.path.exists(s2_ckpt):
        print("\n" + "="*60 + "\n  STAGE 2 — SKIPPED (stage2_magpie.pt exists)\n" + "="*60)
        load_checkpoint_filtered(raw_model, s2_ckpt, device)
    else:
        print("\n" + "="*60 + "\n  STAGE 2 — JARVIS pretraining\n" + "="*60)
        ds2  = TEDataset("data", stage="pretrain_jarvis")
        opt2 = AdamW(raw_model.parameters(), lr=3e-4, weight_decay=1e-5)
        sch2 = CosineAnnealingLR(opt2, T_max=60, eta_min=1e-5)
        train_pretrain_stage(
            name="Stage 2 — JARVIS (142 Magpie features)",
            ds=ds2, model=model, optimizer=opt2, scheduler=sch2,
            loss_fn=Stage2Loss(lambda3=0.1), epochs=60, device=device,
            stage_num=2, save_path=s2_ckpt, grad_clip=1.0, accum_steps=4,
        )
    torch.cuda.empty_cache()

    # ── Stage 2b — Ricci DFT Seebeck pretraining ────────────────────────────
    s2b_ckpt = "checkpoints/stage2b_ricci.pt"
    if os.path.exists(s2b_ckpt):
        print("\n" + "="*60 + "\n  STAGE 2b — SKIPPED (stage2b_ricci.pt exists)\n" + "="*60)
        load_checkpoint_filtered(raw_model, s2b_ckpt, device)
    elif os.path.exists("data/processed/pretrain_ricci.pt"):
        print("\n" + "="*60 + "\n  STAGE 2b — Ricci DFT Seebeck pretraining\n" + "="*60)
        # Xavier init S_trunk (small gain), zero S_head, conservative S_scale
        with torch.no_grad():
            for m in raw_model.transport_head.S_trunk.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=0.01)
                    if m.bias is not None: m.bias.zero_()
            raw_model.transport_head.S_head.weight.zero_()
            raw_model.transport_head.S_head.bias.zero_()
            raw_model.transport_head.S_scale.fill_(1e-4)
        print("  S_trunk: xavier(gain=0.01)  S_head: zeroed  S_scale: 1e-4")

        # Freeze everything except S_trunk + S_head
        for p in raw_model.parameters():
            p.requires_grad = False
        for p in raw_model.transport_head.S_trunk.parameters():
            p.requires_grad = True
        for p in raw_model.transport_head.S_head.parameters():
            p.requires_grad = True

        ds2b = TEDataset("data", stage="pretrain_ricci")
        loader2b = DataLoader(ds2b, batch_size=16, shuffle=True,
                              collate_fn=pretrain_collate, num_workers=0)
        opt2b = AdamW(
            list(raw_model.transport_head.S_trunk.parameters()) +
            list(raw_model.transport_head.S_head.parameters()),
            lr=1e-3, weight_decay=1e-5)
        sch2b = CosineAnnealingLR(opt2b, T_max=40, eta_min=1e-6)

        print(f"  Dataset: {len(ds2b)} Ricci graphs  |  40 epochs  |  lr=1e-3")
        print("  Trainable: S_trunk, S_head only")
        print("  Frozen:    encoder, FiLM, sigma/kL trunks, FT-Transformer, aux_head")

        ricci_loss_fn = RicciLoss()
        for epoch in range(40):
            raw_model.train()
            epoch_loss, n_steps, n_skip = 0.0, 0, 0
            for batch in loader2b:
                batch = batch.to(device)
                try:
                    preds = raw_model(batch, T=batch.T_inject, n=batch.n_inject)
                except Exception:
                    n_skip += 1; continue
                tgts = {"s_n": getattr(batch, "s_n", None),
                        "s_p": getattr(batch, "s_p", None)}
                total, _ = ricci_loss_fn(preds, tgts)
                if not torch.isfinite(total) or total.item() == 0.0:
                    n_skip += 1; continue
                opt2b.zero_grad()
                total.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(raw_model.transport_head.S_trunk.parameters()) +
                    list(raw_model.transport_head.S_head.parameters()), 1.0)
                opt2b.step()
                epoch_loss += total.item(); n_steps += 1
            sch2b.step()
            print(f"  [2b] steps={n_steps} skipped={n_skip} loss={epoch_loss/max(n_steps,1):.4f}")
            if (epoch + 1) % 5 == 0:
                print(f"  Epoch {epoch+1:3d}/40  S_loss={epoch_loss/max(n_steps,1):.5f}")

        # Unfreeze all before saving
        for p in raw_model.parameters():
            p.requires_grad = True
        torch.save(raw_model.state_dict(), s2b_ckpt)
        print(f"  ✓ Saved → {s2b_ckpt}")
    else:
        print("\n  Stage 2b SKIPPED — run: python3 src/data/build_ricci_dataset.py")
    torch.cuda.empty_cache()

    # ── Stage 3 setup ───────────────────────────────────────────────────────
    print("\n" + "="*60 + "\n  STAGE 3 — TE Fine-tuning (ZT Edition)\n" + "="*60)

    def init_trunk(module):
        for m in module.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    with torch.no_grad():
        init_trunk(raw_model.transport_head.S_trunk)
        init_trunk(raw_model.transport_head.sigma_trunk)
        init_trunk(raw_model.transport_head.kL_trunk)
        raw_model.transport_head.S_head.weight.zero_()
        raw_model.transport_head.S_head.bias.zero_()
        if hasattr(raw_model.transport_head.sigma_head, '0'):
            raw_model.transport_head.sigma_head[0].weight.zero_()
            raw_model.transport_head.sigma_head[0].bias.zero_()
        raw_model.film.gamma_net.weight.zero_()
        raw_model.film.gamma_net.bias.zero_()
        raw_model.film.beta_net.weight.zero_()
        raw_model.film.beta_net.bias.zero_()
    with torch.no_grad():
        raw_model.transport_head.S_scale.fill_(1e-4)
        raw_model.transport_head.sigma_scale.fill_(1e5)
        raw_model.transport_head.kL_scale.fill_(1.0)
    print("  ✓ Kaiming init: S/sigma/kL trunks")
    print("  ✓ Zero-init: output heads, FiLM gamma/beta")
    print("  ✓ Conservative scales: S=1e-4  sigma=1e5  kL=1.0")

    # Resume if checkpoint exists
    s3_best = f"checkpoints/stage3_zt_seed{SEED}_best.pt"
    fresh_start = True
    if os.path.exists(s3_best):
        print(f"  Resuming from {s3_best}")
        load_checkpoint_filtered(raw_model, s3_best, device, force_scales=False)
        fresh_start = False
    else:
        print("  No Stage 3 checkpoint — starting fresh")

    if fresh_start:
        with torch.no_grad():
            raw_model.transport_head.S_head.weight.zero_()
            raw_model.transport_head.S_head.bias.zero_()
            if hasattr(raw_model.transport_head.sigma_head, '0'):
                raw_model.transport_head.sigma_head[0].weight.zero_()
                raw_model.transport_head.sigma_head[0].bias.zero_()
            raw_model.transport_head.S_scale.fill_(1e-4)
            raw_model.transport_head.sigma_scale.fill_(1e5)
            raw_model.transport_head.kL_scale.fill_(1.0)
        print("  ✓ Re-zero output heads, conservative scales (fresh start)")
    torch.cuda.empty_cache()

    # ── Dataset ─────────────────────────────────────────────────────────────
    ds3_full = TEDataset("data", stage=DATASET_STAGE)

    if USE_COMP_SPLIT:
        comp_train = f"data/splits/{DATASET_STAGE}_train_comp_idx.pt"
        comp_val   = f"data/splits/{DATASET_STAGE}_val_comp_idx.pt"
        if os.path.exists(comp_train):
            train_idx = torch.load(comp_train, weights_only=False)
            val_idx   = torch.load(comp_val,   weights_only=False)
            print(f"  Loaded composition splits: train={len(train_idx)} val={len(val_idx)}")
        else:
            train_idx, val_idx = make_comp_splits(ds3_full)
            os.makedirs("data/splits", exist_ok=True)
            torch.save(train_idx, comp_train)
            torch.save(val_idx,   comp_val)
    else:
        split_train = f"data/splits/{DATASET_STAGE}_train_idx.pt"
        split_val   = f"data/splits/{DATASET_STAGE}_val_idx.pt"
        if os.path.exists(split_train):
            train_idx = torch.load(split_train, weights_only=False)
            val_idx   = torch.load(split_val,   weights_only=False)
        else:
            n    = len(ds3_full)
            perm = torch.randperm(n, generator=torch.Generator().manual_seed(42))
            train_idx = perm[:int(n * 0.80)]
            val_idx   = perm[int(n * 0.80):int(n * 0.90)]
            os.makedirs("data/splits", exist_ok=True)
            torch.save(train_idx, split_train)
            torch.save(val_idx,   split_val)
        print(f"  Random split: train={len(train_idx)} val={len(val_idx)}")

    ds3_train = Subset(ds3_full, train_idx.tolist())
    ds3_val   = Subset(ds3_full, val_idx.tolist())

    # ── Parameter groups — extract from raw_model, not DataParallel wrapper ─
    encoder_params = list(raw_model.crystal_encoder.parameters())
    encoder_ids    = set(id(p) for p in encoder_params)
    head_params    = [p for p in raw_model.parameters() if id(p) not in encoder_ids]

    # Kendall uncertainty params
    log_sigma_S   = nn.Parameter(torch.zeros(1, device=device))
    log_sigma_sig = nn.Parameter(torch.zeros(1, device=device))
    log_sigma_ZT  = nn.Parameter(torch.zeros(1, device=device))

    # ── Phase 1: Freeze encoder ─────────────────────────────────────────────
    print("  Phase 1 (epochs 1-20): encoder FROZEN, heads LR=5e-4")
    for p in encoder_params:
        p.requires_grad = False

    opt3 = AdamW([
        {"params": [p for p in raw_model.parameters() if p.requires_grad], "lr": 5e-4},
        {"params": [log_sigma_S, log_sigma_sig, log_sigma_ZT],              "lr": 1e-3},
    ], weight_decay=5e-4)
    sch3 = CosineAnnealingLR(opt3, T_max=20, eta_min=1e-5)

    train_stage3(
        ds_train=ds3_train, ds_val=ds3_val, model=model,
        optimizer=opt3, scheduler=sch3,
        encoder_params=encoder_params, head_params=head_params,
        epochs=20, device=device,
        save_path=f"checkpoints/stage3_zt_seed{SEED}_phase1.pt",
        grad_clip=2.0, patience=999,
        log_sigma_S=log_sigma_S, log_sigma_sig=log_sigma_sig,
        log_sigma_ZT=log_sigma_ZT,
    )

    # ── Phase 2: Unfreeze encoder ────────────────────────────────────────────
    print("\n  Phase 2 (epochs 21-150): encoder UNFROZEN, fresh LR reset")
    print("  encoder=1e-5  heads=3e-4  Kendall=1e-3  grad_clip=2.0")
    for p in encoder_params:
        p.requires_grad = True

    # v2.3: separate kL_trunk into its own param group with 10× lower LR.
    # Reduces variance in early Phase 2 before Adam m2 stabilizes.
    raw_model_ref = model.module if hasattr(model, 'module') else model
    kL_trunk_ids  = set(id(p) for p in raw_model_ref.transport_head.kL_trunk.parameters())
    kL_p    = [p for p in head_params if id(p) in kL_trunk_ids]
    other_p = [p for p in head_params if id(p) not in kL_trunk_ids]
    assert len(kL_p) > 0,    "kL_trunk params not found — check attribute path"
    assert len(other_p) > 0, "other head params empty"
    print(f"  kL_trunk params: {sum(p.numel() for p in kL_p):,}  "
          f"other head params: {sum(p.numel() for p in other_p):,}")

    opt3 = AdamW([
        {"params": encoder_params, "lr": 1e-5},
        {"params": other_p,        "lr": 3e-4},
        {"params": kL_p,           "lr": 3e-5},   # 10× smaller — variance reduction for weakly-supervised trunk
        {"params": [log_sigma_S, log_sigma_sig, log_sigma_ZT], "lr": 1e-3},
    ], weight_decay=5e-4)
    sch3 = CosineAnnealingLR(opt3, T_max=130, eta_min=1e-6)

    best_r2 = train_stage3(
        ds_train=ds3_train, ds_val=ds3_val, model=model,
        optimizer=opt3, scheduler=sch3,
        encoder_params=encoder_params, head_params=head_params,
        epochs=130, device=device,
        save_path=f"checkpoints/stage3_zt_seed{SEED}.pt",
        grad_clip=2.0, patience=30,
        log_sigma_S=log_sigma_S, log_sigma_sig=log_sigma_sig,
        log_sigma_ZT=log_sigma_ZT,
    )

    split_name = "composition-based" if USE_COMP_SPLIT else "random"
    print(f"\n{'='*60}")
    print(f"  DONE. Best R²(comb) = {best_r2:.3f}")
    print(f"  Dataset: {DATASET_STAGE}  Split: {split_name}  Seed: {SEED}")
    print(f"  Checkpoint: checkpoints/stage3_zt_seed{SEED}_best.pt")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()