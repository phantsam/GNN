# src/loss/physics_loss.py
#
# With separate trunks in physics_heads.py, sigma loss can no longer corrupt
# S learning through the shared trunk. So we can restore sigma_weight closer
# to 1.0 — both properties now train on equal footing.
#
# sigma_weight = 0.5:
#   S_loss   ≈ 0.010
#   sigma_loss × 0.5 ≈ 0.010-0.015   → balanced
#
# Huber loss on both S and log-sigma: caps outlier influence.
# Physical range mask on sigma: log10 ∈ [0, 8] (TE materials only).
# S normalization: /2e-3 (correct scale for Huber delta=1.5).

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import warnings

S_NORM        = 2e-3
KL_SCALE      = 5.0
SIGMA_LOG_MIN = 0.0
SIGMA_LOG_MAX = 8.0
HUBER_DELTA_S     = 1.5
HUBER_DELTA_SIGMA = 1.5


class PhysicsLoss(nn.Module):
    def __init__(
        self,
        lambda3   = 0.1,
        lambda4   = 0.0,
        lambda5   = 0.02,
        lambda6   = 0.05,
        lambda8   = 0.0,
        kL_weight = 0.0,
        lambda_ZT = 0.0,
        S_weight     = 1.0,
        sigma_weight = 0.5,   # can be equal now — trunks are separate
    ):
        super().__init__()
        self.l3      = lambda3
        self.l4      = lambda4
        self.l5      = lambda5
        self.l6      = lambda6
        self.l8      = lambda8
        self.kL_w    = kL_weight
        self.l_ZT    = lambda_ZT
        self.S_w     = S_weight
        self.sigma_w = sigma_weight

    def forward(self, preds, targets, data):
        losses = {}
        device = preds["S"].device

        # S — Huber with /2e-3 normalization
        S_pred = preds["S"]
        S_tgt  = targets["S"]
        mask_S = ~torch.isnan(S_tgt)
        if mask_S.any():
            losses["S"] = self.S_w * F.huber_loss(
                S_pred[mask_S] / S_NORM,
                S_tgt[mask_S]  / S_NORM,
                delta=HUBER_DELTA_S,
            )

        # sigma — Huber + TE range mask
        sig_pred  = preds["sigma"]
        sig_tgt   = targets["sigma"]
        mask_base = ~torch.isnan(sig_tgt) & (sig_tgt > 0) & (sig_pred > 0)
        if mask_base.any():
            log_t = torch.log10(sig_tgt[mask_base])
            in_te = (log_t >= SIGMA_LOG_MIN) & (log_t <= SIGMA_LOG_MAX)
            if in_te.any():
                log_p = torch.log10(sig_pred[mask_base][in_te].clamp(min=1e-10))
                losses["sigma"] = self.sigma_w * F.huber_loss(
                    log_p, log_t[in_te], delta=HUBER_DELTA_SIGMA
                )

        # kL (disabled — 100% NaN)
        if self.kL_w > 0.0:
            kL_pred = preds["kappa_L"]
            kL_tgt  = targets["kappa_L"].clamp(max=20.0)
            mask_kL = ~torch.isnan(kL_tgt)
            if mask_kL.any():
                losses["kL"] = self.kL_w * nn.MSELoss()(
                    kL_pred[mask_kL] / KL_SCALE, kL_tgt[mask_kL] / KL_SCALE)

        # lambda3 — auxiliary heads
        aux = torch.tensor(0.0, device=device)
        for key in ("m_star", "Eg"):
            t = targets.get(key)
            p = preds.get(key)
            if t is not None and p is not None:
                m = ~torch.isnan(t)
                if m.any():
                    aux = aux + nn.MSELoss()(p[m], t[m])
        losses["lambda3"] = self.l3 * aux

        # lambda4 (disabled)
        if self.l4 > 0.0:
            e    = 1.602e-19
            n    = targets.get("n", torch.ones_like(sig_pred))
            s_mu = (n * 1e6) * e * preds["mu"]
            ml4  = (s_mu > 0) & (sig_pred > 0)
            if ml4.any():
                losses["lambda4"] = self.l4 * nn.MSELoss()(
                    torch.log10(sig_pred[ml4]),
                    torch.log10(s_mu[ml4].detach()))

        # lambda5 — Mott sign
        if self.l5 > 0.0 and "dos_ef" in preds:
            losses["lambda5"] = self.l5 * torch.relu(
                -preds["S"] * preds["dos_ef"]).mean()

        # ZT auxiliary
        if self.l_ZT > 0.0 and "L" in preds:
            ZT_tgt = targets.get("ZT")
            if ZT_tgt is not None:
                mZT = ~torch.isnan(ZT_tgt) & (ZT_tgt > 0) & (ZT_tgt < 10)
                if mZT.any():
                    S_z    = preds["S"][mZT]
                    sig_z  = preds["sigma"][mZT].clamp(min=1.0)
                    T_z    = targets["T"][mZT]
                    kpe    = preds["L"][mZT] * sig_z * T_z
                    ZT_p   = (S_z**2 * sig_z * T_z) / kpe.clamp(min=1e-10)
                    losses["ZT_aux"] = self.l_ZT * F.huber_loss(
                        torch.log10(ZT_p.clamp(1e-6, 50.0)),
                        torch.log10(ZT_tgt[mZT]), delta=1.0)

        # lambda6 — dZT/dT
        if self.l6 > 0.0:
            v = self._dZT_loss(preds, data)
            if v.item() != 0.0:
                losses["lambda6"] = self.l6 * v

        # lambda8 (disabled)
        if self.l8 > 0.0:
            ke = targets.get("kappa_e_measured")
            if ke is not None:
                m8 = ~torch.isnan(ke)
                if m8.any():
                    L_tr = ke[m8] / (preds["sigma"][m8].detach() * targets["T"][m8] + 1e-10)
                    losses["lambda8"] = self.l8 * nn.MSELoss()(preds["L"][m8], L_tr)

        total = sum(losses.values())
        if not torch.isfinite(total):
            total = preds["S"].sum() * 0.0
        return total, losses

    def _dZT_loss(self, preds, data):
        loss  = torch.tensor(0.0, device=preds["S"].device)
        count = 0
        for i, num_T in enumerate(data.num_T):
            num_T = num_T.item()
            if num_T < 2:
                continue
            T_pts  = data.T_points[i][:num_T]
            ZT_pts = data.ZT_targets[i][:num_T]
            valid  = ~torch.isnan(ZT_pts)
            if valid.sum() < 2:
                continue
            T_pts = T_pts[valid]; ZT_pts = ZT_pts[valid]
            if ((T_pts[1:] - T_pts[:-1]) < 100).sum() == 0:
                continue
            T_np = T_pts.cpu().numpy(); ZT_np = ZT_pts.cpu().numpy()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", np.RankWarning)
                if len(T_np) >= 3:
                    c = np.polyfit(T_np, ZT_np, deg=2)
                    dZT_true = np.polyval(np.polyder(c), T_np)
                else:
                    g = (ZT_np[1]-ZT_np[0])/(T_np[1]-T_np[0]+1e-3)
                    dZT_true = np.array([g, g])
            dZT_t = torch.tensor(dZT_true, dtype=torch.float32, device=preds["S"].device)
            if f"dZT_dT_{i}" in preds:
                loss  += min(1.0, num_T/5.0) * nn.MSELoss()(preds[f"dZT_dT_{i}"], dZT_t)
                count += 1
        return loss / max(count, 1)