"""
hard_layers.py  —  PI-HMGNN v2  ZT Edition
===========================================
v2.3: Kim et al. PNAS 2015 S-conditioned Lorenz correction.
  L(S) = (1.5 + exp(-|S|/116)) × 1e-8 replaces fixed L0=2.44e-8.
  Zero new parameters. S.detach() prevents gradient to S_trunk.

v2.4 changes (this file):
  ZT_max:   20.0 → 4.0
    Reason: training filters ZT_target < 4.0 in te_collate.
    Allowing ZT_pred up to 20 creates phantom gradient signal toward
    physically impossible states during training. Consistent clamping
    eliminates this. World record experimental ZT = 3.5 (SnSe, 2014).

  kappa_min: 1e-4 → 0.1
    Reason: 1e-4 W/mK is 1500× below the lowest measured κ_L in any
    thermoelectric (~0.15 W/mK for glass-ceramic TEs, ~0.23 for SnSe).
    Allowing κ_total → 0 collapses the ZT denominator and creates
    unstable, inflated ZT predictions that destabilize kL_trunk training.
    0.1 W/mK is the physically defensible lower bound for polycrystalline
    TE materials. Verified: even SnSe world-record needs κ_L ≈ 0.115 W/mK
    to hit ZT=3.5 at 923K, well above 0.1.

    Gradient implication: when κ_total hits the 0.1 clamp, gradient to
    kL_trunk is zero — correct behavior, prevents reward for unphysical
    κ_L < 0.1 predictions.

No checkpoint rebuild required: HardPhysicsLayer has no state_dict params.
"""

import torch
import torch.nn as nn


class HardPhysicsLayer(nn.Module):
    """
    Differentiable physics layer. No learnable parameters.

    ZT = S²σT / (κ_L + L(S)σT)  — Kim et al. PNAS 2015 Lorenz correction

    Physical bounds (v2.4):
      kappa_min = 1e-4 W/mK — soft numerical floor (reverted; 0.1 cut high-ZT regime)
      ZT_max    = 4.0       — consistent with training filter (ZT_target < 4.0)
    """

    def __init__(self):
        super().__init__()
        # Sommerfeld Lorenz number — kept as buffer for reference / power-factor-only use
        # Not used in ZT computation (Kim correction is used instead)
        self.register_buffer('L0', torch.tensor(2.44e-8))
        self._kappa_min = 1e-4    # reverted: 0.1 cut off valid ultra-low-κ_L materials
        self._ZT_max    = 4.0     # v2.4: lowered from 20.0 (matches training filter)

    def forward(self,
                S:       torch.Tensor,
                sigma:   torch.Tensor,
                kappa_L: torch.Tensor,
                T:       torch.Tensor,
                n:       torch.Tensor,
                Eg:      torch.Tensor,
                Th:      torch.Tensor = None,
                Tc:      torch.Tensor = None) -> dict:

        # Kim et al. PNAS 2015: S-conditioned Lorenz correction.
        # L(S) = (1.5 + exp(-|S|/116)) × 1e-8  with |S| in µV/K
        # Valid range: metals (|S|→0, L→2.5e-8 ≈ L0) to
        #              non-degenerate (|S|>300 µV/K, L→1.5e-8)
        # S.detach(): zero gradient from L computation to S_trunk.
        S_uV = S.detach().abs() * 1.0e6                     # V/K → µV/K  [total_T]
        L    = (1.5 + torch.exp(-S_uV / 116.0)) * 1.0e-8   # W·Ω/K²       [total_T]

        kappa_e      = L * sigma * T.float()
        kappa_total  = (kappa_L + kappa_e).clamp(min=self._kappa_min)
        power_factor = S ** 2 * sigma
        ZT           = (power_factor * T.float() / kappa_total).clamp(max=self._ZT_max)

        eta = None
        if Th is not None and Tc is not None:
            ZT_mean   = ZT.mean()
            sqrt_term = (1.0 + ZT_mean).sqrt()
            Th_f = Th.float()
            Tc_f = Tc.float()
            eta  = ((Th_f - Tc_f) / Th_f) * (sqrt_term - 1.0) / (sqrt_term + Tc_f / Th_f)

        out = {
            "kappa_e":      kappa_e,
            "kappa_total":  kappa_total,
            "power_factor": power_factor,
            "ZT":           ZT,
        }
        if eta is not None:
            out["eta"] = eta

        return out