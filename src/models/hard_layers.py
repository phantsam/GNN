"""
hard_layers.py  —  PI-HMGNN v2  ZT Edition
===========================================
No changes vs previous version.

Note on LorenzMLP: we deliberately keep fixed L0=2.44e-8 rather than
adding a learned Lorenz MLP. The MLP approach requires Eg as input, but
Eg from the aux head is unreliable during early training. Feeding noisy
Eg into L would corrupt kappa_e → kappa_total → ZT every batch.
A learned L only makes sense after Eg prediction stabilizes (~epoch 30+),
which would require staged unfreezing. Not worth the complexity now.
"""

import torch
import torch.nn as nn


class HardPhysicsLayer(nn.Module):
    """
    Differentiable physics layer. No learnable parameters.

    ZT = S²σT / (κ_L + L₀σT)
    """

    def __init__(self):
        super().__init__()
        # Sommerfeld Lorenz number — exact physical constant
        self.register_buffer('L0', torch.tensor(2.44e-8))
        self._kappa_min = 1e-4
        self._ZT_max    = 20.0

    def forward(self,
                S:       torch.Tensor,
                sigma:   torch.Tensor,
                kappa_L: torch.Tensor,
                T:       torch.Tensor,
                n:       torch.Tensor,
                Eg:      torch.Tensor,
                Th:      torch.Tensor = None,
                Tc:      torch.Tensor = None) -> dict:

        kappa_e     = self.L0 * sigma * T.float()
        kappa_total = (kappa_L + kappa_e).clamp(min=self._kappa_min)
        power_factor = S ** 2 * sigma
        ZT = (power_factor * T.float() / kappa_total).clamp(max=self._ZT_max)

        eta = None
        if Th is not None and Tc is not None:
            ZT_mean   = ZT.mean()
            sqrt_term = (1.0 + ZT_mean).sqrt()
            Th_f = Th.float()
            Tc_f = Tc.float()
            eta = ((Th_f - Tc_f) / Th_f) * (sqrt_term - 1.0) / (sqrt_term + Tc_f / Th_f)

        out = {
            "kappa_e":      kappa_e,
            "kappa_total":  kappa_total,
            "power_factor": power_factor,
            "ZT":           ZT,
        }
        if eta is not None:
            out["eta"] = eta

        return out