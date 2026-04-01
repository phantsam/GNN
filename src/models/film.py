"""
film.py  —  PI-HMGNN v2  ZT Edition
=====================================
Changes vs previous version:
  - hidden default: 128 → 256
  - gamma_net and beta_net: Linear(64, 256) (was Linear(64, 128))
  - SinusoidalTEncoding, FiLMConditioner conditioning path: unchanged
"""

import math
import torch
import torch.nn as nn


class SinusoidalTEncoding(nn.Module):
    """
    Projects scalar temperature T into a 64-dimensional sinusoidal vector.

    Input:  T [B] in Kelvin
    Output: T_enc [B, dim]
    """

    def __init__(self, dim: int = 64):
        super().__init__()
        assert dim % 2 == 0
        half = dim // 2
        freqs = torch.exp(
            -torch.arange(half, dtype=torch.float32)
            * math.log(10000.0) / (half - 1)
        )
        self.register_buffer('freqs', freqs)
        self.dim = dim

    def forward(self, T: torch.Tensor) -> torch.Tensor:
        T = T.float().view(-1)
        T_norm = (torch.log(T.clamp(min=1.0)) - math.log(200.0)) / math.log(7.0)
        args   = T_norm.unsqueeze(-1) * self.freqs
        return torch.cat([args.sin(), args.cos()], dim=-1)


class FiLMConditioner(nn.Module):
    """
    FiLM conditioning with sinusoidal T encoding:
        h' = gamma(c) * h + beta(c)

    cond_dim = T_enc(64) + n_norm(1) + comp_feat(142) = 207

    Parameters
    ----------
    hidden   : int  — crystal embedding dim (256)
    comp_dim : int  — composition feature dim (142)
    t_enc_dim: int  — sinusoidal T encoding dim (64)
    """

    def __init__(self,
                 hidden:    int = 256,     # ← changed from 128
                 comp_dim:  int = 142,
                 t_enc_dim: int = 64):
        super().__init__()

        self.t_enc = SinusoidalTEncoding(dim=t_enc_dim)

        cond_dim = t_enc_dim + 1 + comp_dim   # 207 — unchanged

        self.cond_net = nn.Sequential(
            nn.Linear(cond_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
        )

        # These now output hidden=256 (was 128)
        self.gamma_net = nn.Linear(64, hidden)   # Linear(64, 256)
        self.beta_net  = nn.Linear(64, hidden)   # Linear(64, 256)

    def forward(self,
                h: torch.Tensor,          # [B, hidden=256]
                T: torch.Tensor,          # [B]
                n: torch.Tensor,          # [B]
                comp_feat: torch.Tensor,  # [B, 142]
                ) -> torch.Tensor:

        T_enc = self.t_enc(T)

        n_norm = ((torch.log10(n.float().clamp(min=1e10)) - 18.0) / 3.0
                  ).unsqueeze(-1)

        cond_input = torch.cat([T_enc, n_norm, comp_feat], dim=-1)   # [B, 207]
        cond_h = self.cond_net(cond_input)                            # [B, 64]

        gamma = 1.0 + self.gamma_net(cond_h)   # [B, 256]
        beta  = self.beta_net(cond_h)           # [B, 256]

        return gamma * h + beta