"""
physics_heads.py  —  PI-HMGNN v2  ZT Edition
=============================================
Changes vs previous version:
  - hidden default: 128 → 256
  - TransportHead in_dim: 257 → 385
      h_film(256) + T_enc(64) + n_norm(1) + ft_out(64) = 385
  - Eg injected into ALL THREE trunks (S, sigma, kL), not just S
      All trunks: in_dim+1 = 386
  - FTTransformer is NO LONGER called inside TransportHead.forward()
      ft_out [total_T, 64] is now passed in as a pre-computed argument
      This eliminates running expensive attention on duplicate comp_feat
      at every temperature step. FTTransformer runs once per material
      in pi_hmgnn.py before repeat_interleave.
  - AuxiliaryHead first Linear: 128→256
"""

import torch
import torch.nn as nn


# ─── Feature Tokenizer Transformer ───────────────────────────────────────────

class FeatureTokenizer(nn.Module):
    def __init__(self, n_features: int = 142, d_token: int = 64):
        super().__init__()
        self.W   = nn.Parameter(torch.empty(n_features, d_token))
        self.b   = nn.Parameter(torch.zeros(n_features, d_token))
        self.cls = nn.Parameter(torch.empty(1, d_token))
        nn.init.normal_(self.W,   std=0.02)
        nn.init.normal_(self.cls, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        tokens = x.unsqueeze(-1) * self.W + self.b
        cls    = self.cls.expand(B, -1, -1)
        return torch.cat([cls, tokens], dim=1)


class FTTransformer(nn.Module):
    """
    Feature Tokenizer + Transformer for tabular Magpie features.
    Called ONCE per material (before repeat_interleave), not per T-step.

    Input:  comp_feat [B, 142]
    Output: CLS token [B, 64]
    """

    def __init__(self,
                 n_features: int = 142,
                 d_token:    int = 64,
                 n_heads:    int = 4,
                 n_layers:   int = 2,
                 dropout:    float = 0.0):
        super().__init__()

        self.tokenizer = FeatureTokenizer(n_features=n_features, d_token=d_token)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model         = d_token,
            nhead           = n_heads,
            dim_feedforward = d_token * 4,
            dropout         = dropout,
            activation      = 'gelu',
            batch_first     = True,
            norm_first      = True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.out_norm    = nn.LayerNorm(d_token)
        self.d_out       = d_token

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.tokenizer(x)
        tokens = self.transformer(tokens)
        return self.out_norm(tokens[:, 0, :])


# ─── Auxiliary Head ───────────────────────────────────────────────────────────

class AuxiliaryHead(nn.Module):
    """
    Predicts Eg, m*, dos_ef from crystal embedding h [B, hidden=256].
    Receives h directly (not h_film) — intrinsic properties don't need
    temperature conditioning.
    """

    def __init__(self, hidden: int = 256):    # ← was 128
        super().__init__()
        self.m_star_head = nn.Sequential(
            nn.Linear(hidden, 64), nn.SiLU(), nn.Linear(64, 1))
        self.dos_head = nn.Sequential(
            nn.Linear(hidden, 64), nn.SiLU(), nn.Linear(64, 1))
        self.eg_head = nn.Sequential(
            nn.Linear(hidden, 64), nn.SiLU(), nn.Linear(64, 1))
        self.mu_head = nn.Sequential(
            nn.Linear(hidden, 64), nn.SiLU(),
            nn.Linear(64, 1), nn.Softplus())

    def forward(self, h: torch.Tensor) -> dict:
        return {
            "m_star": self.m_star_head(h).squeeze(-1),
            "dos_ef": self.dos_head(h).squeeze(-1),
            "Eg":     self.eg_head(h).squeeze(-1),
            "mu":     self.mu_head(h).squeeze(-1),
        }


# ─── Transport Head ───────────────────────────────────────────────────────────

class TransportHead(nn.Module):
    """
    Late Fusion Transport Head.

    Input pipeline:
        h_film   [total_T, 256]  — FiLM-modulated crystal embedding
        T_enc    [total_T, 64]   — sinusoidal T encoding
        n_norm   [total_T, 1]    — log-normalised carrier concentration
        ft_out   [total_T, 64]   — FT-Transformer output (pre-computed per material)
        Eg_exp   [total_T]       — band gap (detached), injected into ALL trunks

    h_fused = cat([h_film(256), T_enc(64), n_norm(1), ft_out(64)]) = 385-dim
    All trunks receive cat([h_fused, Eg]) = 386-dim

    WHY Eg into all trunks (not just S):
        CraLiGNN (Wang et al., J. Appl. Phys. 2024) shows Eg improves
        prediction of all transport properties, not just Seebeck.
        Eg → σ via Jonker relationship (narrow gap → higher σ at given n).
        Eg → κ_L indirectly via electronic contribution.
    """

    def __init__(self,
                 hidden:      int = 256,     # ← was 128
                 comp_dim:    int = 142,
                 t_enc_dim:   int = 64,
                 ft_d_token:  int = 64):
        super().__init__()

        # FTTransformer lives here but is called from pi_hmgnn.py
        # before repeat_interleave for efficiency
        self.ft_transformer = FTTransformer(
            n_features = comp_dim,
            d_token    = ft_d_token,
            n_heads    = 4,
            n_layers   = 2,
            dropout    = 0.0,
        )

        # h_film(256) + T_enc(64) + n_norm(1) + ft_out(64) = 385
        in_dim = hidden + t_enc_dim + 1 + ft_d_token   # 385

        # All three trunks get Eg injected: in_dim + 1 = 386
        trunk_in = in_dim + 1   # 386

        # ── S trunk ──
        self.S_trunk = nn.Sequential(
            nn.Linear(trunk_in, 256), nn.SiLU(),
            nn.Linear(256, 64),       nn.SiLU(),
        )
        self.S_head = nn.Linear(64, 1)

        # ── sigma trunk ──
        self.sigma_trunk = nn.Sequential(
            nn.Linear(trunk_in, 256), nn.SiLU(),
            nn.Linear(256, 64),       nn.SiLU(),
        )
        self.sigma_head = nn.Sequential(
            nn.Linear(64, 1), nn.Softplus())

        # ── kL trunk ──
        self.kL_trunk = nn.Sequential(
            nn.Linear(trunk_in, 64), nn.SiLU(),
        )
        self.kL_head = nn.Sequential(
            nn.Linear(64, 1), nn.Softplus())

        # Output scales — conservative starting points
        self.register_buffer('S_scale',     torch.tensor(2e-2))
        self.register_buffer('sigma_scale', torch.tensor(1e7))
        self.register_buffer('kL_scale',    torch.tensor(10.0))

    def forward(self,
                h_film:    torch.Tensor,           # [total_T, 256]
                T_enc:     torch.Tensor,           # [total_T, 64]
                n_norm:    torch.Tensor,           # [total_T, 1]
                ft_out:    torch.Tensor,           # [total_T, 64] — pre-computed
                Eg_exp:    torch.Tensor = None,    # [total_T]
                ) -> dict:
        """
        Note: ft_out is now passed in pre-computed (run once per material
        in pi_hmgnn.py before repeat_interleave). This is a pure efficiency
        change — the computation is identical, just not repeated per T-step.
        """

        # Late fusion
        h_fused = torch.cat([
            h_film,   # [total_T, 256]
            T_enc,    # [total_T, 64]
            n_norm,   # [total_T, 1]
            ft_out,   # [total_T, 64]
        ], dim=-1)    # [total_T, 385]

        # Inject Eg into all trunks
        if Eg_exp is not None:
            eg = Eg_exp.unsqueeze(-1)   # [total_T, 1]
        else:
            eg = torch.zeros(h_fused.shape[0], 1, device=h_fused.device)

        h_all = torch.cat([h_fused, eg], dim=-1)   # [total_T, 386]

        return {
            "S":       self.S_head(self.S_trunk(h_all)).squeeze(-1)       * self.S_scale,
            "sigma":   self.sigma_head(self.sigma_trunk(h_all)).squeeze(-1) * self.sigma_scale,
            "kappa_L": self.kL_head(self.kL_trunk(h_all)).squeeze(-1)      * self.kL_scale,
        }