"""
pi_hmgnn.py  —  PI-HMGNN v2  ZT Edition
=========================================
Changes vs previous version:
  - hidden default: 128 → 256
  - FTTransformer runs ONCE per material on comp_feat [B, 142]
    BEFORE repeat_interleave → output expanded via repeat_interleave
    Eliminates running 143-token attention ~6× per material per batch
  - AuxiliaryHead receives h directly (not h_film_aux)
    Eg, m*, dos_ef are intrinsic — no temperature conditioning needed
    Removes unnecessary FiLM call for aux head
  - Eg injected into all three transport trunks via TransportHead
  - transport_in: 257 → 385  (h_film:256 + T_enc:64 + n_norm:1 + ft_out:64)
"""

import math
import torch
import torch.nn as nn

from .atom_conv      import CrystalEncoder
from .film           import FiLMConditioner
from .physics_heads  import AuxiliaryHead, TransportHead
from .hard_layers    import HardPhysicsLayer


class PI_HMGNN(nn.Module):

    def __init__(self,
                 hidden:          int   = 256,     # ← was 128
                 num_conv_layers: int   = 4,
                 alignn_layers:   int   = 4,
                 atom_in:         int   = 9,
                 comp_feat_dim:   int   = 142,
                 t_enc_dim:       int   = 64,
                 ft_d_token:      int   = 64):
        super().__init__()

        self.crystal_encoder = CrystalEncoder(
            atom_in       = atom_in,
            bond_in       = 64,
            angle_in      = 1,
            hidden        = hidden,
            num_layers    = num_conv_layers,
            alignn_layers = alignn_layers,
            comp_feat_dim = comp_feat_dim,
        )

        self.film = FiLMConditioner(
            hidden    = hidden,
            comp_dim  = comp_feat_dim,
            t_enc_dim = t_enc_dim,
        )

        # Aux head receives h directly — no FiLM needed for intrinsic properties
        self.aux_head = AuxiliaryHead(hidden)

        self.transport_head = TransportHead(
            hidden     = hidden,
            comp_dim   = comp_feat_dim,
            t_enc_dim  = t_enc_dim,
            ft_d_token = ft_d_token,
        )

        self.hard_physics = HardPhysicsLayer()

        self._comp_feat_dim = comp_feat_dim
        self._t_enc_dim     = t_enc_dim

        # h_film(256) + T_enc(64) + n_norm(1) + ft_out(64) = 385
        transport_in = hidden + t_enc_dim + 1 + ft_d_token

        print("\n" + "="*60)
        print("  PI-HMGNN v2  (hidden=256 + FT-once + Eg-all-trunks)")
        print("="*60)
        print(f"  hidden          = {hidden}  (was 128)")
        print(f"  atom_in         = {atom_in}")
        print(f"  alignn_layers   = {alignn_layers}")
        print(f"  gcn_layers      = {num_conv_layers}")
        print(f"  comp_feat_dim   = {comp_feat_dim}")
        print(f"  t_enc_dim       = {t_enc_dim}")
        print(f"  ft_d_token      = {ft_d_token}")
        print(f"  transport_in    = {transport_in}  (was 257, +Eg → 386 per trunk)")
        print(f"  S_scale         = {self.transport_head.S_scale.item():.2e}")
        print(f"  sigma_scale     = {self.transport_head.sigma_scale.item():.2e}")
        print("="*60 + "\n")

    def _T_enc_and_n_norm(self, T: torch.Tensor, n: torch.Tensor,
                          device: torch.device):
        T_enc  = self.film.t_enc(T.to(device))
        n_norm = ((torch.log10(n.float().clamp(min=1e10)) - 18.0) / 3.0
                  ).unsqueeze(-1).to(device)
        return T_enc, n_norm

    def forward(self,
                data,
                T:  torch.Tensor,
                n:  torch.Tensor,
                Th: torch.Tensor = None,
                Tc: torch.Tensor = None) -> dict:

        # ── 1. Crystal embedding — runs ONCE per material ───────────────
        h = self.crystal_encoder(data)          # [B, 256]
        if not torch.isfinite(h).all():
            h = torch.where(torch.isfinite(h), h, torch.zeros_like(h))

        B         = h.shape[0]
        comp_feat = data.comp_feat.view(B, -1)  # [B, 142]
        device    = h.device

        # ── 2. Auxiliary head — receives h directly, no FiLM ───────────
        # Eg, m*, dos_ef are intrinsic properties that don't depend on T
        aux = self.aux_head(h)                  # Eg [B], etc.
        Eg  = aux["Eg"]                          # [B]

        # ── 3. FT-Transformer — runs ONCE per material ─────────────────
        # Key fix: run on comp_feat [B, 142] BEFORE repeat_interleave
        # Then expand ft_out via repeat_interleave — no recomputation
        ft_out_per_mat = self.transport_head.ft_transformer(comp_feat)  # [B, 64]

        has_repeats = hasattr(data, 'repeats') and data.repeats is not None

        if has_repeats:
            repeats = data.repeats.to(device)   # [B]

            # ── 4. Expand all per-material tensors to total_T ──────────
            h_exp      = torch.repeat_interleave(h,              repeats, dim=0)  # [total_T, 256]
            comp_exp   = torch.repeat_interleave(comp_feat,      repeats, dim=0)  # [total_T, 142]
            Eg_exp     = torch.repeat_interleave(Eg,             repeats, dim=0)  # [total_T]
            ft_out_exp = torch.repeat_interleave(ft_out_per_mat, repeats, dim=0)  # [total_T, 64]

            T_exp = T.to(device)
            n_exp = n.to(device)

            # ── 5. FiLM with real T ────────────────────────────────────
            h_film = self.film(h_exp, T_exp, n_exp, comp_exp)  # [total_T, 256]

            # ── 6. T_enc and n_norm for transport head ─────────────────
            T_enc_exp, n_norm_exp = self._T_enc_and_n_norm(T_exp, n_exp, device)

            # ── 7. Transport head ──────────────────────────────────────
            Eg_safe = Eg_exp.detach().clamp(-1.0, 12.0)
            transport = self.transport_head(
                h_film  = h_film,
                T_enc   = T_enc_exp,
                n_norm  = n_norm_exp,
                ft_out  = ft_out_exp,    # pre-computed, just expanded
                Eg_exp  = Eg_safe,
            )

            S       = transport["S"]
            sigma   = transport["sigma"]
            kappa_L = transport["kappa_L"]

            physics = self.hard_physics(S, sigma, kappa_L, T_exp, n_exp,
                                        Eg_exp, Th, Tc)

        else:
            # ── Pretrain path (no repeats) ─────────────────────────────
            T_dev = T.to(device)
            n_dev = n.to(device)

            h_film = self.film(h, T_dev, n_dev, comp_feat)

            T_enc, n_norm = self._T_enc_and_n_norm(T_dev, n_dev, device)

            Eg_safe = Eg.detach().clamp(-1.0, 12.0)
            transport = self.transport_head(
                h_film  = h_film,
                T_enc   = T_enc,
                n_norm  = n_norm,
                ft_out  = ft_out_per_mat,   # [B, 64] directly
                Eg_exp  = Eg_safe,
            )

            S       = transport["S"]
            sigma   = transport["sigma"]
            kappa_L = transport["kappa_L"]

            physics = self.hard_physics(S, sigma, kappa_L, T_dev, n_dev,
                                        Eg, Th, Tc)

        return {**aux, **transport, **physics}


def load_checkpoint_filtered(model: PI_HMGNN,
                              path: str,
                              device: torch.device,
                              force_scales: bool = False,   # ← default changed to False
                              verbose: bool = True) -> dict:
    """
    Load checkpoint, skip shape mismatches silently.

    force_scales default changed to False:
      - True only when you explicitly want to reset scales (fresh start)
      - False for normal loading — trusts the saved scales
    """
    ckpt  = torch.load(path, map_location=device, weights_only=False)
    state = model.state_dict()

    loaded, skipped_shape, skipped_missing = [], [], []

    filtered = {}
    for k, v in ckpt.items():
        if k not in state:
            skipped_missing.append(k)
        elif state[k].shape != v.shape:
            skipped_shape.append((k, state[k].shape, v.shape))
        else:
            filtered[k] = v
            loaded.append(k)

    model.load_state_dict(filtered, strict=False)

    if force_scales:
        model.transport_head.S_scale.fill_(2e-2)
        model.transport_head.sigma_scale.fill_(1e7)
        model.transport_head.kL_scale.fill_(10.0)

    if verbose:
        print(f"\n[load_checkpoint_filtered] {path}")
        print(f"  loaded          : {len(loaded)}")
        print(f"  skipped (shape) : {len(skipped_shape)}")
        print(f"  skipped (new)   : {len(skipped_missing)}")
        for k, sm, sc in skipped_shape[:8]:
            print(f"    shape mismatch  {k}: model={sm} ckpt={sc}")
        print(f"  S_scale         : {model.transport_head.S_scale.item():.2e}")
        print(f"  sigma_scale     : {model.transport_head.sigma_scale.item():.2e}")
        print()

    return {"loaded": loaded, "skipped_shape": skipped_shape,
            "skipped_missing": skipped_missing}