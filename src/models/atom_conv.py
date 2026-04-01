"""
atom_conv.py  —  PI-HMGNN v2
==============================
Changes vs v1
-------------
1. EdgeGatedConvPyG  — replaces old AtomConv
     Port of ALIGNN's EdgeGatedGraphConv to PyG scatter primitives.
     Updates BOTH node AND edge features each layer.

2. ALIGNNConvPyG  — NEW
     One ALIGNN layer = two EdgeGatedConvPyG calls:
       Call A: line graph  (bonds=nodes, angles=edges) → updates bond features
       Call B: atom graph  (atoms=nodes, bonds=edges)  → updates atom features

3. CrystalEncoder  — updated
     4 ALIGNN layers  +  4 plain GCN layers
     LayerNorm throughout (more stable than BatchNorm for fine-tuning)
     comp_feat fused INSIDE encoder after pooling (removed from FiLM loop)

Interface to pi_hmgnn.py: UNCHANGED
    h = encoder(data)  →  FloatTensor [B, hidden]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter
from torch_geometric.nn import global_mean_pool


class EdgeGatedConvPyG(nn.Module):

    def __init__(self, node_dim: int, edge_dim: int, residual: bool = True):
        super().__init__()
        self.residual = residual

        self.W_src_gate  = nn.Linear(node_dim, edge_dim, bias=False)
        self.W_dst_gate  = nn.Linear(node_dim, edge_dim, bias=False)
        self.W_edge_gate = nn.Linear(edge_dim, edge_dim)

        self.W_src_upd = nn.Linear(node_dim, node_dim, bias=False)
        self.W_msg     = nn.Linear(node_dim, node_dim, bias=False)

        self.norm_nodes = nn.LayerNorm(node_dim)
        self.norm_edges = nn.LayerNorm(edge_dim)

    def forward(self, x, edge_index, edge_attr, num_nodes):
        src_idx = edge_index[0]
        dst_idx = edge_index[1]

        m = (self.W_src_gate(x)[src_idx]
           + self.W_dst_gate(x)[dst_idx]
           + self.W_edge_gate(edge_attr))

        sigma = torch.sigmoid(m)

        numer = scatter(sigma * self.W_msg(x)[src_idx],
                        dst_idx, dim=0, dim_size=num_nodes, reduce='sum')
        denom = scatter(sigma,
                        dst_idx, dim=0, dim_size=num_nodes, reduce='sum')
        h_agg = numer / (denom + 1e-6)

        x_new = F.silu(self.norm_nodes(self.W_src_upd(x) + h_agg))
        e_new = F.silu(self.norm_edges(m))

        if self.residual:
            x_new = x        + x_new
            e_new = edge_attr + e_new

        return x_new, e_new


class ALIGNNConvPyG(nn.Module):

    def __init__(self, hidden: int):
        super().__init__()
        self.atom_conv = EdgeGatedConvPyG(node_dim=hidden, edge_dim=hidden, residual=True)
        self.line_conv = EdgeGatedConvPyG(node_dim=hidden, edge_dim=hidden, residual=True)

    def forward(self, x_atom, x_bond, x_angle, edge_index, angle_index, num_atoms, num_bonds):
        x_atom_new, m = self.atom_conv(x_atom, edge_index, x_bond, num_atoms)
        x_bond_new, x_angle_new = self.line_conv(m, angle_index, x_angle, num_bonds)
        return x_atom_new, x_bond_new, x_angle_new


class _EmbedBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )
    def forward(self, x):
        return self.net(x)


class CrystalEncoder(nn.Module):

    def __init__(self,
                 atom_in:       int = 9,
                 bond_in:       int = 64,
                 angle_in:      int = 1,
                 hidden:        int = 128,
                 num_layers:    int = 4,
                 alignn_layers: int = 4,
                 comp_feat_dim: int = 8):
        super().__init__()

        self.n_alignn = alignn_layers
        self.n_gcn    = num_layers

        self.atom_embed  = _EmbedBlock(atom_in,  hidden)
        self.bond_embed  = _EmbedBlock(bond_in,  hidden)
        self.angle_embed = _EmbedBlock(angle_in, hidden)

        self.alignn_convs = nn.ModuleList([
            ALIGNNConvPyG(hidden) for _ in range(alignn_layers)
        ])

        self.gcn_convs = nn.ModuleList([
            EdgeGatedConvPyG(hidden, hidden) for _ in range(num_layers)
        ])

        self.global_pool = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )

        self.comp_embed = _EmbedBlock(comp_feat_dim, hidden)
        self.combine    = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )

    def forward(self, data):
        x_atom  = self.atom_embed(data.x)
        x_bond  = self.bond_embed(data.edge_attr)
        x_angle = self.angle_embed(data.angle_attr)

        edge_index  = data.edge_index
        angle_index = data.angle_index
        num_atoms   = x_atom.shape[0]
        num_bonds   = x_bond.shape[0]

        for conv in self.alignn_convs:
            x_atom, x_bond, x_angle = conv(
                x_atom, x_bond, x_angle,
                edge_index, angle_index,
                num_atoms, num_bonds,
            )

        for conv in self.gcn_convs:
            x_atom, x_bond = conv(x_atom, edge_index, x_bond, num_atoms)

        h = global_mean_pool(x_atom, data.batch)
        h = self.global_pool(h)

        comp = data.comp_feat.view(h.shape[0], -1)
        comp_h = self.comp_embed(comp)
        h = self.combine(torch.cat([h, comp_h], dim=-1))

        return h