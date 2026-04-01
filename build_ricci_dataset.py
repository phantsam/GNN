#!/usr/bin/env python3
"""
build_ricci_dataset.py  —  PI-HMGNN v2 Stage 2b Dataset Builder
================================================================
Fixed column names from actual dataframe inspection:
  is_metal: 'Yes'/'No' strings (not booleans)
  S columns: 'S.p [µV/K]', 'S.n [µV/K]'  (unicode µ)
  formula:   'pretty_formula'

Run from ~/pi_hmgnn:
    python3 build_ricci_dataset.py
"""

import sys, os, torch, numpy as np, pandas as pd
sys.path.insert(0, ".")

_GRAPH_FN = None
for fn_name in ["structure_to_graph", "build_graph", "crystal_to_graph"]:
    try:
        mod = __import__("src.data.crystal_graph", fromlist=[fn_name])
        _GRAPH_FN = getattr(mod, fn_name)
        print(f"Using src.data.crystal_graph.{fn_name}")
        break
    except (ImportError, AttributeError):
        continue
if _GRAPH_FN is None:
    print("ERROR: Cannot import crystal graph builder")
    sys.exit(1)

_COMP_FN = None
for fn_name in ["get_composition_features", "get_magpie_features"]:
    try:
        mod = __import__("src.data.composition", fromlist=[fn_name])
        _COMP_FN = getattr(mod, fn_name)
        print(f"Using src.data.composition.{fn_name}")
        break
    except (ImportError, AttributeError):
        continue
if _COMP_FN is None:
    print("WARNING: composition module not found — using zero comp_feat")

S_PHYS_MAX = 800.0   # µV/K — physical filter
EG_MIN     = 0.1     # eV   — exclude near-metals


def main():
    tabular = "data/raw/ricci_boltztrap_mp_tabular.pkl"
    out     = "data/processed/pretrain_ricci.pt"

    if not os.path.exists(tabular):
        print(f"ERROR: {tabular} not found. Download with matminer first.")
        sys.exit(1)

    print(f"Loading {tabular}...")
    df = pd.read_pickle(tabular)
    print(f"  Raw: {df.shape}")

    # ── is_metal is a string 'Yes'/'No' — NOT boolean ──────────────
    n0 = len(df)
    df = df[df['is_metal'] == 'No'].copy()
    print(f"  After metal filter (is_metal=='No'): {len(df)}  (removed {n0-len(df)})")

    # ── Band gap filter ─────────────────────────────────────────────
    eg_col = 'ΔE [eV]'
    n1 = len(df)
    df[eg_col] = pd.to_numeric(df[eg_col], errors='coerce')
    df = df[df[eg_col] >= EG_MIN].copy()
    print(f"  After gap filter (ΔE >= {EG_MIN} eV): {len(df)}  (removed {n1-len(df)})")

    # ── S column names use unicode µ ────────────────────────────────
    s_n_col = 'S.n [µV/K]'
    s_p_col = 'S.p [µV/K]'
    df['_sn'] = pd.to_numeric(df[s_n_col], errors='coerce')
    df['_sp'] = pd.to_numeric(df[s_p_col], errors='coerce')

    # Physical S filter
    n2 = len(df)
    valid_sn = df['_sn'].abs() <= S_PHYS_MAX
    valid_sp = df['_sp'].abs() <= S_PHYS_MAX
    df = df[valid_sn | valid_sp].copy()
    print(f"  After S filter (|S| <= {S_PHYS_MAX} µV/K): {len(df)}  (removed {n2-len(df)})")
    print(f"  S.n range: {df['_sn'].min():.1f} to {df['_sn'].max():.1f} µV/K")
    print(f"  S.p range: {df['_sp'].min():.1f} to {df['_sp'].max():.1f} µV/K")

    graphs, failed, no_s = [], 0, 0

    for i, (_, row) in enumerate(df.iterrows()):
        if i % 2000 == 0:
            print(f"  [{i:6d}/{len(df)}] built={len(graphs)}  failed={failed}")

        struct = row.get('structure')
        if struct is None:
            failed += 1
            continue

        try:
            g = _GRAPH_FN(struct)
        except Exception as e:
            failed += 1
            continue

        # S values in V/K (convert from µV/K)
        sn = float(row['_sn']) if not np.isnan(float(row['_sn'])) else float('nan')
        sp = float(row['_sp']) if not np.isnan(float(row['_sp'])) else float('nan')
        if abs(sn) > S_PHYS_MAX: sn = float('nan')
        if abs(sp) > S_PHYS_MAX: sp = float('nan')
        if np.isnan(sn) and np.isnan(sp):
            no_s += 1

        g.s_n     = torch.tensor(sn * 1e-6, dtype=torch.float32)   # V/K
        g.s_p     = torch.tensor(sp * 1e-6, dtype=torch.float32)   # V/K
        g.formula = str(row.get('pretty_formula', ''))

        # 142-dim Magpie composition features
        if _COMP_FN and g.formula:
            try:
                g.comp_feat = torch.tensor(_COMP_FN(g.formula), dtype=torch.float32)
            except Exception:
                g.comp_feat = torch.zeros(142, dtype=torch.float32)
        else:
            g.comp_feat = torch.zeros(142, dtype=torch.float32)

        # Standard injection conditions (300K, 1e18 cm⁻³)
        g.T_inject = torch.tensor(300.0, dtype=torch.float32)
        g.n_inject = torch.tensor(1e18,  dtype=torch.float32)

        # Ensure angle attrs exist for ALIGNN collate
        if not hasattr(g, 'angle_index') or g.angle_index is None:
            g.angle_index = torch.zeros(2, 0, dtype=torch.long)
        if not hasattr(g, 'angle_attr') or g.angle_attr is None:
            g.angle_attr  = torch.zeros(0, 1, dtype=torch.float32)

        graphs.append(g)

    print(f"\nBuilt:   {len(graphs):,}")
    print(f"Failed:  {failed:,}  (bad structure)")
    print(f"No-S:    {no_s:,}   (both S.n and S.p NaN — still included)")

    if len(graphs) == 0:
        print("ERROR: Zero graphs built. Check the dataset.")
        sys.exit(1)

    os.makedirs("data/processed", exist_ok=True)
    torch.save(graphs, out)
    sz = os.path.getsize(out) / 1e6
    print(f"Saved -> {out}  ({sz:.1f} MB)")

    # Verification
    sample = graphs[0]
    print(f"\nSample graph:")
    print(f"  formula:  {sample.formula}")
    print(f"  s_n:      {sample.s_n.item()*1e6:.1f} µV/K")
    print(f"  s_p:      {sample.s_p.item()*1e6:.1f} µV/K")
    print(f"  comp_feat nonzero: {(sample.comp_feat != 0).sum().item()}/142")
    print(f"  x shape:  {sample.x.shape}")

    print("\nNext steps:")
    print("  1. Add 'pretrain_ricci': 'pretrain_ricci.pt' to src/data/dataset.py")
    print("  2. python3 train.py --seed 0")


if __name__ == "__main__":
    main()