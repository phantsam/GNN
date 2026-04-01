#!/usr/bin/env python3
"""
convert_starrydata2.py

Converts StarryData2 interpolated CSV into a format compatible with
build_te_dataset.py, then merges with your existing TE dataset.

Usage:
    python convert_starrydata2.py \
        --starry  "C:/Users/Rakshit Joshi/Downloads/20220801/20220801_interpolated_data.csv" \
        --existing data/raw/thermoelectric_dataset_clean.csv \
        --out      data/raw/thermoelectric_merged.csv
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--starry",   required=True,
                   help="Path to 20220801_interpolated_data.csv")
    p.add_argument("--existing", default="data/raw/thermoelectric_dataset_clean.csv",
                   help="Your current TE CSV")
    p.add_argument("--out",      default="data/raw/thermoelectric_merged.csv")
    p.add_argument("--min_T_points", type=int, default=3,
                   help="Minimum T points per material to keep")
    return p.parse_args()


def load_starry(path):
    print(f"[StarryData2] Loading {path} ...")
    df = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip", low_memory=False)
    print(f"[StarryData2] Raw: {len(df)} rows, {df['composition'].nunique()} unique compositions")
    return df


def clean_starry(df):
    # ── Rename to pipeline column names ──────────────────────────────────────
    df = df.rename(columns={
        "composition":              "formula",
        "Temperature":              "T",
        "Seebeck coefficient":      "S_VK",       # already V/K
        "Thermal conductivity":     "kappa_WmK",
        "Lattice thermal conductivity": "kL_WmK", # prefer this over total kappa
        "Electrical resistivity":   "rho_Ohmm",   # Ω·m — will invert to S/m
        "Electrical conductivity":  "sigma_Sm",   # S/m directly if present
        "ZT":                       "ZT",
    })

    # ── Keep only relevant columns ────────────────────────────────────────────
    keep = [c for c in ["formula","T","S_VK","kappa_WmK","kL_WmK",
                        "rho_Ohmm","sigma_Sm","ZT"] if c in df.columns]
    df = df[keep].copy()

    # ── Basic type coercion ───────────────────────────────────────────────────
    for col in keep:
        if col not in ["formula"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # ── Drop rows with no formula or T ───────────────────────────────────────
    df = df.dropna(subset=["formula", "T"])
    df = df[(df["T"] >= 100) & (df["T"] <= 1500)]

    # ── Build sigma_Scm (S/cm) for pipeline compatibility ────────────────────
    # Pipeline build_te_dataset.py expects S/cm (sigma_Scm)
    # Priority: direct sigma_Sm > inverted rho
    df["sigma_Scm"] = np.nan

    if "sigma_Sm" in df.columns:
        mask = df["sigma_Sm"].notna() & (df["sigma_Sm"] > 0)
        df.loc[mask, "sigma_Scm"] = df.loc[mask, "sigma_Sm"] / 100.0  # S/m → S/cm

    if "rho_Ohmm" in df.columns:
        # Fill remaining from resistivity inversion
        mask_rho = df["rho_Ohmm"].notna() & (df["rho_Ohmm"] > 0) & df["sigma_Scm"].isna()
        # rho in Ω·m → sigma in S/m → S/cm
        df.loc[mask_rho, "sigma_Scm"] = 1.0 / (df.loc[mask_rho, "rho_Ohmm"] * 100.0)

    # ── Seebeck: already V/K, convert to μV/K for pipeline ───────────────────
    # build_te_dataset.py expects μV/K in column S_uVK
    if "S_VK" in df.columns:
        df["S_uVK"] = df["S_VK"] * 1e6   # V/K → μV/K

    # ── Thermal conductivity: prefer kL, fall back to total kappa ─────────────
    df["kappa_out"] = np.nan
    if "kL_WmK" in df.columns:
        mask_kL = df["kL_WmK"].notna() & (df["kL_WmK"] > 0) & (df["kL_WmK"] < 100)
        df.loc[mask_kL, "kappa_out"] = df.loc[mask_kL, "kL_WmK"]
    if "kappa_WmK" in df.columns:
        mask_k = df["kappa_WmK"].notna() & (df["kappa_WmK"] > 0) & \
                 (df["kappa_WmK"] < 100) & df["kappa_out"].isna()
        df.loc[mask_k, "kappa_out"] = df.loc[mask_k, "kappa_WmK"]

    df = df.rename(columns={"kappa_out": "kappa_WmK_clean"})

    # ── Physical filters ──────────────────────────────────────────────────────
    if "S_uVK" in df.columns:
        df = df[df["S_uVK"].isna() | (df["S_uVK"].abs() < 5000)]
    if "sigma_Scm" in df.columns:
        df = df[df["sigma_Scm"].isna() | (df["sigma_Scm"] > 0)]
    if "ZT" in df.columns:
        df = df[df["ZT"].isna() | ((df["ZT"] >= 0) & (df["ZT"] < 10))]

    # ── Drop rows with no property data at all ────────────────────────────────
    prop_cols = [c for c in ["S_uVK","sigma_Scm","kappa_WmK_clean","ZT"] if c in df.columns]
    df = df.dropna(subset=prop_cols, how="all")

    # ── Require minimum T points per material ────────────────────────────────
    t_counts = df.groupby("formula")["T"].nunique()
    valid_formulae = t_counts[t_counts >= 3].index
    df = df[df["formula"].isin(valid_formulae)]

    # ── Final output columns matching pipeline expectations ───────────────────
    out_cols = {"formula": "formula", "T": "T"}
    if "S_uVK" in df.columns:
        out_cols["S_uVK"] = "S_uVK"
    if "sigma_Scm" in df.columns:
        out_cols["sigma_Scm"] = "sigma_Scm"
    if "kappa_WmK_clean" in df.columns:
        out_cols["kappa_WmK_clean"] = "kappa_WmK"
    if "ZT" in df.columns:
        out_cols["ZT"] = "ZT"

    df = df[list(out_cols.keys())].rename(columns=out_cols)
    df["source"] = "StarryData2"

    print(f"[StarryData2] After cleaning: {len(df)} rows")
    print(f"[StarryData2] Unique formulae: {df['formula'].nunique()}")

    # ── Coverage report ───────────────────────────────────────────────────────
    for col in ["S_uVK","sigma_Scm","kappa_WmK","ZT"]:
        if col in df.columns:
            n = df[col].notna().sum()
            print(f"  {col:15s}: {n:6d} non-null ({100*n/len(df):.1f}%)")

    return df


def main():
    args = parse_args()

    # Load and clean StarryData2
    df_starry_raw = load_starry(args.starry)
    df_starry = clean_starry(df_starry_raw)

    frames = [df_starry]

    # Load existing dataset
    if os.path.exists(args.existing):
        df_exist = pd.read_csv(args.existing, encoding="utf-8", on_bad_lines="skip")
        df_exist["source"] = "original"
        frames.insert(0, df_exist)   # original first → wins dedup
        print(f"\n[Existing] {len(df_exist)} rows, "
              f"{df_exist['formula'].nunique() if 'formula' in df_exist.columns else '?'} formulae")
    else:
        print(f"[Existing] Not found: {args.existing} — output will be StarryData2 only")

    # Merge
    df_merged = pd.concat(frames, ignore_index=True, sort=False)
    print(f"\n[Merge] Total before dedup: {len(df_merged)}")

    if "formula" in df_merged.columns and "T" in df_merged.columns:
        before = len(df_merged)
        df_merged = df_merged.drop_duplicates(subset=["formula","T"], keep="first")
        print(f"[Merge] After dedup: {len(df_merged)} "
              f"({before-len(df_merged)} duplicates removed)")

    # Summary
    print(f"\n{'─'*50}")
    print(f"FINAL MERGED DATASET")
    print(f"{'─'*50}")
    print(f"Total rows     : {len(df_merged)}")
    if "formula" in df_merged.columns:
        print(f"Unique formulae: {df_merged['formula'].nunique()}")
    if "source" in df_merged.columns:
        for src, grp in df_merged.groupby("source"):
            nf = grp["formula"].nunique() if "formula" in grp.columns else "?"
            print(f"  {src:20s}: {len(grp):6d} rows, {nf} formulae")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df_merged.to_csv(args.out, index=False, encoding="utf-8")
    print(f"\n[Output] Saved → {args.out}")
    print(f"\nNext steps:")
    print(f"  python src/data/build_te_dataset.py \\")
    print(f"      --csv {args.out} \\")
    print(f"      --api_key YOUR_MP_API_KEY")
    print(f"  python src/data/split_data.py")
    print(f"  python train.py")


if __name__ == "__main__":
    main()