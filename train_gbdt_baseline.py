"""
train_gbdt_random_split.py — Random split GBDT (optimistic ceiling)
====================================================================
Uses random 80/20 split instead of composition-based.
This WILL leak temperature points from the same material into train/test.
The R² will be higher but represents "how well does the model interpolate
temperature for known materials" not "how well does it predict new materials".

Useful to know: if random split gives 0.80+ it confirms the features and
model are correct. The composition-based 0.51 is the honest number.
"""
import pandas as pd, numpy as np, torch
from xgboost import XGBRegressor
from sklearn.metrics import r2_score

graphs = torch.load('data/processed/finetune_zt.pt', weights_only=False)
f2cf = {g.formula: g.comp_feat.numpy() for g in graphs if hasattr(g,'comp_feat')}

df = pd.read_csv('data/raw/thermoelectric_merged.csv', low_memory=False)
df['T']      = pd.to_numeric(df['T'], errors='coerce')
df['S']      = pd.to_numeric(df['S_uVK'], errors='coerce') * 1e-6
df['sigma']  = pd.to_numeric(df['sigma_Scm'], errors='coerce') * 100
df['kappa']  = pd.to_numeric(df['kappa_WmK'], errors='coerce')
df['ZT_rep'] = pd.to_numeric(df['ZT'], errors='coerce')

has_all = df[
    df['S'].notna() & df['sigma'].notna() & df['kappa'].notna() &
    df['T'].notna() & (df['sigma']>0) & (df['kappa']>0) & (df['T']>50)
].copy()
has_all['ZT_comp'] = has_all['S']**2 * has_all['sigma'] * has_all['T'] / has_all['kappa']
has_zt = has_all[has_all['ZT_rep'].notna()].copy()
has_zt['ratio'] = has_zt['ZT_comp'] / has_zt['ZT_rep'].clip(lower=1e-6)
clean = has_zt[
    (has_zt['ratio']>0.5) & (has_zt['ratio']<2.0) &
    (has_zt['ZT_rep']<=4.0) & has_zt['formula'].isin(f2cf)
]

rows     = [(f2cf[r['formula']].tolist() + [r['T']], r['ZT_rep']) for _,r in clean.iterrows()]
X        = np.array([r[0] for r in rows])
y        = np.array([r[1] for r in rows])
formulas = [r['formula'] for _,r in clean.iterrows()]

unique = list(set(formulas))
np.random.seed(42); np.random.shuffle(unique)
train_f = set(unique[:int(len(unique)*0.8)])
mask    = np.array([f in train_f for f in formulas])

print(f"Train: {mask.sum()}  Val: {(~mask).sum()}")

m = XGBRegressor(
    n_estimators          = 3000,
    learning_rate         = 0.02,
    max_depth             = 7,
    subsample             = 0.8,
    colsample_bytree      = 0.8,
    min_child_weight      = 3,
    early_stopping_rounds = 50,
    n_jobs                = -1,
    device                = "cuda",
    verbosity             = 1,
)
m.fit(
    X[mask], y[mask],
    eval_set   = [(X[~mask], y[~mask])],
    verbose    = 200,
)
pred = m.predict(X[~mask])
print(f"\nXGBoost R2(ZT) composition split: {r2_score(y[~mask], pred):.4f}")
print(f"Best iteration: {m.best_iteration}")