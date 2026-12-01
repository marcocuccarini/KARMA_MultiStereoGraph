#!/usr/bin/env python3
"""Human evaluation: baseline vs KARMA means and inter-annotator agreement from a filled sheet.
Sheet columns: Row_ID, label_a_<name>, label_b_<name> (0-3 per annotator). A/B position is randomised per row;
the Tracking_Key csv (Row_ID, 'Baseline_Location (A/B)') maps it back to baseline / KARMA.
Usage: python human_eval_stats.py sheet.csv --key Tracking_Key_it.csv"""
import argparse, itertools, pandas as pd
from scipy.stats import spearmanr, ttest_rel
from sklearn.metrics import cohen_kappa_score
ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("--key", required=True)
a = ap.parse_args()
df = pd.read_csv(a.csv); df.columns = [c.strip() for c in df.columns]
df = df[df["Row_ID"].notna()].copy()
key = pd.read_csv(a.key).set_index("Row_ID")["Baseline_Location (A/B)"]
loc = df["Row_ID"].map(key)
names = sorted({c.split("label_a_")[1] for c in df.columns if c.startswith("label_a_")})
S = {}
for n in names:
    A, B = df[f"label_a_{n}"], df[f"label_b_{n}"]
    S[n] = (A.where(loc == "A", B), B.where(loc == "A", A))   # (baseline, KARMA)
print(f"{a.csv}: {len(df)} rows; annotators: {', '.join(names)}\n")
print("Mean score per annotator (rows annotated)")
for n in names:
    m = pd.DataFrame({"b": S[n][0], "k": S[n][1]}).dropna()
    w, l, t = (m.k > m.b).sum(), (m.k < m.b).sum(), (m.k == m.b).sum()
    print(f"  {n:10s} n={len(m):3d} baseline={m.b.mean():.2f} KARMA={m.k.mean():.2f} diff={m.k.mean()-m.b.mean():+.2f} p(t)={ttest_rel(m.k, m.b)[1]:.3f} higher/lower/tie={w}/{l}/{t}")
print("\nPairwise agreement (quadratic-weighted kappa, exact agreement)")
for x, y in itertools.combinations(names, 2):
    for i, nm in enumerate(("baseline", "KARMA")):
        m = pd.DataFrame({"x": S[x][i], "y": S[y][i]}).dropna()
        if len(m) >= 3:
            print(f"  {x}-{y} {nm:8s} n={len(m):3d} qwk={cohen_kappa_score(m.x, m.y, weights='quadratic'):.2f} exact={(m.x==m.y).mean():.2f}")
