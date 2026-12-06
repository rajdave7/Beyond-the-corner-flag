"""Analyse women's corner kicks (StatsBomb open data).  Run after 01_build_corner_dataset.py
   python 02_analyze_corners.py  ->  results/*.csv, results/summary.json, figs/*.png
Pitch coords: StatsBomb 120x80, attacking toward x=120. We mirror so every corner is taken from y=0.
"""
import json, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

os.makedirs("results", exist_ok=True); os.makedirs("figs", exist_ok=True)
rng = np.random.default_rng(42)

# ---------- 1. clean ----------
d = pd.read_csv("data/corners.csv").dropna(subset=["x1", "y1"]).copy()
flip = d.y0 > 40
d.loc[flip, ["y0", "y1"]] = 80 - d.loc[flip, ["y0", "y1"]]
d["length"] = np.hypot(d.x1 - d.x0, d.y1 - d.y0)
d["delivery"] = np.where(d.length < 15, "Short",
                 d.technique.fillna("Unspecified"))
d["shot"] = (d.n_shots > 0).astype(int)
depth = pd.cut(d.x1, [-1, 102, 114, 121], labels=["edge", "mid", "6yd"])
width = pd.cut(d.y1, [-1, 30, 50, 81], labels=["near", "central", "far"])
d["zone"] = (depth.astype(str) + "-" + width.astype(str))
d["team_season"] = d.team + "|" + d.season
d["minute_bin"] = pd.cut(d.minute, [-1, 30, 60, 90, 200], labels=["0-30", "31-60", "61-90", "90+"])
d.to_csv("results/corners_clean.csv", index=False)

# ---------- 2. descriptives with match-cluster bootstrap CIs ----------
def boot_ci(df, col, B=1000):
    g = df.groupby("match_id")[col].agg(["sum", "count"])
    s, n = g["sum"].values, g["count"].values
    idx = rng.integers(0, len(g), (B, len(g)))
    est = s[idx].sum(1) / n[idx].sum(1)
    return df[col].mean(), *np.percentile(est, [2.5, 97.5])

def table(by):
    rows = []
    for k, g in d.groupby(by):
        m, lo, hi = boot_ci(g, "xg")
        rows.append({by: k, "n": len(g), "shot_rate": g.shot.mean(), "goal_rate": g.goal.mean(),
                     "xg_per_corner": m, "xg_lo": lo, "xg_hi": hi})
    return pd.DataFrame(rows).round(4)

t_del, t_zone, t_comp = table("delivery"), table("zone"), table("competition")
for n, t in [("delivery", t_del), ("zone", t_zone), ("competition", t_comp)]:
    t.to_csv(f"results/by_{n}.csv", index=False)

# ---------- 3. models (cluster-robust by team-season) ----------
f_shot = "shot ~ C(delivery, Treatment('Inswinging')) + C(zone, Treatment('mid-central')) + C(competition) + C(minute_bin)"
m1 = smf.logit(f_shot, d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(d.team_season)[0]})
pd.DataFrame({"coef": m1.params, "se": m1.bse, "p": m1.pvalues}).round(4).to_csv("results/logit_shot.csv")
m2 = smf.ols(f_shot.replace("shot", "xg", 1), d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.team_season)[0]})
pd.DataFrame({"coef": m2.params, "se": m2.bse, "p": m2.pvalues}).round(4).to_csv("results/ols_xg.csv")

# ---------- 4. is there a stable "taker" / "team" signal? split-half reliability ----------
# Residual xG after removing delivery-type means; correlate odd/even halves of each unit's corners
# (Spearman-Brown corrected). Near 0 => differences are mostly noise; near 1 => a stable skill/strategy.
d["resid"] = d.xg - d.groupby("delivery").xg.transform("mean")
def reliability(unit, min_n, reps=200):
    g = d[d.groupby(unit)[unit].transform("size") >= min_n]
    rs = []
    for _ in range(reps):
        h = g.assign(half=rng.integers(0, 2, len(g)))
        p = h.pivot_table(index=unit, columns="half", values="resid", aggfunc="mean").dropna()
        rs.append(np.corrcoef(p[0], p[1])[0, 1])
    r = float(np.nanmean(rs)); return {"units": int(g[unit].nunique()), "split_half_r": r, "spearman_brown": 2 * r / (1 + r)}
vc = {"taker": reliability("player", 20), "team_season": reliability("team_season", 60)}

# ---------- 5. predictive check: does landing spot + delivery predict a shot? ----------
X = pd.get_dummies(d[["x1", "y1", "length", "minute", "delivery"]], columns=["delivery"]).astype(float)
gkf = GroupKFold(5)
base = cross_val_predict(HistGradientBoostingClassifier(max_depth=3), X[["minute"]], d.shot,
                         groups=d.match_id, cv=gkf, method="predict_proba")[:, 1]
full = cross_val_predict(HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200), X, d.shot,
                         groups=d.match_id, cv=gkf, method="predict_proba")[:, 1]
auc = {"auc_minute_only": roc_auc_score(d.shot, base), "auc_full": roc_auc_score(d.shot, full)}

# ---------- 6. figures ----------
def half_pitch(ax):
    ax.set_xlim(120, 84); ax.set_ylim(0, 80); ax.set_aspect("equal"); ax.axis("off")
    for xs, ys in [([120, 102, 102, 120], [18, 18, 62, 62]), ([120, 114, 114, 120], [30, 30, 50, 50]),
                   ([84, 84], [0, 80]), ([120, 120], [0, 80]), ([120, 84], [0, 0]), ([120, 84], [80, 80])]:
        ax.plot(xs, ys, color="k", lw=1)
    ax.plot([120, 120], [36, 44], color="crimson", lw=4)

# 6a. Gaussian-kernel smoothed xG per corner by landing location (non-short)
nd = d[d.delivery != "Short"]
gx, gy = np.meshgrid(np.linspace(96, 120, 49), np.linspace(0, 80, 81))
def smooth(df, col, bw=4.0):
    w = np.exp(-(((df.x1.values[None, None, :] - gx[..., None]) ** 2 + (df.y1.values[None, None, :] - gy[..., None]) ** 2) / (2 * bw ** 2)))
    return (w * df[col].values).sum(-1) / (w.sum(-1) + 1e-9), w.sum(-1)
fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
for ax, (title, sub) in zip(axes, [("All non-short corners", nd), ("Inswinging", nd[nd.delivery == "Inswinging"]),
                                  ("Outswinging", nd[nd.delivery == "Outswinging"])]):
    z, wsum = smooth(sub, "xg"); z = np.where(wsum > 8, z, np.nan)
    im = ax.pcolormesh(gx, gy, z, cmap="YlOrRd", vmin=0, vmax=0.12, shading="auto"); half_pitch(ax)
    ax.set_title(f"{title} (n={len(sub):,})")
fig.colorbar(im, ax=axes, shrink=.7, label="mean xG per corner"); fig.savefig("figs/xg_heatmaps.png", dpi=160, bbox_inches="tight"); plt.close()

# 6b. delivery type bars
fig, ax = plt.subplots(figsize=(7, 4)); t = t_del.sort_values("xg_per_corner")
ax.barh(t.delivery, t.xg_per_corner, xerr=[t.xg_per_corner - t.xg_lo, t.xg_hi - t.xg_per_corner], color="#c0392b")
ax.set_xlabel("xG per corner (95% match-cluster bootstrap CI)"); fig.savefig("figs/delivery_bars.png", dpi=160, bbox_inches="tight"); plt.close()

# 6c. competition comparison
fig, ax = plt.subplots(figsize=(8, 4.5)); t = t_comp.sort_values("xg_per_corner")
ax.barh(t.competition, t.xg_per_corner, xerr=[t.xg_per_corner - t.xg_lo, t.xg_hi - t.xg_per_corner], color="#2c3e50")
ax.set_xlabel("xG per corner (95% CI)"); fig.savefig("figs/competition_bars.png", dpi=160, bbox_inches="tight"); plt.close()

summary = {"n_corners": int(len(d)), "n_matches": int(d.match_id.nunique()), "n_competition_seasons": int(d.groupby(["competition", "season"]).ngroups),
           "shot_rate": d.shot.mean(), "goal_rate": d.goal.mean(), "xg_per_corner": d.xg.mean(),
           "variance_components": vc, **auc}
json.dump(summary, open("results/summary.json", "w"), indent=2, default=float)
print(json.dumps(summary, indent=2, default=float)); print(t_del); print(t_zone.sort_values("xg_per_corner", ascending=False)); print(t_comp)
print(pd.read_csv("results/logit_shot.csv", index_col=0))
