"""New analyses using only the original data/corners.csv. No downloads.
Outputs CSVs, PNG/PDF figures and a machine-readable summary.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

TIME = ["0–15", "15–30", "30–45+", "45–60", "60–75", "75–90+", "Extra time"]
def clean(d):
    d = d.copy()
    d["side"] = np.where(d.y0 > 40, "Right", "Left")
    d["ym"] = np.where(d.y0 > 40, 80-d.y1, d.y1)
    d["length"] = np.hypot(d.x1-d.x0,d.y1-d.y0)
    d["delivery"] = np.where(d.length < 15, "Short",d.technique.fillna("Unspecified"))
    d["shot"] = (d.n_shots > 0).astype(int)
    d["zone"] = (pd.cut(d.x1, [-np.inf,102,114,np.inf], labels=["edge","mid","6yd"]).astype("string")+"-"+pd.cut(d.ym,[-np.inf,30,50,np.inf],labels=["near","central","far"]).astype("string")).fillna("Unknown")
    d.loc[d.delivery=="Short","zone"]="Short"
    d["time"] = np.select([d.period==1, d.period==2], [np.select([d.minute<15,d.minute<30],TIME[:2],TIME[2]),np.select([d.minute<60,d.minute<75],TIME[3:5],TIME[5])], default=TIME[6])
    d["season_key"]=d.competition.astype(str)+" | "+d.season.astype(str)
    return d

def cluster_ci(g, col, rng, B=600):
    a = g.groupby("match_id")[col].agg(["sum","count"]).to_numpy()
    if len(a)<2: return (np.nan,np.nan)
    ix = rng.integers(0,len(a),(B,len(a)))
    x=a[ix].sum(axis=1)
    return np.quantile(x[:,0]/x[:,1],[.025,.975])

def tables(d, keys, seed=42):
    rng=np.random.default_rng(seed)
    rows=[]
    for k,g in d.groupby(keys,dropna=False,observed=True):
        k=k if isinstance(k,tuple) else (k,)
        row=dict(zip(keys,k)); row.update(n=len(g),matches=g.match_id.nunique(),goals=int(g.goal.sum()),shots=int(g.shot.sum()))
        for metric, col in [("goal_rate","goal"),("shot_rate","shot"),("xg","xg")]:
            row[metric]=g[col].mean(); row[metric+"_lo"],row[metric+"_hi"]=cluster_ci(g,col,rng)
        rows.append(row)
    return pd.DataFrame(rows)

def savefig(fig,p):
    fig.tight_layout(); fig.savefig(str(p)+".png",dpi=180,bbox_inches="tight"); fig.savefig(str(p)+".pdf",bbox_inches="tight"); plt.close(fig)

def chart(t, key, path, order=None):
    if order: t=t.set_index(key).reindex(order).dropna(subset=["n"]).reset_index()
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    for ax,met,title in zip(axs,["goal_rate","shot_rate","xg"],["Goal conversion","Shot probability","xG per corner"]):
        y=t[met].to_numpy(); lo=t[met+"_lo"].to_numpy(); hi=t[met+"_hi"].to_numpy()
        ax.bar(np.arange(len(t)),y,color="#287F8E")
        ok=np.isfinite(lo)&np.isfinite(hi)
        ax.errorbar(np.arange(len(t))[ok],y[ok],yerr=[np.maximum(y[ok]-lo[ok],0),np.maximum(hi[ok]-y[ok],0)],fmt="none",color="#333333",capsize=3)
        ax.set_xticks(range(len(t)),[f"{k}\n(n={n})" for k,n in zip(t[key],t.n)],rotation=40,ha="right");ax.set_title(title);ax.grid(axis="y",alpha=.25)
    savefig(fig,path)

def main():
    p=argparse.ArgumentParser();p.add_argument("--input",default="data/corners.csv");p.add_argument("--out",default="results");p.add_argument("--figs",default="figs");a=p.parse_args()
    out=Path(a.out);figs=Path(a.figs);out.mkdir(parents=True,exist_ok=True);figs.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(a.input);d=clean(raw.dropna(subset=["x0","y0","x1","y1"]))
    d.to_csv(out/"corners_context.csv",index=False)
    groups={"time":["time"],"zone":["zone"],"delivery":["delivery"],"time_delivery":["time","delivery"],"time_zone":["time","zone"],"zone_delivery":["zone","delivery"],"competition_season":["season_key"],"foot_side":["body_part","side"]}
    if "score_state" in d: groups.update(score_state=["score_state"],situation=["time","score_state","delivery","zone"])
    for name,cols in groups.items():
        t=tables(d,cols);t.to_csv(out/f"context_{name}.csv",index=False)
        if name in ("time","delivery","score_state"):chart(t,cols[0],figs/f"context_{name}",TIME if name=="time" else None)
    # Heatmaps with explicit denominators and no low-support values.
    tz=tables(d,["time","zone"]); zones=sorted(tz.zone.unique())
    fig,axs=plt.subplots(1,2,figsize=(13,5))
    for ax,metric,ttl in zip(axs,["goal_rate","xg"],["Goal conversion","xG per corner"]):
        pivot=tz.pivot(index="time",columns="zone",values=metric).reindex(index=TIME,columns=zones)
        n=tz.pivot(index="time",columns="zone",values="n").reindex(index=TIME,columns=zones).fillna(0)
        values=pivot.where(n>=50).to_numpy(float)
        im=ax.imshow(values,aspect="auto",cmap="viridis")
        ax.set_xticks(range(len(zones)),zones,rotation=45,ha="right");ax.set_yticks(range(len(TIME)),TIME)
        for i in range(len(TIME)):
            for j in range(len(zones)):
                val=values[i,j]
                label=(f"{val:.1%}" if metric=="goal_rate" else f"{val:.3f}") if np.isfinite(val) else "—"
                ax.text(j,i,label,ha="center",va="center",fontsize=7,color="white" if np.isfinite(val) else "#555")
        ax.set_title(ttl+" (n ≥ 50)");fig.colorbar(im,ax=ax,shrink=.7)
    savefig(fig,figs/"context_time_zone")
    if all(f"goal_{w}s" in d for w in [5,10,20]):
        sensitivity=[]
        for w in (5,10,20):
            for metric in ("goal","xg"):
                col=f"{metric}_{w}s";lo,hi=cluster_ci(d,col,np.random.default_rng(42))
                sensitivity.append(dict(window_seconds=w,metric=metric,n=len(d),mean=d[col].mean(),lo=lo,hi=hi))
        pd.DataFrame(sensitivity).to_csv(out/"context_window_sensitivity.csv",index=False)
    # Team-match units incl. teams with zero corners cannot be recovered from original table.
    mt=d.groupby(["match_id","team"]).agg(corners=("goal","size"),corner_goals=("goal","sum"),corner_xg=("xg","sum")).reset_index()
    mt.to_csv(out/"corner_team_matches_nonzero.csv",index=False)
    # Part-whole mechanical association, explicitly not total match goals.
    r=spearmanr(mt.corners,mt.corner_goals).statistic if mt.corners.nunique()>1 and mt.corner_goals.nunique()>1 else np.nan
    overall={"n":len(d),"matches":int(d.match_id.nunique()),"goal_rate":float(d.goal.mean()),"shot_rate":float(d.shot.mean()),"xg":float(d.xg.mean()),"excluded_missing_coordinates":len(raw)-len(d),"spearman_corners_vs_corner_goals_nonzero_team_matches":float(r) if np.isfinite(r) else None}
    (out/"context_summary.json").write_text(json.dumps(overall,indent=2))
    lines=["# Context analysis — observed associations",f"Analysed {len(d):,} corners in {d.match_id.nunique():,} matches.",f"Goal conversion {d.goal.mean():.2%}; shot occurrence {d.shot.mean():.2%}; mean xG {d.xg.mean():.4f}."]
    for k in ["time","delivery","zone","score_state"]:
        if k not in d:continue
        t=tables(d,[k]);eligible=t[(t.n>=100)&(t.matches>=20)&(t[k]!="Unspecified")&(t[k]!="Unverified")]
        if len(eligible):
            for metric in ["goal_rate","xg"]:
                best=eligible.loc[eligible[metric].idxmax()]; worst=eligible.loc[eligible[metric].idxmin()]
                lines.append(f"- In {k}, highest supported {metric}: {best[k]} = {best[metric]:.4f} (n={best.n}, 95% CI {best[metric+'_lo']:.4f}–{best[metric+'_hi']:.4f}); lowest: {worst[k]} = {worst[metric]:.4f} (n={worst.n}). This is an exploratory comparison, not a significance test.")
    lines.append("Interpretation: goal conversion is rare; report shot probability and xG alongside it. Realized endpoints may reflect defending/interceptions. Compare intervals and held-out results before recommending routines.")
    (out/"context_findings.md").write_text("\n\n".join(lines))
    print(json.dumps(overall,indent=2));print(tables(d,["time"]).to_string(index=False))
if __name__=="__main__":main()
