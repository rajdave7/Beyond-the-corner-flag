"""Match-level associations and held-out situation recommendations.
Run on enriched data, or --input data/corners.csv for models without score context.
"""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold,GroupShuffleSplit
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from scipy.stats import spearmanr
from sklearn.calibration import calibration_curve
from importlib import import_module
c=import_module("03_context_analysis")

def main():
    p=argparse.ArgumentParser();p.add_argument("--input",default="data/corners_enriched.csv");p.add_argument("--team-matches",default="data/team_matches.csv");p.add_argument("--out",default="results");p.add_argument("--figs",default="figs");a=p.parse_args()
    out=Path(a.out);figs=Path(a.figs);out.mkdir(exist_ok=True,parents=True);figs.mkdir(exist_ok=True,parents=True)
    d=c.clean(pd.read_csv(a.input).dropna(subset=["x0","y0","x1","y1"])).reset_index(drop=True)
    if "score_state" in d:d=d[d.score_state!="Unverified"].reset_index(drop=True)
    context=["time","competition"]+(["score_state"] if "score_state" in d else [])
    action=["delivery","zone"]; specs={"context":context,"context_plus_delivery":context+["delivery"],"context_plus_zone":context+["zone"],"full":context+action}
    def model(cols):
        # categorical features, regularization; never use n_shots, xG or pass outcome
        prep=ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore"),cols)])
        return make_pipeline(prep,LogisticRegression(C=.5,max_iter=1000))
    metrics=[]; pred=d[["match_id","goal","shot"]].copy()
    for target in ["goal","shot"]:
        if d[target].nunique()<2:continue
        for name,cols in specs.items():
            pr=np.full(len(d),np.nan)
            for tr,te in GroupKFold(n_splits=min(5,d.match_id.nunique())).split(d,groups=d.match_id):
                if d.iloc[tr][target].nunique()<2:pr[te]=d.iloc[tr][target].mean()
                else:
                    m=model(cols);m.fit(d.iloc[tr][cols],d.iloc[tr][target]);pr[te]=m.predict_proba(d.iloc[te][cols])[:,1]
            metrics.append(dict(target=target,model=name,auc=roc_auc_score(d[target],pr),average_precision=average_precision_score(d[target],pr),brier=brier_score_loss(d[target],pr),base_rate=d[target].mean()))
            pred[f"{target}_{name}"]=pr
    pd.DataFrame(metrics).to_csv(out/"context_model_metrics.csv",index=False);pred.to_csv(out/"context_oof_predictions.csv",index=False)
    if "goal_full" in pred:
        y,x=calibration_curve(pred.goal,pred.goal_full,n_bins=8,strategy="quantile")
        fig,ax=plt.subplots(figsize=(5,4));ax.plot(x,y,"o-",label="OOF goal model");lim=max(x.max(),y.max(),.05)*1.1;ax.plot([0,lim],[0,lim],"--",color="grey");ax.set(xlabel="Predicted probability",ylabel="Observed conversion",xlim=(0,lim),ylim=(0,lim));ax.legend();c.savefig(fig,figs/"context_calibration")
    # Train candidates at multiple levels of context; never select from test outcomes.
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.35,random_state=42).split(d,groups=d.match_id))
    train,test=d.iloc[tr].copy(),d.iloc[te].copy()
    train["all_situations"]="All";test["all_situations"]="All"
    levels=[["all_situations"],["time"]]
    if "score_state" in d:levels += [["score_state"],["time","score_state"]]
    evals=[]
    for keys in levels:
        agg=train.groupby(keys+action).agg(n=("goal","size"),matches=("match_id","nunique"),goals=("goal","sum"),xg=("xg","mean")).reset_index()
        agg=agg[(agg.n>=50)&(agg.matches>=10)&(agg.goals>=3)&(agg.delivery!="Unspecified")]
        agg["rank_score"]=(agg.goals+100*train.goal.mean())/(agg.n+100)
        if agg.empty:continue
        selected=agg.sort_values(["rank_score","xg"],ascending=False).drop_duplicates(keys)
        held=c.tables(test,keys+action)
        ev=selected.merge(held,on=keys+action,how="left",suffixes=("_train","_test"))
        baseline=test.groupby(keys).goal.agg(["mean","size"]).reset_index().rename(columns={"mean":"test_situation_goal_rate","size":"test_situation_n"})
        ev=ev.merge(baseline,on=keys,how="left");ev["context_level"]=" + ".join(keys)
        ev["test_supported"]=(ev.n_test>=25)&(ev.matches_test>=10)
        evals.append(ev)
    if evals:pd.concat(evals,ignore_index=True).to_csv(out/"heldout_situation_recommendations.csv",index=False)
    else:pd.DataFrame(columns=["context_level","delivery","zone","n_train","n_test","test_supported"]).to_csv(out/"heldout_situation_recommendations.csv",index=False)
    # Match scores genuinely available only after enrichment; two rows per match, including zero-corner teams.
    if Path(a.team_matches).exists() and "score_state" in d:
        tm=pd.read_csv(a.team_matches).copy()  # includes matches/teams with zero corners
        tm["goal_diff"]=tm.goals_for-tm.goals_against
        rr=[]
        rng=np.random.default_rng(42);ma=tm.match_id.unique();groups={k:v for k,v in tm.groupby("match_id")}
        for y in ["goals_for","noncorner_goals","goal_diff"]:
            subset=tm.dropna(subset=[y]);r=spearmanr(subset.corners,subset[y]).statistic
            # paired match-cluster resampling via vectorized row indices
            ix={k:np.flatnonzero(tm.match_id.to_numpy()==k) for k in ma};rs=[]
            for _ in range(300):
                idx=np.concatenate([ix[k] for k in rng.choice(ma,len(ma),replace=True)]);b=tm.iloc[idx].dropna(subset=[y]);rs.append(spearmanr(b.corners,b[y]).statistic)
            rr.append(dict(outcome=y,n=len(subset),rho=r,lo=np.nanquantile(rs,.025),hi=np.nanquantile(rs,.975)))
        pd.DataFrame(rr).to_csv(out/"match_correlations.csv",index=False)
        tab=tm.groupby("corners").agg(n=("goals_for","size"),mean_goals=("goals_for","mean"),win_rate=("result",lambda x:(x=="Win").mean())).reset_index();tab.to_csv(out/"match_corner_count.csv",index=False)
        fig,axs=plt.subplots(1,2,figsize=(9,4));q=tab[tab.n>=15]
        axs[0].plot(q.corners,q.mean_goals,"o-");axs[1].plot(q.corners,q.win_rate,"o-")
        for ax,y in zip(axs,["Mean goals scored","Win fraction"]):ax.set(xlabel="Corners per team-match",ylabel=y);ax.grid(alpha=.25)
        c.savefig(fig,figs/"match_corners_and_outcomes")
    report=["# Model and match findings","Out-of-fold validation holds entire matches out; endpoint features describe realized outcomes and are not true pre-kick inputs."]
    for row in metrics:
        report.append(f"- {row['target']} / {row['model']}: AUC {row['auc']:.3f}, average precision {row['average_precision']:.3f} (base rate {row['base_rate']:.3f}), Brier {row['brier']:.4f}.")
    if "rr" in locals():
        for r in rr:
            report.append(f"- Corner count vs {r['outcome']}: Spearman rho {r['rho']:.3f} (match-bootstrap 95% interval {r['lo']:.3f} to {r['hi']:.3f}; n={r['n']} team-matches). Not causal.")
    report.append("Use heldout_situation_recommendations.csv for support and test outcomes. Only claim transfer if the held-out sample supports it; a selected candidate is not an intervention.")
    (out/"model_and_match_findings.md").write_text("\n\n".join(report))
    print(pd.DataFrame(metrics).to_string(index=False))
if __name__=="__main__":main()
