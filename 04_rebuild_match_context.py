"""
Adds pre-corner score, final result, opponent and shot attribution with sensitivity windows.
No modification to original corners.csv. Excludes shootouts; verifies final score from metadata.
"""
import argparse,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np

def flatten(ev):
    rows=[]
    for e in ev:
        v={k:e.get(k) for k in ("id","index","period","timestamp","minute","second","possession","location")}
        for k in ("team","player","type"):v[k]=e.get(k,{}).get("name")
        for typ,fields in {"pass":["type","technique","height","body_part","outcome","end_location"],"shot":["outcome","statsbomb_xg"]}.items():
            for f in fields:
                x=e.get(typ,{}).get(f);v[f"{typ}_{f}"]=x.get("name") if isinstance(x,dict) else x
        rows.append(v)
    return pd.DataFrame(rows)

def process(ev,meta):
    ev=ev[ev.period<5].sort_values("index").copy()
    ev["sec"]=pd.to_timedelta(ev.timestamp).dt.total_seconds()
    def col(c):return ev[c] if c in ev else pd.Series(None,index=ev.index)
    corners=ev[(ev.type=="Pass")&(col("pass_type")=="Corner")]
    shots=ev[ev.type=="Shot"]
    goals=ev[((ev.type=="Shot")&(col("shot_outcome")=="Goal"))|(ev.type=="Own Goal For")]
    home,away=meta["home_team"],meta["away_team"]
    final={home:int(meta["home_score"]),away:int(meta["away_score"])}
    counts=goals.team.value_counts().to_dict()
    verified=all(counts.get(t,0)==final[t] for t in final)
    rows=[]
    for _,c in corners.iterrows():
        team=c.team;opp=away if team==home else home
        before=goals[goals["index"]<c["index"]].team.value_counts()
        gf,ga=int(before.get(team,0)),int(before.get(opp,0))
        # Assign shots to latest preceding corner, not multiple corners in one possession.
        later=corners[(corners["index"]>c["index"])&(corners.period==c.period)]
        cutoff=later["index"].min() if len(later) else np.inf
        s=shots[(shots.period==c.period)&(shots.possession==c.possession)&(shots.team==team)&(shots["index"]>c["index"])&(shots["index"]<cutoff)]
        dt=s.sec-c.sec;s=s[(dt>=0)&(dt<=20)]
        own=goals[(goals.type=="Own Goal For")&(goals.team==team)&(goals.period==c.period)&(goals.possession==c.possession)&(goals["index"]>c["index"])&(goals["index"]<cutoff)&(goals.sec>=c.sec)&(goals.sec-c.sec<=20)]
        def xy(v,i):return v[i] if isinstance(v,(list,tuple)) and len(v)>i else np.nan
        loc,end=c.get("location"),c.get("pass_end_location")
        row=dict(**meta,corner_id=c.id,team=team,opponent=opp,player=c.player,period=c.period,minute=c.minute,second=c.second,x0=xy(loc,0),y0=xy(loc,1),x1=xy(end,0),y1=xy(end,1),technique=c.get("pass_technique"),height=c.get("pass_height"),body_part=c.get("pass_body_part"),outcome=c.get("pass_outcome"),goals_for_before=gf if verified else np.nan,goals_against_before=ga if verified else np.nan,score_state=("Leading" if gf>ga else "Trailing" if gf<ga else "Drawing") if verified else "Unverified",score_verified=verified,n_shots=len(s),xg=float(s.get("shot_statsbomb_xg",pd.Series(dtype=float)).sum()),goal=int((s.get("shot_outcome",pd.Series(dtype=str))=="Goal").any()),own_goal_for=int(len(own)>0))
        for w in (5,10,20):
            q=s[s.sec-c.sec<=w];row[f"goal_{w}s"]=int((q.get("shot_outcome",pd.Series(dtype=str))=="Goal").any());row[f"xg_{w}s"]=float(q.get("shot_statsbomb_xg",pd.Series(dtype=float)).sum())
        rows.append(row)
    teamrows=[]
    for t,o in [(home,away),(away,home)]:
        rr=[r for r in rows if r["team"]==t];cg=sum(r["goal"] for r in rr);own=sum(r["own_goal_for"] for r in rr)
        teamrows.append(dict(**meta,team=t,opponent=o,is_home=int(t==home),corners=len(rr),corner_goals=cg,corner_own_goals=own,corner_xg=sum(r["xg"] for r in rr),goals_for=final[t],goals_against=final[o],noncorner_goals=final[t]-cg-own if verified else np.nan,score_verified=verified,result="Win" if final[t]>final[o] else "Loss" if final[t]<final[o] else "Draw"))
    return rows,teamrows

def main():
    p=argparse.ArgumentParser();p.add_argument("--open-data",type=Path);p.add_argument("--original",default="data/corners.csv",help="Restrict to matches in existing dataset; use --all for all released female matches");p.add_argument("--all",action="store_true");p.add_argument("--workers",type=int,default=4);p.add_argument("--out",type=Path,default=Path("data"));a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.open_data:
        root=a.open_data/"data" if (a.open_data/"data").exists() else a.open_data
        comps=pd.DataFrame(json.loads((root/"competitions.json").read_text()))
        def matches(c,s):
            raw=json.loads((root/"matches"/str(c)/f"{s}.json").read_text())
            for m in raw:
                m["home_team"]=m["home_team"]["home_team_name"];m["away_team"]=m["away_team"]["away_team_name"]
            return pd.DataFrame(raw)
        def events(mid):return flatten(json.loads((root/"events"/f"{mid}.json").read_text()))
    else:
        from statsbombpy import sb
        comps=sb.competitions()
        def matches(c,s):return sb.matches(competition_id=c,season_id=s)
        def events(mid):return sb.events(match_id=mid)
    allowed=None if a.all else set(pd.read_csv(a.original).match_id)
    jobs=[]
    for _,c in comps[comps.competition_gender=="female"].iterrows():
        for _,m in matches(c.competition_id,c.season_id).iterrows():
            if allowed is not None and m.match_id not in allowed:continue
            jobs.append(dict(match_id=int(m.match_id),competition=c.competition_name,season=c.season_name,home_team=m.home_team,away_team=m.away_team,home_score=int(m.home_score),away_score=int(m.away_score)))
    if not jobs:raise SystemExit("No matching matches.")
    def work(m):
        try:return (*process(events(m["match_id"]),m),None)
        except Exception as e:return [],[],dict(match_id=m["match_id"],error=str(e))
    with ThreadPoolExecutor(max_workers=a.workers) as ex:out=list(ex.map(work,jobs))
    cr=pd.DataFrame([r for x,_,_ in out for r in x]);tm=pd.DataFrame([r for _,x,_ in out for r in x]);failed=[e for _,_,e in out if e]
    pd.DataFrame(failed,columns=["match_id","error"]).to_csv(a.out/"failed_matches.csv",index=False)
    if cr.empty:raise SystemExit("No corner records recovered; inspect failed_matches.csv")
    cr.to_csv(a.out/"corners_enriched.csv",index=False);tm.to_csv(a.out/"team_matches.csv",index=False)
    print(f"{len(cr)} corners; {tm.match_id.nunique()} matches; {len(failed)} failed; {tm.score_verified.mean():.1%} of team-match scorelines verified.")
if __name__=="__main__":main()
