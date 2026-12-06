"""Build a corner-kick dataset from StatsBomb OPEN women's data.
Run: python 01_build_corner_dataset.py   ->  data/corners.csv
Attribution required by StatsBomb's open-data licence: cite "StatsBomb" in any output.
"""
import warnings, os
warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
from concurrent.futures import ThreadPoolExecutor
from statsbombpy import sb

os.makedirs("data", exist_ok=True)

def corner_rows(match_id, meta):
    try:
        ev = sb.events(match_id=match_id)
    except Exception as e:
        print("skip", match_id, e); return []
    ev = ev.sort_values(["period", "minute", "second", "index"]).reset_index(drop=True)
    is_corner = (ev["type"] == "Pass") & (ev.get("pass_type") == "Corner")
    shots = ev[ev["type"] == "Shot"]
    rows = []
    for _, c in ev[is_corner].iterrows():
        # Shots by the same team in the same possession after the corner
        s = shots[(shots["possession"] == c["possession"]) & (shots["team"] == c["team"])
                  & (shots["index"] > c["index"])]
        t0 = c["minute"] * 60 + c["second"]
        s = s[(s["minute"] * 60 + s["second"] - t0) <= 20]  # 20 s window guard
        end = c.get("pass_end_location")
        loc = c.get("location")
        rows.append(dict(
            match_id=match_id, **meta, team=c["team"], player=c["player"],
            period=c["period"], minute=c["minute"],
            x0=loc[0] if isinstance(loc, list) else np.nan,
            y0=loc[1] if isinstance(loc, list) else np.nan,
            x1=end[0] if isinstance(end, list) else np.nan,
            y1=end[1] if isinstance(end, list) else np.nan,
            technique=c.get("pass_technique"), height=c.get("pass_height"),
            body_part=c.get("pass_body_part"), outcome=c.get("pass_outcome"),
            n_shots=len(s), xg=float(s["shot_statsbomb_xg"].sum()) if len(s) else 0.0,
            goal=int((s["shot_outcome"] == "Goal").any()) if len(s) else 0,
        ))
    return rows

if __name__ == "__main__":
    comps = sb.competitions()
    comps = comps[comps.competition_gender == "female"]
    jobs = []
    for _, r in comps.iterrows():
        m = sb.matches(competition_id=r.competition_id, season_id=r.season_id)
        meta = dict(competition=r.competition_name, season=r.season_name)
        jobs += [(mid, meta) for mid in m.match_id]
    print(len(jobs), "matches")
    with ThreadPoolExecutor(8) as ex:
        out = list(ex.map(lambda j: corner_rows(*j), jobs))
    df = pd.DataFrame([r for rs in out for r in rs])
    df.to_csv("data/corners.csv", index=False)
    print(len(df), "corners saved to data/corners.csv")
    print(df.groupby(["competition", "season"]).size())
