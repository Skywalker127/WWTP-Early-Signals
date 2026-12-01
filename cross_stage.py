"""Recompute Figure 5 and the supplementary scale and curvature checks."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

EDGES = [
    ("codcon114","scod57","cod_in","cod_anoxic"),
    ("scod57","scodl40","cod_anoxic","cod_aerobic"),
    ("scodl40","scod77","cod_aerobic","cod_effluent"),
    ("tkncon114","snh57","tn_in","tn_anoxic"),
    ("snh57","tn77","tn_anoxic","tn_effluent"),
]

def operational(path):
    a=pd.read_excel(path,nrows=7000)
    def mean(columns):
        return a[columns].mean(axis=1)
    return pd.DataFrame({
        "cod_in":a["\u751f\u5316\u6c60\u8fdb\u6c34-COD(mg/L)"],
        "cod_anoxic":mean(["\u897f\u7f3a\u6c27\u6c60-COD(mg/L)","\u4e1c\u7f3a\u6c27\u6c60-COD(mg/L)"]),
        "cod_aerobic":mean(["\u897f\u597d\u6c27\u6c602-COD(mg/L)","\u4e1c\u597d\u6c27\u6c602-COD(mg/L)"]),
        "cod_effluent":a["\u51fa\u6c34SCOD"],
        "tn_in":a["\u751f\u5316\u6c60\u8fdb\u6c34-\u603b\u6c2e(mg/L)"],
        "tn_anoxic":mean(["\u897f\u7f3a\u6c27\u6c60-\u603b\u6c2e(mg/L)","\u4e1c\u7f3a\u6c27\u6c60-\u603b\u6c2e(mg/L)"]),
        "tn_effluent":a["\u51fa\u6c34\u603b\u6c2e(mg/l)"],
    })

def simulation(path):
    d=pd.read_csv(path).set_index("simulation_hour")
    if d.index.has_duplicates:
        raise ValueError("Duplicate simulation hours.")
    d=d.loc[list(range(120,7120))].reset_index(drop=True)
    if "scodl40" not in d:
        d["scodl40"]=d["scodl40(1)"]
    return d

def scores(q,u,v,cut=None):
    return np.array([q[u].shift(k).iloc[:cut].corr(q[v].iloc[:cut]) for k in range(37)])

def analyze(sim,obs):
    rows=[]; fits=[]; scales=[]
    for variant in ["raw","ewma24_only","ewma24_difference6"]:
        for edge,(su,sv,ou,ov) in enumerate(EDGES):
            for kind,data,u,v in [("SIM",sim,su,sv),("REAL",obs,ou,ov)]:
                q=data[[u,v]].copy()
                if variant!="raw":
                    q=q.ewm(span=24,adjust=False,min_periods=1).mean()
                if variant=="ewma24_difference6":
                    q=q.diff(6)
                r=scores(q,u,v)
                peak=int(np.nanargmax(r))
                if kind=="SIM":
                    simlag=peak
                ref=kind=="REAL" and r[peak]<.2
                lag=simlag if ref else peak
                near=np.flatnonzero(r>=.95*r[peak])
                pair=pd.DataFrame({"up":q[u].shift(lag),"down":q[v]}).dropna()
                rows.append(dict(dataset=kind,edge=edge,variant=variant,best=peak,lag=lag,r=r[lag],
                                 r_searched=r[peak],r_lag0=r[0],n=len(pair),reference_lag=ref,
                                 near_peak_low=int(near[0]) if len(near) else None,
                                 near_peak_high=int(near[-1]) if len(near) else None))
                if variant=="raw":
                    z=pair.copy()
                    for c in z:
                        med=z[c].median()
                        scale=1.4826*(z[c]-med).abs().median()
                        if scale<1e-12:
                            scale=z[c].std()
                        z[c]=(z[c]-med)/scale
                    view=z[(z.abs()<5).all(axis=1)]
                    x,y=view.up,view.down
                    fit=[1-((y-np.polyval(np.polyfit(x,y,d),x))**2).sum()/((y-y.mean())**2).sum()
                         for d in (1,2)]
                    fits.append(dict(dataset=kind,edge=edge,n=len(view),linear_R2=fit[0],
                                     quadratic_R2=fit[1],delta_R2=fit[1]-fit[0]))
                if variant=="ewma24_difference6":
                    for span,diff in [(12,3),(24,6),(48,12)]:
                        trend=data[[u,v]].ewm(span=span,adjust=False,min_periods=1).mean().diff(diff)
                        cut=int(len(trend)*.8)
                        best=int(np.nanargmax(scores(trend,u,v,cut)))
                        scales.append(dict(dataset=kind,edge=edge,span=span,step=diff,lag_fixed=lag,
                                           lag_train=best,r_full=trend[u].shift(lag).corr(trend[v]),
                                           r_test=trend[u].shift(best).iloc[cut:].corr(trend[v].iloc[cut:])))
    return map(pd.DataFrame,(rows,fits,scales))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--observed",type=Path,required=True)
    p.add_argument("--simulation",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    obs,sim=operational(a.observed),simulation(a.simulation)
    assert len(obs)==len(sim)==7000
    a.output.mkdir(parents=True,exist_ok=True)
    for name,frame in zip(["preprocessing","curvature","cross_stage_scale_audit"],analyze(sim,obs)):
        frame.to_csv(a.output/(name+".csv"),index=False)

if __name__=="__main__":
    main()
