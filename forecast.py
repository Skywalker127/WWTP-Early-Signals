"""Operational forecasting: archived reporting, frozen refit and feature reselection."""
import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
for env_key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(env_key,"1")
import numpy as np
import pandas as pd
from core.headers import public_feature, source_feature

REFERENCE = Path(__file__).parent / "reference"
KEY = ["task", "arm", "family", "forced_mode"]

def write_panel(table, output):
    public = table.copy()
    public["selected_features"] = public["selected_features"].map(
        lambda cell: " | ".join(public_feature(f) for f in cell.split(" | ")))
    csv = public.to_csv(index=False)
    if not csv.isascii():
        raise ValueError("Reporting output contains a non-English source label.")
    output.write_text(csv, encoding="utf-8")
TASKS = {
    "plant_a_scod_8h": ("A", "\u51fa\u6c34SCOD", "\u751f\u5316\u6c60\u8fdb\u6c34-COD(mg/L)", "\u8fdb\u6c34\u6d41\u91cf(m3/h)", 8, 5600, 6988),
    "plant_a_tn_12h": ("A", "\u51fa\u6c34\u603b\u6c2e(mg/l)", "\u751f\u5316\u6c60\u8fdb\u6c34-\u603b\u6c2e(mg/L)", "\u8fdb\u6c34\u6d41\u91cf(m3/h)", 12, 5600, 6988),
    "plant_b_tn_4h": ("B", "\u603b\u6c2e", "\u603b\u6c2ein", "\u4e8c\u671f\u8fdb\u6c34\u6d41\u91cf", 4, 5239, 6549),
    "plant_b_cod_12h": ("B", "COD", "COD in", "\u4e8c\u671f\u8fdb\u6c34\u6d41\u91cf", 12, 5234, 6543),
}

def archive(name):
    return json.loads((REFERENCE / (name + ".json")).read_text(encoding="utf-8"))

def display_tables(grid):
    a = grid.sort_values(["R2", *KEY], ascending=[False, True, True, True, True])
    a = a.drop_duplicates(["task", "family"])
    keep = grid.R2 >= grid.groupby("task").R2.transform("max") - 0.02
    b = grid.loc[keep].sort_values(["seg_abs_phase_h", "R2", *KEY],
                                  ascending=[True, False, True, True, True, True])
    return a, b.drop_duplicates("task")

def load_task(name, path):
    from core.tasks import TaskData, _load_excel
    plant, target, influent, flow, h, cut, end = TASKS[name]
    raw = _load_excel(path, "real" if plant == "A" else "xy")
    raw = raw.dropna(subset=[target]).reset_index(drop=True)
    if plant == "A":
        raw = raw.iloc[:7000]
    if len(raw) < end + h:
        raise ValueError("Input does not cover the frozen forecast and target rows.")
    y = raw[target].to_numpy(float)
    dataset = "plant_a" if plant == "A" else "plant_b"
    return TaskData(name, dataset, target, h, raw.iloc[:end].copy(), y[h:h+end],
                    y[:end], int(cut * .8), cut, influent, flow)

def run(args):
    import torch
    from config import FINAL_EPOCHS, SEEDS, TREE, TABULAR
    from core.evaluate import compute_metrics
    from core.models import fit_tabular, predict_tabular, get_device
    from core.phase import temporal
    from core.protocol import (apply_arm, comprehensive_slope_bank, cv_compact_search,
                               fit_clean, eliminate, _best_sequence_forced)
    from rank import rank_features

    cell = next(c for c in archive("figure1_grid")
                if [c[k] for k in KEY] == [args.task,args.arm,args.family,args.mode])
    if (args.withhold_anoxic or args.refit_without_anoxic or args.archived_pool) and (args.task,args.arm,args.family,args.mode) != ("plant_a_tn_12h","restricted_target_history","Huber","direct"):
        raise ValueError("The matched all-anoxic deletion is defined only for the displayed direct Huber TN cell.")
    if args.fixed_deletion and (args.task,args.arm,args.family,args.mode) != ("plant_a_tn_12h","restricted_target_history","Huber","direct"):
        raise ValueError("Fixed deletion is defined only for the displayed direct Huber TN cell.")
    task=load_task(args.task,args.input)
    bank,_=comprehensive_slope_bank(task)
    bank,_=apply_arm(bank,task,args.arm)
    plant=TASKS[args.task][0]
    features=[source_feature(f,plant) for f in cell["selected_features"].split(" | ")]
    params=json.loads(cell["params"])
    lookback=cell["lookback"]
    n=task.test_start
    pre=replace(task,raw=task.raw.iloc[:n].copy(),y=task.y[:n].copy(),persistence=task.persistence[:n].copy())
    device=get_device()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.fixed_deletion:
        features=[f for f in features if "\u7f3a\u6c27\u6c60" not in f]
    if args.withhold_anoxic or args.refit_without_anoxic or args.archived_pool:
        bank=bank.drop(columns=[f for f in bank if "\u7f3a\u6c27\u6c60" in f])
    if args.refit_without_anoxic:
        saved=archive("figure2_reselection")
        features=[source_feature(f,plant) for f in saved["selected_features"]]
        params=saved["selected_configuration"]["params"]
    if args.search or args.withhold_anoxic or args.archived_pool:
        if args.archived_pool:
            pool=[source_feature(f,plant) for f in archive("figure2_reselection")["candidate_pool"]]
        else:
            pool,ranking=rank_features(pre,bank,device=torch.device("cpu"),top_k=25,
                                       use_mrmr=False,ranking_train_end=int(pre.val_start*.75),xgb_n_jobs=4)
            if task.target not in bank:
                pool=ranking.feature.tolist()[:25]
            ranking.assign(feature=ranking.feature.map(public_feature)).to_csv(args.output/"ranking.csv",index=False)
        prebank=bank.iloc[:n]
        if cell["protocol_full_sequence"]:
            cache={}
            def best(fs):
                ev=_best_sequence_forced(pre,prebank,args.family,fs,device,cache,args.mode)
                d=asdict(ev)
                return {**d,"weighted_R2":d["val_r2"],"R2_std":d["val_r2_std"]}
            selected,path,_,_=eliminate(pool,best,lambda *_:None)
            features,params,lookback=(selected[k] for k in ["features","params","lookback"])
            display_path=[{**row,"features":" | ".join(map(public_feature,row["features"])),
                           "removed":public_feature(row["removed"])} for row in path]
            pd.DataFrame(display_path).to_csv(args.output/"search_path.csv",index=False)
        else:
            features,selected,_,_=cv_compact_search(
                pre,prebank,args.family,pool,device,args.output/"search_path.csv",
                force_mode=args.mode,protect_floor=False,exhaustive_small_n=args.family not in TREE)
            params,lookback=selected.params,selected.lookback
    x=bank[features].to_numpy()
    target=pre.y-pre.persistence if args.mode=="delta" else pre.y
    if args.family in TABULAR:
        model=fit_tabular(args.family,params,x[:n],target,device)
        pred=predict_tabular(args.family,model,x[n:])
    else:
        estimates=[]
        split=int(n*.8)
        for seed in SEEDS:
            trace=fit_clean(x[:n],target,args.family,int(lookback),params,seed,split,split,n,
                            FINAL_EPOCHS,validation_end=n)
            p,idx,_=fit_clean(x,target,args.family,int(lookback),params,seed,n,n,len(x),trace["selected_epoch"])
            np.testing.assert_array_equal(idx,np.arange(n,len(x)))
            estimates.append(p)
        pred=np.mean(estimates,axis=0)
    if args.mode=="delta":
        pred=pred+task.persistence[n:]
    obs=task.y[n:]
    res={**compute_metrics(obs,pred),**temporal(obs,pred),"features":[public_feature(f) for f in features],"params":params,"lookback":lookback,
         "persistence":{**compute_metrics(obs,task.persistence[n:]),**temporal(obs,task.persistence[n:])}}
    (args.output/"metrics.json").write_text(json.dumps(res,indent=2,ensure_ascii=False),encoding="utf-8")
    pd.DataFrame(dict(origin=np.arange(n,len(x)),observed=obs,prediction=pred,
                      persistence=task.persistence[n:])).to_csv(args.output/"private_predictions.csv",index=False)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    verify=sub.add_parser("verify")
    verify.add_argument("--output",type=Path,default=Path("runs/reporting"))
    fit=sub.add_parser("fit")
    fit.add_argument("--task",choices=TASKS,required=True)
    fit.add_argument("--input",type=Path,required=True)
    fit.add_argument("--family",choices=["Ridge","Huber","XGBoost","LightGBM","GRU","LSTM"],required=True)
    fit.add_argument("--arm",choices=["full_target_history","restricted_target_history"],required=True)
    fit.add_argument("--mode",choices=["direct","delta"],required=True)
    fit.add_argument("--output",type=Path,required=True)
    flags=fit.add_mutually_exclusive_group()
    flags.add_argument("--search",action="store_true")
    flags.add_argument("--withhold-anoxic",action="store_true")
    flags.add_argument("--archived-pool",action="store_true")
    flags.add_argument("--refit-without-anoxic",action="store_true")
    flags.add_argument("--fixed-deletion",action="store_true")
    args=parser.parse_args()
    if args.command=="fit":
        run(args)
        return
    grid=pd.DataFrame(archive("figure1_grid"))
    assert len(grid)==96 and not grid.duplicated(KEY).any()
    args.output.mkdir(parents=True,exist_ok=True)
    for panel, table in zip("ab",display_tables(grid)):
        ref=pd.DataFrame(archive("figure1_panel_"+panel))
        left=table.set_index(KEY).sort_index()
        right=ref.set_index(KEY).sort_index()
        assert left.index.equals(right.index),panel
        np.testing.assert_allclose(left[["R2","seg_abs_phase_h"]],right[["R2","seg_abs_phase_h"]],rtol=0,atol=1e-12)
        write_panel(table,args.output/f"figure1_panel_{panel}.csv")
        print(f"Figure 1{panel}: {len(table)} rows match the archived display.")

if __name__=="__main__":
    main()
