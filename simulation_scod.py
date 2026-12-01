"""Figure S3 SCOD: development grid, fixed refit, permutation importance and SHAP."""
import argparse
import copy
from itertools import product
import json
from pathlib import Path
import random
import numpy as np
import pandas as pd
import shap
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import r2_score
from sklearn.preprocessing import MinMaxScaler
from core.phase import temporal
from core.evaluate import compute_metrics

def simulate(frame,out):
    ref=Path(__file__).parent/"reference/simulation_channels.json"
    features=json.loads(ref.read_text(encoding="utf-8"))
    names=[c for c in features if c!="scod77"]+["scod77"]
    d=frame[names]
    def windows(part,sx,sy,win,warm=None):
        m=np.column_stack([sx.transform(part.iloc[:,:-1]),sy.transform(part.iloc[:,[-1]])]).astype("float32")
        rows=np.arange(win+7 if warm is None else warm,len(part))
        x=np.stack([m[t-8-win+1:t-8+1] for t in rows])
        return torch.from_numpy(x),torch.from_numpy(m[rows,-1]),rows
    class Model(nn.Module):
        def __init__(self,hid,layers):
            super().__init__()
            self.rnn=nn.LSTM(len(names),hid,layers,batch_first=True,dropout=.1 if layers==2 else 0)
            self.head=nn.Linear(hid,1)
        def forward(self,x):
            return self.head(self.rnn(x)[0][:,-1,:])
    def fit(train,win,hid,layers,val=None,epochs=20):
        random.seed(42);np.random.seed(42);torch.manual_seed(42)
        sx=MinMaxScaler().fit(train.iloc[:,:-1]);sy=MinMaxScaler().fit(train.iloc[:,[-1]])
        x,y,_=windows(train,sx,sy,win)
        if val is not None:
            vx,vy,_=windows(val,sx,sy,win,31)
        loader=DataLoader(TensorDataset(x,y),batch_size=64,shuffle=True)
        model=Model(hid,layers)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=1e-4)
        loss=nn.SmoothL1Loss(beta=.5)
        best_score=float("inf");wait=0
        for epoch in range(1,epochs+1):
            model.train()
            for a,b in loader:
                optimizer.zero_grad()
                loss(model(a).squeeze(-1),b).backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
            if val is not None:
                model.eval()
                with torch.no_grad():
                    p=model(vx).squeeze(-1)
                    score=float(loss(p,vy))
                if score<best_score-1e-7:
                    best_score=score;wait=0
                    selected=dict(epoch=epoch,r2=float(r2_score(vy.numpy(),p.numpy())))
                else:
                    wait+=1
                    if wait==4:
                        break
        return (model.eval(),sx,sy,x) if val is None else selected
    grid=[]
    for win,hid,layers in list(product((8,12,16,24),(32,48,64),(1,)))+[(12,48,2),(16,48,2),(24,48,2)]:
        folds=[fit(d.iloc[:lo],win,hid,layers,d.iloc[lo:hi]) for lo,hi in [(4200,5600),(5600,6300)]]
        r=np.array([f["r2"] for f in folds]);w=np.array([.35,.65]);m=float(w@r)
        grid.append(dict(win=win,hidden=hid,layers=layers,folds=folds,score=m-.1*np.sqrt(w@((r-m)**2))))
    selected=max(grid,key=lambda a:a["score"])
    win=selected["win"]
    model,sx,sy,x=fit(d.iloc[:6300],win,selected["hidden"],selected["layers"],epochs=selected["folds"][-1]["epoch"])
    tx,_,rows=windows(d.iloc[6300:],sx,sy,win,37)
    obs=d.scod77.iloc[6300+rows].to_numpy()
    def predict(x):
        with torch.no_grad():
            return sy.inverse_transform(model(x).numpy()).ravel()
    p=predict(tx)
    stats={**compute_metrics(obs,p),**temporal(obs,p)}
    ranks=[]
    rng=np.random.default_rng(42)
    for j,key in enumerate(names):
        delta=[]
        for _ in range(6):
            perm=tx.clone();perm[:,:,j]=tx[rng.permutation(len(tx)),:,j]
            delta.append(compute_metrics(obs,predict(perm))["RMSE"]-stats["RMSE"])
        ranks.append(dict(feature="scod77_history" if key=="scod77" else key,importance=float(np.mean(delta))))
    pd.DataFrame(ranks).sort_values("importance",ascending=False).to_csv(out/"permutation.csv",index=False)
    sv=np.asarray(shap.GradientExplainer(model,x[-80:]).shap_values(tx[:160],nsamples=200,rseed=42))
    if sv.ndim==4 and sv.shape[-1]==1:
        sv=sv[...,0]
    pd.DataFrame(dict(feature=[r["feature"] for r in ranks],importance=np.abs(sv).mean(axis=(0,1)))).sort_values("importance",ascending=False).to_csv(out/"shap.csv",index=False)
    (out/"summary.json").write_text(json.dumps(dict(metrics=stats,selected=selected,grid=grid),indent=2),encoding="utf-8")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(3);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    frame=pd.read_csv(args.input).set_index("simulation_hour")
    assert list(frame.index)==list(range(120,7120))
    simulate(frame,args.output)
