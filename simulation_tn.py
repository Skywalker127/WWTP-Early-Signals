"""Figure S3 TN: two-fold lookback selection and final ensemble."""
import argparse, copy, json, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

def phase(a,b):
 shifts=[]
 for start in range(0,len(a)-167,168):
  x=np.array(a[start:start+168]);z=np.array(b[start:start+168]);rs=[]
  for t in range(-24,25):
   aa,bb=(x[-t:],z[:t]) if t<0 else ((x[:-t],z[t:]) if t>0 else (x,z))
   rs.append(np.corrcoef(aa,bb)[0,1])
  shifts.append(int(np.nanargmax(rs))-24)
 return {'phase_offset_h':float(np.mean(np.abs(shifts))),'segment_offsets_h':[abs(v) for v in shifts]}

def run(data, out):
    H, width = 8, 48
    base=[k for k in data if k not in ['scod57','snh57','tn77']]
    features=[base,base+['snh57']]
    class Model(nn.Module):
        def __init__(self,d):
            super().__init__()
            self.lstm=nn.LSTM(d,width,batch_first=True)
            self.head=nn.Linear(width,1)
        def forward(self,x):
            return self.head(self.lstm(x)[0][:,-1])

    def arrays(d,scale,win,start):
        v=scale.transform(d).astype('f')
        indexes=np.arange(start,len(v))
        origin=indexes-H
        x=np.stack([v[i-win+1:i+1] for i in origin])
        assert origin[0]-win+1>=0
        return torch.from_numpy(x),torch.from_numpy(v[indexes,-1]),indexes

    def fit(x,y,seed,val=None,max_epochs=20):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        net=Model(x.shape[-1])
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=1e-4)
        err=nn.SmoothL1Loss(beta=.5)
        loader=DataLoader(TensorDataset(x,y),batch_size=64,shuffle=True)
        best=1e6
        wait=0
        for ep in range(1,max_epochs+1):
            net.train()
            for a,b in loader:
                opt.zero_grad()
                err(net(a).squeeze(-1),b).backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
            if val is None:
                continue
            net.eval()
            with torch.no_grad():
                p=net(val[0]).squeeze(-1)
                v=float(err(p,val[1]))
            if v<best-1e-7:
                best=v
                checkpoint=ep
                score=float(r2_score(val[1].numpy(),p.numpy()))
                wait=0
            else:
                wait+=1
                if wait==4: break
        net.eval()
        return net if val is None else {'epoch':checkpoint,'r2':score,'loss':best}

    fold_limits=[(4200,5600),(5600,6300)]
    lookbacks=[8,12,16,24]
    val_start=max(lookbacks)+H-1
    weights=np.array([.35,.65])
    scores=[]
    for win in lookbacks:
        results=[]
        for arm,inputs in enumerate(features):
            d=data[inputs+['tn77']].iloc[:6300]
            rows=[]
            for a,b in fold_limits:
                scaler=MinMaxScaler().fit(d.iloc[:a])
                x,y,_=arrays(d.iloc[:a],scaler,win,win+H-1)
                xv,yv,_=arrays(d.iloc[a:b],scaler,win,val_start)
                rows.append(fit(x,y,42,val=(xv,yv)))
            rs=np.array([item['r2'] for item in rows])
            mean=float(np.dot(weights,rs))
            score=mean-.1*float(np.sqrt(np.dot(weights,(rs-mean)**2)))
            results.append({'arm':['no_anoxic','with_snh57'][arm],'score':score,'folds':rows})
        record={'lookback_h':win,'validation':results,'mean_score':float(np.mean([q['score'] for q in results]))}
        scores.append(record)
        print('SEARCH',json.dumps(record),flush=True)
    best=max(scores,key=lambda x:x['mean_score'])
    (out/'validation.json').write_text(json.dumps({'windows_h':lookbacks,'folds':fold_limits,'score_rule':'average of both arms, each scored by weighted fold R² less 0.1 times weighted population standard deviation','selected':best,'candidates':scores},indent=2))
    print('SELECTED',json.dumps(best),flush=True)

    class Ensemble(nn.Module):
        def __init__(self,nets):
            super().__init__()
            self.nets=nn.ModuleList(nets)
        def forward(self,x):
            return torch.stack([net(x) for net in self.nets]).mean(dim=0)

    outcomes=[]
    for arm,inputs in enumerate(features):
        d=data[inputs+['tn77']]
        win=best['lookback_h']
        config=best['validation'][arm]
        final_epochs=config['folds'][-1]['epoch']
        scaler=MinMaxScaler().fit(d.iloc[:6300])
        x,y,_=arrays(d.iloc[:6300],scaler,win,win+H-1)
        tx,ty,idx=arrays(d.iloc[6300:],scaler,win,val_start)
        ref=d.tn77.iloc[6300+idx].to_numpy()
        seeds=[42,43,44]
        nets=[fit(x,y,s,max_epochs=final_epochs) for s in seeds]
        net=Ensemble(nets).eval()
        def predict(model,a):
            with torch.no_grad():
                pred=np.concatenate([model(block).numpy().reshape(-1) for block in a.split(64)])
            return (pred-scaler.min_[-1])/scaler.scale_[-1]
        def metrics(pred):
            return {'R2':float(r2_score(ref,pred)), 'MAE':float(mean_absolute_error(ref,pred)), 'RMSE':float(np.sqrt(mean_squared_error(ref,pred))),**phase(ref,pred)}
        preds=predict(net,tx)
        ens=metrics(preds)
        members={s:metrics(predict(m,tx)) for s,m in zip(seeds,nets)}
        task=out/config['arm']
        task.mkdir(exist_ok=True)
        pd.DataFrame({'test_segment_row_index':idx,'target_simulation_hour':6420+idx,'forecast_origin_simulation_hour':6420+idx-H,
                      'gpsx_output':ref,'lstm_forecast':preds,'residual':ref-preds}).to_csv(task/'test_predictions.csv',index=False)
        labs=inputs+['tn77_history']
        rng=np.random.default_rng(42)
        ranks=[]
        for j,label in enumerate(labs):
            delta=[]
            for _ in range(6):
                txp=tx.clone()
                txp[:,:,j]=tx[rng.permutation(len(tx)),:,j]
                delta.append(float(np.sqrt(mean_squared_error(ref,predict(net,txp))))-ens['RMSE'])
            ranks.append({'feature':label,'importance':np.mean(delta),'std':np.std(delta)})
        pi=pd.DataFrame(ranks).sort_values('importance',ascending=False).reset_index(drop=True)
        pi.insert(0,'rank',np.arange(1,len(pi)+1))
        pi.to_csv(task/'permutation_importance.csv',index=False)
        import shap
        sv=np.asarray(shap.GradientExplainer(net,x[-80:]).shap_values(tx[:160],nsamples=200,rseed=42))
        if sv.ndim==4 and sv.shape[-1]==1:
            sv=sv[...,0]
        assert sv.shape==(160,win,len(labs))
        sh=pd.DataFrame({'feature':labs,'importance':np.abs(sv).mean(axis=(0,1))}).sort_values('importance',ascending=False).reset_index(drop=True)
        sh.insert(0,'rank',np.arange(1,len(sh)+1))
        sh.to_csv(task/'shap_importance.csv',index=False)
        outcome={'arm':config['arm'],'epochs':final_epochs,'sequence_count':len(ref),'ensemble':ens,'seeds':members,
                 'snh57_permutation':pi[pi.feature=='snh57'].to_dict('records'),
                 'snh57_shap':sh[sh.feature=='snh57'].to_dict('records')}
        outcomes.append(outcome)
        print('FINAL',json.dumps(outcome),flush=True)

    (out/'summary.json').write_text(json.dumps({'selection':best,'outcomes':outcomes,'test_start_offset':val_start,'seed_list':[42,43,44],
                                              'simulation_hours':[120,7119],'horizon_h':H},indent=2))

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    frame=pd.read_csv(args.input).set_index('simulation_hour')
    assert list(frame.index)==list(range(120,7120))
    keys=json.loads((Path(__file__).parent/'reference/simulation_channels.json').read_text())
    run(frame[keys],args.output)
