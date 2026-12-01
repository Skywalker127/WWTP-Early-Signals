"""Publication workflow components extracted from the archived analysis."""
from __future__ import annotations
from pathlib import Path
from itertools import combinations
import math
import re
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from config import (COMPACT_TOLERANCE, EXHAUSTIVE_N_MAX, SEARCH_STOP_DROP, SEQUENCE,
                    TABULAR, BATCH_SIZE, PATIENCE, SEQUENCE_LR, SEQUENCE_WEIGHT_DECAY)
from core.models import SequenceModel, _sequence_arrays, get_device, set_seed
from core.evaluate import lookback_candidates
from config import SEQUENCE_PARAMS
import search as _search
from search import (PathStep, _protected_floor,
                    _best_tabular_config, SEQ_REOPT_INTERVAL)
from core.features import build_v3_bank
from core.headers import public_feature

TARGET_SMOOTH = re.compile(r"^target_(ewma|roll_mean|ewma_slope)_(\d+)$")


def _best_sequence_forced(task, bank, family, features, device,
                          eval_cache=None, force_mode=None):
    """`search._best_sequence_config` with the mode loop made a parameter.

    Upstream hard-codes both modes and `_best_config` never forwards
    `force_mode` on the sequence branch, so a forced mode would be ignored.
    Cache key, grid order and tie-break are left exactly as upstream.
    """
    modes = (force_mode,) if force_mode is not None else ("direct", "delta")
    best: tuple[float, object] = (-np.inf, None)
    feature_key = frozenset(features)
    for lookback in lookback_candidates(task):
        for mode in modes:
            for params in SEQUENCE_PARAMS[family]:
                cache_key = (feature_key, family, mode,
                             (lookback, _search._params_key(params)))
                eval_result = (eval_cache.get(cache_key)
                               if eval_cache is not None else None)
                if eval_result is None:
                    result = _search._eval_sequence(
                        task, bank, family, mode, lookback, params, features,
                        device)
                    eval_result = _search.EvalResult(
                        mode=mode, params=dict(params), lookback=lookback,
                        robust_score=result["Robust_score"],
                        val_r2=result["R2"], val_r2_std=result["R2_std"])
                    if eval_cache is not None:
                        eval_cache[cache_key] = eval_result
                if eval_result.robust_score > best[0]:
                    best = (eval_result.robust_score, eval_result)
    return best[1]

_best_sequence_config = _best_sequence_forced

def _best_config(task, bank, family, features, device, fixed_eval=None,
                 eval_cache=None, force_mode=None):
    if family in SEQUENCE and fixed_eval is None and force_mode is not None:
        return _best_sequence_forced(task, bank, family, features, device, eval_cache, force_mode)
    return _search._best_config(task, bank, family, features, device, fixed_eval, eval_cache, force_mode)


def comprehensive_slope_bank(task: TaskData) -> tuple[pd.DataFrame, dict]:
    bank = build_v3_bank(task, ewma_with_lags=False, row_limit=len(task.y))
    old_n = bank.shape[1]
    scales = sorted({task.horizon // 2, task.horizon, 2 * task.horizon})
    sources = [c for c in task.raw if c != task.target]
    added = []
    for source in sources:
        values = task.raw[source]
        for scale in scales:
            feature = f"{source}__slope{scale}"
            slope = values.diff(scale) / scale
            if slope.std(skipna=True) > 1e-10:
                bank[feature] = slope
                added.append(feature)
    return bank, {"old_bank_n": old_n, "new_bank_n": bank.shape[1],
                  "uniform_process_slope_scales": scales,
                  "uniform_process_slope_sources": sources,
                  "uniform_process_slope_features": added}

def apply_arm(bank: pd.DataFrame, task: TaskData, arm: str) -> tuple[pd.DataFrame, dict]:
    if arm == "full_target_history":
        return bank.copy(), {"removed_target_features": [],
                             "retained_target_features": [c for c in bank if c.startswith("target_")]}
    threshold = 2 * task.horizon
    target_derived = [c for c in bank if c.startswith("target_")]
    keep = [c for c in target_derived
            if (match := TARGET_SMOOTH.match(c)) and int(match.group(2)) >= threshold]
    removed = [task.target] + [c for c in target_derived if c not in keep]
    out = bank.drop(columns=removed)
    return out, {"target_rule_threshold": threshold,
                 "target_rule": "retain target EWMA/rolling-mean/EWMA-slope span >= 2*H; remove current, point lags, deltas, current-minus-EWMA, and shorter smoothers",
                 "removed_target_features": removed,
                 "retained_target_features": keep}

def cv_compact_search(task, bank, family, pool, device, checkpoint: Path,
                      force_mode: str | None = None,
                      protect_floor: bool = False,
                      exhaustive_small_n: bool = True):
    """P1 ICS, with the test/fallback phase deliberately omitted."""
    cache = {}
    protected = _protected_floor(task, pool) if protect_floor else set()
    initial = _best_config(task, bank, family, pool, device, eval_cache=cache,
                           force_mode=force_mode)
    path = [PathStep(len(pool), list(pool), initial.mode, initial.lookback,
                     initial.robust_score, initial.val_r2, "initial")]
    current, current_eval = list(pool), initial
    path_best, accepted = initial.robust_score, 0

    def checkpoint_path():
        pd.DataFrame([{
            "n_features": p.n_features, "stage": p.stage, "removed": public_feature(p.removed or ""),
            "mode": p.mode, "lookback": p.lookback if p.lookback is not None else "",
            "robust_score": p.robust_score, "weighted_R2": p.val_r2,
            "features": " | ".join(map(public_feature,p.features)),
        } for p in path]).to_csv(checkpoint, index=False, encoding="utf-8-sig")

    checkpoint_path()
    while len(current) > 1:
        best_score, best_remove, best_retained, best_eval = -np.inf, None, None, None
        for feat in current:
            if feat in protected:
                continue
            retained = [f for f in current if f != feat]
            trial = _best_config(task, bank, family, retained, device,
                                 fixed_eval=current_eval if family in SEQUENCE else None,
                                 eval_cache=cache, force_mode=force_mode)
            if trial.robust_score > best_score:
                best_score, best_remove, best_retained, best_eval = (
                    trial.robust_score, feat, retained, trial)
        if best_remove is None or best_score < path_best - SEARCH_STOP_DROP:
            break
        current, accepted = best_retained, accepted + 1
        if family in SEQUENCE and (accepted % SEQ_REOPT_INTERVAL == 0 or len(current) <= 3):
            current_eval = _best_sequence_config(task, bank, family, current, device, cache, force_mode)
        else:
            current_eval = best_eval
        path_best = max(path_best, current_eval.robust_score)
        path.append(PathStep(len(current), list(current), current_eval.mode,
                             current_eval.lookback, current_eval.robust_score,
                             current_eval.val_r2, "removal", best_remove))
        checkpoint_path()
        print(f"  [{task.name}/{family}] n={len(current)} robust={current_eval.robust_score:.6f} removed={public_feature(best_remove)}", flush=True)

    eligible = [p for p in path if p.robust_score >= path_best - COMPACT_TOLERANCE]
    chosen = min(eligible, key=lambda p: (p.n_features, -p.robust_score))
    features = list(chosen.features)
    selected = _best_config(task, bank, family, features, device, eval_cache=cache,
                            force_mode=force_mode)
    if exhaustive_small_n and family in TABULAR and len(features) <= EXHAUSTIVE_N_MAX:
        for subset in combinations(pool, len(features)):
            trial = _best_tabular_config(task, bank, family, list(subset), device, cache,
                                         force_mode=force_mode)
            if trial.robust_score > selected.robust_score:
                features, selected = list(subset), trial
    return features, selected, path, initial

def prepare_arrays(matrix,pretest_target,lookback,train_end):
    """No post-pretest target is passed or available to this function."""
    if train_end>len(pretest_target):raise ValueError('Requested targets beyond supplied pre-test labels')
    imputer=SimpleImputer(strategy='median');scaler=MinMaxScaler()
    train_matrix=imputer.fit_transform(matrix[:train_end]);scaler.fit(train_matrix)
    transformed=scaler.transform(imputer.transform(matrix)).astype(np.float32)
    target_scaler=MinMaxScaler();target_scaler.fit(pretest_target[:train_end].reshape(-1,1))
    # Dummy values beyond the pre-test boundary are NEVER real held-out labels.
    target=np.zeros(len(matrix),dtype=np.float32)
    target[:len(pretest_target)]=target_scaler.transform(pretest_target.reshape(-1,1)).ravel()
    xs,ys,ends=_sequence_arrays(transformed,target,lookback)
    return xs,ys,ends,target_scaler

def fit_clean(matrix,pretest_target,family,lookback,params,seed,train_end,eval_start,eval_end,epochs,validation_end=None):
    """Fixed epoch fit, or prefix-validation selection; no test-label argument."""
    set_seed(seed);device=get_device()
    xs,ys,ends,target_scaler=prepare_arrays(matrix,pretest_target,lookback,train_end)
    mask=ends<train_end
    model=SequenceModel(family,matrix.shape[1],params).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=float(params.get('lr',SEQUENCE_LR)),weight_decay=float(params.get('weight_decay',SEQUENCE_WEIGHT_DECAY)))
    loss_fn=nn.SmoothL1Loss(beta=.5)
    loader=DataLoader(TensorDataset(torch.from_numpy(xs[mask]),torch.from_numpy(ys[mask])),batch_size=BATCH_SIZE,shuffle=True,pin_memory=True)
    if validation_end is not None:
        if validation_end>len(pretest_target) or validation_end<=train_end:raise ValueError('Validation outside pre-test prefix')
        vm=(ends>=train_end)&(ends<validation_end)
        vx=torch.from_numpy(xs[vm]).to(device);vy=torch.from_numpy(ys[vm]).to(device)
    history=[];best_loss=math.inf;best_epoch=None;stall=0
    for epoch in range(1,epochs+1):
        model.train()
        for xb,yb in loader:
            xb=xb.to(device,non_blocking=True);yb=yb.to(device,non_blocking=True)
            optimizer.zero_grad(set_to_none=True);loss=loss_fn(model(xb),yb);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
        if validation_end is not None:
            model.eval()
            with torch.no_grad():v_loss=float(loss_fn(model(vx),vy))
            history.append({'epoch':epoch,'validation_loss':v_loss})
            if v_loss<best_loss-1e-6:best_loss=v_loss;best_epoch=epoch;stall=0
            else:
                stall+=1
                if stall>=PATIENCE:break
    if validation_end is not None:
        return {'selected_epoch':best_epoch,'trained_epochs':epoch,'validation_history':history,'validation_start':train_end,'validation_end':validation_end,'max_epochs':epochs,'patience':PATIENCE}
    # Predictions only; the evaluation target is neither passed nor consulted.
    em=(ends>=eval_start)&(ends<eval_end)
    model.eval()
    with torch.no_grad():p=model(torch.from_numpy(xs[em]).to(device)).cpu().numpy()
    return target_scaler.inverse_transform(p.reshape(-1,1)).ravel(),ends[em],{'trained_epochs':epoch,'selected_epoch':epochs,'checkpoint':'last_weight'}

class Paused(Exception):pass

def choose(path):
    path_best=max(s['robust_score'] for s in path)
    eligible=[s for s in path if s['robust_score']>=path_best-COMPACT_TOLERANCE]
    return min(eligible,key=lambda s:(s['n_features'],-s['robust_score']))

def eliminate(pool,best,checkpoint,stop_requested=lambda:False):
    """Pure CV selection. `best` must search the full grid on EVERY call."""
    initial=best(list(pool));path=[];trials=[]
    def step(features,ev,removed=None):
        return {'n_features':len(features),'features':list(features),'mode':ev['mode'],'lookback':ev['lookback'],'params':dict(ev['params']),'robust_score':ev['robust_score'],'weighted_R2':ev['weighted_R2'],'R2_std':ev['R2_std'],'stage':'initial' if removed is None else 'removal','removed':removed or ''}
    path.append(step(pool,initial));current=list(pool);path_best=initial['robust_score']
    checkpoint(path,trials,None)
    while len(current)>1:
        if stop_requested():raise Paused('Pause marker requested')
        winner=None
        # Preserve the original pool/feature iteration order and strict > tie-break.
        for feat in current:
            retained=[f for f in current if f!=feat]
            ev=best(retained)
            trials.append({'from_n':len(current),'removed':feat,'retained':retained,'best_config':ev})
            if winner is None or ev['robust_score']>winner[2]['robust_score']:winner=(feat,retained,ev)
        feat,retained,ev=winner
        if ev['robust_score']<path_best-SEARCH_STOP_DROP:
            terminal={'reason':'best_full_grid_removal_below_path_max_minus_stop_drop','from_n':len(current),'best_trial_score':ev['robust_score'],'path_best':path_best,'threshold':path_best-SEARCH_STOP_DROP}
            checkpoint(path,trials,terminal);return choose(path),path,trials,terminal
        current=retained;path_best=max(path_best,ev['robust_score'])
        path.append(step(current,ev,feat));checkpoint(path,trials,None)
    terminal={'reason':'one_feature_remaining','from_n':1,'path_best':path_best}
    checkpoint(path,trials,terminal);return choose(path),path,trials,terminal
