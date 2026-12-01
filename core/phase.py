import numpy as np

def temporal(a,b):
 lags=[]
 for start in range(0,len(a)-167,168):
  aa=a[start:start+168];bb=b[start:start+168];rr=[]
  for s in range(-24,25):
   x,z=(aa[-s:],bb[:s]) if s<0 else ((aa[:-s],bb[s:]) if s>0 else (aa,bb))
   rr.append(np.corrcoef(x,z)[0,1])
  lags.append(int(np.nanargmax(rr))-24)
 return {'mean_signed_lag_h':float(np.mean(lags)),'mean_absolute_offset_h':float(np.mean(np.abs(lags))),'segment_lags_h':lags}
