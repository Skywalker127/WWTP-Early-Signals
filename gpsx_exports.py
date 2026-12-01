"""Prepare authorized GPS-X exports; optionally audit the calibration panels."""
import argparse
import json
from pathlib import Path
import numpy as np
import openpyxl
import pandas as pd

REF=Path(__file__).parent/"reference"
HOURS=pd.Index(range(120,7120),name="simulation_hour")

def prepare(export,forcing,sheet,kind,export_sheet="dynamic_output"):
    output=pd.read_excel(export,sheet_name=export_sheet).iloc[1:].reset_index(drop=True)
    output=output.loc[HOURS].apply(pd.to_numeric,errors="coerce")
    output.index=HOURS
    inp=pd.read_excel(forcing,sheet_name=sheet).iloc[1:].apply(pd.to_numeric,errors="coerce")
    inp=inp.dropna(subset=["t"])
    raw=inp.pop("t").to_numpy()*24
    hours=np.rint(raw)
    if np.max(abs(raw-hours))>=.01:
        raise ValueError("Forcing timestamps are not on the hourly grid.")
    inp.index=hours.astype(int)
    if not inp.index.is_unique:
        raise ValueError("Duplicate forcing hours.")
    if kind=="s3":
        if not HOURS.isin(inp.index).all():
            raise ValueError("Figure S3 forcing must cover every analysis hour.")
        state=["scod77","tn77","scod57","snh57"]
        channels=json.loads((REF/"simulation_channels.json").read_text(encoding="utf-8"))
        d=output[state].join(inp[[c for c in channels if c not in state]])[channels]
        if not np.isfinite(d.to_numpy()).all():
            raise ValueError("Nonfinite Figure S3 input.")
        return d
    for c in inp:
        output[c]=inp[c].reindex(HOURS)
    return output

def calibration(observed,export,observed_sheet,export_sheet="dynamic_output"):
    spec=json.loads((REF/"figure3_calibration.json").read_text(encoding="utf-8"))
    def rows(path,sheet,maxcol):
        book=openpyxl.load_workbook(path,data_only=True,read_only=True)
        try:
            return list(book[sheet].iter_rows(max_row=7122,max_col=maxcol,values_only=True))
        finally:
            book.close()
    old,new=rows(observed,observed_sheet,57),rows(export,export_sheet,64)
    def col(table,name,ranges):
        j=table[0].index(name)
        v=[table[i-1][j] for start,end in ranges for i in range(start,end+1)]
        return np.asarray([float(x) if isinstance(x,(int,float)) else np.nan for x in v])
    out={}
    for letter,m,s in [("(a)","\u51fa\u6c34 SCOD","scod77"),("(b)","\u51fa\u6c34\u603b\u6c2e(mg/l)","tn77")]:
        a,b=[col(t,c,[spec["row_range"]]) for t,c in [(old,m),(new,s)]]
        good=np.isfinite(a)&np.isfinite(b)&(a!=0)
        out[letter]={"MAPE":float(np.abs((b[good]-a[good])/a[good]).mean()*100),"n":len(a)}
    for offset,season in [(0,"non_winter_rows"),(4,"winter_rows")]:
        pairs=[("\u897f\u597d\u6c27\u6c602-COD(mg/L)","scodl40(1)"),("\u897f\u7f3a\u6c27\u6c60-\u603b\u6c2e(mg/L)","snh57"),
               ("\u897f\u597d\u6c27\u6c602-\u6c28\u6c2e(mg/L)","snhl40(3)"),("\u897f\u597d\u6c27\u6c602-\u603b\u78f7(mg/L)","spl40(3)")]
        for i,(m,s) in enumerate(pairs):
            stats={}
            for label,data,key in [("observed",old,m),("simulated",new,s)]:
                x=col(data,key,spec[season])
                stats.update({label+"_median":float(np.nanmedian(x)),label+"_n":int(np.isfinite(x).sum()),
                              label+"_iqr":float(np.subtract(*np.nanpercentile(x,[75,25])))})
            out["("+chr(99+i+offset)+")"]=stats
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="kind",required=True)
    for command in ["cross","s3","calibration"]:
        ap=sub.add_parser(command)
        ap.add_argument("--export",type=Path,required=True)
        ap.add_argument("--export-sheet",default="dynamic_output")
        ap.add_argument("--output",type=Path,required=True)
        if command=="calibration":
            ap.add_argument("--observed",type=Path,required=True)
            ap.add_argument("--sheet",default="calibration_observations")
        else:
            ap.add_argument("--forcing",type=Path,required=True)
            ap.add_argument("--sheet",default="hourly_forcing")
    a=p.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.kind=="calibration":
        a.output.write_text(json.dumps(calibration(a.observed,a.export,a.sheet,a.export_sheet),indent=2),encoding="utf-8")
    else:
        prepare(a.export,a.forcing,a.sheet,a.kind,a.export_sheet).to_csv(a.output)

if __name__=="__main__":
    main()
