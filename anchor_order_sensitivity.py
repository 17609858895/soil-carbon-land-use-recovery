"""Re-score the frozen predictions on strictly ordered common target sets."""
from pathlib import Path
import numpy as np
import pandas as pd
from common import load
ROOT=Path(__file__).resolve().parents[1]
def run():
    data=load()
    out=[]
    for mode,keys,order,kmax in [
        ("time",["ID","Lat","Lon","Upper","Lower","LUC"],"Time",3),
        ("depth",["ID","Lat","Lon","LUC","Time"],"Upper",2)]:
        rows=data.sort_values(keys+[order]).copy()
        rows["rank"]=rows.groupby(keys,sort=False).cumcount()
        target=pd.read_csv(ROOT/"results"/f"15_fewshot_targets_{mode}.csv")
        for k in range(1,kmax+1):
            anchors=rows[rows["rank"]<k].groupby(keys)[order].max().rename("boundary")
            target=target.join(anchors.rename(f"boundary{k}"),on=keys,validate="many_to_one")
        for k in range(1,kmax+1):
            strict=target[order]>target[f"boundary{k}"]
            common=target[order]>target[f"boundary{kmax}"]
            for name,subset in [("All ordered records",target),("Strict common targets",target[common])]:
                def r2(col):
                    return 1-((subset.y-subset[col])**2).sum()/((subset.y-subset.y.mean())**2).sum()
                out.append(dict(order=mode,cohort=name,k=k,n=len(subset),ties_all=int((~strict).sum()),studies=subset.ID.nunique(),base=r2("p_Blend"),anchored=r2(f"anch{k}")))
    tab=pd.DataFrame(out)
    tab.to_csv(ROOT/"results"/"25_anchor_order_sensitivity.csv",index=False)
    print(tab.round(3).to_string(index=False))
if __name__=="__main__":run()

