"""Run after analyze.py. All probability values in percent, differences in pp."""
import numpy as np
from persistence import (read,save,stations,cells,weights,design,model,terrain_groups,
                         tables,simulate,SEASONS,LABEL)


def run():
    data = read("anomalies")
    records,summary,transitions,intervals = [],[],[],[]
    for key,g in stations().groupby("Dataset",sort=False):
        g = g.reset_index(drop=True)
        a = data[data.Dataset==key]
        rows,n,p,base,excess = tables(g,a)
        records.extend(rows)
        groups = dict(SEASONS,**{str(i+1):[i] for i in range(12)})
        coef = model(design(g),weights(cells(g)))[1]
        for band,h in terrain_groups(g):
            idx = h.index.values
            w = weights(cells(h))
            for period,months in groups.items():
                meta = dict(Dataset=key,Band=band,Period=period,Stations=len(h),Cells=len(np.unique(cells(h))))
                raw = n[idx][:,months].sum(axis=(0,1))
                avg = np.einsum("i,ijk->jk",w,p[idx][:,months].mean(1))
                freq = w@base[idx][:,months].mean(1)
                for i,v in enumerate(LABEL):
                    for j,u in enumerate(LABEL):
                        transitions.append(dict(**meta,Start=v,Target=u,Both=raw[i,j],Starts=raw[i].sum(),
                            Targets=raw[:,j].sum(),Pairs=raw.sum(),Conditional=avg[i,j],Base=freq[j],
                            Excess=avg[i,j]-freq[j]))
                cold,warm = avg[0,0]-freq[0],avg[2,2]-freq[2]
                summary.append(dict(**meta,Cold=avg[0,0],Cold_base=freq[0],Cold_pp=cold,
                                    Warm=avg[2,2],Warm_base=freq[2],Warm_pp=warm,Asymmetry=warm-cold))
        save("persistence_station",records)
        save("persistence_summary",summary)
        save("persistence_matrix",transitions)
        if key!="NB":
            continue
        sim = simulate(g,a,excess)
        def report(band,period,values):
            for effect,x in zip(["Cold","Warm","Asymmetry"],[values[:,0],values[:,1],values[:,1]-values[:,0]]):
                ok = np.isfinite(x[1:])
                lo,hi = np.quantile(x[1:][ok],[.025,.975])
                intervals.append(dict(Band=band,Period=period,Effect=effect,Estimate=x[0],Low=lo,High=hi,Failed=5000-ok.sum()))
        for period,months in dict(groups,DJF_minus_JJA=[]).items():
            v = (sim[:,:,months].mean(2) if months else
                 sim[:,:,SEASONS["DJF"]].mean(2)-sim[:,:,SEASONS["JJA"]].mean(2))
            for band,h in terrain_groups(g):
                report(band,period,np.einsum("i,bij->bj",weights(cells(h)),v[:,h.index]))
            report("per100km",period,np.einsum("i,bij->bj",coef,v))
        save("persistence_intervals",intervals)


if __name__=="__main__":
    run()
