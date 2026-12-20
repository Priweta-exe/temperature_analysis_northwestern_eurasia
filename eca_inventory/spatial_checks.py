"""Spatial sensitivity and regression diagnostics. Pass the original data directory."""
import sys
from zipfile import ZipFile
import numpy as np
import pandas as pd
from audit import daily
from analyze import calculate, monthly
from coast import (THIN, LABELS, TARGETS, read, save, model, stations, weights,
                   cells, point, design, project, bootstrap, counts, Path)


def pilot(data):
    g = read("geography").query("Pilot_km<=10 and Pairs_NB>=50").copy()
    with ZipFile(data/"nonblend.zip") as archive:
        for i,s in g.iterrows():
            tg,_,full = daily(archive,int(s.STAID),int(s.SOUID),{})
            _,rows = calculate("NB",int(s.STAID),full,monthly(tg,full))
            r = np.array([a["r"] for a in rows])
            g.loc[i,["R","W","S","FebApr"]] = [r[:12].mean(),r[[11,0,1]].mean(),
                                                r[5:8].mean(),r[13]]
    g["SW"] = g.S-g.W
    g[["X","Y"]] = project(g.Longitude.values,g.Latitude.values)
    return g


def run(data):
    s = stations()
    rows, water, bins, diagnostics = [], [], [], []
    for key,g in s.groupby("Dataset",sort=False):
        c = cells(g)
        w = weights(c)
        np.testing.assert_allclose(w,g.Weight,atol=1e-9)
        x = design(g)
        baseline = point(g,w)
        def record(name,h,grid=None):
            z = cells(h) if grid is None else grid
            est = point(h,weights(z))
            occupied = cells(h) if name=="equal" else z
            rows.append(dict(Dataset=key,Test=name,N=len(h),Cells=len(np.unique(occupied)),
                             **dict(zip(LABELS,est)),**dict(zip(["Delta_"+l for l in LABELS],est-baseline))))
        record("main",g)
        record("equal",g,np.arange(len(g)))
        for size,dx,dy in [(50,0,0),(200,0,0),(100,50,0),(100,0,50),(100,50,50)]:
            record(f"grid_{size}_{dx}_{dy}",g,cells(g,size,dx,dy))
        arctic = (g.Latitude>=74)|(g.Longitude<0)|g.STAID.isin([2959,8058])
        dk = g.Country=="DK"
        for name,drop in [("no_islands",arctic),("no_DK",dk),("neither",arctic|dk),
                          ("within300",g.Coast_km>300),("within200",g.Coast_km>200),
                          ("no_RU",g.Country=="RU")]:
            record(name,g[~drop])
        if key=="NB":
            record("with_pilot",pd.concat([g,pilot(data)],ignore_index=True))
        blocks = cells(g,200)
        for i in np.unique(blocks):
            record(f"omit_{i}",g[blocks!=i])
        groups = [np.flatnonzero(c==i) for i in np.unique(c)]
        draws = np.column_stack([THIN.choice(idx,1000) for idx in groups])
        for i,idx in enumerate(draws):
            record(f"thin_{i}",g.iloc[idx])
        for col in ["Sea_50","Sea_100","Lake_50","Lake_100"]:
            z = np.column_stack([x,10*g[col]])
            fit = model(z,w)@g.R.values
            water.append(dict(Dataset=key,Variable=col,Coast=fit[1],Per10pp=fit[-1],
                              RMSE=np.sqrt(w@((g.R.values-z@fit)**2))))
        for lo,hi in [(0,25),(25,100),(100,200),(200,300),(300,700)]:
            h = g[(g.Coast_km>=lo)&(g.Coast_km<hi)]
            bins.append(dict(Dataset=key,From=lo,To=hi,N=len(h),Cells=len(np.unique(cells(h))),
                             **dict(zip(TARGETS,weights(cells(h))@h[TARGETS].values))))
        d = g[["Dataset","STAID","Station","Country","Coast_km","Latitude","Elevation_m"]].copy()
        for col in TARGETS:
            b = model(x,w)@g[col].values
            d[col] = g[col]
            d[col+"_residual"] = g[col]-x@b
            d[col+"_adjusted"] = g[col]-x[:,2:]@b[2:]
            d[col+"_line"] = x[:,:2]@b[:2]
        diagnostics.append(d)
    save("spatial_checks",rows)
    save("water_models",water)
    save("distance_groups",bins)
    save("diagnostics",pd.concat(diagnostics))
    g = s[s.Dataset=="NB"]
    a = read("anomalies").query("Dataset=='NB'")
    draws = counts(5)
    results = []
    for name,w in [("equal",np.ones(len(g))/len(g)),("50",weights(cells(g,50))),
                   ("200",weights(cells(g,200)))]:
        vals = bootstrap(g,a,draws,w)
        for label,v in zip(LABELS,vals.T):
            low,high = np.quantile(v,[1/120,119/120])
            results.append(dict(Test=name,Effect=label,Low=low,High=high))
    save("weight_intervals",results)


if __name__=="__main__":
    run(Path(sys.argv[1]))
