"""Protocol 1.1 H4, and additional station influence checks."""
import json
import numpy as np
from coast import OUT, read, save, cells, weights, design, model, bootstrap, counts, stations


def run():
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([19402025,4])))
    terrain = read("terrain")
    g = stations().query("Dataset=='NB'").merge(
        terrain, on=["STAID","Latitude","Longitude","Elevation_m","Station","Country"],
        validate="one_to_one").sort_values("C_deg",ascending=False).reset_index(drop=True)
    assert sorted(g.STAID)==json.loads((OUT.parent/"samples.json").read_text())["NB"]
    assert np.array_equal(g.Check_height,g.Delta_m.abs()>50)
    a = read("anomalies").query("Dataset=='NB'")
    all_ids = np.arange(len(g))
    flags = g.index[g.Check_height].to_numpy()
    results = []
    effects = ["S","W","SW"]
    for block in (5,3,10):
        draws = np.vstack((np.ones(86),counts(block,rng)))
        # Two distinct years are fitted exactly by a line, so residual
        # correlation cannot be defined even if the years are repeated.
        avail = a.query("Month==1").pivot(index="STAID",columns="Year",values="TG_C")
        ok = avail.reindex(g.STAID).notna().to_numpy()
        unique = (draws>0).astype(float)
        valid = ((unique@ok.T>=3)&(unique[:,:-1]@(ok[:,1:]&ok[:,:-1]).T>=2)).all(axis=1)
        y = np.full((len(draws),len(g),2),np.nan)
        y[valid] = bootstrap(g,a,draws[valid],seasonal=True)
        np.testing.assert_allclose(y[0],g[["S","W"]].values,atol=2e-8)

        def fit(test,drop=(),col="C_deg",size=100,equal=False,sea=False):
            idx = np.setdiff1d(all_ids,drop)
            h = g.iloc[idx]
            cell = cells(h,size)
            w = np.ones(len(h))/len(h) if equal else weights(cell)
            x = np.column_stack((design(h),h[col]/5))
            if sea:
                x = np.column_stack([x,h.Sea_50])
            coef = model(x,w)[4]
            values = np.stack([y[:,idx,k]@coef for k in range(2)],axis=1)
            values = np.column_stack([values,values[:,0]-values[:,1]])
            np.testing.assert_allclose(values[0],np.linalg.lstsq(
                x*np.sqrt(w[:,None]),h[["S","W","SW"]].values*np.sqrt(w[:,None]),
                rcond=None)[0][4],atol=2e-8)
            ok = np.isfinite(values[1:]).all(axis=1)
            row = dict(Test=test,Block=block,N=len(h),Cells=len(np.unique(cell)),
                       Removed=" ".join(map(str,g.loc[list(drop),"STAID"])),
                       Failed=5000-ok.sum(),Max_angle=h[col].max())
            for j,label in enumerate(effects):
                row[label] = values[0,j]
                row[label+"_low"],row[label+"_high"] = np.quantile(values[1:,j][ok],[.025,.975])
            row["Delta_SW"] = row["SW"]-results[0]["SW"] if results else 0
            results.append(row)
            return values

        main = fit("main")
        if block!=5:
            continue
        fit("equal",equal=True)
        for size in (50,200):
            fit(f"grid_{size}",size=size)
        for c in ["C_10km_deg","C_from2km_deg","C_dem_deg","C_rot5_deg"]:
            fit(c,col=c)
        fit("sea50",sea=True)
        fit("no_flags",flags)
        for k in range(1,17):
            fit(f"top_{k}",all_ids[:k])
            fit(f"top_{k}_no_flags",np.union1d(all_ids[:k],flags))
        blocks = cells(g,200)
        for b in np.unique(blocks):
            fit(f"block_{b}",all_ids[blocks==b])
        w = weights(cells(g))
        x = np.column_stack([design(g),g.C_deg/5])
        hat = x@model(x,w)
        diag = g[["STAID","Station","Country","C_deg","Elevation_m","DEM_m","Check_height","S","W","SW"]].copy()
        diag["Leverage"] = hat.diagonal()
        diag["Residual"] = g.SW-hat@g.SW
        adj = np.eye(len(g))-x[:,:4]@model(x[:,:4],w)
        diag["C_partial"] = adj@g.C_deg
        diag["SW_partial"] = adj@g.SW
        info = w*diag.C_partial**2
        diag["Angle_share"] = info/info.sum()
        for i in all_ids:
            v = fit(f"omit_{g.STAID[i]}",[i])
            diag.loc[i,"Without_SW"] = v[0,2]
            diag.loc[i,"Change"] = v[0,2]-main[0,2]
        save("h4_stations",diag)
    save("h4_checks",results)
    assert not any(row["Failed"]>250 for row in results)
    print(len(results),max(row["Failed"] for row in results))


if __name__=="__main__":
    run()
