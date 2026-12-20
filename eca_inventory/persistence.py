"""Protocol §7. Positive asymmetry means a larger warm persistence excess."""
import numpy as np
import pandas as pd
from coast import read, save, cells, weights, model, design, counts, stations

SEASONS = dict(DJF=[11,0,1], MAM=[2,3,4], JJA=[5,6,7], SON=[8,9,10], Year=list(range(12)))
BANDS = [(0,25),(25,100),(100,200),(200,300),(300,700)]
LABEL = ["cold","middle","warm"]


def terrain_groups(g):
    yield "All",g
    for lo,hi in BANDS:
        yield str(lo),g[(g.Coast_km>=lo)&(g.Coast_km<hi)]


def resample(t,draws):
    # Repeated start years; one shared calendar draw across the whole network.
    valid = np.isfinite(t[:,0])
    x = np.arange(86)-40.
    f = draws*valid
    n = f.sum(1)
    z = np.nan_to_num(t)
    b = ((f*x)@z-(f@x/n)[:,None]*(f@z))/((f@(x*x))-(f@x)**2/n)[:,None]
    # The intercept shifts both thresholds equally. Sort only valid starts.
    i,j = np.nonzero(f)
    row = np.repeat(i,f[i,j])
    year = np.repeat(j,f[i,j])
    col = np.arange(len(row))-np.repeat(n.cumsum()-n,n)
    values = np.full((len(n),12,n.max()),np.inf)
    values[row,:,col] = z[year]-b[row]*x[year,None]
    ordered = np.sort(values,axis=2)
    def threshold(k):
        q,rem = np.divmod((n-1)*k,3)
        idx = np.arange(len(n))
        low = ordered[idx,:,q]
        high = ordered[idx,:,q+(rem!=0)]
        return (low+(high-low)*(rem[:,None]/3))[:,:,None]
    l,h = threshold(1),threshold(2)
    next_year = np.minimum(year+1,85)
    paired = (year<85)&valid[next_year]
    jan = np.full((len(n),n.max()),np.inf)
    jan[row[paired],col[paired]] = (z[next_year[paired],0]-
                                    b[row[paired],0]*x[next_year[paired]])
    real = np.isfinite(values[:,0])
    dec = np.isfinite(jan)
    def excess(bound,op):
        state = op(values,bound)&real[:,None]
        target = np.roll(state,-1,axis=1)
        target[:,-1] = op(jan,bound[:,0])&dec
        state[:,-1] &= dec
        denom = np.broadcast_to(n[:,None],state.shape[:2]).copy()
        denom[:,-1] = dec.sum(1)
        with np.errstate(invalid="ignore",divide="ignore"):
            return 100*((state&target).sum(2)/state.sum(2)-target.sum(2)/denom)
    return np.stack([excess(l,np.less),excess(h,np.greater)],axis=-1)


def simulate(g,a,expected):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([19402025,7])))
    draws = np.vstack([np.ones(86),counts(5,rng)]).astype(int)
    idx = pd.MultiIndex.from_product([g.STAID,range(1940,2026),range(1,13)])
    temp = a.set_index(["STAID","Year","Month"]).TG_C.reindex(idx).values.reshape(len(g),86,12)
    out = np.empty((len(draws),len(g),12,2))
    for j,t in enumerate(temp):
        out[:,j] = resample(t,draws)
        np.testing.assert_allclose(out[0,j],expected[j],atol=1e-8)
        if j%50==0:
            print("bootstrap",j,flush=True)
    return out


def tables(g,a):
    rows = []
    counts3 = np.zeros((len(g),12,3,3),int)
    series = dict(tuple(a.groupby("STAID")))
    for j,s in enumerate(g.itertuples()):
        t = series[s.STAID].pivot(index="Year",columns="Month",values="Anomaly_C").reindex(range(1940,2026)).values
        low,high = np.nanquantile(t,[1/3,2/3],axis=0)
        cat = np.select([t<low,t>high,np.isnan(t)],[0,2,-1],default=1)
        nxt = np.r_[cat.ravel()[1:],-1].reshape(cat.shape)
        for m in range(12):
            mask = (cat[:,m]>=0)&(nxt[:,m]>=0)
            assert mask.sum()==(s.Pairs if m==11 else s.Full_years)
            mat = counts3[j,m]
            np.add.at(mat,(cat[mask,m],nxt[mask,m]),1)
            rows.append(dict(Dataset=s.Dataset,STAID=s.STAID,Month=m+1,Target=m%12+2 if m<11 else 1,
                             Low=low[m],High=high[m],Pairs=mat.sum(),
                             **{f"{v}_{w}":mat[i,k] for i,v in enumerate(LABEL) for k,w in enumerate(LABEL)}))
    start = counts3.sum(3)
    target = counts3.sum(2)
    total = start.sum(2)
    cond = 100*counts3/start[:,:,:,None]
    base = 100*target/total[:,:,None]
    e = (np.diagonal(cond,axis1=2,axis2=3)-base)[:,:,[0,2]]
    for k,i in enumerate((0,2)):
        for row,v in zip(rows,e[:,:,k].flat):
            row[LABEL[i]+"_pp"] = v
    return rows,counts3,cond,base,e
