"""Protocol 1.0: spatial models and common calendar block bootstrap."""
from pathlib import Path
import numpy as np
import pandas as pd
from water import project

OUT = Path(__file__).parent / "protocol"
LABELS = ["H1", "H2", "H3", "Winter", "Summer", "FebApr"]
TARGETS = ["R", "SW", "W", "S", "FebApr"]
BOOT, THIN = [np.random.Generator(np.random.PCG64(s))
              for s in np.random.SeedSequence(19402025).spawn(2)]


def read(name):
    return pd.read_csv(OUT / (name+".csv"), sep=";", decimal=",")


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT / (name+".csv"), sep=";", decimal=",",
                              encoding="utf-8-sig", index=False, float_format="%.9f")


def stations():
    c = read("correlations").query("Variant=='main' and Lag==2 and Month==2")
    s = read("station_results").merge(c[["Dataset","STAID","r"]], on=["Dataset","STAID"],
                                       validate="one_to_one").rename(columns={"r":"FebApr"})
    s["SW"] = s.S - s.W
    s[["X","Y"]] = project(s.Longitude.values, s.Latitude.values)
    return s


def cells(g, size=100, dx=0, dy=0):
    xy = np.floor((g[["X","Y"]].values + [dx,dy])/size)
    return np.unique(xy, axis=0, return_inverse=True)[1].ravel()


def weights(c):
    w = 1/np.bincount(c)[c]
    return w/w.sum()


def design(g):
    return np.column_stack([np.ones(len(g)), g.Coast_km/100, g.Latitude-63, g.Elevation_m/100])


def model(x,w):
    return np.linalg.solve((x.T*w)@x, x.T*w)


def point(g,w):
    return np.r_[-w@g.SW.values, model(design(g),w)[1]@g[TARGETS].values]


def counts(length, rng=BOOT):
    starts = rng.integers(87-length, size=(5000, (85+length)//length))
    years = (starts[:,:,None]+np.arange(length)).reshape(5000,-1)[:,:86]
    return np.array([np.bincount(y,minlength=86) for y in years], float)


def bootstrap(g, a, draws, w=None, *, seasonal=False):
    # Refit linear trends from weighted sufficient statistics. For within-year
    # pairs the covariance of residuals equals the partial covariance given time.
    idx = pd.MultiIndex.from_product([g.STAID, range(1940,2026), range(1,13)])
    temp = a.set_index(["STAID","Year","Month"]).TG_C.reindex(idx).values.reshape(len(g),86,12)
    mask = np.isfinite(temp[:,:,0])
    assert np.all(np.isfinite(temp)==mask[:,:,None])
    v = np.nan_to_num(temp).transpose(1,0,2)
    t = np.arange(86)[:,None]-40.
    ok = mask.T.astype(float)
    i,j = np.r_[0:11,1], np.r_[1:12,3]
    within = np.concatenate([v,v*t[:,:,None],v*v,v[:,:,i]*v[:,:,j]],axis=2)
    mat = np.ascontiguousarray(within.reshape(86,-1))
    # December pairs use start-year weights, including at the ends of blocks.
    x,y = v[:-1,:,11],v[1:,:,0]
    p = ok[:-1]*ok[1:]
    u = t[:-1]
    pair = np.stack([p,p*u,p*u*u,p*x,p*y,p*x*x,p*y*y,p*x*y,p*x*u,p*y*u],axis=2)
    pair = np.ascontiguousarray(pair.reshape(85,-1))
    if w is None:
        w = weights(cells(g))
    b = model(design(g),w)[1]
    output = []
    for lo in range(0,len(draws),64):
        f = draws[lo:lo+64]
        n = f@ok
        st = f@(ok*t)
        tt = f@(ok*t*t)-st**2/n
        z = (f@mat).reshape(len(f),len(g),48)
        s,ts,ss,xy = np.split(z,4,axis=2)
        ts = ts-s*(st/n)[:,:,None]
        slope = ts/tt[:,:,None]
        var = ss-s*s/n[:,:,None]-slope*ts
        cov = xy-s[:,:,i]*s[:,:,j]/n[:,:,None]-slope[:,:,i]*ts[:,:,j]
        r = cov/np.sqrt(var[:,:,i]*var[:,:,j])
        n,st,tt,sx,sy,xx,yy,xy,tx,ty = (f[:,:85]@pair).reshape(len(f),len(g),10).transpose(2,0,1)
        tt = tt-st*st/n
        tx,ty = tx-st*sx/n,ty-st*sy/n
        h,k = slope[:,:,11],slope[:,:,0]
        vx = xx-sx*sx/n-2*h*tx+h*h*tt
        vy = yy-sy*sy/n-2*k*ty+k*k*tt
        dec = (xy-sx*sy/n-h*ty-k*tx+h*k*tt)/np.sqrt(vx*vy)
        winter = (dec+r[:,:,0]+r[:,:,1])/3
        summer = r[:,:,5:8].mean(axis=2)
        if seasonal:
            output.append(np.stack([summer,winter],axis=-1))
            continue
        annual = (dec+r[:,:,:11].sum(axis=2))/12
        diff = summer-winter
        output.append(np.column_stack([-diff@w,annual@b,diff@b,winter@b,summer@b,r[:,:,11]@b]))
    return np.vstack(output)


if __name__ == "__main__":
    s,a = stations(),read("anomalies")
    rows = []
    for length in (5,3,10):
        draws = np.vstack([np.ones(86),counts(length)])
        for key in (["NB","B","P"] if length==5 else ["NB"]):
            g = s[s.Dataset==key]
            result = bootstrap(g,a[a.Dataset==key],draws)
            np.testing.assert_allclose(result[0],point(g,weights(cells(g))),atol=2e-8)
            for label,values in zip(LABELS,result.T):
                good = values[1:][np.isfinite(values[1:])]
                l,h,ll,hh = np.quantile(good,[.025,.975,1/120,119/120])
                rows.append(dict(Dataset=key,Block=length,Effect=label,Estimate=values[0],
                                 Low95=l,High95=h,Low98_33=ll,High98_33=hh,Failed=5000-len(good)))
            save("coast_intervals",rows)
            print(key,length,flush=True)
