"""Protocol addendum F. Run after persistence_tables.py on the frozen NB sample."""
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from coast import cells, counts, design, model, read, stations, weights
from persistence import LABEL, SEASONS, terrain_groups
from time_checks import correlations, interval

OUT = Path(__file__).resolve().parents[1] / "results" / "repeat"
QS = {"third": (1, 3), "30pct": (3, 10), "25pct": (1, 4)}
PERIODS = {**SEASONS, **{str(i+1): [i] for i in range(12)}}
EDGES = [1, 4, 7, 10]  # zero-based last month of each season
WITHIN = {k: [m for m in v if m not in EDGES] for k, v in SEASONS.items()}
assert WITHIN == {"DJF":[11,0], "MAM":[2,3], "JJA":[5,6], "SON":[8,9],
                  "Year":[0,2,3,5,6,8,9,11]}
GRID, GW = np.polynomial.legendre.leggauss(24)


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT / (name+".csv"), sep=";", decimal=",", index=False,
                              encoding="utf-8-sig", float_format="%.9f")


def gaussian(r, q):
    """Same-tail conditional probability (%). Plackett integral, t = sin(theta)."""
    z = NormalDist().inv_cdf(q)
    h = .5*np.arcsin(np.clip(r, -1, 1))
    integral = np.zeros_like(h)
    for x, w in zip(GRID, GW):
        integral += w*np.exp(-z*z/(1+np.sin(h*(1+x))))
    return 100*(q+h*integral/(2*np.pi*q))


def sample(t, draws):
    """Expand years by multiplicity, fit once for all cutoffs, keep actual next Januaries."""
    valid = np.isfinite(t[:, 0])
    np.testing.assert_array_equal(np.isfinite(t), np.broadcast_to(valid[:, None], t.shape))
    x = np.arange(86)-40.
    f = draws*valid
    n = f.sum(1)
    z = np.nan_to_num(t)
    b = ((f*x)@z-(f@x/n)[:, None]*(f@z))/((f@(x*x))-(f@x)**2/n)[:, None]
    i, j = np.nonzero(f)
    row = np.repeat(i, f[i,j])
    year = np.repeat(j, f[i,j])
    col = np.arange(len(row))-np.repeat(n.cumsum()-n, n)
    values = np.full((len(n), n.max(), 12), np.nan)
    values[row, col] = z[year]-b[row]*x[year, None]
    # The intercept cancels in comparisons. Center observed thresholds for export.
    intercept = np.nanmean(values[0], axis=0)
    jan = np.full(values.shape[:2], np.nan)
    ok = (year < 85) & valid[np.minimum(year+1, 85)]
    k = year[ok]+1
    jan[row[ok], col[ok]] = z[k, 0]-b[row[ok], 0]*x[k]
    paired = np.isfinite(jan)
    a = np.ascontiguousarray(values.swapaxes(1, 2))
    ordered = np.sort(a, axis=2)
    ix = np.arange(len(n))
    pairs = np.broadcast_to(n[:, None], a.shape[:2]).copy()
    pairs[:, -1] = paired.sum(1)

    def cut(k, den):
        left, rem = np.divmod((n-1)*k, den)
        lo = ordered[ix, :, left]
        hi = ordered[ix, :, left+(rem != 0)]
        return lo+(hi-lo)*(rem[:, None]/den)

    def tail(th, op):
        state = op(a, th[:, :, None])
        starts = state.sum(2)
        targets = np.roll(starts, -1, axis=1)
        both = np.empty_like(starts)
        both[:, :-1] = (state[:, :-1] & state[:, 1:]).sum(2)
        dec = state[:, -1] & paired
        nxt = op(jan, th[:, 0, None])
        starts[:, -1] = dec.sum(1)
        targets[:, -1] = nxt.sum(1)
        both[:, -1] = (dec & nxt).sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return 100*both/starts, 100*targets/pairs

    for key, (k, den) in QS.items():
        low, high = cut(k, den), cut(den-k, den)
        cold, bc = tail(low, np.less)
        warm, bw = tail(high, np.greater)
        yield key, np.stack([cold, bc, warm, bw], axis=2), low[0]-intercept, high[0]-intercept


def observed(a, q, freq):
    """Independent observed counts, cutoffs and ties on paired dates, by station and month."""
    low, high = np.nanquantile(a, [q, 1-q], axis=0)
    # A rational position that is integral must select the datum exactly.
    n = np.isfinite(a[:, 0]).sum()
    for p, bound in [(q, low), (1-q, high)]:
        pos = (n-1)*p
        if abs(pos-round(pos)) < 1e-10:
            bound[:] = np.sort(a, axis=0)[round(pos)]
    cat = np.select([np.isnan(a), a < low, a > high], [-1, 0, 2], default=1)
    data = np.zeros((12, 3, 3), dtype=int)
    ties = np.zeros((12, 4), dtype=int)
    for m in range(12):
        k = (m+1)%12
        start = slice(None, -1 if m==11 else None)
        end = slice(1 if m==11 else 0, None)
        u, v = cat[start,m], cat[end,k]
        use = (u>=0) & (v>=0)
        np.add.at(data[m], (u[use], v[use]), 1)
        for i, bound in enumerate([low, high]):
            ties[m,i] = np.sum(a[start,m][use] == bound[m])
            ties[m,i+2] = np.sum(a[end,k][use] == bound[k])
    for j, state in enumerate([0,2]):
        np.testing.assert_allclose(freq[:,2*j], 100*data[:,state,state]/data[:,state].sum(1))
        np.testing.assert_allclose(freq[:,2*j+1], 100*data[:,:,state].sum(1)/data.sum((1,2)))
    return data, ties


def collect(g, a, operators):
    idx = pd.MultiIndex.from_product([range(1940,2026), g.STAID, range(1,13)])
    v = a.set_index(["Year","STAID","Month"]).reindex(idx)
    t = v.TG_C.to_numpy().reshape(86,len(g),12)
    anomalies = v.Anomaly_C.to_numpy().reshape(t.shape)
    rng = np.random.default_rng(np.random.SeedSequence([19402025,7]))
    draws = np.vstack([np.ones(86), counts(5,rng)]).astype(int)
    r = correlations(t, t, draws.astype(float), degree=1)
    ref = read("correlations").query("Dataset=='NB' and Variant=='main' and Lag==1")
    np.testing.assert_allclose(r[0], ref.pivot(index="STAID",columns="Month",values="r").loc[g.STAID], atol=2e-8)
    agg = {key: {band: np.zeros((len(draws),12,5)) for band in operators} for key in QS}
    raw = {key: np.zeros((len(g),12,3,3), int) for key in QS}
    ties = {key: np.zeros((len(g),12,4), int) for key in QS}
    rows = []
    for i, station in enumerate(g.itertuples()):
        for key, freq, low, high in sample(t[:,i], draws):
            k, den = QS[key]
            expected = gaussian(r[:,i], k/den)
            mat, equal = observed(anomalies[:,i], k/den, freq[0])
            raw[key][i], ties[key][i] = mat, equal
            np.testing.assert_array_equal(mat.sum((1,2)), [station.Full_years]*11+[station.Pairs])
            for band, op in operators.items():
                if op[i] != 0:
                    agg[key][band][:,:,:4] += op[i]*freq
                    agg[key][band][:,:,4] += op[i]*expected
            for m in range(12):
                c, bc, w, bw = freq[0,m]
                rows.append(dict(Cut=key, STAID=station.STAID, Month=m+1, Target=(m+1)%12+1,
                                 Low=low[m], High=high[m], Pairs=mat[m].sum(),
                                 **counts_row(mat[m], equal[m]), r=r[0,i,m], G=expected[0,m],
                                 Cold=c, ColdBase=bc, Warm=w, WarmBase=bw,
                                 ColdU=c-bc, WarmU=w-bw, D=(w-bw)-(c-bc),
                                 ColdGap=c-expected[0,m], WarmGap=w-expected[0,m]))
        if i%25 == 0:
            print("Station", i+1, "of", len(g), flush=True)
    save("station", rows)
    return agg, raw, ties


def counts_row(mat, equal):
    return {**{f"{v}_{w}":mat[i,j] for i,v in enumerate(LABEL) for j,w in enumerate(LABEL)},
            **dict(zip(["StartLow","StartHigh","TargetLow","TargetHigh"], equal))}


def inputs():
    g = stations().query("Dataset=='NB'").reset_index(drop=True)
    a = read("anomalies").query("Dataset=='NB'")
    operators = {}
    for band, h in terrain_groups(g):
        op = np.zeros(len(g))
        op[h.index] = weights(cells(h))
        operators[band] = op
    operators["per100km"] = model(design(g), operators["All"])[1]
    return g, a, operators


def metrics(v, q, slope):
    c, bc, w, bw, expect = v.T
    uc, uw = c-bc, w-bw
    normal_u = expect - (0 if slope else 100*q)
    return dict(Cold=c, Warm=w, ColdBase=bc, WarmBase=bw, ColdU=uc, WarmU=uw,
                D=uw-uc, WarmMinusCold=w-c, G=expect, NormalU=normal_u,
                ColdGap=c-expect, WarmGap=w-expect, ColdUGap=uc-normal_u, WarmUGap=uw-normal_u)


def summarize(g, agg, raw, ties):
    groups = dict(terrain_groups(g))
    groups["per100km"] = g
    matrix, totals, estimates, contrasts = [], [], [], []
    saved = {}
    for key, (k, den) in QS.items():
        for band, h in groups.items():
            slope = band == "per100km"
            w = weights(cells(h))
            n = raw[key][h.index]
            equal = ties[key][h.index]
            for mode, periods in [("start", PERIODS), ("inside", WITHIN)]:
                for period, months in periods.items():
                    mat = n[:, months]
                    z = mat.sum((0,1))
                    eq = equal[:,months].sum((0,1))
                    meta = dict(Cut=key, Band=band, Mode=mode, Period=period, Stations=len(h),
                                Cells=len(np.unique(cells(h))), Pairs=z.sum(),
                                Missing=len(h)*(86*len(months)-int(11 in months))-z.sum())
                    vals = metrics(agg[key][band][:,months].mean(1), k/den, slope)
                    saved[key,band,mode,period] = vals
                    totals.append(dict(**meta, **counts_row(z,eq), **{a:v[0] for a,v in vals.items()}))
                    for metric,v in vals.items():
                        estimates.append(dict(**meta, Metric=metric, **interval(v)))
                    if not slope:
                        starts = mat.sum(3)
                        targets = mat.sum(2)
                        pairs = mat.sum((2,3))
                        def percent(p):
                            return 100*(w @ p.mean(1))
                        for i, u in enumerate(LABEL):
                            for j, v in enumerate(LABEL):
                                cond = percent(mat[:,:,i,j]/starts[:,:,i])
                                bg = percent(targets[:,:,j]/pairs)
                                matrix.append(dict(**meta, Start=u, Target=v, Both=z[i,j],
                                                   Starts=z[i].sum(), Targets=z[:,j].sum(),
                                                   StartShare=percent(starts[:,:,i]/pairs),
                                                   Base=bg, Conditional=cond, Excess=cond-bg))
                    refs = []
                    if period=="DJF":
                        # JJA is evaluated after DJF. Resolve references in a second pass.
                        refs.append(("WinterMinusSummer", key, mode, "JJA"))
                    if mode=="inside":
                        refs.append(("InsideMinusStart", key, "start", period))
                    if key!="third":
                        refs.append(("MinusThird", "third", mode, period))
                    for label, other, refmode, refperiod in refs:
                        contrasts.append((meta,label,(other,band,refmode,refperiod)))
    rows = []
    sizes = {(t["Cut"], t["Band"], t["Mode"], t["Period"]):t for t in totals}
    for meta, label, ref in contrasts:
        curr = saved[meta["Cut"],meta["Band"],meta["Mode"],meta["Period"]]
        for metric, v in curr.items():
            diff = v-saved[ref][metric]
            rows.append(dict(**meta, Contrast=label, RefPairs=sizes[ref]["Pairs"],
                             RefMissing=sizes[ref]["Missing"], Metric=metric, **interval(diff)))
    # Secondary paired comparisons of winter-minus-summer estimates.
    changes = []
    for key in QS:
        for band in groups:
            for mode in ("start", "inside"):
                refs = []
                if mode == "inside":
                    refs.append((key, "start"))
                if key != "third":
                    refs.append(("third", mode))
                for other, refmode in refs:
                    for metric in ("D", "ColdU", "WarmU"):
                        def contrast(q, how):
                            return saved[q,band,how,"DJF"][metric]-saved[q,band,how,"JJA"][metric]
                        v, ref = contrast(key, mode), contrast(other, refmode)
                        changes.append(dict(Cut=key, Band=band, Mode=mode, RefCut=other,
                                            RefMode=refmode, Metric=metric, WinterSummer=v[0],
                                            Reference=ref[0], **interval(v-ref)))
    save("season_changes", changes)
    base = pd.DataFrame(matrix)
    # Verify the exact real-calendar membership of within-season transitions.
    point = pd.DataFrame(totals)
    inside = point.query("Mode=='inside'").set_index(["Cut","Band","Period"])
    monthly = point.query("Mode=='start'").set_index(["Cut","Band","Period"])
    for period, starts in {"DJF":[12,1], "MAM":[3,4], "JJA":[6,7], "SON":[9,10],
                           "Year":[12,1,3,4,6,7,9,10]}.items():
        target = inside.xs(period, level="Period")
        sub = monthly.loc[monthly.index.get_level_values("Period").isin(map(str,starts))]
        by = sub.groupby(level=["Cut","Band"])
        np.testing.assert_array_equal(target.Pairs, by.Pairs.sum().reindex(target.index))
        for col in ("Cold","Warm","D","G"):
            np.testing.assert_allclose(target[col], by[col].mean().reindex(target.index), atol=1e-8)
    np.testing.assert_allclose(base.groupby(["Cut","Band","Mode","Period","Start"]).Conditional.sum(), 100)
    assert point.query("Mode=='start' and Band=='All' and Period=='Year'").Pairs.eq(189557).all()
    assert point.query("Mode=='inside' and Band=='All' and Period=='Year'").Pairs.eq(126049).all()
    check = base.query("Cut=='third' and Mode=='start'").set_index(["Band","Period","Start","Target"])
    prior = read("persistence_matrix").query("Dataset=='NB'").set_index(check.index.names)
    cols = ["Starts","Targets","Both","Pairs","Conditional","Base","Excess"]
    np.testing.assert_allclose(check[cols], prior.loc[check.index,cols], atol=2e-8)
    est = pd.DataFrame(estimates)
    diff = pd.DataFrame(rows)
    old = read("persistence_intervals")
    test = diff.query("Contrast=='WinterMinusSummer'").assign(Period="DJF_minus_JJA")
    ref = pd.concat([est,test]).query("Cut=='third' and Mode=='start'").set_index(["Band","Period","Metric"])
    idx = [(a,b,{"Cold":"ColdU","Warm":"WarmU","Asymmetry":"D"}[c]) for a,b,c in old[["Band","Period","Effect"]].values]
    match = ref.loc[idx,["Estimate","Low95","High95","Failed"]].to_numpy()
    np.testing.assert_allclose(match, old[["Estimate","Low","High","Failed"]], atol=2e-8)
    print("Reproduced matrix rows / intervals:", len(check), len(idx))
    print("Maximum failed repeats:", est.Failed.max(), diff.Failed.max())
    save("matrix", matrix)
    save("summary", totals)
    save("intervals", estimates)
    save("contrasts", rows)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    g, a, ops = inputs()
    summarize(g, *collect(g, a, ops))
