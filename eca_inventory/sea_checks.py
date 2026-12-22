"""Protocol addendum E. Run after coast.py, with the original coastline.zip."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from coast import cells, weights, design, read, counts, stations
from geography import Shore, xyz, RADIUS, angle
from time_checks import correlations, interval

OUT = Path(__file__).resolve().parents[1] / "results" / "sea"
REGIONS = ["Baltic", "West", "White", "North"]
WATER = ["Sea_50", "Sea_100", "Lake_50", "Lake_100"]
MODELS = ["base", "lon", *WATER, "region", "slopes", "spline", "spline_Sea_50", "spline_Sea_100"]
EXTRA = ["only_Sea_50", "only_Sea_100", "raw_slopes", "slopes_Sea_50", "slopes_Sea_100"]
TARGETS = ["H2", "H3"]
STEPS = [(0, 100), (100, 200), (200, 300), (300, 500)]


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT / (name+".csv"), sep=";", decimal=",", index=False,
                              encoding="utf-8-sig", float_format="%.9f")


def shores(g, data):
    shore = Shore(data / "coastline.zip")
    points = []
    for p in xyz(g.Latitude, g.Longitude):
        dot = shore.start @ p
        near = dot >= np.cos(angle(dot.max()) + shore.max_arc) - 1e-14
        a, b = shore.start[near], shore.end[near]
        n = np.cross(a, b)
        n = n[(np.cross(n, a) @ p > 0) & (np.cross(b, n) @ p > 0)]
        foot = p - n * ((n @ p) / (n*n).sum(1))[:, None]
        candidates = np.vstack([a, b, foot / np.linalg.norm(foot, axis=1)[:, None]])
        x, y, z = q = candidates[(candidates @ p).argmax()]
        points.append([np.degrees(np.arcsin(z)), np.degrees(np.arctan2(y, x)),
                       2*RADIUS*np.arcsin(np.linalg.norm(q-p)/2)])
    lat, lon, km = np.array(points).T
    np.testing.assert_allclose(km, g.Coast_km, atol=2e-5)
    return lat, lon


def geography(data):
    sha = hashlib.sha256((data/"coastline.zip").read_bytes()).hexdigest()
    if sha != "bfa04cdbcbef07ef90dfca1dabb48062eca29900a113df0f389303e255484017":
        raise ValueError("Check Natural Earth coastline.zip version")
    g = stations().query("Dataset=='NB'").reset_index(drop=True)
    a, b = shores(g, data)
    g["Shore_lat"], g["Shore_lon"] = a, b
    g["Basin"] = np.select([
        ((a < 66.5) & (b >= 13.3) & (b < 31)) | ((a < 55.4) & (b >= 12.8)),
        (a < 67.5) & (b >= 31) & (b < 46),
        (b >= 25.75) | (a > 74) | (b < 0)], ["Baltic", "White", "North"], default="West")
    g["Band"] = pd.cut(g.Coast_km, [0, 25, 100, 200, 300, np.inf], right=False,
                       labels=["0-25", "25-100", "100-200", "200-300", "300+"])
    g["Cell100"], g["Block200"] = cells(g), cells(g, 200)
    g["Weight"] = weights(g.Cell100.to_numpy())
    nearest = read("geography").set_index("STAID").Nearest_km
    g["Nearest_km"] = g.STAID.map(nearest)
    assert g.Nearest_km.notna().all()
    g["AllPairs"] = 11*g.Full_years+g.Pairs
    assert (len(g), g.Cell100.nunique(), g.AllPairs.sum(), (g.Coast_km >= 300).sum()) == (235, 153, 189557, 9)
    assert g[WATER].notna().all().all()
    return g


def outcomes(g):
    a = read("anomalies").query("Dataset=='NB'").set_index(["Year", "STAID", "Month"])
    idx = pd.MultiIndex.from_product([range(1940, 2026), g.STAID, range(1, 13)])
    t = a.TG_C.reindex(idx).to_numpy().reshape(86, len(g), 12)
    rng = np.random.default_rng(np.random.SeedSequence(19402025).spawn(2)[0])
    draws = np.vstack([np.ones(86), counts(5, rng)])
    r = correlations(t, t, draws, degree=1)
    sw = r[:, :, 5:8].mean(2)-r[:, :, [11, 0, 1]].mean(2)
    y = np.stack([r.mean(2), sw], axis=2)
    np.testing.assert_allclose(y[0], g[["R", "SW"]], atol=2e-8)
    return y


def basis(d):
    # Natural cubic spline, units of 100 km. Tails are linear.
    def h(k):
        return (np.maximum(d-k, 0.)**3 - np.maximum(d-3., 0.)**3)/(3.-k)
    return np.stack([d, h(0.)-h(1.5), h(.5)-h(1.5)], axis=-1)


def matrix(g, name):
    x = dict(zip(["constant", "distance", "lat", "height"], design(g).T))
    if name != "base":
        x["longitude"] = (g.Longitude.to_numpy()-23)/10
    if name.startswith("spline"):
        x["curve1"], x["curve2"] = basis(x["distance"]).T[1:]
    if name.startswith("only_"):
        del x["distance"]
    if name == "raw_slopes":
        x = {k: x[k] for k in ["constant", "distance"]}
    key = name[name.find("Sea_"):] if "Sea_" in name else name
    if key in WATER:
        x[key] = 10*g[key].to_numpy()
    if name == "region" or "slopes" in name:
        for key in REGIONS[1:]:
            flag = (g.Basin == key).to_numpy().astype(float)
            if flag.any():
                x[key] = flag
                if "slopes" in name:
                    x["distance_"+key] = flag*x["distance"]
    return list(x), np.column_stack(list(x.values()))


def contrasts(cols, name, full):
    unit = dict(zip(cols, np.eye(len(cols))))
    dist = unit.get("distance")
    if name.startswith("spline"):
        def step(a, b):
            return (basis(b/100)-basis(a/100)) @ np.stack([dist, unit["curve1"], unit["curve2"]])
        for a, b in STEPS if full else STEPS[:1]:
            yield f"{a}-{b}", step(a, b)
        if full:
            yield "bend", step(100, 200)-step(0, 100)
    elif "slopes" in name:
        yield "slope_Baltic", dist
        for key in REGIONS[1:]:
            if key in unit:
                yield "slope_"+key, dist+unit["distance_"+key]
                yield "vs_Baltic_"+key, unit["distance_"+key]
    elif dist is not None:
        yield "distance", dist
    for key in ["longitude", *WATER, *REGIONS[1:]]:
        if key in unit:
            yield key, unit[key]


def fit(x, w):
    root = np.sqrt(w)
    z = x*root[:, None]
    if np.linalg.matrix_rank(z) != x.shape[1]:
        return None
    return np.linalg.pinv(z)*root


def filters(g):
    yield "all", np.ones(len(g), dtype=bool), True
    yield "minor", np.ones(len(g), dtype=bool), True
    yield "noRygge", g.STAID.to_numpy() != 2589, True
    yield "under5", g.Coast_km.to_numpy() < 5, True
    yield "under300", g.Coast_km.to_numpy() < 300, True
    yield "noRU", g.Country.to_numpy() != "RU", True
    yield "under100", g.Coast_km.to_numpy() < 100, True
    border = (g.Shore_lat > 74) | (g.Shore_lon < 0) | g.Station.isin(["FALSTERBO", "KANIN NOS"])
    assert border.sum() == 5
    yield "border", ~border.to_numpy(), False
    for sid in g.loc[g.Coast_km >= 300, "STAID"]:
        yield f"station_{sid}", g.STAID.to_numpy() != sid, False
    for block in sorted(g.Block200.unique()):
        yield f"block_{block}", g.Block200.to_numpy() != block, False


def sizes(g):
    n = len(g)
    return dict(Stations=n, Cells=g.Cell100.nunique(), Pairs=g.AllPairs.sum(),
                Missing=n*1031-g.AllPairs.sum(), MinKm=g.Coast_km.min(), MaxKm=g.Coast_km.max())


def diagnostics(g, x, cols, y, w, beta, name, neighbours, perms, records, collinear):
    z = x[:, 1:] - w @ x[:, 1:]
    z /= np.sqrt(w @ (z*z))
    cor = z.T @ (w[:, None]*z)
    def corr(i, key):
        return cor[i, cols.index(key)-1] if key in cols else np.nan
    for i, key in enumerate(cols[1:]):
        collinear.append(dict(Model=name, Variable=key, VIF=np.linalg.inv(cor)[i, i],
                              Corr_distance=corr(i, "distance"), Corr_longitude=corr(i, "longitude")))
    err = y-x @ beta
    held = np.empty_like(err)
    for block in g.Block200.unique():
        test = (g.Block200 == block).to_numpy()
        op = fit(x[~test], w[~test])
        held[test] = np.nan if op is None else y[test]-x[test] @ op @ y[~test]
    for j, target in enumerate(TARGETS):
        g[f"{target}_{name}"] = err[:, j]
        residual = g.groupby("Cell100")[f"{target}_{name}"].mean().to_numpy()
        r = residual-residual.mean()
        v = np.vstack([r, r[perms]])
        moran = (v*v[:, neighbours].mean(2)).sum(1) / (r@r)
        low, high = np.quantile(moran[1:], [.025, .975])
        records.append(dict(Model=name, Target=target, RMSE=np.sqrt(w @ err[:, j]**2),
                            CV_RMSE=np.sqrt(w @ held[:, j]**2), CV_missing=np.isnan(held[:, j]).sum(),
                            Moran=moran[0], ShuffleLow=low, ShuffleHigh=high,
                            R2=1-(w @ err[:, j]**2)/(w @ (y[:, j]-w @ y[:, j])**2)))


def comparison(g, samples):
    means = g.groupby("Cell100")[["X", "Y"]].mean().to_numpy()
    dist = np.linalg.norm(means[:, None]-means[None, :], axis=2)
    np.fill_diagonal(dist, np.inf)
    neighbours = dist.argsort(axis=1, kind="stable")[:, :4]
    rng = np.random.default_rng(np.random.SeedSequence([19402025, 12, 5]))
    perms = np.array([rng.permutation(len(means)) for _ in range(4999)])
    records, collinear, rows, curves, excluded = [], [], [], [], []
    original = {}
    for case, keep, boot in filters(g):
        h = g.loc[keep]
        if case == "minor":
            h = h.assign(Coast_km=h.Nearest_km)
        w = weights(cells(h))
        y = samples[:, keep] if boot else samples[:1, keep]
        meta = dict(Sample=case, **sizes(h))

        def emit(name, target, key, v, base=None, ref=None, factor=1.):
            item = (name, target, key)
            if case == "all":
                original[item] = v
            row = dict(**meta, Model=name, Target=target, Term=key, Estimate=v[0],
                       ChangeFull=v[0]-original[item][0])
            if boot:
                row.update(interval(v, key == "distance" or target == "H1"))
                if case != "all":
                    delta = interval(v-original[item])
                    row.update(FullLow=delta["Low95"], FullHigh=delta["High95"], FullFailed=delta["Failed"])
            for lab, other in [("Base", base), ("Ref", ref)]:
                if other is None:
                    continue
                diff = v-factor*other
                row["Delta"+lab] = diff[0]
                if boot:
                    delta = interval(diff)
                    row.update({lab+"Low": delta["Low95"], lab+"High": delta["High95"], lab+"Failed": delta["Failed"]})
            rows.append(row)

        emit("base", "H1", "W-S", -y[:, :, 1] @ w)
        slopes = {}
        for name in MODELS + (EXTRA if case == "all" else []):
            if case in ["under5", "under100"] and name.startswith("spline"):
                continue
            if case == "under5" and name not in ["base", "lon", "Sea_50", "Sea_100"]:
                continue
            cols, x = matrix(h, name)
            op = fit(x, w)
            if op is None:
                excluded.append(dict(**meta, Model=name, Reason="rank"))
                continue
            beta = op @ y
            if case == "all":
                diagnostics(g, x, cols, y[0], w, beta[0], name, neighbours, perms, records, collinear)
                if name in ["lon", "spline", "spline_Sea_50", "spline_Sea_100"]:
                    for km in range(0, 614, 2):
                        v = beta[:, 1]*km/100 if name == "lon" else basis(km/100) @ beta[:, [1, 5, 6], :]
                        for j, target in enumerate(TARGETS):
                            curves.append(dict(Model=name, Target=target, Km=km, **interval(v[:, j])))
            for key, contrast in contrasts(cols, name, case == "all"):
                values = contrast @ beta
                if key == "distance":
                    slopes[name] = values
                scaled = key == "distance" or key.startswith("slope_") or key[0].isdigit()
                factor = (int(key.split("-")[1])-int(key.split("-")[0]))/100 if key[0].isdigit() else 1.
                for j, target in enumerate(TARGETS):
                    base = slopes["base"][:, j] if scaled else None
                    ref = slopes["lon"][:, j] if scaled and name not in ("base", "lon") else None
                    emit(name, target, key, values[:, j], base, ref, factor)
    save("diagnostics", records)
    save("collinearity", collinear)
    save("curves", curves)
    save("stations", g)
    save("neighbours", [dict(Cell100=i, **{f"Cell{j+1}": v for j, v in enumerate(row)})
                        for i, row in enumerate(neighbours)])
    if excluded:
        print("Rank exclusions", [(r["Sample"], r["Model"]) for r in excluded])
        save("unavailable", excluded)
    table = pd.DataFrame(rows)
    save("models", table[table.Repeats.notna()])
    save("omissions", table[table.Repeats.isna()].dropna(axis=1, how="all"))
    ref = read("coast_intervals").query("Dataset=='NB' and Block==5").set_index("Effect")
    keys = ["Estimate", "Low95", "High95", "Low98_33", "High98_33"]
    main = table.query("Sample=='all' and Model=='base'").set_index("Target")
    np.testing.assert_allclose(main[keys], ref.loc[main.index, keys], atol=2e-8)
    print("Fits with bootstrap, point estimates, max failures:", table.Repeats.count(),
          table.Repeats.isna().sum(), table.Failed.max())


def run(data):
    OUT.mkdir(parents=True, exist_ok=True)
    g = geography(data)
    groups = []
    for key in ["Country", "Basin"]:
        for label, h in g.groupby(key):
            groups.append(dict(Group=key, Name=label, Weight=h.Weight.sum(), **sizes(h),
                               **h.Band.value_counts().to_dict()))
    save("coverage", groups)
    comparison(g, outcomes(g))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="directory with the original coastline.zip")
    run(parser.parse_args().data)
