"""Protocol addendum 1.2 B. Run after spatial_checks.py, from the project root."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from coast import bootstrap, cells, counts, point, read, stations, weights

OUT = Path(__file__).resolve().parents[1] / "results" / "weighting"
EFFECTS = ["H1", "H2", "H3"]
SIZES = (50, 100, 200)


def save(name, data):
    pd.DataFrame(data).to_csv(OUT / (name + ".csv"), index=False, sep=";", decimal=",",
                              encoding="utf-8-sig", float_format="%.9f")


def cell_weights(ids, years=None):
    if years is None:
        w = weights(ids)
    else:
        w = years / np.bincount(ids, weights=years)[ids] / len(np.unique(ids))
    mass = np.bincount(ids, weights=w)
    np.testing.assert_allclose(mass, 1 / len(mass), rtol=1e-12)
    return w


def interval(series, adjusted=False):
    """First row = observed sample. All other rows are synchronised time replicates."""
    finite = series[1:][np.isfinite(series[1:])]
    failed = len(series) - 1 - len(finite)
    limits = [.025, .975] + ([1/120, 119/120] if adjusted else [])
    names = ["Low95", "High95", "Low98_33", "High98_33"]
    q = np.quantile(finite, limits) if len(finite) else np.full(len(limits), np.nan)
    return dict(Estimate=series[0], Repeats=len(series)-1, Failed=failed,
                Valid=failed <= .05*(len(series)-1), **dict(zip(names, q)))


def metadata(g):
    pairs = int(11*g.Full_years.sum() + g.Pairs.sum())
    return dict(Dataset="NB", Stations=len(g), Pairs=pairs,
                Missing_pairs=len(g)*(86*12-1) - pairs)


def country_weights(g, w):
    for country in sorted(g.Country.unique()):
        mask = g.Country.to_numpy() == country
        share = w[mask].sum()
        yield country, mask, share, w[mask]/share


def shift_scan(g, baseline):
    results, parts = [], []
    meta = metadata(g)
    samples = {c: metadata(h) for c, h in g.groupby("Country")}
    for size in SIZES:
        for i, j in np.ndindex(10, 10):
            dx, dy = i*size//10, j*size//10
            ids = cells(g, size, dx, dy)
            w = cell_weights(ids)
            config = dict(Size=size, DX=dx, DY=dy)
            values = point(g, w)[:3]
            results.append(dict(**meta, **config, Cells=len(np.unique(ids)),
                                **dict(zip(EFFECTS, values)),
                                **dict(zip(["Delta_"+k for k in EFFECTS], values-baseline))))
            total = 0.
            for code, mask, share, local in country_weights(g, w):
                winter = local @ g.W.to_numpy()[mask]
                summer = local @ g.S.to_numpy()[mask]
                total += share * (winter-summer)
                parts.append(dict(**samples[code], **config, Country=code, Share=share,
                                  Cells=len(np.unique(ids[mask])), W=winter, S=summer,
                                  H1=winter-summer))
            np.testing.assert_allclose(total, values[0], atol=1e-12)
    results, parts = pd.DataFrame(results), pd.DataFrame(parts)
    assert len(results) == 300 and not results.isna().any().any()
    save("offsets", results)
    save("offset_countries", parts)
    summary = []
    for keys, data, columns in [(["Size"], results, ["Cells"]+EFFECTS),
                                (["Size", "Country"], parts, ["Cells", "Share", "W", "S", "H1"])]:
        for key, frame in data.groupby(keys):
            assert len(frame) == 100
            for col in columns:
                summary.append(dict(**dict(zip(keys, key)), Metric=col, Positions=len(frame),
                                    Min=frame[col].min(), Median=frame[col].median(), Max=frame[col].max()))
    save("offset_ranges", summary)
    return results


def split_change(by_country, reference, target):
    """Separate the change in country shares from reweighting within each country."""
    rows = []
    for order, first in [("shares_first", True), ("within_first", False)]:
        base = reference if first else target
        shares, inside = np.zeros_like(base), np.zeros_like(base)
        for country, (p, mu) in by_country["grid100"].items():
            q, nu = by_country["grid200"][country]
            # Centering the contributions does not change their sum.
            change_share = (q-p) * ((mu if first else nu) - base)
            change_inside = (q if first else p) * (nu-mu)
            shares += change_share
            inside += change_inside
            for part, series in [("shares", change_share), ("within", change_inside)]:
                rows.append(dict(Order=order, Country=country, Part=part, **interval(series)))
        np.testing.assert_allclose(shares+inside, target-reference, atol=1e-12)
        for part, series in [("shares", shares), ("within", inside), ("total", target-reference)]:
            rows.append(dict(Order=order, Country="All", Part=part, **interval(series)))
    save("decomposition", rows)


def run():
    g = stations().query("Dataset=='NB'").reset_index(drop=True)
    frozen = json.loads(Path(__file__).with_name("samples.json").read_text())
    assert sorted(g.STAID) == frozen["NB"]
    a = read("anomalies").query("Dataset=='NB'")
    assert len(a) - metadata(g)["Pairs"] == (g.Full_years - g.Pairs).sum()
    assert metadata(g)["Pairs"] == 189557
    OUT.mkdir(exist_ok=True, parents=True)
    grids = {size: cells(g, size) for size in SIZES}
    configs = {"equal": (100, np.ones(len(g))/len(g))}
    for size, ids in grids.items():
        configs[f"grid{size}"] = (size, cell_weights(ids))
        configs[f"years{size}"] = (size, cell_weights(ids, g.Full_years.to_numpy()))
    reference = configs["grid100"][1]
    np.testing.assert_allclose(reference, g.Weight, atol=1e-9)
    offsets = shift_scan(g, point(g, reference)[:3])
    rng = np.random.default_rng(np.random.SeedSequence(19402025).spawn(2)[0])
    draws = np.vstack([np.ones(86), counts(5, rng)])
    seasons = bootstrap(g, a, draws, seasonal=True)
    summer, winter = seasons[:, :, 0], seasons[:, :, 1]
    station_data = g[["STAID", "Country", "Station", "Full_years", "X", "Y", "W", "S", "R"]].copy()
    station_data["H1"] = g.W - g.S
    estimates, country_rows, differences = [], [], []
    series, by_country = {}, {}
    for key, (size, w) in configs.items():
        ids = grids[size]
        station_data[key] = w
        arr = bootstrap(g, a, draws, w)[:, :3]
        np.testing.assert_allclose(arr[0], point(g, w)[:3], atol=2e-8)
        np.testing.assert_allclose(arr[:, 0], (winter-summer) @ w, atol=1e-12)
        if key.startswith("grid"):
            zero = offsets.query("Size==@size and DX==0 and DY==0")[EFFECTS].values[0]
            np.testing.assert_allclose(arr[0], zero, atol=2e-8)
        series[key] = dict(zip(EFFECTS, arr.T))
        series[key].update(W=winter @ w, S=summer @ w)
        by_country[key] = {}
        for code, mask, share, local in country_weights(g, w):
            winter_c, summer_c = winter[:, mask] @ local, summer[:, mask] @ local
            by_country[key][code] = share, winter_c-summer_c
            country_rows.append(dict(**metadata(g[mask]), Model=key, Country=code, Share=share,
                                     Cells=len(np.unique(ids[mask])), W=winter_c[0], S=summer_c[0],
                                     **interval(winter_c-summer_c)))
    for key, values in series.items():
        size = configs[key][0]
        meta = dict(**metadata(g), Model=key, Cells=len(np.unique(grids[size])))
        for effect, v in values.items():
            base = series["grid100"][effect]
            estimates.append(dict(**meta, Effect=effect, Delta=v[0]-base[0],
                                  **interval(v, effect in EFFECTS)))
            if key != "grid100":
                differences.append(dict(**meta, Reference="grid100", Effect=effect, **interval(v-base)))
            if key.startswith("years") and size != 100:
                ref = f"grid{size}"
                differences.append(dict(**meta, Reference=ref, Effect=effect,
                                        **interval(v-series[ref][effect])))
    estimates = pd.DataFrame(estimates)
    verify(estimates)
    split_change(by_country, series["grid100"]["H1"], series["grid200"]["H1"])
    save("stations", station_data)
    save("countries", country_rows)
    save("estimates", estimates)
    save("differences", differences)
    print(estimates[estimates.Effect.isin(EFFECTS)].pivot(index="Model", columns="Effect", values="Estimate"))
    print(f"Checked {len(offsets)} offsets. Largest number of failed replicates: {estimates.Failed.max()}")


def verify(estimates):
    base = read("coast_intervals").query("Dataset=='NB' and Block==5").set_index("Effect")
    other = read("weight_intervals").set_index(["Test", "Effect"])
    old = read("spatial_checks").query("Dataset=='NB'").set_index("Test")
    for effect in EFFECTS:
        ref = estimates[estimates.Effect == effect].set_index("Model")
        cols = ["Estimate", "Low95", "High95", "Low98_33", "High98_33"]
        np.testing.assert_allclose(ref.loc["grid100", cols].astype(float),
                                   base.loc[effect, cols].astype(float), atol=2e-8)
        for key, tag in [("equal", "equal"), ("grid50", "50"), ("grid200", "200")]:
            name = tag if tag == "equal" else f"grid_{tag}_0_0"
            low, high = other.loc[(tag, effect), ["Low", "High"]]
            np.testing.assert_allclose(ref.loc[key, ["Estimate", "Low98_33", "High98_33"]].astype(float),
                                       [old.loc[name, effect], low, high], atol=2e-8)


if __name__ == "__main__":
    run()
