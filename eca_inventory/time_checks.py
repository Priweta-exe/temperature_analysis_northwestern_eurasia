"""Protocol addendum 1.2 C. Run after analyze.py and coast.py."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from analyze import START, END, YEARS, monthly
from audit import daily
from coast import OUT as SOURCE, cells, weights, model, design, read, counts, stations
from verify import verify

OUT = Path(__file__).resolve().parents[1] / "results" / "time"
EFFECTS = ["H1", "H2", "H3", "R", "W", "S"] + [f"M{i:02}" for i in range(1, 13)]


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False, sep=";", decimal=",",
                              encoding="utf-8-sig", float_format="%.9f")


def collect(data, g):
    sample = verify(data, SOURCE).query("Dataset=='NB'").set_index("STAID")
    arrays = np.full((4, len(YEARS), len(g), 12), np.nan)
    middle_start = START + (END-START-7)//2
    with ZipFile(data / "nonblend.zip") as archive:
        for i, sid in enumerate(g.STAID):
            tg, _, mask = daily(archive, sid, int(sample.at[sid, "Main_SOUID"]), {})
            arrays[:3, :, i][:, mask] = monthly(tg, mask)
            total = np.r_[0, np.cumsum(tg, dtype=np.int64)]
            rest = total[END]-total[START]-(total[middle_start+7]-total[middle_start])
            arrays[3, mask, i] = (rest/(END-START-7)/10).reshape(-1, 12)[mask]
    old = read("anomalies").query("Dataset=='NB'").set_index(["Year", "STAID", "Month"])
    idx = pd.MultiIndex.from_product([YEARS, g.STAID, range(1, 13)])
    np.testing.assert_allclose(arrays[0].ravel(), old.TG_C.reindex(idx), atol=1e-8)
    np.testing.assert_array_equal(np.isfinite(arrays), np.broadcast_to(np.isfinite(arrays[0]), arrays.shape))
    return arrays


def draws(n, stream, circular=False):
    rng = np.random.default_rng(np.random.SeedSequence([19402025, 12, stream]))
    starts = rng.integers(n if circular else n-4, size=(5000, (n+4)//5))
    sample = (starts[:, :, None]+np.arange(5)).reshape(5000, -1)[:, :n] % n
    return np.vstack([np.ones(n), [np.bincount(row, minlength=n) for row in sample]])


def direct(x, y, f, degree):
    # Independent reference fit for one station, using repeated rows.
    years = np.arange(len(f))
    valid = np.isfinite(x[:, 0])
    rows = np.repeat(years[valid], f[valid].astype(int))
    z = np.vander(np.linspace(-1, 1, len(f)), degree+1, increasing=True)
    data = np.column_stack([x, y])
    r = data-z @ np.linalg.lstsq(z[rows], data[rows], rcond=None)[0]
    start = r[:, :12]
    end = np.roll(r[:, 12:].ravel(), -1).reshape(len(f), 12)
    end[-1, -1] = np.nan
    output = []
    for m in range(12):
        use = rows[np.isfinite(end[rows, m])]
        output.append(np.corrcoef(start[use, m], end[use, m])[0, 1])
    return output


def correlations(left, right, samples, degree):
    """Batch weighted least squares. Time is scaled to [-1,1] within the period."""
    n, size, _ = left.shape
    valid = np.isfinite(left[:, :, 0])
    np.testing.assert_array_equal(valid, np.isfinite(right[:, :, 0]))
    z = np.vander(np.linspace(-1, 1, n), degree+1, increasing=True)
    p = z.shape[1]
    values = np.nan_to_num(np.concatenate([left, right], axis=2))
    start, target = values[:, :, :11], values[:, :, 13:]
    sums = np.concatenate([start**2, target**2, start*target], axis=2)
    zz = (z[:, :, None]*z[:, None, :]).reshape(n, -1)
    # December and next January use different trends and only actual date pairs.
    pair = valid[:-1] & valid[1:]
    basis = np.column_stack([z[:-1], z[1:]])
    zz_dec = (basis[:, :, None]*basis[:, None, :]).reshape(n-1, -1)
    dec = values[:-1, :, 11] * pair
    jan = values[1:, :, 12] * pair
    raw = np.stack([dec, jan, dec**2, jan**2, dec*jan], axis=2)
    out = np.empty((len(samples), size, 12))

    def aggregate(f, a, basis):
        coefficients = (f[:, :, None]*basis).transpose(0, 2, 1)
        result = coefficients.reshape(-1, f.shape[1]) @ a.reshape(f.shape[1], -1)
        return result.reshape(len(f), basis.shape[1], size, -1).transpose(0, 2, 1, 3)

    for lo in range(0, len(samples), 64):
        f = samples[lo:lo+64]
        gram = aggregate(f, valid, zz).reshape(len(f), size, p, p)
        rhs = aggregate(f, values, z)
        enough = (f > 0).astype(float) @ valid >= p+1
        gram[~enough] = np.eye(p)
        coef = np.linalg.solve(gram, rhs)
        # Within a year both months have the same valid dates and trend basis.
        xx, yy, xy = np.split((f @ sums.reshape(n, -1)).reshape(len(f), size, 33), 3, axis=2)
        xx -= (coef[..., :11]*rhs[..., :11]).sum(2)
        yy -= (coef[..., 13:]*rhs[..., 13:]).sum(2)
        xy -= (coef[..., :11]*rhs[..., 13:]).sum(2)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = xy / np.sqrt(xx*yy)
        r[(xx <= 1e-10) | (yy <= 1e-10) | ~enough[:, :, None]] = np.nan
        # For a December pair evaluate both fitted trends at the correct years.
        a = f[:, :-1]
        q = aggregate(a, pair, zz_dec).reshape(len(f), size, 2*p, 2*p)
        v = aggregate(a, raw[:, :, :2], basis)
        sx, sy, dx, dy, dxy = (a @ raw.reshape(n-1, -1)).reshape(len(f), size, 5).transpose(2, 0, 1)
        bx, by = coef[..., 11], coef[..., 12]

        def dot(u, v):
            return (u*v).sum(-1)

        def product(u, mat, v):
            return dot(u, (mat @ v[..., None])[..., 0])

        sx -= dot(bx, q[..., :p, 0])
        sy -= dot(by, q[..., p:, 0])
        dx += product(bx, q[..., :p, :p], bx)-2*dot(bx, v[..., :p, 0])
        dy += product(by, q[..., p:, p:], by)-2*dot(by, v[..., p:, 1])
        dxy += product(bx, q[..., :p, p:], by)-dot(bx, v[..., :p, 1])-dot(by, v[..., p:, 0])
        count = np.maximum(1, q[..., 0, 0])
        dx -= sx*sx/count
        dy -= sy*sy/count
        with np.errstate(divide="ignore", invalid="ignore"):
            dec_r = (dxy-sx*sy/count)/np.sqrt(dx*dy)
        bad = ((a > 0).astype(float) @ pair < 2) | ~enough | (dx <= 1e-10) | (dy <= 1e-10)
        dec_r[bad] = np.nan
        out[lo:lo+len(f), :, :11] = r
        out[lo:lo+len(f), :, 11] = dec_r
    if np.nanmax(abs(out)) > 1+1e-6:
        raise ValueError("Pearson correlation outside valid range")
    for row in [0, 1, 247, 4999]:
        for i in sorted({0, size//2, size-1, int(valid.sum(0).argmin())}):
            expected = direct(left[:, i], right[:, i], samples[row], degree)
            np.testing.assert_allclose(out[row, i], expected, atol=1e-7)
    return out


def interval(v, adjusted=False):
    good = v[1:][np.isfinite(v[1:])]
    failed = len(v)-1-len(good)
    levels = [.025, .975] + ([1/120, 119/120] if adjusted else [])
    limits = np.quantile(good, levels) if len(good) else np.full(len(levels), np.nan)
    return dict(Estimate=v[0], Repeats=len(v)-1, Failed=failed, Valid=failed <= .05*(len(v)-1),
                **dict(zip(["Low95", "High95", "Low98_33", "High98_33"], limits)))


def summarize(g, r):
    w = weights(cells(g))
    coef = model(design(g), w)[1]
    winter = r[:, :, [11, 0, 1]].mean(2)
    summer = r[:, :, 5:8].mean(2)
    total = r.mean(2)
    return np.column_stack([(winter-summer) @ w, total @ coef, (summer-winter) @ coef,
                            total @ w, winter @ w, summer @ w, np.einsum("ijk,j->ik", r, w)])


def enough_years(mask, threshold):
    return ((mask[:-1] & mask[1:]).sum(0) >= threshold) & (mask.sum(0) >= threshold)


def run(data):
    g = stations().query("Dataset=='NB'").reset_index(drop=True)
    full, left, right, center = collect(data, g)
    valid = np.isfinite(full[:, :, 0])
    assert enough_years(valid, 50).all()
    np.testing.assert_array_equal(valid.sum(0), g.Full_years)
    early, late = YEARS <= 1982, YEARS >= 1983
    common = (YEARS >= 1961) & (YEARS <= 2011)
    both = enough_years(valid[early], 30) & enough_years(valid[late], 30)
    whole = valid[common].all(0)
    all_stations = np.ones(len(g), bool)
    distinct = ~g.STAID.isin([5371, 5488]).to_numpy()
    long_records = {f"years{n}": valid.sum(0) >= n for n in (60, 70)}
    original = np.vstack([np.ones(86), counts(5, np.random.default_rng(
        np.random.SeedSequence(19402025).spawn(2)[0]))])
    summaries, coverage, details, differences = [], [], [], []
    results = {}
    known = read("correlations").query("Dataset=='NB' and Lag==1")

    def fit(tag, selected, period, f, x=full, y=full, degree=1, subsets=None, check=None):
        print(tag, int(selected.sum()), flush=True)
        dates = YEARS[period]
        r = correlations(x[period][:, selected], y[period][:, selected], f, degree)
        if check:
            ref = known[known.Variant == check].pivot(index="STAID", columns="Month", values="r")
            np.testing.assert_allclose(r[0], ref.loc[g.STAID[selected]], atol=2e-8)
        for label, take in {tag: selected, **(subsets or {})}.items():
            assert not (take & ~selected).any()
            h = g[take]
            mask = valid[period][:, take]
            n = mask.sum(0)
            dec = (mask[:-1] & mask[1:]).sum(0)
            pairs = 11*n+dec
            values = r[:, take[selected], :]
            results[label] = summarize(h, values)
            if label == "shared_draws":
                continue
            meta = dict(Model=label, Start=dates[0], End=dates[-1], Stations=len(h),
                        Cells=len(np.unique(cells(h))), Full_years=n.sum(), Pairs=pairs.sum(),
                        Missing_pairs=len(h)*(12*len(dates)-1)-pairs.sum(), Dec_pairs=dec.sum(),
                        Min_pairs=dec.min(), Min_km=h.Coast_km.min(), Max_km=h.Coast_km.max(),
                        Far300=(h.Coast_km >= 300).sum(),
                        **{k: int((h.Country == k).sum()) for k in ["NO", "SE", "FI", "DK", "RU"]})
            coverage.append(meta)
            block = h[["STAID", "Country", "Station", "Coast_km"]].copy()
            block["Model"], block["Full_years"], block["Dec_pairs"] = label, n, dec
            block["Pairs"], block["Weight"] = pairs, weights(cells(h))
            block["Years"] = [" ".join(map(str, dates[m])) for m in mask.T]
            for j in range(12):
                block[f"M{j+1:02}"] = values[0, :, j]
            details.append(block)
            for effect, series, base in zip(EFFECTS, results[label].T, results["main"][0]):
                summaries.append(dict(Model=label, Effect=effect, Delta_main=series[0]-base,
                                      **interval(series, effect in EFFECTS[:3])))

    all_years = np.ones(86, bool)
    fit("main", all_stations, all_years, original, check="main",
        subsets=dict(**long_records, both_full=both, common_full=whole,
                     distinct_full=distinct, distinct_both_full=distinct & both))
    for label, period, stream in [("early", early, 1), ("late", late, 2)]:
        fit(label, both, period, draws(period.sum(), stream), subsets={"distinct_"+label: both & distinct})
    fit("common", whole, common, draws(common.sum(), 3))
    fit("shared_draws", whole, common, original[:, common])
    fit("constant", all_stations, all_years, original, degree=0, check="centered")
    fit("quadratic", all_stations, all_years, original, degree=2)
    fit("gap", all_stations, all_years, original, left, right, check="trim7")
    fit("middle", all_stations, all_years, original, center, center)
    fit("circular", all_stations, all_years, draws(86, 4, circular=True))
    np.testing.assert_allclose(results["common"][0], results["shared_draws"][0])
    np.testing.assert_allclose(results["main"][0], results["circular"][0])
    tests = [(k, "main", "paired") for k in [*long_records, "both_full", "common_full",
             "constant", "quadratic", "gap", "middle", "distinct_full"]]
    tests += [("gap", "middle", "paired"), ("late", "early", "independent_blocks"),
              ("distinct_late", "distinct_early", "independent_blocks"),
              ("distinct_early", "early", "paired"), ("distinct_late", "late", "paired"),
              ("shared_draws", "common_full", "restricted_86_year_draws")]
    for tag, ref, method in tests:
        delta = results[tag]-results[ref]
        for effect, v in zip(EFFECTS, delta.T):
            differences.append(dict(Model="common" if tag == "shared_draws" else tag,
                                    Reference=ref, Method=method, Effect=effect, **interval(v)))
    summary = pd.DataFrame(summaries)
    ref = read("coast_intervals").query("Dataset=='NB' and Block==5").set_index("Effect")
    cols = ["Estimate", "Low95", "High95", "Low98_33", "High98_33"]
    main = summary.query("Model=='main'").set_index("Effect")
    np.testing.assert_allclose(main.loc[EFFECTS[:3], cols], ref.loc[EFFECTS[:3], cols], atol=2e-8)
    OUT.mkdir(exist_ok=True, parents=True)
    save("coverage", coverage)
    save("estimates", summary)
    save("contrasts", differences)
    save("stations", pd.concat(details))
    print(summary.pivot(index="Model", columns="Effect", values="Estimate")[EFFECTS[:6]])
    print("Maximum failed replicates:", summary.Failed.max(), pd.DataFrame(differences).Failed.max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    run(parser.parse_args().data)
