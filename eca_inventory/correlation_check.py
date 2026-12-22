"""Protocol 1.2 D. Run after coast.py, with the original NB sample."""
from pathlib import Path

import numpy as np
import pandas as pd

from coast import cells, counts, design, model, read, stations, weights
from time_checks import correlations, interval, summarize

OUT = Path(__file__).resolve().parents[1] / "results" / "correlation_check.csv"
EFFECTS = ["H1", "H2", "H3", "R", "W", "S"]


def ranks(values):
    """Average ranks, centered and scaled to length one. Missing positions contribute zero."""
    flat = values.reshape(-1, values.shape[-1])
    r = pd.DataFrame(flat).rank(axis=1, method="average").to_numpy(copy=True)
    r -= np.nanmean(r, axis=1, keepdims=True)
    r[np.isnan(r)] = 0
    with np.errstate(invalid="ignore"):
        r /= np.linalg.norm(r, axis=1, keepdims=True)
    return r.reshape(values.shape)


def spearman(temp, draws):
    # Each row of "years" literally repeats each start year as often as it was drawn.
    years = np.repeat(np.tile(np.arange(86), len(draws)), draws.astype(int).ravel()).reshape(-1, 86)
    out = np.empty((len(draws), temp.shape[1], 12))
    t = np.arange(86) - 40.
    for i, series in enumerate(temp.transpose(1, 0, 2)):
        valid = np.isfinite(series[:, 0])
        assert np.array_equal(np.isfinite(series).all(axis=1), valid)
        f = draws * valid
        z = t - (f @ t / f.sum(axis=1))[:, None]
        beta = ((f*z) @ np.nan_to_num(series)) / (f*z**2).sum(axis=1)[:, None]
        # Removing the intercept has no effect on ranks within a month.
        x = series[years] - t[years, None]*beta[:, None, :]
        ranked = ranks(x.transpose(0, 2, 1))
        out[:, i, :11] = np.einsum("ijk,ijk->ij", ranked[:, :-1], ranked[:, 1:])
        # January must follow that December in the calendar, even across a block edge.
        january = np.r_[series[1:, 0], np.nan][years] - (t[years]+1)*beta[:, 0, None]
        pair = np.stack([x[:, :, 11], january], axis=1)
        pair = np.where(np.isfinite(pair).all(axis=1, keepdims=True), pair, np.nan)
        u, v = ranks(pair).transpose(1, 0, 2)
        out[:, i, 11] = np.einsum("ij,ij->i", u, v)
        if i % 50 == 0:
            print("Spearman", i+1, "of", temp.shape[1], flush=True)
    return out


def fisher(g, r):
    # Only the three within-station means use the Fisher scale.
    if np.nanmax(np.abs(r)) > 1+1e-10:
        raise ValueError("Invalid Pearson coefficient")
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.arctanh(np.where(np.abs(r) >= 1, np.nan, r))
    total = np.tanh(z.mean(axis=2))
    winter = np.tanh(z[:, :, [11, 0, 1]].mean(axis=2))
    summer = np.tanh(z[:, :, 5:8].mean(axis=2))
    w = weights(cells(g))
    b = model(design(g), w)[1]
    return np.column_stack([(winter-summer) @ w, total @ b, (summer-winter) @ b,
                            total @ w, winter @ w, summer @ w])


def run():
    g = stations().query("Dataset=='NB'").reset_index(drop=True)
    a = read("anomalies").query("Dataset=='NB'").set_index(["Year", "STAID", "Month"])
    idx = pd.MultiIndex.from_product([range(1940, 2026), g.STAID, range(1, 13)])
    temp = a.TG_C.reindex(idx).to_numpy().reshape(86, len(g), 12)
    valid = np.isfinite(temp[:, :, 0])
    np.testing.assert_array_equal(valid.sum(0), g.Full_years)
    np.testing.assert_array_equal((valid[:-1] & valid[1:]).sum(0), g.Pairs)
    pairs = int(11*g.Full_years.sum()+g.Pairs.sum())
    assert (len(g), len(np.unique(cells(g))), pairs) == (235, 153, 189557)
    rng = np.random.default_rng(np.random.SeedSequence(19402025).spawn(2)[0])
    draws = np.vstack([np.ones(86), counts(5, rng)])
    r = correlations(temp, temp, draws, degree=1)
    baseline = summarize(g, r)[:, :6]
    transformed = fisher(g, r)
    limits = np.abs(r) >= 1
    print("Undefined Fisher transforms, observed / bootstrap:", limits[0].sum(), limits[1:].sum())
    del r
    ranked = summarize(g, spearman(temp, draws))[:, :6]
    rows = []
    for name, result in [("Pearson", baseline), ("Fisher", transformed), ("Spearman", ranked)]:
        for j, effect in enumerate(EFFECTS):
            v = result[:, j]
            diff = interval(v - baseline[:, j])
            rows.append(dict(Method=name, Effect=effect, Stations=len(g), Cells=153, Pairs=pairs,
                             Missing_pairs=len(g)*1031-pairs, **interval(v, j<3),
                             Delta=diff["Estimate"], DeltaLow95=diff["Low95"], DeltaHigh95=diff["High95"],
                             DeltaFailed=diff["Failed"]))
    summary = pd.DataFrame(rows)
    ref = read("coast_intervals").query("Dataset=='NB' and Block==5").set_index("Effect")
    cols = ["Estimate", "Low95", "High95", "Low98_33", "High98_33"]
    np.testing.assert_allclose(summary.iloc[:3][cols], ref.loc[EFFECTS[:3], cols], atol=2e-8)
    OUT.parent.mkdir(exist_ok=True, parents=True)
    summary.to_csv(OUT, sep=";", decimal=",", index=False, encoding="utf-8-sig", float_format="%.9f")
    print(summary[["Method", "Effect", "Estimate", "Low98_33", "High98_33", "Failed",
                   "Delta", "DeltaLow95", "DeltaHigh95"]].to_string(index=False))


if __name__ == "__main__":
    run()
