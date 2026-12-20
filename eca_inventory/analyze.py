"""Protocol 1.0, sections 4.1–4.2 and descriptive grid averages."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from audit import DATES, YEAR_LENGTH, catalog, daily, transitions
from verify import verify
from water import project

YEARS = np.arange(1940, 2026)
START = np.flatnonzero(DATES.is_month_start)
END = np.r_[START[1:], len(DATES)]


def monthly(tg, full):
    total = np.r_[0, np.cumsum(tg, dtype=np.int64)]
    values = []
    for left, right in [(0, 0), (0, 7), (7, 0)]:
        means = (total[END-right] - total[START+left]) / (END-START-left-right) / 10
        values.append(means.reshape(-1, 12)[full])
    return np.array(values)


def residuals(data, years):
    design = np.column_stack((np.ones(len(years)), years-1980))
    coeff = np.linalg.lstsq(design, data, rcond=None)[0]
    return data - design @ coeff


def shifted(x, lag):
    return np.r_[x.ravel()[lag:], np.full(lag, np.nan)].reshape(x.shape)


def pearson(x, y):
    if len(x) < 50:
        return np.nan, "below_50"
    if min(np.ptp(x), np.ptp(y)) < 1e-12:
        return np.nan, "constant"
    u, v = x-x.mean(), y-y.mean()
    return (u @ v) / np.sqrt((u @ u)*(v @ v)), ""


def calculate(key, station, full, data):
    years = YEARS[full]
    a, left, right, centered = np.full((4, len(YEARS), 12), np.nan)
    for dest, values in zip((a, left, right), data):
        dest[full] = residuals(values, years)
    centered[full] = data[0] - data[0].mean(axis=0)
    frame = pd.DataFrame(dict(Dataset=key, STAID=station, Year=years.repeat(12),
                              Month=np.tile(np.arange(1, 13), len(years)),
                              TG_C=data[0].ravel(), Anomaly_C=a[full].ravel(),
                              Centered_C=centered[full].ravel()))
    one, two = shifted(a, 1), shifted(a, 2)
    rows = []
    for variant, lag, x, y in [
        ("main", 1, a, one), ("main", 2, a, two),
        ("common", 1, a, one), ("common", 2, a, two),
        ("centered", 1, centered, shifted(centered, 1)),
        ("trim7", 1, left, shifted(right, 1)),
    ]:
        valid = np.isfinite(x) & np.isfinite(y)
        if variant == "common":
            valid &= np.isfinite(one) & np.isfinite(two)
        for m, mask in enumerate(valid.T):
            r, reason = pearson(x[mask, m], y[mask, m])
            rows.append(dict(Dataset=key, STAID=station, Variant=variant, Lag=lag,
                             Month=m+1, Target=(m+lag)%12+1, N=mask.sum(), r=r,
                             Reason=reason, Start_years=" ".join(map(str, YEARS[mask]))))
    return frame, rows


def save(frame, out, name):
    frame.to_csv(out / (name+".csv"), sep=";", decimal=",", encoding="utf-8-sig",
                 index=False, float_format="%.9f")


def summarize(out, sample, correlations):
    water = pd.read_csv(out / "water.csv", sep=";", decimal=",")
    info = sample.merge(water, on="STAID", validate="many_to_one", how="left")
    if info[water.columns].isna().any().any():
        raise ValueError("Missing water data")
    cells = np.floor(project(info.Longitude.to_numpy(), info.Latitude.to_numpy())/100).astype(int)
    info["Cell"] = [f"x{x}_y{y}" for x, y in cells]
    info["Weight"] = 1 / (info.groupby("Dataset").Cell.transform("nunique") *
                          info.groupby(["Dataset", "Cell"]).STAID.transform("size"))
    if not np.allclose(info.groupby("Dataset").Weight.sum(), 1):
        raise ValueError("Incorrect weights")
    index = ["Dataset", "STAID"]
    main = correlations.query("Variant == 'main' and Lag == 1").pivot(
        index=index, columns="Month", values="r")
    if main.isna().any().any():
        raise ValueError("Incomplete station")
    info = info.join(main.mean(axis=1).rename("R"), on=index)
    for name, months in [("W", [12, 1, 2]), ("S", [6, 7, 8])]:
        info = info.join(main[months].mean(axis=1).rename(name), on=index)
    info["W_minus_S"] = info.W - info.S
    save(info, out, "station_results")
    keys = ["Dataset", "Variant", "Lag", "Month", "Target"]
    joined = correlations.dropna(subset=["r"]).merge(info[index+["Cell"]], on=index,
                                                    validate="many_to_one")
    grid = joined.groupby(keys+["Cell"]).r.mean().groupby(keys).agg(["mean", "size"])
    grid.columns = ["Grid_r", "Cells"]
    grid["Station_r"] = joined.groupby(keys).r.mean()
    grid["Stations"] = joined.groupby(keys).size()
    save(grid.reset_index(), out, "regional")
    for key, group in info.groupby("Dataset"):
        print(key, len(group), group.Cell.nunique(),
              np.average(group[["W", "S", "W_minus_S", "R"]], weights=group.Weight, axis=0))


def run(data, out):
    sample = verify(data, out)
    geo = pd.read_csv(out / "geography.csv", sep=";", decimal=",").set_index("STAID")
    frames, rows, cache, check, metadata = [], [], {}, [], []
    for key, file in [("NB", "nonblend.zip"), ("B", "blend.zip")]:
        with ZipFile(data / file) as archive:
            names = catalog(archive) if key == "B" else {}
            for s in sample[sample.Dataset == key].itertuples():
                sid = s.STAID
                source = int(geo.loc[sid, "SOUID"]) if key == "NB" else None
                tg, origin, full = daily(archive, sid, source, names)
                if (full.sum(), transitions(full)) != (s.Full_years, s.Pairs):
                    raise ValueError(sid)
                frame, result = calculate(key, sid, full, monthly(tg, full))
                frames.append(frame)
                rows.extend(result)
                metadata.append((key, sid, full.sum(), transitions(full)))
                if not s.Paired:
                    continue
                if key == "NB":
                    cache[sid] = tg, origin, full
                    continue
                raw, ids, available = cache.pop(sid)
                common = available & full
                days = np.repeat(common, YEAR_LENGTH)
                if transitions(common) < 50:
                    raise ValueError(sid)
                pair, base = calculate("P", sid, common, monthly(raw, common))
                other, test = calculate("P", sid, common, monthly(tg, common))
                changes = np.count_nonzero(tg[days] != raw[days])
                if changes or not pair.equals(other):
                    raise ValueError(f"Paired data differ at {sid}, store both series")
                frames.append(pair)
                rows.extend(base)
                metadata.append(("P", sid, common.sum(), transitions(common)))
                for a, b in zip(base[:24], test[:24]):
                    check.append(dict(STAID=sid, Days=days.sum(), Changed_TG=changes,
                                      Changed_SOUID=np.count_nonzero(ids[days] != origin[days]),
                                      Month=a["Month"], Lag=a["Lag"], N=a["N"],
                                      Delta_r=b["r"]-a["r"]))
    if cache:
        raise ValueError("Missing paired stations")
    meta = pd.DataFrame(metadata, columns=["Dataset", "STAID", "Full_years", "Pairs"])
    locations = sample.drop_duplicates("STAID")[["STAID", "Station", "Country", "Region",
                                                 "Latitude", "Longitude", "Elevation_m", "Coast_km"]]
    corr = pd.DataFrame(rows)
    summarize(out, meta.merge(locations, on="STAID"), corr)
    save(pd.DataFrame(check), out, "paired_check")
    save(corr, out, "correlations")
    save(pd.concat(frames, ignore_index=True), out, "anomalies")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
