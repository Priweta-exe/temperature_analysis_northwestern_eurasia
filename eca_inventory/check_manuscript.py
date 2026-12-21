"""Independently cross-check first-draft estimates using the exported tables."""
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile
import argparse

import numpy as np
import pandas as pd


def check(directory, data=None):
    def nb(file):
        frame = pd.read_csv(directory / (file + ".csv"), sep=";", decimal=",")
        if "Dataset" in frame:
            frame = frame[frame.Dataset == "NB"]
        return frame

    def close(actual, expected):
        # Exports round temperatures and coefficients to nine decimal places.
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-7)

    def weights(frame):
        return 1 / (frame.Cell.nunique() * frame.groupby("Cell").Cell.transform("size").to_numpy())

    s = nb("station_results").set_index("STAID").sort_index()
    w = weights(s)
    close(w, s.Weight)
    close([len(s), s.Cell.nunique(), s.Full_years.sum(), s.Pairs.sum()], [235, 153, 15877, 14910])
    close(np.histogram(s.Pairs, [50, 60, 70, 80, 86])[0], [92, 77, 57, 9])

    # Make a real calendar. A gap must not connect non-consecutive years.
    a = nb("anomalies").set_index(["STAID", "Year", "Month"])
    idx = pd.MultiIndex.from_product([s.index, range(1940, 2026), range(1, 13)])
    grid = a.reindex(idx)
    close(len(a), grid.TG_C.notna().sum())
    temp = grid.TG_C.to_numpy().reshape(len(s), 86, 12)
    residual = grid.Anomaly_C.to_numpy().reshape(temp.shape)
    valid = np.isfinite(temp).all(2)
    close(valid.sum(1), s.Full_years)
    close((valid[:, 1:] & valid[:, :-1]).sum(1), s.Pairs)
    for i, mask in enumerate(valid):
        years = np.arange(1940, 2026)[mask]
        x = np.column_stack([np.ones(len(years)), years - years.mean()])
        y = temp[i, mask]
        close(y - x @ np.linalg.lstsq(x, y, rcond=None)[0], residual[i, mask])

    flat = residual.reshape(len(s), -1)
    lead = [np.pad(flat[:, k:], ((0, 0), (0, k)), constant_values=np.nan).reshape(temp.shape)
            for k in (1, 2)]
    corr = nb("correlations")
    region = nb("regional")
    for variant, lag in [("main", 1), ("common", 1), ("common", 2)]:
        other = lead[lag-1]
        ok = np.isfinite(residual) & np.isfinite(other)
        if variant == "common":
            ok &= np.isfinite(lead[0]) & np.isfinite(lead[1])
        x, y = [np.where(ok, v, np.nan) for v in (residual, other)]
        x -= np.nanmean(x, axis=1, keepdims=True)
        y -= np.nanmean(y, axis=1, keepdims=True)
        r = np.nansum(x*y, axis=1) / np.sqrt(np.nansum(x*x, axis=1)*np.nansum(y*y, axis=1))
        ref = corr[(corr.Variant == variant) & (corr.Lag == lag)]
        for col, value in [("r", r), ("N", ok.sum(1))]:
            close(value, ref.pivot(index="STAID", columns="Month", values=col).loc[s.index])
        rows = region[(region.Variant == variant) & (region.Lag == lag)].sort_values("Month")
        close(w @ r, rows.Grid_r)
        if variant == "main":
            close(r.mean(1), s.R)
            close(r[:, [11, 0, 1]].mean(1), s.W)
            close(r[:, 5:8].mean(1), s.S)

    # Solve the weighted regressions by least squares rather than normal equations.
    design = np.column_stack([np.ones(len(s)), s.Coast_km/100, s.Latitude-63, s.Elevation_m/100])
    diag = nb("diagnostics").set_index("STAID").loc[s.index]
    root = np.sqrt(w)
    slopes = {}
    for key in ["R", "W", "S"]:
        beta = np.linalg.lstsq(design * root[:, None], s[key] * root, rcond=None)[0]
        slopes[key] = beta[1]
        close(design[:, :2] @ beta[:2], diag[key + "_line"])
        close(s[key] - design[:, 2:] @ beta[2:], diag[key + "_adjusted"])
    estimates = [w @ (s.W-s.S), slopes["R"], slopes["S"]-slopes["W"]]
    ci = nb("coast_intervals").query("Block == 5").set_index("Effect").loc[["H1", "H2", "H3"]]
    close(estimates, ci.Estimate)
    print(ci[["Estimate", "Low95", "High95", "Low98_33", "High98_33"]].to_string())

    # Classify the target with the thresholds of its own calendar month.
    lo, hi = np.nanquantile(residual, [1/3, 2/3], axis=1, keepdims=True)
    state = np.where(residual < lo, 0, np.where(residual > hi, 2, 1))
    target = np.roll(state.reshape(len(s), -1), -1, axis=1).reshape(temp.shape)
    ok = np.isfinite(residual) & np.isfinite(lead[0])
    counts = np.stack([((state == i) & (target == j) & ok).sum(1)
                       for i in range(3) for j in range(3)], axis=-1).reshape(len(s), 12, 3, 3)
    close(counts.sum(), 189557)
    freq = 100 * counts / counts.sum(3, keepdims=True)
    base = 100 * counts.sum(2) / counts.sum((2, 3))[:, :, None]
    table = nb("persistence_matrix")
    summary = nb("persistence_summary")
    periods = {"DJF": [11, 0, 1], "MAM": [2, 3, 4], "JJA": [5, 6, 7],
               "SON": [8, 9, 10], "Year": list(range(12))}
    periods.update({str(m+1): [m] for m in range(12)})
    bands = np.digitize(s.Coast_km, [25, 100, 200, 300])
    labels = ["cold", "middle", "warm"]
    rows = pd.MultiIndex.from_product([labels, labels])
    for j, band in enumerate(["0", "25", "100", "200", "300", "All"]):
        take = (bands == j) if band != "All" else np.ones(len(s), dtype=bool)
        weight = weights(s[take])
        for period, months in periods.items():
            raw = counts[take][:, months].sum((0, 1))
            p = np.average(freq[take][:, months].mean(1), weights=weight, axis=0)
            b = weight @ base[take][:, months].mean(1)
            t = table[(table.Band == band) & (table.Period == period)]
            t = t.set_index(["Start", "Target"]).loc[rows]
            close(t.Both, raw.ravel())
            close(t.Starts, np.repeat(raw.sum(1), 3))
            close(t.Targets, np.tile(raw.sum(0), 3))
            close(t.Conditional, p.ravel())
            close(t.Base, np.tile(b, 3))
            u = summary[(summary.Band == band) & (summary.Period == period)].iloc[0]
            close([u.Cold, u.Warm, u.Asymmetry],
                  [p[0, 0], p[2, 2], (p[2, 2]-b[2]) - (p[0, 0]-b[0])])
            if band == "All" and period == "MAM":
                print(f"MAM warm to cold: {p[2, 0]:.6f}% ({raw[2, 0]} of {raw[2].sum()} unweighted)")

    year = np.mean(residual, axis=2)
    cut = np.nanquantile(year, [.1, .9], axis=1)
    annual = nb("annual_summary").query("Method == 'Detrended'")
    for metric, tail in [("Cold", year <= cut[0, :, None]), ("Warm", year >= cut[1, :, None])]:
        close(tail.sum(), 1690)
        contribution = np.nanmean(np.where(tail[:, :, None], residual, np.nan), axis=1)/12
        v = w @ contribution
        close(np.r_[v.sum(), v], annual[annual.Metric == metric].sort_values("Month").Estimate)
        print(f"{metric}, Feb minus Jan: {v[1]-v[0]:+.6f} C")

    h = nb("h4_stations").set_index("STAID").loc[s.index]
    angles = nb("horizon").groupby("STAID").Angle_deg.mean().loc[s.index]
    close(angles, h.C_deg)
    h4 = nb("h4_checks")
    for test, drop in [("main", []), ("no_flags", h.index[h.Check_height]),
                       ("top_4", h.nlargest(4, "C_deg").index),
                       ("top_4_no_flags", h.index[h.Check_height].union(h.nlargest(4, "C_deg").index))]:
        keep = ~s.index.isin(drop)
        scale = np.sqrt(weights(s[keep]))
        matrix = np.column_stack([design, angles/5])[keep]
        value = np.linalg.lstsq(matrix * scale[:, None], (s.S-s.W)[keep] * scale, rcond=None)[0][-1]
        ref = h4[(h4.Test == test) & (h4.Block == 5)].iloc[0]
        close([value, keep.sum()], [ref.SW, ref.N])
    print("All exported-table cross-checks passed.")

    geo = nb("geography").set_index("STAID").loc[s.index]
    close(geo.Coast_km, s.Coast_km)
    edges = [25, 100, 200, 300]
    changed = np.digitize(geo.Nearest_km, edges) != bands
    print("Minor islands, reductions over 1 km:", int((geo.Coast_km-geo.Nearest_km > 1).sum()))
    print(geo.loc[changed, ["Station", "Coast_km", "Nearest_km"]].to_string())
    if data is not None:
        # Only the optional daily check reuses the release reader and verifier.
        from audit import MISSING, daily
        from verify import verify

        verify(data, directory)
        lat, lon = np.radians(s.Latitude.to_numpy()), np.radians(s.Longitude.to_numpy())
        print("Nearby pairs: STAIDs, km, matching days / common valid days")
        with ZipFile(data / "nonblend.zip") as archive:
            for i, j in combinations(range(len(s)), 2):
                hav = (np.sin((lat[i]-lat[j])/2)**2 + np.cos(lat[i])*np.cos(lat[j])
                       * np.sin((lon[i]-lon[j])/2)**2)
                distance = 12742*np.arcsin(np.sqrt(hav))
                if distance > 10:
                    continue
                first, second = s.index[i], s.index[j]
                x, y = [daily(archive, k, int(geo.at[k, "SOUID"]), {})[0]
                        for k in (first, second)]
                common = (x != MISSING) & (y != MISSING)
                print(first, second, round(distance, 3), (common & (x == y)).sum(), "/", common.sum())
        # Diagnostic only. Do not remove any stations from the frozen sample.
        for drop in ([5371, 5488], [5372, 5484]):
            keep = ~s.index.isin(drop)
            weight = weights(s[keep])
            scale = np.sqrt(weight)
            outcomes = s.loc[keep, ["R", "W", "S"]].to_numpy()
            slopes = np.linalg.lstsq(design[keep] * scale[:, None],
                                     outcomes * scale[:, None], rcond=None)[0][1]
            print("Without", drop, "H1-H3:", weight @ (outcomes[:, 1]-outcomes[:, 2]),
                  slopes[0], slopes[2]-slopes[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).with_name("protocol"))
    parser.add_argument("--data", type=Path, help="Optional directory with five frozen archives")
    args = parser.parse_args()
    check(args.directory, args.data)
