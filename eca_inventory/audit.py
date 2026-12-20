"""Audit ECA&D TG 1940–2025 against the protocol geography inventory."""
import argparse
from collections import defaultdict
from io import BytesIO
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


DATES = pd.date_range("1940-01-01", "2025-12-31")
DATE_KEYS = DATES.strftime("%Y%m%d").astype(int).to_numpy()
YEAR_START = np.flatnonzero(DATES.is_year_start)
YEAR_LENGTH = np.diff(np.append(YEAR_START, len(DATES)))
MISSING = -9999


def catalog(archive):
    sources = {}
    for line in archive.read("sources.txt").decode("latin1").splitlines():
        fields = line.split(",")
        if fields[0].strip().isdigit():
            station, source = map(int, fields[:2])
            sources[station, source] = fields[2].strip()
    return sources


def daily(archive, station, source, names):
    key = f"STAID{station:06d}" if source is None else f"SOUID{source:06d}"
    body = archive.read(f"TG_{key}.txt").rsplit(b"Q_TG", 1)[1]
    frame = pd.read_csv(BytesIO(body), names=["station", "source", "date", "tg", "flag"],
                        dtype="int32")
    if not frame.station.eq(station).all():
        raise ValueError(f"Unexpected STAID in {key}")
    frame = frame[frame.date.between(19400101, 20251231) &
                  frame.flag.eq(0) & frame.tg.ne(MISSING)].copy()
    if frame.date.duplicated().any():
        frame = frame.drop_duplicates()
        if frame.date.duplicated().any():
            raise ValueError(f"Inspect conflicting observations in {key}")
    index = np.searchsorted(DATE_KEYS, frame.date)
    if not np.array_equal(DATE_KEYS[index], frame.date):
        raise ValueError(f"Invalid date in {key}")
    tg = np.full(len(DATES), MISSING, dtype=np.int16)
    origin = np.zeros(len(DATES), dtype=np.int32)
    tg[index] = frame.tg
    if source is None:
        # In this release daily blended identifiers use a different numerical base.
        # Validate each conversion against this station's own sources.txt entries.
        for raw in frame.source.unique():
            code = int(raw) if raw >= 900000 else int(raw) + 100000
            if (station, code) not in names:
                raise ValueError(f"Unknown source {station}/{raw} -> {code}")
            origin[index[frame.source.to_numpy() == raw]] = code
    else:
        if not frame.source.eq(source).all():
            raise ValueError(f"Unexpected SOUID in {key}")
        origin[index] = source
    full = np.logical_and.reduceat(tg != MISSING, YEAR_START)
    return tg, origin, full


def transitions(full):
    return int(np.count_nonzero(full[1:] & full[:-1]))


def overlaps(series):
    owners = defaultdict(list)
    for station, (_, origin, _) in series.items():
        for code in np.unique(origin):
            if code:
                owners[code].append(station)
    pairs = sorted({pair for ids in owners.values() for pair in combinations(ids, 2)})
    rows = []
    for left, right in pairs:
        x, a, _ = series[left]
        y, b, _ = series[right]
        both = (a != 0) & (b != 0)
        shared = both & (a == b)
        count = int(shared.sum())
        if count:
            rows.append([left, right, count, int(both.sum()), count / both.sum(),
                         count / min(np.count_nonzero(a), np.count_nonzero(b)),
                         int((x[shared] != y[shared]).sum())])
    return pd.DataFrame(rows, columns=["STAID_A", "STAID_B", "Shared_days", "Common_days",
                                       "Share_common", "Share_shorter", "Different_TG"])


def audit(archive, geo, label, names):
    first = {}
    first_full = {}
    retained = {}
    summary = []
    provenance = []
    for station, row in geo[geo["Candidate_" + label]].sort_index().iterrows():
        source = int(row.SOUID) if label == "NB" else None
        tg, origin, full = daily(archive, station, source, names)
        if transitions(full) != row["Pairs_" + label]:
            raise ValueError(f"Inventory mismatch for {label} {station}")
        # A fixed calendar preserves the dates of missing observations in comparisons.
        keep = first.setdefault(tg.tobytes(), station)
        used = np.repeat(full, YEAR_LENGTH)
        full_key = np.where(used, tg, MISSING).tobytes()
        keep_full = first_full.setdefault(full_key, station)
        if keep == station:
            retained[station] = (tg, np.where(used, origin, 0), full)
        codes, counts = np.unique(origin[used], return_counts=True)
        for code, count in zip(codes, counts):
            dates = DATES[used & (origin == code)]
            provenance.append([label, station, code, names[station, code], int(count),
                               count / used.sum(), dates[0].date(), dates[-1].date(),
                               code == row.SOUID, keep])
        summary.append([label, station, row.Station, row.Country, row.Region, keep, keep_full,
                        int(full.sum()), transitions(full), int(used.sum()), len(codes),
                        int(codes[counts.argmax()]), counts.max()/used.sum(),
                        float(np.mean(origin[used] != row.SOUID))])
    return retained, summary, provenance


def compare_versions(single, blended):
    rows = []
    for station in sorted(single.keys() & blended.keys()):
        x, a, years_a = single[station]
        y, b, years_b = blended[station]
        full = years_a & years_b
        used = np.repeat(full, YEAR_LENGTH)
        rows.append([station, int(full.sum()), transitions(full), int(used.sum()),
                     int((a[used] != b[used]).sum()), int((x[used] != y[used]).sum())])
    return pd.DataFrame(rows, columns=["STAID","Full_years","Pairs","Days","Changed_SOUID","Changed_TG"])


def check_origins(archive, mixed):
    """Compare every attributed observation with its separate series when available."""
    owners = defaultdict(list)
    for station, (_, origin, _) in mixed.items():
        for code in np.unique(origin):
            if code:
                owners[code].append(station)
    rows = []
    for code, stations in sorted(owners.items()):
        filename = f"TG_SOUID{code:06d}.txt"
        total = matched = different = 0
        available = filename in archive.NameToInfo
        if available:
            header = archive.read(filename).rsplit(b"Q_TG", 1)[1]
            station = int(header.split(b",", 1)[0])
            ref, _, _ = daily(archive, station, code, {})
        for station in stations:
            tg, origin, _ = mixed[station]
            mask = origin == code
            total += int(mask.sum())
            if available:
                mask &= ref != MISSING
                matched += int(mask.sum())
                different += int((tg[mask] != ref[mask]).sum())
        rows.append([code, len(stations), available, total, matched, different])
    return pd.DataFrame(rows, columns=["SOUID", "Stations", "Available", "Days", "Checked", "Different_TG"])


def run(folder, output):
    geo = pd.read_csv(output / "geography.csv", sep=";", decimal=",", index_col="STAID")
    with ZipFile(folder / "blend.zip") as blend, ZipFile(folder / "nonblend.zip") as raw:
        names = catalog(blend)
        nb, stats_nb, sources_nb = audit(raw, geo, "NB", names)
        mixed, stats_b, sources_b = audit(blend, geo, "B", names)
        checks = check_origins(raw, mixed)
    summary = pd.DataFrame(stats_nb + stats_b, columns=[
        "Dataset", "STAID", "Station", "Country", "Region", "Keep_STAID", "Full_only_STAID",
        "Full_years", "Pairs", "Days", "Sources", "Main_SOUID", "Main_share", "Other_share"])
    origins = pd.DataFrame(sources_nb + sources_b, columns=[
        "Dataset","STAID","SOUID","Source","Days","Share","First_date","Last_date","Reference","Keep_STAID"])
    shared = overlaps(mixed)
    paired = compare_versions(nb, mixed)
    selected = summary[summary.STAID == summary.Keep_STAID].copy()
    selected["Shared_B"] = selected.Dataset.eq("B") & selected.STAID.isin(
        set(shared.STAID_A) | set(shared.STAID_B))
    selected["Paired"] = selected.STAID.isin(paired.loc[paired.Pairs >= 50, "STAID"])
    selected = selected.join(geo[["Latitude", "Longitude", "Elevation_m", "Coast_km"]], on="STAID")
    files = {"audit": summary, "origins": origins, "shared_B": shared,
             "shared_NB": overlaps(nb), "paired": paired, "sample": selected,
             "source_checks": checks}
    for name, table in files.items():
        table.to_csv(output / f"{name}.csv", sep=";", decimal=",", encoding="utf-8-sig",
                     index=False, float_format="%.8f")
    print("Non-blended", len(nb), "Blended", len(mixed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.folder, args.output)

