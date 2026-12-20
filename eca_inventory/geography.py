"""Join station and source metadata and measure spherical distances to mapped shores."""
import argparse
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import shapefile


RADIUS = 6371.0
PILOT_IDS = [18232, 18263, 18245, 2685, 18144, 18217]


def xyz(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)


def angle(dot):
    return np.arccos(np.clip(dot, -1, 1))


class Shore:
    def __init__(self, path):
        segments = []
        with shapefile.Reader(str(path)) as reader:
            for line in reader.iterShapes():
                points = np.asarray(line.points)
                for start, end in zip(line.parts, [*line.parts[1:], len(points)]):
                    vectors = xyz(points[start:end, 1], points[start:end, 0])
                    segments.append(np.stack((vectors[:-1], vectors[1:]), axis=1))
        edges = np.concatenate(segments)
        self.start = edges[:, 0].copy()
        self.end = edges[:, 1].copy()
        self.max_arc = angle((self.start * self.end).sum(axis=1)).max()

    def distance(self, point):
        # A closer arc must start within the best endpoint distance plus one arc length.
        dots = np.einsum("ij,j->i", self.start, point)
        bound = min(np.pi, angle(dots.max()) + self.max_arc)
        nearby = dots >= np.cos(bound) - 1e-14
        a, b = self.start[nearby], self.end[nearby]
        best = angle(max(dots.max(), (b @ point).max()))
        normal = np.cross(a, b)
        # The perpendicular foot is on the minor arc only between the two endpoints.
        inside = ((np.cross(normal, a) @ point > 0) &
                  (np.cross(b, normal) @ point > 0))
        if inside.any():
            n = normal[inside]
            sine = np.abs(n @ point) / np.linalg.norm(n, axis=1)
            best = min(best, np.arcsin(np.clip(sine.min(), 0, 1)))
        return RADIUS * best


def degrees(value):
    d, m, s = map(int, value[1:].split(":"))
    return round((d + m / 60 + s / 3600) * (-1 if value.startswith("-") else 1), 6)


def source_metadata(path):
    with ZipFile(path) as archive:
        lines = archive.read("sources.txt").decode("latin1").splitlines()
    pattern = re.compile(r"^\s*(\d+),(.+?),\s*[A-Z]{2},\s*([+-]\d+:\d+:\d+),\s*([+-]\d+:\d+:\d+),\s*(-?\d+),")
    rows = []
    for line in lines:
        match = pattern.match(line)
        if match:
            source, name, lat, lon, height = match.groups()
            rows.append((int(source), name.strip(), degrees(lat), degrees(lon), int(height)))
    columns = ["SOUID", "Source_name", "Source_lat", "Source_lon", "Source_height_m"]
    metadata = pd.DataFrame(rows, columns=columns).set_index("SOUID")
    if not metadata.index.is_unique:
        raise ValueError("Duplicate SOUID in sources.txt")
    return metadata


def pair_count(years):
    full = set(map(int, years.split()))
    return sum(year + 1 in full for year in full)


def build(folder, output):
    stations = pd.read_csv(output / "stations.csv", sep=";", decimal=",", index_col="STAID")
    selected = stations[stations.Pass_NB | stations.Pass_B].copy()
    selected = selected.join(source_metadata(folder / "nonblend.zip"), on="SOUID")
    for col in ["Elevation_m", "Source_height_m"]:
        selected[col] = selected[col].replace(-9999, np.nan)
    points = xyz(selected.Latitude, selected.Longitude)
    sources = xyz(selected.Source_lat, selected.Source_lon)
    selected["Offset_km"] = 2 * RADIUS * np.arcsin(np.linalg.norm(points - sources, axis=1) / 2)
    selected["Height_delta_m"] = selected.Source_height_m - selected.Elevation_m
    pilot = stations.loc[PILOT_IDS]
    pilot_xyz = xyz(pilot.Latitude, pilot.Longitude)
    selected["Pilot_km"] = RADIUS * angle((points @ pilot_xyz.T).max(axis=1))
    for label in ["NB", "B"]:
        pairs = selected["Years_" + label].fillna("").map(pair_count)
        selected["Pairs_" + label] = pairs
        selected["Candidate_" + label] = (pairs >= 50) & (selected.Pilot_km > 10)

    primary = Shore(folder / "coastline.zip")
    minor = Shore(folder / "minor.zip")
    selected["Coast_km"] = [primary.distance(p) for p in points]
    selected["Minor_km"] = [minor.distance(p) for p in points]
    selected["Nearest_km"] = selected[["Coast_km", "Minor_km"]].min(axis=1)
    selected["Source_coast_km"] = [
        primary.distance(p) if np.isfinite(p).all() else np.nan for p in sources
    ]
    selected["Check_island"] = selected.Coast_km - selected.Nearest_km > 1
    selected["Check_metadata"] = (
        selected.Source_lat.isna() | selected.Height_delta_m.isna() |
        (selected.Offset_km > 0.001) | (selected.Height_delta_m != 0)
    )
    selected = selected.drop(columns=["Years_NB", "Years_B"])
    selected.to_csv(output / "geography.csv", sep=";", decimal=",", encoding="utf-8-sig",
                    float_format="%.6f")
    for label in ["NB", "B"]:
        group = selected[selected["Candidate_" + label]]
        print(label, len(group), group[["Elevation_m","Source_height_m","Coast_km"]].count().to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Directory containing stations.csv")
    args = parser.parse_args()
    build(args.folder, args.output)

