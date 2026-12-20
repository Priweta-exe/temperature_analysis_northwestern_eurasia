"""Natural Earth 10m land and lakes. Pass directory with land.zip and lakes.zip."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import shapefile
import shapely as sh
from shapely.geometry import shape

R = 6371.


def project(lon, lat, lon0=23., lat0=63.):
    dl = np.radians(lon - lon0)
    p, p0 = np.radians(lat), np.radians(lat0)
    a, b = np.sin(p0), np.cos(p0)
    u, v = np.sin(p), np.cos(p) * np.cos(dl)
    k = R * np.sqrt(2 / (1 + a*u + b*v))
    return np.column_stack((k*np.cos(p)*np.sin(dl), k*(b*u - a*v)))


def layer(path):
    bounds = (-19, 51, 74, 82)
    pieces = []
    with shapefile.Reader(str(path)) as reader:
        for record in reader.iterShapes(bbox=bounds):
            geom = sh.clip_by_rect(shape(record.__geo_interface__), *bounds)
            if not geom.is_empty:
                pieces.append(sh.make_valid(geom))
    return sh.union_all(pieces)


def fractions(lon, lat, land, lakes):
    # The clipping edges lie outside both geodesic disks.
    dx = 1.15 / np.cos(np.radians(lat+1.15))
    def local(layer):
        geom = sh.clip_by_rect(layer, lon-dx, lat-1.15, lon+dx, lat+1.15)
        geom = sh.segmentize(sh.make_valid(geom), 0.05)
        return sh.make_valid(sh.transform(geom, lambda xy: project(*xy.T, lon, lat)))

    dry, lake = local(land), local(lakes)
    result = {}
    for radius in (50, 100):
        disk = sh.Point(0, 0).buffer(2*R*np.sin(radius/(2*R)), quad_segs=128)
        inland = disk.intersection(lake).area / disk.area
        sea = disk.difference(dry).difference(lake).area / disk.area
        if not 0 <= sea + inland <= 1.00000001:
            raise ValueError((lon, lat, sea, inland))
        result[f"Sea_{radius}"] = min(1., sea)
        result[f"Lake_{radius}"] = min(1., inland)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("maps", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sample = pd.read_csv(args.output / "sample.csv", sep=";", decimal=",")
    stations = sample.drop_duplicates("STAID")
    layers = []
    for name in ("land.zip", "lakes.zip"):
        path = args.maps / name
        print(name, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
        layers.append(layer(path))
    rows = [dict(STAID=s.STAID, **fractions(s.Longitude, s.Latitude, *layers))
            for s in stations.itertuples()]
    pd.DataFrame(rows).to_csv(args.output / "water.csv", sep=";", decimal=",",
                              encoding="utf-8-sig", index=False, float_format="%.9f")
