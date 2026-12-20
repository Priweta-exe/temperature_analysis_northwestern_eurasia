"""Protocol 1.1. Run with DEM cache and Natural Earth directory as arguments."""
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import shapely as sh

from fetch_dem import OUT, name, tiles
from water import layer

R = 6371000.
AZ = np.arange(0,360,10)
DIST = np.arange(1000,25001,100)
SECTOR = (np.arange(36)[:,None]+np.arange(-4,5))%36


def destination(s, az, distance):
    a,p = np.radians(az), np.radians(s.Latitude)
    d = distance/R
    lat = np.arcsin(np.sin(p)*np.cos(d)+np.cos(p)*np.sin(d)*np.cos(a))
    dl = np.arctan2(np.sin(a)*np.sin(d)*np.cos(p),np.cos(d)-np.sin(p)*np.sin(lat))
    return np.degrees(lat), s.Longitude+np.degrees(dl)


class Dem:
    def __init__(self, folder):
        self.folder = folder
        self.listed = {n.strip().strip("/") for n in (folder/"tileList.txt").read_text().splitlines()}
        self.files = pd.read_csv(OUT/"terrain_tiles.csv",sep=";").set_index("Tile").SHA256.to_dict()
        if sorted(self.files)!=tiles():
            raise ValueError("Check tile manifest")
        self.checked = set()

    @lru_cache(maxsize=16)
    def load(self, key):
        digest = self.files[key]
        if key not in self.listed and digest=="ocean":
            return None
        path = self.folder/(key+".tif")
        if key not in self.checked:
            if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                raise ValueError(key)
            self.checked.add(key)
        with rasterio.open(path) as f:
            if f.crs.to_epsg()!=4326 or f.height!=1200:
                raise ValueError(key)
            return f.read(1,masked=True).filled(np.nan), ~f.transform

    def sample(self, lat, lon):
        out = np.zeros_like(lat,dtype=float)
        # GLO-90 includes the north and west nodes of each tile.
        y = np.ceil(lat-0.5/1200).astype(int)-1
        x = np.floor(lon).astype(int)
        for j in np.unique(y):
            for i in np.unique(x[y==j]):
                mask = (y==j)&(x==i)
                item = self.load(name(j,i))
                if item is None:
                    continue
                z,inv = item
                col,row = inv*(lon[mask],lat[mask])
                index = np.floor(col).astype(int)
                rows = np.clip(np.floor(row).astype(int),0,z.shape[0]-1)
                vals = z[rows,np.minimum(index,z.shape[1]-1)].astype(float)
                edge = index>=z.shape[1]
                if edge.any():
                    east = self.load(name(j,i+1))
                    vals[edge] = 0 if east is None else east[0][rows[edge],0]
                out[mask] = vals
        if not np.all(np.isfinite(out)) or np.any((out < -500)|(out > 9000)):
            raise ValueError("Invalid DEM sample")
        return out


def angles(z,h,d=DIST):
    t = d/R
    a = np.arctan2((R+z)*np.cos(t)-(R+h),(R+z)*np.sin(t))
    return np.maximum(0,np.degrees(a))


def station(s,dem,land,lakes):
    h = s.Elevation_m
    center = dem.sample(np.array([s.Latitude]),np.array([s.Longitude]))[0]
    z = dem.sample(*destination(s,AZ[:,None],DIST))
    rotated = dem.sample(*destination(s,AZ[:,None]+5,DIST))
    a = angles(z,h)
    peaks = a.max(axis=1)
    barrier = np.maximum(0,z.max(axis=1)-h)
    radius = R*np.arccos(np.cos(25000/R)+(np.arange(50)+.5)/50*
                         (np.cos(100000/R)-np.cos(25000/R)))
    lat,lon = destination(s,AZ[:,None],radius)
    sea = ~(sh.contains_xy(land,lon,lat)|sh.contains_xy(lakes,lon,lat))
    counts = sea.sum(axis=1)[SECTOR].sum(axis=1)
    best = counts.argmax() if np.ptp(counts)>0 else None
    xy = np.arange(-25000,25001,250)
    x,y = np.meshgrid(xy,xy)
    r = np.hypot(x,y)
    keep = r<=25000
    lat,lon = destination(s,np.degrees(np.arctan2(x[keep],y[keep])),r[keep])
    heights = dem.sample(lat,lon)
    dry = sh.contains_xy(land,lon,lat)&~sh.contains_xy(lakes,lon,lat)
    row = {k:getattr(s,k) for k in ["STAID","Country","Station","Latitude","Longitude","Elevation_m"]}
    row.update(C_deg=peaks.mean(),West_deg=peaks[23:32].mean(),
               C_10km_deg=a[:,DIST<=10000].max(axis=1).mean(),
               C_from2km_deg=a[:,DIST>=2000].max(axis=1).mean(),
               C_dem_deg=angles(z,center).max(axis=1).mean(),
               C_rot5_deg=angles(rotated,h).max(axis=1).mean(),
               DEM_m=center,Delta_m=center-h,Check_height=abs(center-h)>50,
               Sea_direction_deg=AZ[best] if best is not None else np.nan,
               Sea_sector_share=counts.max()/450,
               Barrier_m=barrier[SECTOR[best]].mean() if best is not None else np.nan,
               Land_nodes=int(dry.sum()),Nodes=len(heights))
    for suffix,data in [("",heights),("_land",heights[dry])]:
        row["Depth"+suffix+"_m"] = data.mean()-h if data.size else np.nan
        row["Relief"+suffix+"_m"] = np.ptp(np.percentile(data,[5,95])) if data.size else np.nan
    profile = pd.DataFrame(dict(STAID=s.STAID,Azimuth_deg=AZ,Angle_deg=peaks,
                                Peak_distance_m=np.where(peaks>0,DIST[a.argmax(axis=1)],np.nan),
                                Barrier_m=barrier,Sea_sector_share=counts/450))
    return row,profile


def run(folder,maps):
    dem = Dem(folder)
    land,lakes = [layer(maps/n) for n in ("land.zip","lakes.zip")]
    sh.prepare(land)
    sh.prepare(lakes)
    g = pd.read_csv(OUT/"station_results.csv",sep=";",decimal=",").query("Dataset=='NB'")
    frozen = json.loads((OUT.parent/"samples.json").read_text())["NB"]
    if sorted(g.STAID)!=frozen:
        raise ValueError("Sample differs")
    rows,profiles = [],[]
    for s in g.sort_values(["Latitude","Longitude"]).itertuples():
        row,profile = station(s,dem,land,lakes)
        rows.append(row)
        profiles.append(profile)
    result = pd.DataFrame(rows).sort_values("STAID")
    rays = pd.concat(profiles).sort_values(["STAID","Azimuth_deg"])
    np.testing.assert_allclose(rays.groupby("STAID").Angle_deg.mean(),result.C_deg)
    assert (result.C_10km_deg<=result.C_deg+1e-10).all()
    assert (result.C_from2km_deg<=result.C_deg+1e-10).all()
    for file,frame in [("terrain",result),("horizon",rays)]:
        frame.to_csv(OUT/(file+".csv"),index=False,sep=";",decimal=",",
                     encoding="utf-8-sig",float_format="%.7f")
    print(len(result),len(rays),len(dem.checked))


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
