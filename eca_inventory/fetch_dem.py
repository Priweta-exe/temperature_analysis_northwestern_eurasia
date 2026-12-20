"""Download Copernicus DEM GLO-90 for 25 km neighborhoods only."""
from pathlib import Path
import sys
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "protocol"
BASE = "https://copernicus-dem-90m.s3.amazonaws.com/"


def name(lat, lon):
    return f"Copernicus_DSM_COG_30_N{lat:02}_00_{'E' if lon>=0 else 'W'}{abs(lon):03}_00_DEM"


def tiles():
    stations = pd.read_csv(OUT/"station_results.csv", sep=";", decimal=",").query("Dataset=='NB'")
    assert len(stations)==235
    needed = set()
    for s in stations.itertuples():
        dy = .228
        dx = dy/np.cos(np.radians(s.Latitude+dy))
        for y in range(int(s.Latitude-dy),int(s.Latitude+dy)+1):
            for x in range(int(np.floor(s.Longitude-dx)),int(np.floor(s.Longitude+dx))+1):
                needed.add(name(y,x))
    return sorted(needed)


def get(url,path):
    if not path.exists():
        temp = path.with_suffix(".part")
        subprocess.run(["curl.exe","-fsS","--retry","3","--max-time","90",url,"-o",str(temp)],check=True)
        temp.replace(path)


def fetch(folder):
    folder.mkdir(exist_ok=True,parents=True)
    get(BASE+"tileList.txt",folder/"tileList.txt")
    listed = set(t.strip().strip("/") for t in (folder/"tileList.txt").read_text().splitlines())
    needed = tiles()
    if not set(needed).intersection(listed):
        raise ValueError(list(listed)[:3])
    print(len(needed),len(set(needed)&listed),flush=True)
    def download(n):
        if n not in listed:
            return (n,"ocean",0)
        path = folder/(n+".tif")
        try:
            get(BASE+n+"/"+n+".tif",path)
        except subprocess.CalledProcessError:
            return (n,"failed",0)
        return (n,hashlib.sha256(path.read_bytes()).hexdigest(),path.stat().st_size)
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(download,needed))
    df = pd.DataFrame(rows,columns=["Tile","SHA256","Bytes"])
    df.to_csv(OUT/"terrain_tiles.csv",sep=";",index=False)
    print(df.Bytes.sum(),df.SHA256.value_counts().head())
    if (df.SHA256=="failed").any():
        raise ValueError("Retry missing tiles")


if __name__=="__main__":
    fetch(Path(sys.argv[1]))
