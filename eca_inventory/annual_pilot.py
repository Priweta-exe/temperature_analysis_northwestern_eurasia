"""Recheck the original Taranix groups on their original common years."""
import sys
import numpy as np
from coast import OUT,save
sys.path.insert(0,str(OUT.parent.parent))
from temperature_parser import read_temperatures
from annual import metrics

def pilot_file(sid):
    files = list(OUT.parent.parent.glob(f'*station-{sid}.csv'))
    if len(files) != 1:
        raise ValueError(f"Expected one Taranix file for station {sid}, found {len(files)}")
    return files[0]


rows = []
for ids in ([6602,6626,6845],[6617,6824,6565]):
    arrays = [read_temperatures(pilot_file(sid))
              .reindex(range(1940,2026)).to_numpy(dtype=float) for sid in ids]
    valid = np.isfinite(arrays).all(axis=(0,2))
    for sid,z in zip(ids,arrays):
        for detrend in [False,True]:
            d = metrics(z[valid],np.arange(1940,2026)[valid]-1980,np.ones((1,valid.sum()),int),detrend)
            for m in [2,3,4]:
                rows.append(dict(ID=sid,N=valid.sum(),Detrended=detrend,Month=m,
                                 R11=d['R11'][0,m-1],R9=d['R9'][0,m-2],
                                 Warm=d['Warm'][0,m-1],Cold=d['Cold'][0,m-1]))
save('annual_pilot',rows)
