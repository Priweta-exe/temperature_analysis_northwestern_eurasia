from pathlib import Path
from zipfile import ZipFile
import argparse
import csv
import numpy as np
import pandas as pd
import shapefile
from shapely.geometry import Point, shape
from shapely.ops import nearest_points

parser = argparse.ArgumentParser(description="Inventory ECA&D daily temperature records.")
parser.add_argument("folder", type=Path)
parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
parser.add_argument("--protocol", action="store_true", help="Include Svalbard and Arctic outposts and exclude the Faroes")
args = parser.parse_args()
folder = args.folder
output = args.output
output.mkdir(parents=True, exist_ok=True)
regions = 'PSK MUR KR LEN KGD NEN SPE ARK VLG NGR KO'.split()
admin = shapefile.Reader(str(folder / 'admin.zip'))
areas = {s.record.iso_3166_2[3:]: shape(s.shape.__geo_interface__)
         for s in admin.iterShapeRecords()
         if s.record.iso_3166_2 in {'RU-' + key for key in regions}}
assert len(areas) == 11

def region_for(lat, lon):
    p = Point(lon, lat)
    for code, polygon in areas.items():
        if polygon.covers(p):
            return code
    # Islands and coastal instruments may lie offshore on a generalized map.
    distances = {}
    for code, polygon in areas.items():
        q = nearest_points(p, polygon)[1]
        distances[code] = 111.2 * np.hypot(lat-q.y, (lon-q.x)*np.cos(np.radians(lat)))
    nearest = min(distances, key=distances.get)
    return nearest + '*' if distances[nearest] <= 10 else ''

def degrees(s):
    d,m,sec = map(int,s[1:].split(':'))
    return round((d+m/60+sec/3600)*(-1 if s.startswith('-') else 1),6)

def read_stations(z):
    stations = {}
    for line in z.read('stations.txt').decode('latin1').splitlines():
        bits = [x.strip() for x in line.split(',')]
        if len(bits)<6 or not bits[0].isdigit():
            continue
        country,lat,lon,height = bits[-4:]
        expanded = args.protocol
        if country not in ('NO','SE','FI','DK','RU') and not (expanded and country=='SJ'):
            continue
        lat,lon = degrees(lat),degrees(lon)
        region = ''
        if expanded and country == 'DK' and lon < 0:
            continue
        if expanded and (country == 'SJ' or int(bits[0]) in (1067, 2958)):
            region = 'Arctic'
        elif country=='RU':
            if not (53 < lat < 84 and 18 < lon < 75):
                continue
            region = region_for(lat,lon)
            if not region:
                continue
        stations[int(bits[0])] = (country,region,','.join(bits[1:-4]),lat,lon,height)
    return stations

calendar = np.arange('1940-01-01','2026-01-01',dtype='datetime64[D]')
dates = np.char.replace(calendar.astype(str),'-','').astype('S8')
years = np.arange(1940,2026)
starts = np.searchsorted(dates, (years*10000+101).astype('S8'))

def count_years(data):
    body = data[data.index(b'Q_TG',data.rindex(b'STAID,'))+4:].strip(b'\r\n').replace(b'\r',b'') + b'\n'
    records = np.frombuffer(body,dtype='S35')
    matrix = records.view('u1').reshape(-1,35)
    assert np.all(matrix[:,34]==10)
    valid = (matrix[:,33]==48)
    vals = matrix[:,23:28].copy().view('S5').ravel()
    valid &= vals != b'-9999'
    days = matrix[:,14:22].copy().view('S8').ravel()[valid]
    days = days[(days>=dates[0]) & (days<=dates[-1])]
    good = np.zeros(len(dates),bool)
    if len(days):
        idx = np.searchsorted(dates,days)
        assert np.all(dates[idx]==days)
        good[idx] = True
    return years[np.logical_and.reduceat(good,starts)].tolist()

def inventory(kind):
    with ZipFile(folder / (kind+'.zip')) as z:
        print(kind,z.read('date_timestamp.txt'),flush=True)
        stations = read_stations(z)
        rows = []
        for item in z.namelist():
            if not item.startswith('TG_'):
                continue
            with z.open(item) as f:
                prefix = f.read(2048)
                first = prefix.split(b'STAID,')[-1].splitlines()[1]
                station = int(first.split(b',')[0])
                if station not in stations:
                    continue
                full = count_years(prefix+f.read())
            rows.append([station,*stations[station],kind,int(item[8:-4]),len(full),' '.join(map(str,full))])
        print(len(rows),flush=True)
        with open(output/(kind+'.csv'),'w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f,delimiter=';')
            writer.writerow(['STAID','Country','Region','Station','Latitude','Longitude','Elevation_m','Dataset','Series_ID','Full_years','Years'])
            writer.writerows(rows)

for dataset in ['nonblend','blend']:
    inventory(dataset)


def best_series(dataset):
    data = pd.read_csv(output / (dataset + '.csv'), sep=';', keep_default_na=False)
    return (data.sort_values(['Full_years', 'Series_ID'], ascending=[False, True])
            .drop_duplicates('STAID').set_index('STAID'))

single = best_series('nonblend')
blended = best_series('blend')
assert single.index.symmetric_difference(blended.index).empty
metadata = ['Country','Region','Station','Latitude','Longitude','Elevation_m']
assert single[metadata].sort_index().equals(blended[metadata].sort_index())
table = single[metadata].copy()
table['SOUID'] = single.Series_ID
table['Non-blended'] = single.Full_years
table['Blended'] = blended.Full_years
table['Common_years'] = [
    len(set(single.loc[i,'Years'].split()) & set(blended.loc[i,'Years'].split()))
    for i in table.index
]
table['Coastal_match'] = table.Region.str.endswith('*')
table['Region'] = table.Region.str.rstrip('*')
table['Years_NB'] = single.Years
table['Years_B'] = blended.Years
table['Pass_NB'] = table['Non-blended'] >= 50
table['Pass_B'] = table['Blended'] >= 50
table.sort_values(['Country','Station'],inplace=True)
table.to_csv(output/'stations.csv', sep=';', decimal=',', encoding='utf-8-sig')
table[table.Pass_NB | table.Pass_B].to_csv(output/'eligible.csv', sep=';', decimal=',', encoding='utf-8-sig')
print(table.groupby('Country')[['Pass_NB','Pass_B']].sum())

