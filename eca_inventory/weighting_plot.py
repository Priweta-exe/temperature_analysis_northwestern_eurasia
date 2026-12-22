"""Plot the protocol 1.2 B diagnostics. Supply the original Natural Earth admin.zip."""
from base64 import b64encode
from io import BytesIO
from pathlib import Path
import argparse

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import PathPatch
from matplotlib.path import Path as PlotPath
import numpy as np
import pandas as pd
import shapefile
import shapely as sh
from shapely.geometry import shape

from water import project
from weighting import OUT

INK = '#173548'
GREY = '#496477'
TEAL = '#006d66'
ORANGE = '#ba4a22'
BLUE = '#105493'
BOUNDS = (-1300, 1800, -1070, 1610)
PALETTE = LinearSegmentedColormap.from_list('season', [ORANGE, '#f3bb91', '#eeeeea', '#78b6d9', BLUE])
NORM = TwoSlopeNorm(0, -.36, .36)
mpl.rcParams.update({'text.color': INK, 'font.family': 'DejaVu Sans', 'font.size': 9,
                     'axes.spines.top': False, 'axes.spines.bottom': False,
                     'axes.spines.left': False, 'axes.spines.right': False})


def table(name):
    return pd.read_csv(OUT / (name+'.csv'), sep=';', decimal=',')


def fmt(v, n=3):
    return f'{v:.{n}f}'.replace('.', ',').replace('-', '−')


def polygons(path):
    bbox = (-50, 45, 105, 84)
    groups = {}
    with shapefile.Reader(str(path)) as r:
        for record in r.iterShapeRecords(bbox=bbox, fields=['adm0_a3']):
            obj = sh.clip_by_rect(shape(record.shape.__geo_interface__), *bbox)
            if not obj.is_empty:
                groups.setdefault(record.record['adm0_a3'], []).append(sh.make_valid(obj))
    paths = []
    for group in groups.values():
        u = sh.transform(sh.segmentize(sh.union_all(group), .12), lambda xy: project(*xy.T))
        for poly in sh.get_parts(sh.clip_by_rect(u, -1310, -1080, 1810, 1620).simplify(1.7)):
            if poly.geom_type == 'Polygon' and poly.area > 3:
                for ring in [poly.exterior, *poly.interiors]:
                    paths.append(PlotPath(np.array(ring.coords)))
    return PlotPath.make_compound_path(*paths)


def background(ax, paths):
    ax.set_facecolor('#e9f2f5')
    ax.add_patch(PathPatch(paths, fc='#fbf9f2', ec='#97aab0', lw=.38))
    ax.set(xlim=BOUNDS[:2], ylim=BOUNDS[2:], xticks=[], yticks=[], aspect='equal')
    for lat in [55, 60, 65, 70, 75]:
        lon = np.arange(-50., 100., .5)
        ax.plot(*project(lon, np.full_like(lon, lat)).T, color='#a9bfc4', lw=.45, ls=':')
    for lon in range(-20, 100, 10):
        lat = np.arange(46., 83., .2)
        ax.plot(*project(np.full_like(lat, lon), lat).T, color='#a9bfc4', lw=.45, ls=':')
    for x, y, label in [(-1010, 485, 'Норвежское\nморе'), (825, 1300, 'Баренцево море'),
                        (860, -565, 'РОССИЯ'), (-805, 1170, 'Ян-Майен'), (310, 1500, 'Хопен')]:
        ax.text(x, y, label, size=8, color=GREY, ha='center', va='center')


def static(s, offsets, paths):
    fig = plt.figure(figsize=(11, 6), facecolor='white')
    fig.text(.035, .926, 'Сезонный контраст и размер пространственной сетки',
             fontsize=16, weight='bold')
    fig.text(.035, .873, '235 станций ECA&D Non-blended   /   1940–2025   /   Сезон задан месяцем начала перехода',
             fontsize=10, color=GREY)
    ax = fig.add_axes([.035, .135, .425, .675])
    background(ax, paths)
    ax.scatter(s.X, s.Y, s=22, c=PALETTE(NORM(s.H1)), lw=.35, ec='#34444b', zorder=5)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=NORM, cmap=PALETTE),
                      cax=fig.add_axes([.045, .086, .405, .016]), orientation='horizontal')
    ticks = [-.36, -.18, 0, .18, .36]
    cb.set_ticks(ticks, labels=['−0,36', '−0,18', '0', '+0,18', '+0,36'])
    cb.ax.tick_params(length=0, labelsize=8)
    cb.outline.set_visible(False)
    fig.text(.045, .02, 'Летом связь сильнее', color=ORANGE, size=9)
    fig.text(.45, .02, 'Зимой связь сильнее', color=BLUE, ha='right', size=9)
    for i, (k, title) in enumerate([('H1', 'Зима минус лето'), ('H2', 'Наклон средней корреляции за 100 км'),
                                    ('H3', 'Наклон разности «лето − зима» за 100 км')]):
        top = .79 - .235*i
        fig.text(.507, top, k+'    '+title, size=10.4, weight='bold')
        panel = fig.add_axes([.58, top-.165, .176, .135])
        panel.set(yticks=[2, 1, 0], yticklabels=['50 км', '100 км', '200 км'], ylim=(-.55, 2.55), xticks=[])
        panel.tick_params(length=0, colors=GREY, pad=9)
        for level, size in enumerate([50, 100, 200]):
            x = offsets[offsets.Size == size][k]
            y = 2-level
            color = TEAL if size == 100 else GREY
            panel.hlines(y, x.min(), x.max(), color=color, lw=2)
            panel.plot([x.min(), x.max()], [y, y], '|', color=color, ms=7)
            panel.scatter(x.median(), y, s=45, c=color, edgecolors='white', zorder=4)
            panel.text(1.05, y, fmt(x.median(), 4), transform=panel.get_yaxis_transform(),
                       color=color, va='center', weight='bold', size=9)
            panel.text(1.42, y, f'{fmt(x.min(), 4)} … {fmt(x.max(), 4)}',
                       transform=panel.get_yaxis_transform(), color=color, va='center', size=8)
    fig.text(.51, .074, 'Точка — медиана. Отрезок — разброс по 100 положениям сетки.', color=GREY)
    fig.text(.51, .041, 'Шкалы панелей различаются. Карта показывает W − S на станциях.', color=GREY)
    fig.text(.51, .01, 'Основа карты — Natural Earth Admin 1. Проекция Ламберта.', size=7.6, color=GREY)
    fig.savefig(OUT/'sensitivity.png', dpi=200, bbox_inches='tight', pad_inches=.18)
    plt.close(fig)


def interactive(s, offsets, paths):
    fig = plt.figure(figsize=(7.75, 6.7))
    background(fig.add_axes([0, 0, 1, 1]), paths)
    stream = BytesIO()
    fig.savefig(stream, format='png', dpi=200)
    plt.close(fig)
    s['color'] = [mpl.colors.to_hex(c) for c in PALETTE(NORM(s.H1))]
    cols = ['STAID', 'Station', 'Country', 'X', 'Y', 'Full_years', 'W', 'S', 'color']
    records = s[cols].to_json(orient='records', force_ascii=False).replace('<', r'\u003c')
    values = offsets[['Size', 'DX', 'DY', 'H1', 'H2', 'H3', 'Cells']].to_json(orient='records')
    template = Path(__file__).with_name('weighting_map.html').read_text(encoding='utf-8')
    content = (template.replace('@@MAP@@', b64encode(stream.getvalue()).decode('ascii'))
               .replace('@@RESULTS@@', values).replace('@@STATIONS@@', records))
    (OUT/'map.html').write_text(content, encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('admin', type=Path)
    args = parser.parse_args()
    base = polygons(args.admin)
    data, shifts = table('stations'), table('offsets')
    static(data, shifts, base)
    interactive(data, shifts, base)
