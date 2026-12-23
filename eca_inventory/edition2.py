"""Second-edition figures, tables and captioned proof for the NB network."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image
import pymupdf as pdf

from figures import (INK, GREY, TEAL, COLD, WARM, GRID, M, FULL, X, basemap,
                     canvas, error, fmt, grid, shade)
from coast import read
from water import project

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
SEASONS = dict(DJF='Зима', MAM='Весна', JJA='Лето', SON='Осень')
GROUPS = ['cold', 'middle', 'warm']
PERIODS = [str(i) for i in range(1, 13)]
WINDOWS = ['main', 'middle', 'gap']
EFFECTS = ['H1', 'H2', 'H3']
WEIGHTS = ['equal', 'grid50', 'grid100', 'grid200']
LABELS = ['Без сетки', '50 км', '100 км', '200 км']
PAIRS = [m+' → '+M[(i+1) % 12] for i, m in enumerate(M)]
PALE = '#edf4f6'
mpl.rcParams.update({'svg.hashsalt': 'eca-edition-2', 'legend.frameon': False,
                     'axes.titleweight': 'bold', 'axes.titlesize': 9.2})


def table(path):
    return pd.read_csv(RESULTS / (path+'.csv'), sep=';', decimal=',')


def repeats(name, band='All'):
    a = table('repeat/'+name)
    return a[(a.Cut == 'third') & (a.Band == band)]


def count(x):
    return f'{x:,}'.replace(',', ' ')


def note(f, y, text, x=.025, size=7.8):
    f.text(x, y, text, color=GREY, size=size, va='center')


def key(f, x, y, items, cols=None):
    f.legend(handles=[Line2D([], [], color=c, marker=m, label=t, ls=ls, ms=5, lw=1.5)
                      for t, c, m, ls in items],
             loc='center left', bbox_to_anchor=(x, y), ncols=cols or len(items),
             columnspacing=1.6, handletextpad=.45, borderaxespad=0, fontsize=8)


def panel(ax, title):
    ax.set_title(title, loc='left', pad=11)


def distribution(g, admin):
    f = canvas('Сеть метеостанций и полнота наблюдений',
               'ECA&D Non-blended   ·   1940–2025 гг.   ·   235 станций в 153 ячейках 100 × 100 км', 6.95)
    a = f.add_axes([.02, .159, .96, .753], facecolor='#e4f2f6')
    basemap(a, admin)
    for x, y, txt in [(-940, 640, 'Норвежское\nморе'), (560, 1280, 'Баренцево море'),
                      (1140, -570, 'RU'), (-429, -15, 'SE'),
                      (137, 80, 'FI'), (-956, 125, 'NO'), (-1085, -793, 'DK')]:
        a.text(x, y, txt, ha='center', va='center', color='#385965', size=8, weight='normal' if 'море' in txt else 'bold',
               style='italic' if 'море' in txt else 'normal')
    for x, y, x1, y1 in [(-927, 99, -831, 10), (-1040, -764, -900, -639)]:
        a.plot([x, x1], [y, y1], lw=.65, color=GREY)
    for lat in [55, 60, 65, 70, 75]:
        p = np.arange(-55., 105., .1)
        xx, yy = project(p, np.full_like(p, lat)).T
        indices = np.flatnonzero((xx > -1300) & (xx < 1800) & (yy > -1070) & (yy < 1610))
        if len(indices):
            i = indices[-1]
            a.text(xx[i]-30, yy[i]-18, str(lat)+'° с. ш.', ha='right', va='top',
                   size=6.9, color=GREY, clip_on=True)
    north = project(np.array([-12., -12.]), np.array([71., 72.7]))
    a.annotate('С', north[1]+[14, 17], ha='center', weight='bold')
    a.annotate('', north[1], north[0], arrowprops=dict(arrowstyle='-|>', color=INK))
    a.plot([1050, 1050, 1550, 1550], [-907, -940, -940, -907], c=INK, lw=1)
    a.text(1300, -887, '500 км', ha='center')
    assert g.X.between(*a.get_xlim()).all() and g.Y.between(*a.get_ylim()).all()
    f.text(.5, .116, 'Число пар декабрь → январь  (в скобках — число станций)',
           ha='center', weight='bold', size=8.5)
    groups = []
    for i, (l, h, c, m) in enumerate([(50, 59, '#78cbb6', 'o'), (60, 69, '#299b9f', 's'),
                                       (70, 79, '#236596', '^'), (80, 85, '#202d60', 'D')]):
        q = g[g.Pairs.between(l, h)]
        groups.append(len(q))
        a.scatter(q.X, q.Y, s=19, marker=m, fc=c, ec='white', lw=.43, zorder=5)
        x = .127 + .212*i
        f.add_artist(Line2D([x], [.078], marker=m, color=c, ms=5, transform=f.transFigure))
        f.text(x+.019, .078, f'{l}–{h}  ({len(q)})', va='center')
    assert groups == [92, 77, 57, 9]
    note(f, .031, 'DK — Дания     FI — Финляндия     NO — Норвегия     RU — Россия     SE — Швеция', x=.079)
    return f


def calendar():
    est = table('time/estimates').pivot(index='Effect', columns='Model', values='Estimate')
    idx = [f'M{i:02}' for i in range(1, 13)] + ['R']
    x = est.loc[idx]
    d = table('time/contrasts').query("Model=='gap' and Reference=='middle'").set_index('Effect').loc[idx]
    assert np.allclose(x.gap-x.middle, d.Estimate, atol=2e-9)
    f = canvas('Связь соседних месяцев при разных календарных окнах',
               'Переходы по месяцу старта   ·   одинаковые пары лет в трёх вариантах   ·   235 станций', 5.85)
    a = f.add_axes([.16, .15, .365, .61])
    b = f.add_axes([.607, .15, .356, .61])
    y = np.r_[X, 12.65]
    for ax in [a, b]:
        ax.set_ylim(13.35, -.65)
        ax.axhspan(11.9, 13.35, color=PALE, zorder=-1)
        grid(ax, 'x', 1)
        ax.axvline(0, c=GREY, lw=.8)
    a.set(yticks=y, yticklabels=PAIRS+['Среднее R'], xlim=(-.008, .425), xticks=np.arange(5)/10)
    b.set(yticks=[], xlim=(-.335, .132), xticks=np.arange(-3, 2)/10)
    a.hlines(y, x.gap, x.middle, color='#99b4bf', lw=1.4)
    items = [('Полные месяцы', INK, '|', ''), ('Без середины', TEAL, 's', ''),
             ('С разрывом', WARM, 'o', '')]
    for col, (_, c, m, _) in zip(['gap', 'middle', 'main'], items[::-1]):
        a.plot(x[col], y, m, color=c, ms=8 if col == 'main' else 4.7,
               mec=c if col == 'main' else 'white', mew=1.2 if col == 'main' else .5)
    key(f, .15, .846, items)
    for yy, row in zip(y, d.itertuples()):
        error(b, yy, row.Estimate, row.Low95, row.High95, COLD, horizontal=True)
    panel(a, 'А   Корреляция Пирсона r')
    panel(b, 'Б   Разрыв минус «без середины»')
    note(f, .067, 'В сокращённых окнах из каждого месяца удалено по семь дней в середине или у общей границы.')
    note(f, .03, 'Справа — парные разности r и их 95% интервалы. Декабрь сопоставлен с январём следующего года.')
    return f


def geography(g):
    f = canvas('Расстояние до берега и доля моря вокруг станции',
               'R — среднее 12 корреляций соседних месяцев на станции за доступные годы', 4.68)
    a = f.add_axes([.112, .31, .37, .452])
    b = f.add_axes([.61, .31, .355, .452])
    c = table('sea/curves').query("Target=='H2'")
    s, line = c[c.Model == 'spline'], c[c.Model == 'lon']
    a.axvspan(300, 625, color='#f8eee7', zorder=-2)
    a.fill_between(s.Km, s.Low95, s.High95, color='#b6ded8', lw=0)
    a.plot(line.Km, line.Estimate, c=GREY, ls='--', lw=1.15)
    a.plot(s.Km, s.Estimate, c=TEAL, lw=1.9)
    a.plot(g.Coast_km, np.full(len(g), -.218), '|', ms=5, mew=.58, color=INK, alpha=.56)
    a.set(xlim=(-5, 625), ylim=(-.228, .015), yticks=np.arange(-4, 1)*.05,
          xticks=[0, 150, 300, 450, 600], xlabel='Расстояние до берега, км',
          ylabel='Изменение R от уровня у берега')
    a.text(466, -.018, 'От 300 км\n9 станций', color='#864629', size=7.7, ha='center', va='top')
    panel(a, 'А   Вся сеть  ·  235 станций')
    p = g[g.Coast_km < 5]
    assert len(p) == 76 and p.R.between(.18, .52).all()
    items = [('Балтика', COLD, 'o', ''), ('Запад', WARM, 's', ''),
             ('Белое море', '#874687', '^', ''), ('Северные моря', TEAL, 'D', '')]
    for group, (_, color, marker, _) in zip(['Baltic', 'West', 'White', 'North'], items):
        h = p[p.Basin == group]
        b.scatter(100*h.Sea_50, h.R, s=20, color=color, marker=marker, ec='white', lw=.5)
    b.set(xlim=(-3, 103), ylim=(.18, .52), yticks=np.arange(2, 6)/10,
          xticks=[0, 25, 50, 75, 100], xlabel='Море в радиусе 50 км, % площади',
          ylabel='Наблюдаемое R')
    panel(b, 'Б   Ближе 5 км  ·  76 станций')
    for ax in (a, b):
        grid(ax, digits=2)
    key(f, .091, .855, [('Сплайн', TEAL, '', '-'), ('Прямая', GREY, '', '--')])
    key(f, .572, .86, items, 2)
    note(f, .135, 'А   Учтены широта, долгота и высота. Полоса — поточечные 95% интервалы сплайна по годам.')
    note(f, .082, '     Штрихи отмечают расстояния отдельных станций. Для прямой интервалы не показаны.')
    note(f, .029, 'Б   Каждая точка — станция без поправок. Район определён по ближайшему участку берега.')
    return f


def matrices():
    f = canvas('Переходы между температурными группами по сезонам',
               'Строка — группа стартового месяца, столбец — группа следующего. Взвешенные частоты, %', 5.9)
    mat = repeats('matrix').query("Mode=='start'")
    pal = LinearSegmentedColormap.from_list('freq', ['#f1f6f7', '#93d1c6', '#004d58'])
    labels = ['Холод', 'Средняя\nтреть', 'Тепло']
    for i, (k, season) in enumerate(SEASONS.items()):
        t = mat[mat.Period == k].set_index(['Start', 'Target'])
        values = t.Conditional.unstack().loc[GROUPS, GROUPS]
        n = int(t.Pairs.iloc[0])
        assert t.Both.sum() == n and np.allclose(values.sum(axis=1), 100)
        if k == 'MAM':
            assert round(values.loc['warm', 'cold'], 1) == 26.2
        a = f.add_axes([.125+.493*(i%2), .542-.373*(i//2), .351, .222])
        a.set(xlim=(-.5, 2.5), ylim=(2.5, -.5))
        a.axis('off')
        a.text(1, -1.32, season+'   ·   пар '+count(n), weight='bold', size=9.4, ha='center')
        for j, txt in enumerate(labels):
            a.text(j, -.875, txt, va='center', ha='center', size=7.8)
            a.text(-.58, j, txt, va='center', ha='right', size=7.8)
            for m, v in enumerate(values.iloc[j]):
                shade(a, m, j, v, lambda z: pal((z-12)/42), fmt(v))
    note(f, .103, 'Число пар указано без весов. Частоты усреднены с равным весом занятых ячеек 100 × 100 км.')
    note(f, .063, 'До округления сумма каждой строки равна 100%. Чем темнее ячейка, тем чаще переход.')
    note(f, .024, 'Сезон определён по первому месяцу. Зима включает переход февраль → март.')
    return f


def seasonal():
    f = canvas('Повторяемость тепла и холода по сезонам',
               'U — превышение частоты повторения над фоном. Асимметрия D равна U тепла минус U холода.', 5.2)
    a = f.add_axes([.151, .245, .342, .492])
    b = f.add_axes([.608, .245, .36, .492])
    inter = repeats('intervals')
    tests = repeats('contrasts').query("Contrast=='WinterMinusSummer'")
    y = [0, 1, 2, 3, 4.65]
    for ax in [a, b]:
        ax.axhspan(3.88, 5.29, color=PALE, zorder=-1)
        ax.set_ylim(5.29, -.63)
        ax.set_yticks(y, list(SEASONS.values())+['Зима\nминус лето'] if ax is a else ['']*5)
        ax.axvline(0, c=INK, lw=.9)
        grid(ax, 'x')
    a.set(xlim=(-5, 25), xticks=[-5, 0, 5, 10, 15, 20, 25])
    b.set(xlim=(-11, 12), xticks=[-10, -5, 0, 5, 10])
    panel(a, 'А   Превышение U, п. п.')
    panel(b, 'Б   Асимметрия D, п. п.')
    left = [('Холод', COLD, 'o', ''), ('Тепло', WARM, 's', '')]
    right = [('По старту', TEAL, 'o', ''), ('Внутри сезона', '#735490', 'D', '')]
    key(f, .146, .842, left)
    key(f, .589, .842, right)
    for (ax, kind, mode, shift), (_, c, m, _) in zip(
            [(a, 'ColdU', 'start', -.145), (a, 'WarmU', 'start', .145),
             (b, 'D', 'start', -.145), (b, 'D', 'inside', .145)], left+right):
        data = inter[(inter.Mode == mode) & (inter.Metric == kind)].set_index('Period')
        diff = tests[(tests.Mode == mode) & (tests.Metric == kind)]
        assert len(diff) == 1
        rows = [data.loc[k] for k in SEASONS] + [diff.iloc[0]]
        for yy, row in zip(y, rows):
            assert ax.get_xlim()[0] < row.Low95 <= row.High95 < ax.get_xlim()[1]
            error(ax, yy+shift, row.Estimate, row.Low95, row.High95, c, m, True)
    note(f, .137, 'Слева сезон задан месяцем старта. Внутренние переходы охватывают два месяца одного сезона.')
    note(f, .085, 'Отрезки — 95% интервалы. В нижней строке разности рассчитаны в каждом повторе бутстрэпа.')
    note(f, .033, 'При D выше нуля тепло повторяется чаще относительно своего фона, при D ниже нуля — холод.')
    return f


def weights():
    f = canvas('Чувствительность H1–H3 к пространственным весам',
               'Одна сеть из 235 станций   ·   ромб — основная сетка   ·   отрезки — интервалы 98,33%', 3.64)
    t = table('weighting/estimates').set_index(['Effect', 'Model'])
    for i, (k, title, ticks, unit) in enumerate([
            ('H1', 'H1   Зима минус лето', [0, .1, .2], 'Разность W − S'),
            ('H2', 'H2   Все месяцы', [-.04, -.02, 0], 'R на 100 км'),
            ('H3', 'H3   Лето минус зима', [-.02, 0, .02, .04, .06], 'S − W на 100 км')]):
        a = f.add_axes([.136+.292*i, .287, .252, .405])
        a.set(ylim=(3.55, -.55), yticks=range(4), yticklabels=LABELS if not i else ['']*4)
        a.set_xticks(ticks)
        a.axvline(0, c=INK, lw=.8)
        grid(a, 'x', 2)
        a.set_title(title, pad=10, size=8.6)
        a.set_xlabel(unit)
        for j, model in enumerate(WEIGHTS):
            row = t.loc[k, model]
            error(a, j, row.Estimate, row.Low98_33, row.High98_33,
                  TEAL if j == 2 else GREY, 'D' if j == 2 else 'o', True)
    note(f, .048, 'Шкалы панелей различаются. Для H2 и H3 учтены широта и высота станции.')
    return f


def lags():
    t = read('regional').query("Dataset=='NB' and Variant=='common'")
    r = t.pivot(index='Month', columns='Lag', values='Grid_r').loc[range(1, 13)]
    f = canvas('Связь через один и два месяца на общих стартах',
               'У каждой станции для обеих задержек использованы одни и те же годы старта.', 4.95)
    a = f.add_axes([.095, .235, .87, .55])
    a.set(xticks=X, xticklabels=M, xlim=(-.55, 11.55), ylim=(-.11, .428),
          yticks=np.arange(-1, 5)/10, ylabel='Корреляция r')
    grid(a, digits=1)
    a.axhline(0, c=GREY, lw=.8)
    a.plot(X, r[1], 'o-', color=TEAL, lw=1.6, ms=5, label='Через один месяц')
    a.plot(X, r[2], 's--', color=COLD, lw=1.4, ms=4, label='Через два месяца')
    a.legend(loc='lower left', bbox_to_anchor=(0, 1.014), ncols=2)
    a.set_xlabel('Стартовый месяц')
    note(f, .069, 'Для H1–H3 используются все доступные пары соседних месяцев. Здесь их состав ограничен.')
    note(f, .027, 'Для ноябрьского старта нужны декабрь того же года и январь следующего года.')
    return f


def relief():
    f = canvas('Поисковая проверка H4. Закрытость горизонта',
               'Изменение корреляции или разности корреляций при увеличении среднего угла на 5°', 3.95)
    t = read('h4_checks').query('Block==5').set_index('Test')
    a = f.add_axes([.177, .256, .77, .474])
    a.set(xlim=(-.062, .05), yticks=range(4), yticklabels=LABELS, ylim=(3.58, -.58),
          xticks=np.arange(-3, 3)/50)
    grid(a, 'x', 2)
    a.axvline(0, c=INK, lw=.8)
    items = [('Зима W', COLD, 'o', ''), ('Лето S', WARM, 's', ''), ('Разность S − W', TEAL, 'D', '')]
    key(f, .162, .797, items)
    for j, model in enumerate(['equal', 'grid_50', 'main', 'grid_200']):
        row = t.loc[model]
        for k, shift, (_, c, m, _) in zip(['W', 'S', 'SW'], [-.24, 0, .24], items):
            lo, hi = row[k+'_low'], row[k+'_high']
            assert a.get_xlim()[0] < lo <= hi < a.get_xlim()[1]
            error(a, j+shift, row[k], lo, hi, c, m, True)
    note(f, .118, 'Отрезки — 95% интервалы с поправками модели на расстояние до берега, широту и высоту.')
    note(f, .055, 'Для H4 рассматривается разность двух наклонов. Угол характеризует рельеф вокруг станции.')
    return f


def monthly():
    f = canvas('Как часто повторяются тепло и холод',
               'Взвешенные частоты по месяцу старта   ·   нижняя и верхняя трети распределения', 5.4)
    t = repeats('intervals').query("Mode=='start'").set_index(['Metric', 'Period'])
    a = f.add_axes([.095, .562, .87, .238])
    b = f.add_axes([.095, .157, .87, .238])
    for ax in [a, b]:
        grid(ax)
        ax.set(xticks=X, xticklabels=M, xlim=(-.5, 11.5))
    a.set(ylim=(28, 59), yticks=[30, 40, 50], ylabel='Частота, %')
    b.set(ylim=(-5, 31), yticks=[0, 10, 20, 30], ylabel='U, п. п.')
    b.axhline(0, c=INK, lw=.8)
    for k, col, mark, offset, txt in [('Cold', COLD, 'o', -.13, 'Холод'),
                                      ('Warm', WARM, 's', .13, 'Тепло')]:
        a.plot(X, t.loc[k].loc[PERIODS].Estimate, marker=mark, ms=4.5, lw=1.4, color=col, label=txt)
        for i, row in enumerate(t.loc[k+'U'].loc[PERIODS].itertuples()):
            b.errorbar(i+offset, row.Estimate, yerr=[[row.Estimate-row.Low95], [row.High95-row.Estimate]],
                       fmt=mark, ms=4, color=col, capsize=2, lw=1.1)
    a.plot(X, t.loc['G'].loc[PERIODS].Estimate, '--', lw=1.3, color=GREY, label='Симметричная модель')
    a.legend(loc='lower left', bbox_to_anchor=(0, 1.01), ncols=3)
    panel(b, 'Превышение над фоном каждой группы и его 95% интервал')
    note(f, .038, 'Модель использует наблюдаемую корреляцию каждой станции и перехода. Верхняя панель без интервалов.')
    return f


def asymmetry():
    f = canvas('Асимметрия по месяцу старта и расстоянию до моря',
               'D в процентных пунктах   ·   положительные значения в пользу тепла, отрицательные — холода', 5.35)
    d = repeats('intervals').query("Mode=='start' and Metric=='D'").set_index('Period').loc[PERIODS]
    a = f.add_axes([.152, .18, .261, .592])
    a.set(ylim=(11.5, -.5), xlim=(-13, 18), xticks=[-10, 0, 10], yticks=X, yticklabels=FULL)
    grid(a, 'x')
    a.axvline(0, color=GREY, lw=.9)
    for i, row in enumerate(d.itertuples()):
        error(a, i, row.Estimate, row.Low95, row.High95, TEAL, horizontal=True)
    a.set_title('Вся сеть  ·  95% интервалы', fontsize=8.4, pad=15)
    b = f.add_axes([.472, .18, .507, .592])
    b.set(ylim=(11.5, -.5), xlim=(-.5, 4.5))
    b.axis('off')
    pal = LinearSegmentedColormap.from_list('diff', ['#0a5489', '#faf9f5', '#aa370c'])
    b.text(2, -1.84, 'По расстоянию, км  ·  без интервалов', ha='center', weight='bold')
    for j, (band, txt) in enumerate(zip(['0','25','100','200','300'], ['0–25','25–100','100–200','200–300','≥300'])):
        g = repeats('summary', band).query("Mode=='start'").set_index('Period').loc[PERIODS]
        b.text(j, -.9, txt, ha='center', size=7.6)
        b.text(j, 12.35, f'n = {g.Stations.iloc[0]}', ha='center', size=7.6,
               weight='bold' if j > 2 else 'normal', color=WARM if j > 2 else GREY)
        for i, val in enumerate(g.D):
            shade(b, j, i, val, lambda z: pal(.5+z/34), fmt(val, 1, True))
    note(f, .073, 'Справа n — число станций. В двух дальних группах всего 13 и 9 станций. Оценки описательные.')
    note(f, .029, 'На границе диапазонов станция относится к более удалённой группе. Веса пересчитаны внутри групп.')
    return f


def check_captions():
    """Fail if a regenerated table disagrees with a numerical caption."""
    def match(row, values, n=4, cols=('Estimate', 'Low95', 'High95')):
        actual = [round(row[c], n) for c in cols]
        if actual != values:
            raise ValueError(f'Update figure captions: {actual} vs {values}')
    d = table('time/contrasts').query("Model=='gap' and Reference=='middle'").set_index('Effect')
    match(d.loc['R'], [-.1086, -.1265, -.0893])
    match(d.loc['H1'], [-.0195, -.0872, .0477])
    h = table('sea/models').query("Sample=='under5' and Target=='H2' and Model=='Sea_50' and Term=='Sea_50'")
    match(h.iloc[0], [.0205, .0156, .0241])
    m = repeats('matrix').query("Mode=='start' and Period=='MAM'").set_index(['Start','Target'])
    match(m.loc['warm','cold'], [4091, 15894], 0, ('Both','Starts'))
    match(m.loc['cold','warm'], [24.9], 1, ('Conditional',))
    d = repeats('contrasts').query("Contrast=='WinterMinusSummer'").set_index(['Mode','Metric'])
    match(d.loc['start','WarmU'], [7.67, 2.12, 13.01], 2)
    match(d.loc['start','D'], [5.15, -.50, 10.72], 2)
    match(d.loc['inside','D'], [2.14, -4.86, 8.39], 2)
    feb = repeats('intervals').query("Mode=='start' and Period=='2' and Metric=='D'")
    match(feb.iloc[0], [7.70, -.58, 16.49], 2)
    lag = read('regional').query("Dataset=='NB' and Variant=='common'")
    match(lag.groupby('Lag').Grid_r.mean(), [.2621, .1025], 4, (1, 2))
    match(lag.query("Lag==2 and Month==2").iloc[0], [.285], 3, ('Grid_r',))
    relief_row = read('h4_checks').query("Block==5 and Test=='main'").iloc[0]
    match(relief_row, [-.0181, -.0230, -.0049, -.0363, .0270], 4, ('W','S','SW','SW_low','SW_high'))


def export(df, path):
    df.to_csv(path, sep=';', decimal=',', encoding='utf-8-sig', index=False, float_format='%.9f')


def tables(g, out):
    """Assemble manuscript values from the saved estimates, without fitting new models."""
    dest = out / 'tables'
    dest.mkdir(exist_ok=True)
    by_country = []
    countries = {'DK':'Дания', 'NO':'Норвегия', 'RU':'Россия, СЗФО',
                 'FI':'Финляндия', 'SE':'Швеция', 'All':'Вся сеть'}
    md = ['# Таблицы второй редакции', '', '## Таблица 1. Основная сеть ECA&D Non-blended, 1940–2025 гг.', '',
          '| Территория | Станции | Полные годы на станцию | Станционных лет | Пар декабрь → январь | Всего пар | Вес, % |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for code, name in countries.items():
        h = g if code == 'All' else g[g.Country == code]
        years = h.Full_years
        weight = 100*h.Weight.sum()
        by_country.append([code, len(h), years.min(), years.median(), years.max(), years.sum(),
                           h.Pairs.sum(), h.AllPairs.sum(), weight])
        span = str(years.min()) if years.min() == years.max() else f'{years.min()}–{years.max()}'
        md.append(f'| {name} | {len(h)} | {span} | {count(years.sum())} | '
                  f'{count(h.Pairs.sum())} | {count(h.AllPairs.sum())} | {fmt(weight, 2)} |')
    assert g.Pairs.sum() == 14910 and g.Full_years.sum() == 15877
    assert (11*g.Full_years + g.Pairs == g.AllPairs).all() and np.isclose(g.Weight.sum(), 1)
    export(pd.DataFrame(by_country, columns=['Country','Stations','MinYears','MedianYears','MaxYears',
                                             'StationYears','DecemberPairs','Pairs','WeightPercent']),
           dest/'table1.csv')
    md.extend(['', 'Суммы наблюдений приведены без весов. Вес территории равен сумме весов её станций '
               'в 153 занятых ячейках 100 × 100 км. В Дании представлен один пункт.', '',
               '## Таблица 2. Основные оценки и чувствительность к размеру ячейки', '',
               '| Показатель | Оценка | 95% интервал | 98,33% интервал | Решение |',
               '|---|---:|---:|---:|---|'])
    data = table('weighting/estimates')
    base = data[data.Model.isin(WEIGHTS) & data.Effect.isin(EFFECTS)]
    export(base, dest/'table2.csv')
    def interval(lo, hi):
        return fmt(lo, 4, True)+' … '+fmt(hi, 4, True)
    for k, model, title in [('H1','grid100','H1 · W − S'), ('H2','grid100','H2 · R на 100 км'),
                            ('H3','grid100','H3 · S − W на 100 км'), ('H1','grid200','H1 · сетка 200 км')]:
        row = base[(base.Model == model) & (base.Effect == k)].iloc[0]
        support = row.Low98_33 > 0 if k == 'H1' else row.High98_33 < 0
        decision = 'Поддержана' if support else 'Поддержки нет'
        if model == 'grid200':
            decision = 'Проверка чувствительности'
        md.append(f'| {title} | {fmt(row.Estimate, 4, True)} | {interval(row.Low95, row.High95)} | '
                  f'{interval(row.Low98_33, row.High98_33)} | {decision} |')
    md.extend(['', 'Первые три строки относятся к 235 станциям в 153 ячейках 100 км. Для H2 и H3 учтены '
               'широта и высота. Решение по протоколу принято по интервалам 98,33%. Последняя строка '
               'использует те же станции в 76 ячейках. Все 5000 повторов успешны.', '',
               '## Приложение Б. Прореживание и исключения', '',
               '| Показатель | Одна станция на ячейку, медиана | Центральные 95% | Без одного блока 200 км, минимум и максимум |',
               '|---|---:|---:|---:|'])
    spatial = read('spatial_checks').query("Dataset=='NB'")
    thin = spatial[spatial.Test.str.startswith('thin_')]
    omit = spatial[spatial.Test.str.startswith('omit_')]
    assert len(thin) == 1000 and len(omit) == 76
    for k in EFFECTS:
        lo, med, hi = thin[k].quantile([.025,.5,.975])
        md.append(f'| {k} | {fmt(med, 4, True)} | {interval(lo, hi)} | {interval(omit[k].min(), omit[k].max())} |')
    md.extend(['', 'Перебор составов сети описывает чувствительность. Эти диапазоны не оценивают неопределённость по годам.', '',
               '| Территориальная проверка | Станции | Ячейки | H1 | H2 | H3 |', '|---|---:|---:|---:|---:|---:|'])
    for k, name in [('no_islands','Без островной группы'), ('no_DK','Без Дании'), ('neither','Без обеих групп'),
                    ('with_pilot','Возврат подходящей пилотной станции')]:
        r = spatial[spatial.Test == k].iloc[0]
        md.append(f'| {name} | {r.N} | {r.Cells} | '+' | '.join(fmt(r[e], 4, True) for e in EFFECTS)+' |')
    md.extend(['',
               '## Приложение В. Положение исключённых дней', '',
               '| Окна | R | W | S | H1 | H2 | H3 |', '|---|---:|---:|---:|---:|---:|---:|'])
    t = table('time/estimates')
    t = t[t.Model.isin(WINDOWS)]
    export(t, dest/'windows.csv')
    piv = t.pivot(index='Model', columns='Effect', values='Estimate')
    for model, name in zip(WINDOWS, ['Полные месяцы', 'Без середины', 'Разрыв 7 + 7 дней']):
        r = piv.loc[model]
        assert abs(r.W-r.S-r.H1) < 2e-9
        md.append('| '+name+' | '+' | '.join(fmt(r[k], 4, k in EFFECTS) for k in ['R','W','S']+EFFECTS)+' |')
    assert np.allclose(piv.loc['main', EFFECTS],
                       base[base.Model == 'grid100'].set_index('Effect').loc[EFFECTS].Estimate)
    md.extend(['', 'R и S в первой строке совпадают только после округления. H2 и H3 приведены на 100 км.'])
    m = repeats('matrix').query("Mode=='start'")
    export(m, dest/'transitions.csv')
    md.extend(['', '## Приложение Ж. Численности для сезонных матриц', '',
               'В каждой строке показано число переходов из указанной группы в три группы следующего месяца. '
               'В последних трёх столбцах приведены суммы по целевым группам независимо от старта. '
               'Численности даны без весов. Деление сумм не воспроизводит пространственно взвешенные проценты.', '',
               '| Сезон | Старт | В холод | В середину | В тепло | Стартов | Цель Х | Цель С | Цель Т |',
               '|---|---|---:|---:|---:|---:|---:|---:|---:|'])
    for k, season in {**SEASONS, 'Year':'Год'}.items():
        a = m[m.Period == k]
        assert np.allclose(a.groupby('Start').Conditional.sum(), 100)
        assert np.allclose(a.groupby('Start').Both.sum(), a.groupby('Start').Starts.first())
        assert np.allclose(a.groupby('Target').Both.sum(), a.groupby('Target').Targets.first())
        for start, label in zip(GROUPS, ['Холод','Средняя треть','Тепло']):
            q = a[a.Start == start].set_index('Target').loc[GROUPS]
            values = [*q.Both, q.Starts.iloc[0], *q.Targets]
            md.append(f'| {season} | {label} | '+' | '.join(count(v) for v in values)+' |')
    md.extend(['', 'Х, С и Т обозначают нижнюю, среднюю и верхнюю трети. В transitions.csv приведены также '
               'взвешенные частоты Conditional, фон Base и их разность Excess для каждого перехода.'])
    export(read('regional').query("Dataset=='NB' and Variant=='common'"), dest/'common_lags.csv')
    export(read('h4_checks').query("Block==5 and Test in ['equal','grid_50','main','grid_200']"),
           dest/'relief.csv')
    (out/'tables.md').write_text('\n'.join(md)+'\n', encoding='utf-8')


PAGES = [
    ('fig1', '1', 'Станции основной выборки и полнота наблюдений',
     'Для каждого пункта показано число фактических переходов от декабря к январю следующего года. '
     'Всего 14 910 таких пар. В годы с пропусками соседние наблюдаемые годы не соединяли.',
     'В Skara совпадают координаты двух записей. Для Rygge сохранены исходные координаты ECA&D, '
     'требующие сверки. Границы по Natural Earth Admin 1. Проекция Ламберта, азимутальная равновеликая. '
     'Стрелка показывает местное направление на север.'),
    ('fig2', '2', 'Положение исключённых дней и связь соседних месяцев',
     'В полном варианте использованы все календарные дни. В двух сокращённых вариантах исключены '
     'либо центральные семь дней каждого месяца, либо последняя неделя первого и первая неделя второго. '
     'Справа каждый контраст оценён на одних и тех же повторных выборках.',
     'В среднем разность равна −0,1086 (95% интервал −0,1265…−0,0893). Для зимне-летней разности '
     'изменение составляет −0,0195 (−0,0872…+0,0477). Помесячные сравнения описательные.'),
    ('fig3', '3', 'Прибрежный градиент и морское окружение',
     'Слева линии показывают изменение R относительно расчётного уровня у берега при одинаковых широте, '
     'долготе и высоте. Для сплайна приведены поточечные интервалы. От 300 км сеть представлена '
     'девятью российскими станциями. Прямая и сплайн относятся к дополнительным моделям.',
     'Справа показаны исходные R станций ближе 5 км к берегу. В дополнительной модели на этих станциях '
     'при учёте расстояния, широты, долготы и высоты увеличение доли моря на 10 п. п. связано с разностью '
     'R +0,0205 (+0,0156…+0,0241).'),
    ('fig4', '4', 'Условные частоты переходов между третями распределения',
     'Границы групп рассчитаны для каждой станции и каждого месяца после удаления тренда. Наблюдения '
     'точно на пороге включены в среднюю треть. Частоты усреднены по стартовым месяцам и станциям. '
     'Численности в заголовках даны без пространственных весов.',
     'Весной переход из верхней трети в нижнюю имеет взвешенную частоту 26,2%, обратный переход — 24,9%. '
     'Без весов первому направлению соответствуют 4091 переход из 15 894 тёплых стартов.'),
    ('fig5', '5', 'Сезонные различия повторяемости и асимметрии',
     'Фон — доля целевой группы на всех парных датах. U — условная частота повторения группы за вычетом '
     'её фона. D — разность U тепла и U холода. По старту в сезоне три перехода, строго внутри него два.',
     'Для тепла разность U зимы и лета равна +7,67 п. п. (+2,12…+13,01). Для D она составляет +5,15 п. п. '
     '(−0,50…+10,72), а строго внутри сезонов +2,14 п. п. (−4,86…+8,39).'),
    ('app_B1', 'Б1', 'Размер ячейки и оценки H1–H3',
     'В первой строке все станции имеют одинаковый вес. Далее одинаковый вес получает каждая занятая '
     'ячейка. Выборка во всех случаях одинакова. H1 измерена в единицах корреляции, H2 и H3 — на 100 км.',
     'При увеличении ячейки со 100 до 200 км интервал H1 начинает включать ноль. '
     'Оценка H2 отрицательна при всех четырёх способах взвешивания. Заявленное направление H3 не поддержано.'),
    ('app_V1', 'В1', 'Одинаковые стартовые годы для двух задержек',
     'Для каждой станции и стартового месяца оставлены годы, когда известны обе последующие температуры. '
     'На этом наборе средние корреляции для задержек в один и два месяца равны 0,2621 и 0,1025.',
     'Для февраля и апреля получено r = 0,285. Сопоставление отдельных месяцев описательное. '
     'Для H1–H3 и рисунка 2 использованы все подходящие пары соседних месяцев.'),
    ('app_E1', 'Е1', 'Рельеф и сезонный контраст',
     'В регрессию включён средний угол закрытости горизонта. На сетке 100 км при увеличении угла '
     'на 5° наклон для зимы равен −0,0181, для лета −0,0230. Все интервалы здесь поисковые.',
     'Оценка H4 по прямой разности летнего и зимнего наклонов составляет −0,0049 (−0,0363…+0,0270). '
     'Из этих данных нельзя сделать общий вывод о роли гор в местной циркуляции.'),
    ('app_Zh1', 'Ж1', 'Повторение крайних групп и симметричная модель',
     'Штриховая линия — ожидаемая частота повторения каждой крайней трети при совместном нормальном '
     'распределении с наблюдаемым r. Расчёт проведён отдельно по станциям и переходам до усреднения.',
     'В нижней панели отрезки относятся к U каждой группы. Для сравнения групп требуется прямой интервал '
     'разности D, приведённый на рисунке Ж2.'),
    ('app_Zh2', 'Ж2', 'Географические различия асимметрии',
     'Слева показаны 95% интервалы для D по всей сети. Справа представлены только точечные оценки по '
     'группам расстояния. Для перехода февраль → март общесетевое D равно +7,70 п. п. (−0,58…+16,49).',
     'Положительная точечная оценка для перехода февраль → март в последней группе основана на девяти '
     'станциях. По ней нельзя установить усиление асимметрии с расстоянием.'),
]

NOTE = ('Источник — ECA&D Non-blended, TG, выпуск 11.12.2026. Сеть 1940–2025 гг. '
        'Региональные средние рассчитаны с равными весами занятых ячеек 100 × 100 км, если не указано иное. '
        'Интервалы по годам получены синхронным бутстрэпом пятилетних блоков, 5000 повторов. '
        'Дополнительные 95% интервалы приведены без поправки на множественность.')


def book(out):
    doc = pdf.open()
    fonts = Path(mpl.get_data_path())/'fonts'/'ttf'
    captions = ['# Рисунки ко второй редакции', NOTE]
    toc = []
    for i, (stem, code, name, cap, extra) in enumerate(PAGES, 1):
        ET.parse(out/(stem+'.svg'))
        with Image.open(out/(stem+'.png')) as im:
            assert abs(im.info['dpi'][0]-600) < 1 and im.width > 4200
            im.verify()
        page = doc.new_page(width=595.28, height=841.89)
        for label, font in [('body','DejaVuSans'), ('bold','DejaVuSans-Bold')]:
            page.insert_font(fontname=label, fontfile=str(fonts/(font+'.ttf')))

        def line(y, h, txt, size=10, bold=False, clr=(.07,.19,.26)):
            space = page.insert_textbox((43,y,553,y+h), txt, fontname='bold' if bold else 'body',
                                        fontsize=size, lineheight=1.36, color=clr)
            assert space >= 0, (i,space,txt)
        toc.append([1, code+'  '+name, i])
        line(25, 22, ('ОСНОВНОЙ ТЕКСТ' if i <= 5 else 'ПРИЛОЖЕНИЕ')+'    /    '+code, 9, True, (0,.38,.35))
        page.insert_text((360,35), 'СЕВЕРО-ЗАПАД ЕВРАЗИИ     1940–2025', fontname='bold',
                         fontsize=8.5, color=(.25,.36,.41))
        page.draw_line((43,46),(553,46),color=(.54,.71,.72),width=.8)
        with pdf.open(out/(stem+'.pdf')) as fig:
            bottom = 63+fig[0].rect.height
            page.show_pdf_page(pdf.Rect(42.5,63,552.74,bottom), fig, 0)
        y = bottom+17
        line(y, 30, 'Рисунок '+code+'. '+name, 10.2, True)
        line(y+26, 740-y-26, cap+'\n\n'+extra, 9.5)
        page.draw_line((43,747),(553,747),color=(.65,.76,.78),width=.6)
        line(757, 78, NOTE, 8, False, (.25,.36,.41))
        captions.extend(['## Рисунок '+code+'. '+name, f'![{name}]({stem}.png)', cap, extra])
    doc.set_toc(toc)
    doc.set_metadata({'title':'Температурные аномалии. Рисунки ко второй редакции'})
    doc.subset_fonts()
    doc.save(out/'figures.pdf', garbage=4, deflate=True)
    doc.close()
    (out/'captions.md').write_text('\n\n'.join(captions)+'\n', encoding='utf-8')
    with zipfile.ZipFile(out.with_suffix('.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
        for stem, *_ in PAGES:
            for ext in ['pdf','svg','png']:
                name = stem+'.'+ext
                z.write(out/name, name)
        for name in ['captions.md','tables.md','figures.pdf']:
            z.write(out/name, name)
        for name in ['table1','table2','windows','common_lags','relief','transitions']:
            z.write(out/'tables'/(name+'.csv'), 'tables/'+name+'.csv')


def render(admin, out, preview):
    if preview:
        out = out / 'preview'
    out.mkdir(exist_ok=True, parents=True)
    g = table('sea/stations')
    assert len(g) == g.STAID.nunique() == 235 and g.AllPairs.sum() == 189557
    plots = [lambda: distribution(g, admin), calendar, lambda: geography(g), matrices, seasonal,
             weights, lags, relief, monthly, asymmetry]
    for (stem, *_), plot in zip(PAGES, plots, strict=True):
        f = plot()
        f.savefig(out/(stem+'.png'), dpi=110 if preview else 600)
        if not preview:
            for ext in ['pdf', 'svg']:
                f.savefig(out/(stem+'.'+ext))
        plt.close(f)
        print(stem, flush=True)
    if not preview:
        check_captions()
        tables(g, out)
        book(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('admin', type=Path)
    parser.add_argument('--out', type=Path, default=RESULTS / 'edition2')
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    render(args.admin, args.out, args.preview)
