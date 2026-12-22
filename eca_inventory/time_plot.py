"""Generate two stage C diagnostics from the output of time_checks.py."""
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from time_checks import OUT

INK = '#173548'
GREY = '#4c6375'
GRID = '#dce4e8'
TEAL = '#006e65'
ORANGE = '#bf4d1f'
BLUE = '#23669e'
plt.rcParams.update({'text.color': INK, 'font.family': 'DejaVu Sans', 'font.size': 10,
                     'xtick.color': GREY, 'ytick.color': GREY,
                     **{'axes.spines.'+k: False for k in ['left', 'right', 'top', 'bottom']}})


def fmt(v, n=2):
    return f'{v:.{n}f}'.replace('.', ',').replace('-', '−')


def load(name):
    return pd.read_csv(OUT / (name+'.csv'), sep=';', decimal=',')


def grid(ax):
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: fmt(x)))
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis='x', color=GRID, lw=.7)
    ax.axvline(0, color='#7a8a93', lw=.95, zorder=1)


def calendar(est, differences):
    labels = ['Янв → Фев', 'Фев → Мар', 'Мар → Апр', 'Апр → Май', 'Май → Июн', 'Июн → Июл',
              'Июл → Авг', 'Авг → Сен', 'Сен → Окт', 'Окт → Ноя', 'Ноя → Дек', 'Дек → Янв']
    keys = [f'M{i:02}' for i in range(1, 13)] + ['R']
    x = est.pivot(index='Effect', columns='Model', values='Estimate').loc[keys]
    diff = differences.query("Model=='gap' and Reference=='middle'").set_index("Effect").loc[keys]
    fig = plt.figure(figsize=(11.5, 7.25))
    fig.text(.035, .93, 'Какие дни месяца важны для межмесячной связи?', weight='bold', size=17)
    fig.text(.035, .88, '235 станций  /  1940–2025  /  Линейный тренд  /  В обоих сокращённых окнах на 7 дней меньше в каждом месяце',
             size=10, color=GREY)
    a = fig.add_axes([.16, .168, .355, .59])
    b = fig.add_axes([.60, .168, .36, .59])
    y = np.r_[np.arange(12), 12.6]
    for ax in [a, b]:
        ax.set_ylim(13.35, -.65)
        ax.axhspan(11.9, 13.35, color='#edf4f6', zorder=-1)
        grid(ax)
    a.set_yticks(y, labels+['Среднее R'])
    b.set_yticks([])
    a.set_xticks(np.arange(0, .41, .1))
    a.set_xlim(0, .43)
    b.set_xlim(-.325, .13)
    b.set_xticks([-.3, -.2, -.1, 0, .1])
    for yy, g, m in zip(y, x.gap, x.middle):
        a.plot([g, m], [yy, yy], lw=2, color='#b6c8cf', zorder=1)
    for col, color, symbol, label in [('gap', ORANGE, 'o', 'Разрыв'), ('middle', TEAL, 's', 'Без середины'),
                                      ('main', INK, '|', 'Полный месяц')]:
        a.scatter(x[col], y, color=color, marker=symbol, s=42 if col!='main' else 120,
                  edgecolors='white' if col!='main' else None, zorder=4, label=label)
    a.legend(bbox_to_anchor=(-.05, 1.0), loc='lower left', ncol=3, frameon=False, handletextpad=.1,
             columnspacing=.8, fontsize=9)
    b.errorbar(diff.Estimate, y, xerr=[diff.Estimate-diff.Low95, diff.High95-diff.Estimate],
               fmt='o', color=BLUE, ms=5, elinewidth=1.5, capsize=3)
    fig.text(.16, .825, 'А    Корреляция соседних месяцев', size=11.5, weight='bold')
    fig.text(.60, .825, 'Б    Разрыв минус исключение середины', size=11.5, weight='bold')
    fig.text(.60, .785, 'Парные 95% интервалы разности', size=9.5, color=GREY)
    fig.text(.035, .075, 'Разрыв образуют последние 7 дней первого месяца и первые 7 дней следующего. В контроле исключены 7 центральных дней.', size=9.2)
    fig.text(.035, .033, 'Источник — ECA&D Non-blended. Оценки по сетке 100 км. Сравнения по отдельным переходам описательные.', size=9, color=GREY)
    fig.savefig(OUT/'calendar.png', dpi=190)
    plt.close(fig)


def time_comparison(est, coverage):
    models = ['main', 'years60', 'years70', 'both_full', 'early', 'late', 'common_full', 'common',
              'constant', 'quadratic', 'middle', 'gap', 'circular']
    names = ['Основная модель', 'От 60 лет', 'От 70 лет', 'Обе половины, все годы', '1940–1982', '1983–2025',
             'Общая выборка, все годы', '1961–2011', 'Постоянное среднее', 'Квадратичный тренд',
             'Без середины', 'Разрыв на границе', 'Циклические блоки']
    fig = plt.figure(figsize=(12.7, 7.8))
    fig.text(.035, .932, 'Чувствительность H1–H3 к выбору периода и календарных окон', size=16, weight='bold')
    fig.text(.035, .881, 'Точки — оценки по сети. Отрезки — интервалы 98,33% по 5000 выборкам пятилетних блоков. Вертикальная линия — ноль.',
             color=GREY, size=10)
    ys = np.arange(len(names), dtype=float)
    for cut in [3, 6, 8, 10, 12]:
        ys[cut:] += .36
    titles = [('H1    Зима минус лето', [-.05, .0, .1, .2, .3]), ('H2    Наклон R', [-.06, -.04, -.02, 0]),
              ('H3    Наклон S − W', [-.04, 0, .04, .08])]
    for i, (title, ticks) in enumerate(titles):
        ax = fig.add_axes([.276+.245*i, .16, .202, .62])
        ax.set_ylim(ys[-1]+.65, -.65)
        ax.set_xticks(ticks)
        ax.set_yticks([])
        grid(ax)
        ax.set_title(title, fontsize=11, weight='bold', pad=12, color=INK)
        d = est[est.Effect=='H'+str(i+1)].set_index('Model').loc[models]
        for j, (yy, row) in enumerate(zip(ys, d.itertuples())):
            color = ORANGE if row.Low98_33 <= 0 <= row.High98_33 else TEAL
            ax.errorbar(row.Estimate, yy, xerr=[[row.Estimate-row.Low98_33], [row.High98_33-row.Estimate]],
                        fmt='D' if j==0 else 'o', color=color, ms=5, elinewidth=1.4, capsize=2.7)
            if i == 0:
                for pos, align, label in [(-1.19, 'left', names[j]), (-.14, 'right', str(coverage.at[row.Index, 'Stations']))]:
                    ax.text(pos, yy, label, ha=align, va='center', transform=ax.get_yaxis_transform(),
                            size=9.6, weight='bold' if j==0 else 'normal')
        for k in [3, 6, 8, 10, 12]:
            ax.axhline((ys[k]+ys[k-1])/2, xmin=-1.22 if i==0 else 0, xmax=1,
                       clip_on=False, zorder=0, lw=.6, color=GRID)
    fig.text(.035, .802, 'Вариант', weight='bold')
    fig.text(.248, .802, 'Станций', ha='right', weight='bold')
    fig.text(.035, .069, 'Для H2 и H3 показаны изменения за 100 км от моря. Оранжевый интервал содержит ноль. Шкалы панелей различаются.', size=9.6)
    fig.text(.035, .032, 'ECA&D Non-blended   /   1940–2025   /   Сетка 100 км   /   Варианты проверяют чувствительность исходных оценок.', color=GREY, size=9.4)
    fig.savefig(OUT/'time.png', dpi=190)
    plt.close(fig)


if __name__ == '__main__':
    estimates = load('estimates')
    calendar(estimates, load('contrasts'))
    time_comparison(estimates, load('coverage').set_index('Model'))
