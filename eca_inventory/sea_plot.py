"""Plot stage E diagnostics. Pass the folder containing Natural Earth land.zip and lakes.zip."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import shapely as sh

from sea_checks import OUT, REGIONS
import shapefile
from shapely.geometry import shape
from water import project

INK, GREY, GRID = "#123349", "#506778", "#dce5e9"
TEAL, ORANGE, BLUE = "#00766d", "#be4a20", "#2a639f"
NAMES = ["Балтика", "Запад", "Белое море", "Северные моря"]
COLORS = [BLUE, ORANGE, "#984b96", TEAL]
plt.rcParams.update({"text.color": INK, "font.family": "DejaVu Sans", "font.size": 10,
                     "xtick.color": GREY, "ytick.color": GREY,
                     **{"axes.spines."+k: False for k in ["left", "right", "top", "bottom"]}})


def load(name):
    return pd.read_csv(OUT / (name+".csv"), sep=";", decimal=",")


def fmt(v, n=2):
    v = 0 if round(v, n) == 0 else v
    return f"{v:.{n}f}".replace(".", ",").replace("-", "−")


def panel(ax, title):
    ax.set_title(title, loc="left", size=12, weight="bold", color=INK, pad=16)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.tick_params(length=0, pad=6)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: fmt(x)))


def header(fig, title, caption):
    fig.text(.04, .933, title, size=17, weight="bold")
    fig.text(.04, .877, caption, size=10, color=GREY)


def curves(g):
    fig = plt.figure(figsize=(13, 6.7))
    header(fig, "Как меняется связь соседних месяцев в глубине суши?",
           "1940–2025    /    R — среднее 12 межмесячных корреляций станции после удаления тренда    /    ECA&D Non-blended")
    a = fig.add_axes([.078, .285, .42, .47])
    b = fig.add_axes([.577, .285, .386, .47])
    panel(a, "Изменение R относительно берега  ·  235 станций")
    panel(b, "R у самого берега  ·  76 станций ближе 5 км")
    c = load("curves").query("Target=='H2'")
    s = c.query("Model=='spline'")
    l = c.query("Model=='lon'")
    a.axvspan(300, 620, color="#f6eee7", zorder=-3)
    a.fill_between(s.Km, s.Low95, s.High95, color="#bfdfda", alpha=.8, lw=0)
    a.plot(l.Km, l.Estimate, color=GREY, ls="--", lw=1.6, label="Прямая")
    a.plot(s.Km, s.Estimate, color=TEAL, lw=2.5, label="Сплайн")
    a.plot(g.Coast_km, np.full(len(g), -.220), "|", ms=8, alpha=.5, color=INK)
    a.set(xlim=(0, 620), ylim=(-.23, .017), yticks=np.arange(-.2,.01,.05))
    a.set_xlabel("Расстояние до моря, км", color=GREY, labelpad=9)
    a.text(455, -.022, "От 300 км\n9 станций", color="#895032", ha="center", size=9)
    a.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, .055))
    p = g.query("Coast_km<5")
    for key, label, color in zip(REGIONS, NAMES, COLORS):
        h = p[p.Basin == key]
        b.scatter(100*h.Sea_50, h.R, s=44, facecolor=color, edgecolor="white", lw=.65,
                  label=label, alpha=.91)
    b.set(xlim=(-2, 103), ylim=(.185, .522), yticks=np.arange(.2, .51,.05))
    b.set_xlabel("Море в круге радиусом 50 км, % площади", color=GREY, labelpad=9)
    b.legend(loc="upper left", frameon=False, ncol=1, fontsize=9, handletextpad=.3)
    fig.text(.04, .112, "Слева учтены широта, высота и долгота. Полоса показывает поточечные интервалы 95% по годам. Штрихи внизу — станции.", size=10)
    fig.text(.04, .065, "Справа показаны наблюдаемые значения без поправок. Район определён по ближайшему участку морского берега.", color=GREY)
    fig.savefig(OUT/"coast.png", dpi=180)
    plt.close(fig)


def sensitivity():
    m = load("models").query("Target=='H2'")
    fig = plt.figure(figsize=(12.7, 6.35))
    header(fig, "Что сохраняется при смене территории?",
           "Изменение R при одинаковых широте, высоте и долготе. Отрезки показывают 95% интервалы по годам при фиксированном составе станций.")
    a = fig.add_axes([.233, .232, .36, .51])
    b = fig.add_axes([.664, .232, .29, .51])
    samples = ["all", "under300", "noRU", "under100"]
    labels = ["Все станции  ·  235", "Ближе 300 км  ·  226", "Без России  ·  195", "Ближе 100 км  ·  163"]
    for ax, title in [(a, "На 100 км дальше от берега"), (b, "На 10 п. п. больше моря")]:
        panel(ax, title)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID)
        ax.axvline(0, color=GREY, lw=1.1)
        ax.set_ylim(3.55, -.55)
        ax.set_yticks(range(4), labels if ax is a else [""]*4)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: fmt(x, 2 if ax is a else 3)))
        for j in [1,3]:
            ax.axhspan(j-.5, j+.5, color="#f2f6f7", zorder=-1)
    a.set_xticks(np.arange(-.08, .121, .04))
    a.set_xlim(-.09,.125)
    b.set_xticks(np.arange(0,.031,.01))
    b.set_xlim(-.001,.031)
    for ax, model, key, color, shift, label in [
        (a, "lon", "distance", GREY, -.14, "Без доли моря"),
        (a, "Sea_50", "distance", TEAL, .14, "С долей моря в радиусе 50 км"),
        (b, "Sea_50", "Sea_50", TEAL, 0, "При одинаковом расстоянии до моря")]:
        t = m[(m.Model == model) & (m.Term == key)].set_index("Sample").loc[samples]
        yy = np.arange(4)+shift
        ax.hlines(yy, t.Low95, t.High95, color=color, lw=2)
        ax.scatter(t.Estimate, yy, color=color, s=57, edgecolor="white", lw=.85, zorder=4, label=label)
    a.legend(loc="upper left", bbox_to_anchor=(-.05, -.13), frameon=False, ncol=2, fontsize=9, handletextpad=.3)
    b.legend(loc="upper left", bbox_to_anchor=(-.05, -.13), frameon=False, fontsize=9, handletextpad=.3)
    fig.text(.04,.04,"Справа площадь моря измерена в круге радиусом 50 км. Для сравнения наклонов расстояния использована общая единица 100 км.", color=GREY)
    fig.savefig(OUT/"sensitivity.png", dpi=180)
    plt.close(fig)


def maps(g, data):
    def polygons(file):
        # Keep the clipping boundary outside all corners of the projected map.
        bounds = (-50, 40, 112, 88)
        paths = []
        with shapefile.Reader(str(data/file)) as src:
            for geom in src.iterShapes(bbox=bounds):
                clipped = sh.clip_by_rect(shape(geom.__geo_interface__), *bounds)
                for p in sh.get_parts(clipped):
                    if p.area > .002:
                        ring = sh.segmentize(p.simplify(.012).exterior, .5)
                        paths.append(project(*np.asarray(ring.coords).T))
        return paths
    land, lakes = polygons("land.zip"), polygons("lakes.zip")
    fig = plt.figure(figsize=(13, 9.2))
    header(fig, "Где модели недооценивают и переоценивают связь?",
           "Каждая точка — средний остаток ячейки 100 × 100 км у центра группы станций. 153 ячейки. Индекс Морана I рассчитан по четырём соседям.")
    cmap = LinearSegmentedColormap.from_list("residual", ["#094571", "#448aca", "#dfdcd2", "#e98147", "#972c18"])
    diagnostics = load("diagnostics").set_index(["Target", "Model"])
    means = g.groupby("Cell100").mean(numeric_only=True)
    for i, (target, desc, limit) in enumerate([("H2", "Средняя связь R", .16), ("H3", "Разность лета и зимы S − W", .22)]):
        y = .487-.39*i
        fig.text(.04, y+.33, desc, size=12, weight="bold")
        for j, (name, label) in enumerate([("lon", "С долготой"), ("Sea_50", "+ море в радиусе 50 км"),
                                            ("slopes_Sea_50", "+ свои наклоны по районам")]):
            x = .04+.315*j
            ax = fig.add_axes([x, y, .29, .278])
            ax.set_aspect("equal")
            ax.set_facecolor("#e6f0f5")
            for paths, face in [(land, "#f5f4ee"), (lakes, "#e6f0f5")]:
                ax.add_collection(PolyCollection(paths, facecolor=face, edgecolor="#afbbbb", lw=.28))
            ax.set(xlim=(-1240, 1760), ylim=(-1050, 1610), xticks=[], yticks=[])
            sc = ax.scatter(means.X, means.Y, s=23, c=means[target+"_"+name], cmap=cmap,
                            edgecolor="#344553", linewidth=.3, vmin=-limit, vmax=limit)
            ax.set_title(label, fontsize=10, color=INK, pad=6)
            val = diagnostics.loc[(target, name), "Moran"]
            ax.text(.96, .05, "I = "+fmt(val, 3), transform=ax.transAxes, ha="right", size=9, weight="bold")
        bar = fig.colorbar(sc, cax=fig.add_axes([.94, y+.018, .011, .24]), extend="both",
                           ticks=[-limit, 0, limit], format=FuncFormatter(lambda x,_:fmt(x)))
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0, labelsize=8)
    fig.text(.04,.04,"Синий — наблюдения ниже расчёта, оранжевый — выше. Поправки добавляются слева направо. Шкала своя для каждого ряда.", color=GREY)
    fig.savefig(OUT/"residuals.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maps", type=Path)
    g = load("stations")
    curves(g)
    sensitivity()
    maps(g, parser.parse_args().maps)
