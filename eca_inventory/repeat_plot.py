"""Plot post-review persistence checks after repeat_checks.py."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from repeat_checks import OUT, QS

INK, GREY, GRID = "#142f46", "#506778", "#d9e3ea"
COLD, WARM, TEAL = "#2166aa", "#c24920", "#007669"
MONTHS = ["Янв → Фев", "Фев → Мар", "Мар → Апр", "Апр → Май", "Май → Июн", "Июн → Июл",
          "Июл → Авг", "Авг → Сен", "Сен → Окт", "Окт → Ноя", "Ноя → Дек", "Дек → Янв"]
plt.rcParams.update({"text.color":INK, "font.family":"DejaVu Sans", "font.size":10,
                     "xtick.color":GREY, "ytick.color":GREY,
                     **{"axes.spines."+k:False for k in ["left","right","top","bottom"]}})


def load(name):
    df = pd.read_csv(OUT / (name+".csv"), sep=";", decimal=",")
    return df[df.Band=="All"]


def fmt(x, digits=1):
    return f"{x:+.{digits}f}".replace(".",",").replace("-","−")


def axis(ax, title, labels):
    ax.set_title(title, fontsize=12, weight="bold", color=INK, pad=15, loc="left")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.tick_params(length=0, pad=8)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels)-.5,-.5)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_: str(int(x)).replace("-","−")))


def monthly():
    fig = plt.figure(figsize=(12.6,7.65))
    fig.text(.04,.933,"Когда тепло и холод повторяются чаще ожидаемого?", weight="bold", size=17)
    fig.text(.04,.88,"235 станций    /    1940–2025    /    Нижняя и верхняя треть аномалий каждого месяца    /    ECA&D Non-blended", color=GREY)
    m = load("summary").query("Cut=='third' and Mode=='start'").set_index("Period").loc[list(map(str,range(1,13)))]
    d = load("intervals").query("Cut=='third' and Mode=='start' and Metric=='D'").set_index("Period").loc[m.index]
    a = fig.add_axes([.138,.231,.354,.55])
    b = fig.add_axes([.56,.231,.348,.55])
    y = np.arange(12)
    axis(a, "Условная частота повтора, %", MONTHS)
    axis(b, "Перевес тепла над холодом D, п. п.", [""]*12)
    for ax in [a,b]:
        for j in [1,10]:
            ax.axhspan(j-.5,j+.5, color="#eaf3f3", zorder=-1)
    a.set(xlim=(28,62), xticks=[30,35,40,45,50,55,60])
    a.hlines(y,m.Cold,m.Warm,color="#bac8d1",lw=2)
    a.scatter(m.Cold,y+.09,s=46,color=COLD, label="Холод",zorder=3)
    a.scatter(m.Warm,y-.09,s=46,color=WARM, label="Тепло",zorder=3)
    a.scatter(m.G,y,s=56,marker="D",edgecolor=INK,facecolor="white",lw=1.35,label="Ожидание по r",zorder=4)
    a.legend(frameon=False,ncol=3,loc="upper center",bbox_to_anchor=(.5,-.075),columnspacing=1.4,handletextpad=.2)
    b.set(xlim=(-14,18),xticks=[-10,-5,0,5,10,15])
    b.axvline(0,color=INK,lw=1)
    b.hlines(y,d.Low95,d.High95,color="#748994",lw=1.6)
    b.scatter(d.Estimate,y,c=np.where(d.Estimate>0,WARM,COLD),s=54,edgecolor="white",lw=.8,zorder=3)
    for j,value in enumerate(d.Estimate):
        b.text(1.035,j,fmt(value),transform=b.get_yaxis_transform(),va="center",weight="bold",size=9)
    b.text(.5,-.136,"Точки — оценки D, отрезки — интервалы 95%",transform=b.transAxes,ha="center",color=GREY)
    fig.text(.04,.069,"Ромб — ожидаемая частота для обоих краёв при двумерном нормальном распределении с той же корреляцией.",size=10)
    fig.text(.04,.033,"D учитывает фон каждой группы. Интервалы рассчитаны по годам без поправки на перебор месяцев. Выделены максимальные перевесы.",color=GREY,size=9)
    fig.savefig(OUT/"months.png",dpi=180)
    plt.close(fig)


def seasons():
    fig = plt.figure(figsize=(12.8,6.45))
    fig.text(.04,.93,"Насколько зима отличается от лета?",weight="bold",size=17)
    fig.text(.04,.87,"В каждой строке показана разность «зима минус лето» в процентных пунктах. Указаны оценки и интервалы 95% по годам.",color=GREY)
    c = load("contrasts").query("Contrast=='WinterMinusSummer'").set_index(["Metric","Mode","Cut"])
    labels = ["Треть","30%","25%"]
    for j,(metric,title) in enumerate([("ColdU","Повторяемость холода U"), ("WarmU","Повторяемость тепла U"), ("D","Асимметрия D")]):
        ax = fig.add_axes([.085+.315*j,.296,.258,.447])
        axis(ax,title,labels if j==0 else [""]*3)
        ax.axhspan(.5,1.5,color="#f2f6f7",zorder=-1)
        ax.set(xlim=(-12,24),xticks=[-10,0,10,20])
        ax.axvline(0,color=INK,lw=1)
        for mode,delta,color in [("start",-.15,TEAL),("inside",.15,"#925685")]:
            vals=c.loc[[(metric,mode,key) for key in QS]]
            y=np.arange(3)+delta
            ax.hlines(y,vals.Low95,vals.High95,color=color,lw=2)
            ax.scatter(vals.Estimate,y,color=color,s=61,edgecolor="white",lw=1,zorder=4)
    keys = [Line2D([],[],color=color,marker="o",label=lab) for color,lab in
            [(TEAL,"По месяцу старта"),("#925685","Строго внутри сезона")]]
    fig.legend(handles=keys,loc="lower center",bbox_to_anchor=(.5,.143),ncol=2,frameon=False)
    fig.text(.04,.093,"Внутри зимы остаются декабрь → январь и январь → февраль. Внутри лета — июнь → июль и июль → август.",size=10)
    fig.text(.04,.045,"U — превышение частоты повтора над фоном. D — разность U тепла и U холода. Все три порога рассчитаны на одной сети.",color=GREY)
    fig.savefig(OUT/"seasons.png",dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    monthly()
    seasons()
