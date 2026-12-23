"""Print figures for the NB sample. Run with Natural Earth admin.zip path."""
from pathlib import Path
import argparse
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
from coast import read, stations
from water import project

INK='#122f43'
GREY='#435e6c'
COLD='#146499'
WARM='#bf481d'
TEAL='#007368'
GRID='#d8e2e5'
M='Янв Фев Мар Апр Май Июн Июл Авг Сен Окт Ноя Дек'.split()
FULL='Январь Февраль Март Апрель Май Июнь Июль Август Сентябрь Октябрь Ноябрь Декабрь'.split()
X=np.arange(12)
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3,'text.color':INK,
 'axes.labelcolor':INK,'axes.edgecolor':GREY,'xtick.color':INK,'ytick.color':INK,
 'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
 'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,
 'pdf.fonttype':42,'svg.fonttype':'path','svg.hashsalt':'eca1940','axes.unicode_minus':True})
W=180/25.4
def fmt(x,n=1,sign=False):
    if round(x,n)==0:
        x=0.
    return (('+' if sign and x>0 else '')+f'{x:.{n}f}').replace('.',',').replace('-','−')


def canvas(title,note,h=4.5):
    f=plt.figure(figsize=(W,h),facecolor='white')
    f.text(.025,1-.10/h,title,va='top',size=12.4,weight='bold')
    f.text(.025,1-.36/h,note,va='top',size=8.4,color=GREY)
    return f


def grid(ax,axis='y',digits=0):
    ax.set_axisbelow(True)
    ax.grid(axis=axis,lw=.55,color=GRID)
    getattr(ax,axis+'axis').set_major_formatter(FuncFormatter(lambda x,_:fmt(x,digits)))
    ax.tick_params(pad=5)


def error(ax,x,y,lo,hi,color,marker='o',horizontal=False):
    opts=dict(fmt=marker,ms=4.4,color=color,elinewidth=1.1,capsize=2.3,
              markeredgewidth=.8,capthick=.9,zorder=4)
    if horizontal:
        ax.errorbar(y,x,xerr=[[y-lo],[hi-y]],**opts)
    else:
        ax.errorbar(x,y,yerr=[y-lo,hi-y],**opts)


def shade(ax,x,y,value,scale,label,width=1,height=1):
    c=scale(value)
    ax.add_patch(Rectangle((x-width/2,y-height/2),width,height,fc=c,ec='white',lw=1.1))
    ax.text(x,y,label,ha='center',va='center',color='white' if np.dot(c[:3],[.21,.72,.07])<.52 else INK,
            size=8.5)


def basemap(ax, path):
    import shapefile
    import shapely as sh
    from shapely.geometry import shape
    from matplotlib.path import Path as PlotPath
    from matplotlib.patches import PathPatch
    ax.set_aspect('equal')
    ax.set_xlim(-1300,1800)
    ax.set_ylim(-1070,1610)
    ax.set_xticks([]); ax.set_yticks([])
    bbox=(-50,45,105,84)
    countries={}
    with shapefile.Reader(str(path)) as r:
        for record in r.iterShapeRecords(bbox=bbox,fields=['adm0_a3']):
            obj=sh.clip_by_rect(shape(record.shape.__geo_interface__),*bbox)
            if not obj.is_empty:
                countries.setdefault(record.record['adm0_a3'],[]).append(sh.make_valid(obj))
    for group in countries.values():
        u=sh.union_all(group)
        u=sh.transform(sh.segmentize(u,.12),lambda xy:project(*xy.T))
        u=sh.clip_by_rect(u,-1310,-1080,1810,1620).simplify(1.7)
        paths=[]
        for poly in sh.get_parts(u):
            if poly.geom_type=='Polygon' and poly.area>3:
                for ring in [poly.exterior,*poly.interiors]:
                    paths.append(PlotPath(np.array(ring.coords)))
        if paths:
            ax.add_patch(PathPatch(PlotPath.make_compound_path(*paths),fc='#f8f6ee',ec='#9aa9aa',lw=.35))
    for lat in [55,60,65,70,75]:
        lon=np.arange(-50,100,.5)
        ax.plot(*project(lon,np.full_like(lon,lat)).T,color='#8faab4',lw=.43,ls=':')
    for lon in range(-20,100,10):
        lat=np.arange(46,83,.2)
        ax.plot(*project(np.full_like(lat,lon),lat).T,color='#8faab4',lw=.43,ls=':')


def coverage(path):
    f=canvas('Станции и полнота наблюдений','235 станций ECA&D Non-blended   ·   1940–2025 гг.   ·   153 занятые ячейки 100 × 100 км',6.55)
    ax=f.add_axes([.02,.105,.96,.80],facecolor='#e4f2f6')
    basemap(ax, path)
    for x,y,t in [(-1000,510,'Норвежское\nморе'),(646,1360,'Баренцево море'),
                  (935,-635,'РОССИЯ'),(-463,-36,'ШВЕЦИЯ'),(148,85,'ФИНЛЯНДИЯ'),
                  (-937,145,'НОРВЕГИЯ'),(-1050,-705,'ДАНИЯ')]:
        ax.text(x,y,t,ha='center',va='center',color='#385965',fontsize=7.6,
                style='italic' if 'море' in t else 'normal')
    g=stations().query("Dataset=='NB'")
    assert len(g)==235 and g.Pairs.between(50,85).all()
    for i,(l,h,c) in enumerate([(50,59,'#cb631d'),(60,69,'#059486'),(70,79,'#2865ae'),(80,85,'#472452')]):
        q=g[g.Pairs.between(l,h)]
        ax.scatter(q.X,q.Y,s=17,marker=['o','s','^','D'][i],fc=c,ec='white',lw=.45,zorder=5)
        f.text(.255+.186*i,.054,f'{l}–{h}  ({len(q)})',va='center',fontsize=8)
        f.add_artist(plt.Line2D([.235+.186*i],[.054],marker=['o','s','^','D'][i],color=c,
                               ms=5,transform=f.transFigure))
    f.text(.035,.054,'Число пар',weight='bold',va='center')
    ax.plot([1050,1050,1550,1550],[-907,-940,-940,-907],c=INK,lw=1)
    ax.text(1300,-887,'500 км',ha='center')
    for lat in [55,60,65,70,75]:
        p=np.arange(-55.,105.,.1)
        xx,yy=project(p,np.full_like(p,lat)).T
        inside=np.flatnonzero((xx>-1300)&(xx<1800)&(yy>-1070)&(yy<1610))
        if len(inside):
            i=inside[-1]
            ax.text(xx[i]-30,yy[i]-18,str(lat)+'° с. ш.',ha='right',va='top',size=6.6,color=GREY,clip_on=True)
    north=project(np.array([-12.,-12.]),np.array([71.,72.7]))
    ax.annotate('С',north[1]+[14,17],ha='center',weight='bold')
    ax.annotate('',north[1],north[0],arrowprops=dict(arrowstyle='-|>',color=INK))
    return f


def heatmap():
    r=read('regional').query("Dataset=='NB' and Variant=='common'")
    a=r.pivot(index='Month',columns='Lag',values='Grid_r').values
    f=canvas('Связь температурных аномалий через один и два месяца',
             'Коэффициент Пирсона r   ·   для обеих задержек взяты одинаковые стартовые годы',4.72)
    ax=f.add_axes([.025,.075,.95,.73])
    ax.set_xlim(-.12,6.65);ax.set_ylim(11.6,-.6);ax.axis('off')
    norm=TwoSlopeNorm(0,-.4,.4)
    pal=LinearSegmentedColormap.from_list('lag',[WARM,'#f8f8f4','#005859'])
    for j,title in enumerate(['Старт','Через месяц','Через два']):
        ax.text([0,2.1,3.8][j],-1.10,title,ha='left' if not j else 'center',weight='bold')
    for i,row in enumerate(a):
        ax.text(0,i,FULL[i],va='center')
        for k,rho in enumerate(row):
            shade(ax,[2.1,3.8][k],i,rho,lambda z:pal(norm(z)),M[(i+k+1)%12]+'   '+fmt(rho,3),1.69)
    bx=f.add_axes([.716,.081,.235,.718])
    bx.set_ylim(11.5,-.5);bx.set_xlim(-.1,.42)
    bx.set_yticks([]);bx.set_xticks([0,.2,.4]);bx.xaxis.tick_top();grid(bx,'x',1)
    bx.axvline(0,color=GREY,lw=.7)
    for i,(v,u) in enumerate(a):
        bx.plot([v,u],[i,i],color='#8ba3ad',lw=1.35)
    bx.scatter(a[:,0],X,marker='o',c=TEAL,s=17,zorder=4)
    bx.scatter(a[:,1],X,marker='s',facecolor='white',edgecolor=INK,s=15,zorder=4)
    f.text(.50,.026,'●  Один месяц       □  Два месяца',ha='center',size=8)
    return f

def coast_plot():
    g=read('diagnostics').query("Dataset=='NB'").sort_values('Coast_km')
    f=canvas('Устойчивость аномалий и расстояние до моря',
             'Средняя корреляция соседних месяцев с поправкой на широту и высоту',3.65)
    for i,(k,t,c) in enumerate([('R','Весь год',TEAL),('W','Зима',COLD),('S','Лето',WARM)]):
        ax=f.add_axes([.078+i*.309,.195,.276,.54])
        ax.set_ylim(0,.65);ax.set_xlim(-14,630)
        ax.axvspan(300,630,fc='#f3f5f6',zorder=-2)
        ax.set_xticks([0,200,400,600]);ax.set_yticks([0,.2,.4,.6])
        grid(ax,'y',1)
        if i: ax.tick_params(labelleft=False)
        x=g.Coast_km.to_numpy()
        y=g[k+'_line'].to_numpy()
        slope=(y[-1]-y[0])*100/(x[-1]-x[0])
        ax.scatter(x,g[k+'_adjusted'],s=8,c=c,alpha=.46,edgecolors='none')
        ax.plot(x,y,lw=1.6,color=INK)
        ax.set_title(t,weight='bold',size=9.2,pad=16)
        ax.text(.5,1.012,fmt(slope,3)+' на 100 км',transform=ax.transAxes,ha='center',va='bottom',size=8,color=c)
    f.text(.52,.066,'Расстояние до ближайшего морского берега, км',ha='center')
    return f


def frequency():
    f=canvas('Как часто тепло и холод сохраняются в следующем месяце',
             'Нижняя и верхняя трети аномалий   ·   группировка по стартовому месяцу',5.13)
    p=read('persistence_summary').query("Dataset=='NB' and Band=='All'").set_index('Period')
    ci=read('persistence_intervals').query("Band=='All'")
    idx=list(map(str,X+1))
    top=f.add_axes([.085,.541,.88,.26])
    bot=f.add_axes([.085,.118,.88,.277])
    for ax,title,ylim,ticks in [(top,'А   Частота повторения, %',(30,58),[30,35,40,45,50,55]),
                                (bot,'Б   Превышение над фоном, п. п.',(-5,31),[0,10,20,30])]:
        grid(ax);ax.set_xlim(-.5,11.5);ax.set_ylim(*ylim);ax.set_xticks(X,M);ax.set_yticks(ticks)
        ax.set_title(title,loc='left',size=9,weight='bold',pad=8)
    bot.axhline(0,color=GREY,lw=.8)
    for k,color,marker,label,dx in [('Cold',COLD,'o','Холод',-.11),('Warm',WARM,'s','Тепло',.11)]:
        sub=ci[ci.Effect==k].set_index('Period').loc[idx]
        assert np.allclose(p.loc[idx,k+'_pp'],sub.Estimate)
        top.plot(X,p.loc[idx,k],marker=marker,color=color,ms=4,lw=1.3,label=label)
        top.plot(X,p.loc[idx,k+'_base'],color=color,ls=':',lw=1)
        error(bot,X+dx,sub.Estimate,sub.Low,sub.High,color,marker)
    top.legend(frameon=False,ncol=2,loc='lower right',bbox_to_anchor=(1.015,1.00),borderpad=0)
    f.text(.5,.025,'Пунктир — фоновая частота. Вертикальные отрезки — 95% интервалы.',ha='center',size=8)
    return f


def asymmetry():
    f=canvas('Асимметрия устойчивости по месяцам и удалённости от моря',
        'Разность прибавок к фоновой частоте, п. п.   ·   плюс в пользу тепла, минус в пользу холода',5.24)
    p=read('persistence_summary').query("Dataset=='NB'")
    ci=read('persistence_intervals').query("Band=='All' and Effect=='Asymmetry'").set_index('Period')
    idx=list(map(str,X+1))
    d=ci.loc[idx]
    ax=f.add_axes([.16,.128,.267,.651])
    ax.axvline(0,color=GREY,lw=.9)
    ax.set_ylim(11.5,-.5);ax.set_xlim(-13,18);ax.set_xticks([-10,0,10])
    ax.set_yticks(X,FULL);grid(ax,'x')
    for i,row in enumerate(d.itertuples()):
        error(ax,i,row.Estimate,row.Low,row.High,WARM if row.Estimate>0 else COLD,horizontal=True)
    ax.set_title('Вся сеть · 95% интервал',fontsize=8.1,pad=12,weight='bold')
    bx=f.add_axes([.474,.128,.51,.651])
    bx.set_ylim(11.5,-.5);bx.set_xlim(-.5,4.5);bx.axis('off')
    pal=LinearSegmentedColormap.from_list('asym',['#0a5489','#faf9f5','#aa370c'])
    bx.text(2,-1.78,'Расстояние до моря, км',ha='center',weight='bold')
    for j,(k,t) in enumerate(zip(['0','25','100','200','300'],['0–25','25–100','100–200','200–300','≥300'])):
        g=p[p.Band==k].set_index('Period').loc[idx]
        bx.text(j,-.88,t,ha='center',size=7.6)
        bx.text(j,12.23,'n = '+str(g.Stations.iloc[0]),ha='center',size=7.6,color=GREY)
        for i,v in enumerate(g.Asymmetry):
            shade(bx,j,i,v,lambda value:pal(.5+value/34),fmt(v,1,True))
    f.text(.5,.028,'n — число станций. Цвет ячейки показывает направление и величину разности.',ha='center',size=8)
    return f


def contributions():
    s=read('annual_summary').query("Dataset=='NB' and Method=='Detrended'")
    f=canvas('Вклад месяцев в аномально холодные и тёплые годы',
        'Средний вклад в годовую аномалию, °C   ·   нижние и верхние 10% лет каждой станции',5.1)
    ax=f.add_axes([.164,.129,.797,.701])
    ax.set_xlim(-.5,.5);ax.set_ylim(11.5,-.5);ax.set_yticks(X,FULL)
    ax.set_xticks(np.arange(-4,5)/10);grid(ax,'x',1);ax.axvline(0,c=INK,lw=.8)
    for k,c,lab,pos in [('Cold',COLD,'Холодные годы',.235),('Warm',WARM,'Тёплые годы',.765)]:
        d=s[s.Metric==k].set_index('Month')
        v=d.loc[X+1]
        assert np.isclose(v.Estimate.sum(),d.loc[0,'Estimate'])
        ax.barh(X,v.Estimate,height=.60,color=c,alpha=.77)
        ax.errorbar(v.Estimate,X,xerr=[v.Estimate-v.Low,v.High-v.Estimate],fmt='o',
                    color=INK,ms=2.7,capsize=2,lw=.9)
        ax.text(pos,1.035,lab+'  '+fmt(d.loc[0,'Estimate'],2,True)+' °C',color=c,
                transform=ax.transAxes,ha='center',weight='bold',size=8.4)
    f.text(.52,.026,'Точки — средние вклады, отрезки — 95% интервалы. Один месяц имеет вес 1/12.',ha='center',size=8)
    return f

def matrices():
    f=canvas('Переходы между температурными группами по сезонам',
             'Строки — начальный месяц, столбцы — следующий. Частоты в процентах.',5.3)
    p=read('persistence_matrix').query("Dataset=='NB' and Band=='All'")
    pal=LinearSegmentedColormap.from_list('freq',['#f3f6f7','#a3d8d1','#00585a'])
    labels=['Холод','Норма','Тепло']
    for i,(season,k) in enumerate(zip(['Зима','Весна','Лето','Осень'],['DJF','MAM','JJA','SON'])):
        a=p[p.Period==k]
        values=a.Conditional.to_numpy().reshape(3,3)
        assert np.allclose(values.sum(1),100)
        ax=f.add_axes([.112+.495*(i%2),.544-.398*(i//2),.355,.247])
        ax.set_xlim(-.5,2.5);ax.set_ylim(2.5,-.5);ax.axis('off')
        ax.text(1,-1.19,season,ha='center',weight='bold',size=9.6)
        for j,t in enumerate(labels):
            ax.text(j,-.73,t,ha='center')
            ax.text(-.58,j,t,va='center',ha='right')
            for m in range(3):
                val=values[j,m]
                shade(ax,m,j,val,lambda z:pal((z-15)/40),fmt(val))
    f.text(.5,.038,'Норма — средняя треть аномалий. Каждая строка в сумме даёт 100% до округления.',
           ha='center',size=8)
    return f


def sensitivity():
    f=canvas('Как выбор пространственных весов меняет оценки',
             'Точки — оценки для одной сети станций. Отрезки — интервалы по пятилетним блокам.',5.15)
    p=read('spatial_checks').query("Dataset=='NB'").set_index('Test')
    base=read('coast_intervals').query("Dataset=='NB' and Block==5").set_index('Effect')
    other=read('weight_intervals')
    h=read('h4_checks').query("Block==5").set_index('Test')
    labels=['Без сетки','50 км','100 км','200 км']
    titles=['H1   Зима минус лето','H2   Все месяцы','H3   Лето минус зима','H4   Лето минус зима']
    for i,k in enumerate(['H1','H2','H3','H4']):
        ax=f.add_axes([.132+.498*(i%2),.56-.426*(i//2),.34,.234])
        ax.set_ylim(3.5,-.5);ax.set_yticks(range(4),labels)
        ticks=[[0,.1,.2],[-.04,-.02,0],[-.02,0,.02,.04,.06],[-.04,-.02,0,.02]][i]
        ax.set_xticks(ticks);grid(ax,'x',2)
        ax.axvline(0,color=INK,lw=.85)
        ax.set_title(titles[i],weight='bold',size=9.2,pad=17)
        ax.text(.5,1.04,['Разность r','Изменение r на 100 км','Изменение разности на 100 км',
                          'Изменение разности на 5°'][i],transform=ax.transAxes,ha='center',va='bottom',size=7.6)
        for j,t in enumerate(['equal','50','main','200']):
            name='grid_'+t if t.isdigit() else t
            if k=='H4':
                v,l,u=h.loc[name,['SW','SW_low','SW_high']]
            elif t=='main':
                v,l,u=base.loc[k,['Estimate','Low98_33','High98_33']]
            else:
                v=p.loc[name+('_0_0' if t.isdigit() else ''),k]
                l,u=other[(other.Effect==k)&(other.Test==t)][['Low','High']].values[0]
            error(ax,j,v,l,u,TEAL if j==2 else GREY,'D' if j==2 else 'o',True)
    f.text(.5,.02,'Ромб — основная сетка. Для H1–H3 показаны интервалы 98,33%, для H4 — 95%.',
           ha='center',size=8)
    return f



def render(admin,out,preview):
    out.mkdir(exist_ok=True,parents=True)
    for i,func in enumerate([lambda:coverage(admin),heatmap,coast_plot,frequency,matrices,asymmetry,contributions,sensitivity],1):
        f=func()
        f.savefig(out/f'fig{i}.png',dpi=105 if preview else 600)
        if not preview:
            for ext in ('pdf','svg'):
                f.savefig(out/f'fig{i}.{ext}')
        plt.close(f)
        print(i,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('admin',type=Path)
    parser.add_argument('--out',type=Path,default=Path('results/figures'))
    parser.add_argument('--preview',action='store_true')
    args=parser.parse_args()
    render(args.admin,args.out,args.preview)
