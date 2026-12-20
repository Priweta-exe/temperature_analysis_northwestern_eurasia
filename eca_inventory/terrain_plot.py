"""Create an offline horizon profile viewer from protocol 1.1 tables."""
from pathlib import Path
import pandas as pd

out = Path(__file__).parent/"protocol"
def read(stem):
    return pd.read_csv(out/(stem+".csv"),sep=";",decimal=",")

g = read("terrain").sort_values("C_deg",ascending=False)
p = read("horizon").sort_values("Azimuth_deg").groupby("STAID").Angle_deg.agg(list)
g["angles"] = g.STAID.map(p)
page = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Профили горизонта · ECA&D</title><style>
body{max-width:980px;margin:5vh auto;padding:0 14px;font:16px/1.5 system-ui;color:#143749;background:#f6f7f4}
small{color:#486376}select{font:inherit;width:100%;padding:8px;color:inherit}svg{width:100%;background:white}
#flag{color:#9a420e}h1{line-height:1.15}</style>
<small>СЕВЕРО-ЗАПАД ЕВРАЗИИ · 235 СТАНЦИЙ · GLO-90</small>
<h1>Насколько горы закрывают горизонт</h1>
<select id="pick" aria-label="Станция"></select>
<p id="info"></p><p id="flag"></p>
<svg viewBox="0 0 920 360" id="chart"></svg>
<p>Высота столбца показывает, под каким углом видна самая высокая над горизонтом точка в этом направлении на расстоянии от 1 до 25 км. Оранжевая линия — среднее по 36 направлениям. Вертикальная шкала меняется с выбором станции.</p>
<small>Профиль учитывает кривизну Земли. Модель поверхности включает растительность и постройки. Углы ниже горизонта приняты равными нулю. Источники — ECA&D и <a href="https://doi.org/10.5270/ESA-c5d3d65">Copernicus DEM</a>.</small>
<script>
const data=RECORDS,el=id=>document.getElementById(id),pick=el('pick'),f=x=>x.toFixed(2).replace('.',',');
data.forEach((s,i)=>pick.add(new Option(s.Station+' · '+s.Country+' · '+s.STAID+' · '+f(s.C_deg)+'°'+(s.Check_height?' ⚠':''),i)));
function draw(){
 const s=data[pick.value],a=s.angles,max=Math.max(1,Math.ceil(Math.max(...a)*1.05)),y=v=>305-275*v/max;
 el('info').textContent='Средний угол '+f(s.C_deg)+'° · западный сектор '+f(s.West_deg)+'° · перепад P95 − P5 по кругу '+Math.round(s.Relief_m)+' м';
 el('flag').textContent=(s.Check_height?'Проверить высоту. ':'')+'Каталог '+s.Elevation_m+' м · модель '+Math.round(s.DEM_m)+' м · при замене высоты средний угол '+f(s.C_dem_deg)+'°';
 let h='<g fill="#355265" font-size="16">';
 for(let i=0;i<5;i++){let v=i*max/4;h+='<path d="M75 '+y(v)+'H903" stroke="#d1dfe4"/><text x="66" y="'+(y(v)+5)+'" text-anchor="end">'+v+'°</text>'}
 a.forEach((v,i)=>{let x=75+i*23;h+='<rect x="'+x+'" y="'+y(v)+'" width="21" height="'+(305-y(v))+'" fill="#117579"><title>'+i*10+'° · '+f(v)+'°</title></rect>';
 if(i%3===0)h+='<text x="'+(x+10)+'" y="332" text-anchor="middle">'+({0:'С',9:'В',18:'Ю',27:'З'}[i]||i*10+'°')+'</text>'});
 el('chart').innerHTML=h+'<path d="M75 '+y(s.C_deg)+'H903" stroke="#cb591f" stroke-width="2"/></g>'
}
pick.onchange=draw;draw();
</script></html>"""
(out/"terrain.html").write_text(page.replace("RECORDS",g.to_json(orient="records").replace("<","\\u003c")),encoding="utf-8")
