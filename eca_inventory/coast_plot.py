"""Interactive station scatterplots with partial regression and residuals."""
from coast import read, OUT
import json

rows = read("diagnostics").to_dict("records")
page = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Температурные аномалии и расстояние до берега</title>
<style>
body{max-width:980px;margin:4vh auto;padding:10px;font:16px system-ui;color:#153245;background:#f6f7f4}
small{color:#486376}select{font:inherit;padding:8px;color:inherit;margin:4px}svg{width:100%;background:white}
circle:hover{fill:#df5416;opacity:1}p{line-height:1.55}#tip{min-height:44px;color:#11596a}
</style><small>ECA&D · СЕВЕРО-ЗАПАД ЕВРАЗИИ · 1940–2025</small>
<h1>Расстояние до моря и связь аномалий</h1>
<select id="key" aria-label="Показатель"><option value="FebApr">Февраль → апрель</option>
<option value="R">H2 · все месяцы</option><option value="SW">H3 · лето минус зима</option>
<option value="W">Зима</option><option value="S">Лето</option></select>
<select id="group" aria-label="Выборка"><option value="NB">Non-blended</option><option value="B">Blended</option>
<option value="P">Парная</option></select>
<select id="mode" aria-label="Вид графика"><option value="">Наблюдения</option>
<option value="_adjusted">С поправками</option><option value="_residual">Остатки</option></select>
<p id="info"></p><svg viewBox="0 0 920 430" id="plot"></svg>
<p id="tip"></p><small>Одна точка соответствует одной станции. Для оценки прямой каждая занятая ячейка 100 × 100 км имеет одинаковый вес. Модель описывает пространственную связь и не устанавливает причину.</small>
<script>
const data=DATASET;
const el=id=>document.getElementById(id),fmt=(x,n=3)=>x.toFixed(n).replace('.',',');
function draw(){
 const k=el('key').value,m=el('mode').value,d=data.filter(t=>t.Dataset===el('group').value).sort((a,b)=>a.Coast_km-b.Coast_km);
 const a=d[0],b=d[d.length-1],slope=100*(b[k+'_line']-a[k+'_line'])/(b.Coast_km-a.Coast_km);
 const vals=d.map(t=>t[k+m]),lo=Math.floor(10*Math.min(0,...vals))/10,hi=Math.ceil(10*Math.max(0,...vals))/10;
 const X=x=>65+x*810/650,Y=y=>365-(y-lo)*335/(hi-lo);
 el('info').textContent=d.length+' станций. '+(m===''?'Исходные значения без поправок.':m==='_adjusted'?'Значения приведены к широте 63° и высоте 0 м. Наклон прямой за 100 км составляет '+fmt(slope,4)+'.':'Остаток равен наблюдаемому значению за вычетом прогноза модели. Линия отмечает ноль.');
 let h='<g fill="#375065" font-size="15">';
 for(let j=0;j<=6;j++)h+='<text x="'+X(100*j)+'" y="390" text-anchor="middle">'+100*j+'</text>';
 for(let j=lo;j<=hi+.001;j+=.1)h+='<path d="M65 '+Y(j)+'H875" stroke="'+(Math.abs(j)<.01?'#83999e':'#dfebee')+'"/><text x="54" y="'+(Y(j)+5)+'" text-anchor="end">'+fmt(Math.abs(j)<.01?0:j,1)+'</text>';
 h+='<text x="470" y="420" text-anchor="middle">Расстояние до моря, км</text></g>';
 for(const t of d)h+='<circle cx="'+X(t.Coast_km)+'" cy="'+Y(t[k+m])+'" r="4.3" fill="#087583" opacity=".57"/>';
 if(m==='_adjusted')h+='<path d="M'+X(a.Coast_km)+' '+Y(a[k+'_line'])+'L'+X(b.Coast_km)+' '+Y(b[k+'_line'])+'" stroke="#b94d19" stroke-width="3" pointer-events="none"/>';
 el('plot').innerHTML=h;el('tip').textContent='Наведите указатель на точку, чтобы увидеть станцию и значение.';
 document.querySelectorAll('circle').forEach((c,i)=>c.onpointerenter=()=>{const t=d[i];el('tip').textContent=t.Station+' · '+t.Country+' · STAID '+t.STAID+' · '+fmt(t.Coast_km,1)+' км · значение '+fmt(t[k+m])});
}
document.querySelectorAll('select').forEach(s=>s.onchange=draw);draw();
</script></html>"""
(OUT/"coast.html").write_text(page.replace("DATASET",json.dumps(rows,allow_nan=False).replace("<","\\u003c")),encoding="utf-8")
