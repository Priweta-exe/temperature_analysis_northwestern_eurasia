"""Offline H4 sensitivity chart."""
from coast import read,OUT

r = read("h4_checks").query("Block==5").set_index("Test")
s = read("h4_stations")
page = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>H4 · Устойчивость оценки</title>
<style>body{max-width:980px;margin:4vh auto;padding:10px;font:16px/1.5 system-ui;color:#173946;background:#f6f7f4}
small{color:#486376}select{font:inherit;padding:6px;color:inherit}svg{background:white;width:100%}
#detail{min-height:55px}button{font:inherit}h1{line-height:1.15}</style>
<small>ECA&D · NON-BLENDED · 1940–2025</small><h1>Как меняется оценка без горных станций</h1>
<p>По горизонтали — сколько станций исключено, начиная с наибольшего угла. По вертикали — изменение коэффициента корреляции при увеличении угла на 5°. Полоса показывает 95% интервал по пятилетним блокам, пунктир отмечает ноль.</p>
<select id="metric" aria-label="Сезон"><option value="SW">H4 · лето минус зима</option><option value="S">Лето</option><option value="W">Зима</option></select>
<label><input type="checkbox" id="flag"> Также исключить 8 пунктов с расхождением высот</label>
<svg viewBox="0 0 940 390" id="plot"></svg>
<div id="detail"></div>
<p>Выберите точку на графике. После исключения 16 станций весь оставшийся диапазон углов меньше 5°. Оценка на 5° тогда служит только единицей измерения наклона.</p>
<small>Порядок исключения задан по полной выборке. Если станция уже удалена из-за расхождения высот, при очередном шаге выборка остаётся прежней. Для каждой выборки заново рассчитаны веса сетки 100 × 100 км.</small>
<script>
const data=DATA,stations=NAMES,el=id=>document.getElementById(id),fmt=x=>x.toFixed(4).replace('.',',');
function draw(){
 const m=el('metric').value,f=el('flag').checked;
 const d=Array.from({length:17},(_,i)=>data[i?'top_'+i+(f?'_no_flags':''):(f?'no_flags':'main')]);
 const x=i=>90+i*51,y=v=>235-1100*v;
 const points=key=>d.map((a,i)=>[x(i),y(a[key])].join(','));
 let h='<g font-size="16" fill="#284551">';
 for(let j=-2;j<=4;j++){let v=j/20;h+='<path d="M75 '+y(v)+'H920" stroke="'+(j?'#dce4e4':'#803515')+'" stroke-dasharray="'+(j?'none':'6 5')+'"/><text x="66" y="'+(y(v)+5)+'" text-anchor="end">'+v.toFixed(2).replace('.',',')+'</text>'}
 h+='<polygon points="'+points(m+'_low').concat(points(m+'_high').reverse()).join(' ')+'" fill="#158a98" opacity=".16"/><polyline points="'+points(m).join(' ')+'" fill="none" stroke="#146374" stroke-width="3"/>';
 d.forEach((v,i)=>h+='<circle cx="'+x(i)+'" cy="'+y(v[m])+'" r="5" fill="#146374"/><text x="'+x(i)+'" y="376" text-anchor="middle">'+i+'</text><rect x="'+(x(i)-24)+'" width="48" height="385" fill="transparent" style="cursor:pointer"/>');
 el('plot').innerHTML=h+'</g>';
 function show(i){const v=d[i];el('detail').textContent=(i?'Последняя исключаемая станция — '+stations[i-1]+'. ':'')+'Осталось станций — '+v.N+'. Наклон '+fmt(v[m])+'  ·  95% интервал ['+fmt(v[m+'_low'])+'; '+fmt(v[m+'_high'])+']. Максимальный угол '+v.Max_angle.toFixed(2).replace('.',',')+'°.';
 document.querySelectorAll('circle').forEach((c,j)=>c.setAttribute('fill',i===j?'#c45316':'#146374'))}
 document.querySelectorAll('rect').forEach((c,i)=>c.onpointerenter=c.onclick=()=>show(i));show(0)
}
el('metric').onchange=el('flag').onchange=draw;draw();
</script></html>"""
(OUT/"h4.html").write_text(page.replace("DATA",r.loc[r.index.str.startswith("top_")|
    r.index.isin(["main","no_flags"])].to_json(orient="index")).replace("NAMES",
    s.Station.head(16).to_json(orient="values")),encoding="utf-8")
