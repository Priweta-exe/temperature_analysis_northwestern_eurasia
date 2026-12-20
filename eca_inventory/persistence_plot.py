"""Offline matrix viewer. Run after persistence_tables.py."""
from coast import OUT, read
page = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Тепло и холод · ECA&D</title><style>
body{max-width:980px;margin:4vh auto;padding:10px;font:16px/1.5 system-ui;color:#173946;background:#f6f7f4}
small{color:#486376}select{font:inherit;padding:6px;color:inherit;margin:3px}
table{width:100%;table-layout:fixed;border-spacing:4px}td,th{text-align:center;padding:9px 3px;border-radius:4px}th:first-child{text-align:left}
td{font-variant-numeric:tabular-nums;background:white}td small{display:block;font-size:.81em}
h1{line-height:1.15}#info{background:white;border-left:4px solid #148477;padding:12px}
@media(max-width:600px){table{font-size:12px;border-spacing:2px}}
</style><small>1940–2025 · СЕВЕРО-ЗАПАД ЕВРАЗИИ</small>
<h1>После тёплого или холодного месяца</h1>
<select id="dataset" aria-label="Выборка"><option value="NB">Non-blended</option><option value="B">Blended</option><option value="P">Общие годы</option></select>
<select id="season" aria-label="Стартовый месяц"></select><select id="band" aria-label="Расстояние"></select>
<p id="info"></p><h2>Переходы между группами</h2>
<p>Строка — начальный месяц, столбец — следующий. Под частотой указано число таких переходов из всех случаев с данным стартом. Последняя строка показывает частоту без условия о старте.</p>
<table id="matrix"></table>
<small>Проценты усредняются сначала по стартовым месяцам и станциям в ячейке, затем по ячейкам. Численности суммируются без весов, поэтому прямое деление может дать другой процент.</small>
<h2>Асимметрия по расстоянию до моря</h2>
<p>Прибавка — частота продолжения состояния за вычетом его обычной частоты. Разность в пользу тепла выделена оранжевым, в пользу холода — синим. Все значения в процентных пунктах.</p>
<table id="geo"></table><small>95% интервалы приведены для основной выборки. Они получены по 5000 общим пятилетним блочным повторам без поправки на множественные сравнения. Цвет показывает направление оценки.</small>
<script>
const data=MATRIX,ci=BOUNDS,el=id=>document.getElementById(id),f=x=>x.toFixed(2).replace('.',','),sign=x=>(x>0?'+':'')+f(x);
const bands=[['All','Все станции'],['0','0–25 км'],['25','25–100 км'],['100','100–200 км'],['200','200–300 км'],['300','≥300 км']];
const months='Янв Фев Мар Апр Май Июн Июл Авг Сен Окт Ноя Дек'.split(' ');
for(const [v,t] of bands)el('band').add(new Option(t,v));
for(const [v,t] of [['Year','Весь год'],['DJF','Зима'],['MAM','Весна'],['JJA','Лето'],['SON','Осень'],...months.map((s,i)=>[String(i+1),s+' → '+months[(i+1)%12]])])el('season').add(new Option(t,v));
function draw(){
 const k=el('dataset').value,p=el('season').value,b=el('band').value;
 const find=g=>data.filter(r=>r.Dataset===k&&r.Period===p&&r.Band===g);
 const d=find(b),labels=['Холодный','Средний','Тёплый'];
 el('info').textContent=d[0].Stations+' станций · '+d[0].Cells+' ячеек · '+d[0].Pairs+' пар. Прибавка для тепла минус прибавка для холода составляет '+sign(d[8].Excess-d[0].Excess)+' п. п.';
 let h='<tr><th>Старт ↓</th>'+labels.map(x=>'<th>'+x+'</th>').join('')+'</tr>';
 for(let i=0;i<4;i++){h+='<tr><th>'+(labels[i]||'Все старты')+'</th>';
 for(let j=0;j<3;j++){const v=d[(i%3)*3+j],x=i===3?v.Base:v.Conditional;h+='<td style="background:rgba(20,141,131,'+x/145+')">'+f(x)+'%<small>'+(i===3?v.Targets+' / '+v.Pairs:v.Both+' / '+v.Starts)+'</small></td>'}h+='</tr>'}
 el('matrix').innerHTML=h;
 el('geo').innerHTML='<tr><th>Берег</th><th>Станций</th><th>Холод</th><th>Тепло</th><th>Разность</th>'+(k==='NB'?'<th>95% интервал</th>':'')+'</tr>'+bands.map(([v,t])=>{
 const a=find(v),c=a[0].Excess,w=a[8].Excess,r=ci.find(x=>x.Band===v&&x.Period===p);
 return '<tr><th>'+t+'</th><td>'+a[0].Stations+'</td><td>'+sign(c)+'</td><td>'+sign(w)+'</td><td style="background:'+(w>c?'#ffddbd':'#c3e3f6')+'">'+sign(w-c)+'</td>'+(k==='NB'?'<td>['+f(r.Low)+'; '+f(r.High)+']</td>':'')+'</tr>'}).join('')
}
document.querySelectorAll('select').forEach(e=>e.onchange=draw);draw();
</script></html>"""
matrix = read("persistence_matrix")
bounds = read("persistence_intervals").query("Effect=='Asymmetry'")
assert all(len(g)==9 for _,g in matrix.groupby(["Dataset","Band","Period"]))
(OUT/"persistence.html").write_text(page.replace("MATRIX",matrix.to_json(orient="records"))
    .replace("BOUNDS",bounds.to_json(orient="records")),encoding="utf-8")
