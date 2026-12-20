"""Regional contribution profiles for all three samples."""
from coast import OUT,read
d = read("annual_summary")
page = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Вклад месяцев в годовую аномалию</title>
<style>body{max-width:970px;margin:4vh auto;padding:10px;font:16px/1.5 system-ui;color:#183748;background:#f6f7f4}
small{color:#486376}select{font:inherit;padding:6px;color:inherit;margin:3px}
table{width:100%;border-spacing:3px;table-layout:fixed}td,th{text-align:center;padding:6px 1px;border-radius:4px}th:first-child{text-align:left}
td{font-variant-numeric:tabular-nums;background:white}td small{display:block;font-size:.81em}
h1{line-height:1.15}#info{background:white;border-left:4px solid #148477;padding:12px}
@media(max-width:600px){table{font-size:12px;border-spacing:2px}td small{font-size:.77em}}
</style><small>ECA&D · 1940–2025 · СЕВЕРО-ЗАПАД ЕВРАЗИИ</small>
<h1>Из каких месяцев складываются аномальные годы</h1>
<select id="dataset" aria-label="Выборка"><option value="NB">Non-blended · 235</option><option value="B">Blended · 621</option><option value="P">Общие годы · 227</option></select>
<select id="method" aria-label="Метод"><option value="Detrended">После удаления тренда</option><option value="Centered">Относительно постоянной нормы</option></select>
<p id="info"></p>
<p>Для каждой станции выбраны 10% самых холодных и 10% самых тёплых лет по выбранному методу. Вклад месяца — его аномалия, делённая на 12. Полосы показывают абсолютную величину вклада в одинаковом масштабе.</p>
<table id="table"></table>
<p>Коэффициент r₁₁ связывает месяц с остальными одиннадцатью. Для r₉ база одинакова у февраля, марта и апреля — январь и май–декабрь. Оба коэффициента рассчитаны по всем полным годам.</p>
<small>Для основной выборки под оценками приведены поисковые 95% интервалы по 5000 общим пятилетним блочным повторам. Веса учитывают плотность станций в ячейках 100 × 100 км. Вклад в °C и коэффициент корреляции измеряют разные свойства.</small>
<script>
const data=DATA,el=id=>document.getElementById(id),f=x=>x.toFixed(3).replace('.',',');
const names='Январь Февраль Март Апрель Май Июнь Июль Август Сентябрь Октябрь Ноябрь Декабрь'.split(' ');
const max=Math.max(...data.filter(v=>v.Month&&['Cold','Warm'].includes(v.Metric)).map(v=>Math.abs(v.Estimate)));
function draw(){
 const d=data.filter(v=>v.Dataset===el('dataset').value&&v.Method===el('method').value);
 const find=(m,k)=>d.find(v=>v.Month===m&&v.Metric===k);
 el('info').textContent='Средняя годовая аномалия в холодной группе '+f(find(0,'Cold').Estimate)+' °C, в тёплой группе +'+f(find(0,'Warm').Estimate)+' °C.';
 let h='<tr><th>Месяц</th><th>Холодные годы, °C</th><th>Тёплые годы, °C</th><th>r₁₁</th><th>r₉</th></tr>';
 names.forEach((name,i)=>{h+='<tr><th>'+name+'</th>';
 for(const k of ['Cold','Warm','R11','R9']){
 const v=find(i+1,k);if(!v){h+='<td>—</td>';continue}
 const b=Math.abs(v.Estimate)*100/max, color=k==='Cold'?'#c5e1f4':'#ffd7af';
 const style=k.startsWith('R')?'':'background:linear-gradient(to right,'+color+' '+b+'%,white '+b+'%)';
 h+='<td style="'+style+'">'+f(v.Estimate)+(v.Repeats?'<small>['+f(v.Low)+'; '+f(v.High)+']</small>':'')+'</td>'}
 h+='</tr>'});el('table').innerHTML=h
}
document.querySelectorAll('select').forEach(e=>e.onchange=draw);draw();
</script></html>"""
(OUT/"annual.html").write_text(page.replace("DATA",d.to_json(orient='records')),encoding="utf-8")
