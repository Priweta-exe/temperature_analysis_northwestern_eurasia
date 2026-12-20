"""Build an offline heatmap next to regional.csv."""
from pathlib import Path
import pandas as pd

out = Path(__file__).parent / "protocol"
r = pd.read_csv(out / "regional.csv", sep=";", decimal=",")
html = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Связь температурных аномалий</title>
<style>
body{font:16px system-ui;color:#153245;background:#f6f7f4;max-width:920px;margin:4vh auto;padding:0 12px}
h1{font-size:clamp(23px,4vw,36px);letter-spacing:-.03em}p{line-height:1.55}
select{font:inherit;padding:8px;color:inherit}table{width:100%;border-spacing:3px;table-layout:fixed}
td,th{padding:7px 2px;text-align:center;border-radius:4px;font-variant-numeric:tabular-nums}
th:first-child{text-align:left}small{color:#4b6471}td small{color:inherit;opacity:.85}
@media(max-width:550px){table{font-size:13px}td small{display:block}}
</style>
<small>ECA&D &nbsp; / &nbsp; СЕВЕРО-ЗАПАД ЕВРАЗИИ &nbsp; / &nbsp; 1940–2025</small>
<h1>Как связаны аномалии температуры</h1>
<select id="dataset" aria-label="Выборка"><option value="NB">Non-blended · 235 станций</option>
<option value="B">Blended · 621 станция</option><option value="P">Общие годы · 227 станций</option></select>
<p>Для каждого стартового месяца сравниваем две задержки на одинаковых датах после удаления тренда. Цвет показывает величину r. Синий означает положительную связь, оранжевый — отрицательную.</p>
<table><thead><tr><th>Старт</th><th>Через месяц</th><th>Через два</th></tr></thead><tbody></tbody></table>
<p id="foot"></p><small>Среднее по ячейкам 100 × 100 км. Внутри ячейки станции имеют равный вес. Цвет не показывает статистическую значимость.</small>
<script>
const data = """ + r.query("Variant=='common'").to_json(orient="records") + """;
const names='Январь Февраль Март Апрель Май Июнь Июль Август Сентябрь Октябрь Ноябрь Декабрь'.split(' ');
const select=document.querySelector('select');
function draw(){
 const rows=data.filter(x=>x.Dataset===select.value);
 const body=document.querySelector('tbody');body.replaceChildren();
 names.forEach((name,i)=>{
  const tr=body.insertRow();const th=document.createElement('th');th.textContent=name;tr.append(th);
  for(const lag of [1,2]){
   const d=rows.find(x=>x.Month===i+1&&x.Lag===lag),v=d.Grid_r;
   const cell=tr.insertCell();
   cell.style.background='rgba('+(v<0?'212,95,20':'12,86,138')+','+Math.min(1,Math.abs(v)/.43)+')';
   if(Math.abs(v)>.26)cell.style.color='white';
   cell.innerHTML='<small>'+names[d.Target-1].toLowerCase()+' </small><b>'+v.toFixed(3).replace('.',',')+'</b>';
  }
 });
 document.querySelector('#foot').textContent='Занято ячеек — '+rows[0].Cells+'. Декабрь и январь относятся к соседним годам.';
}
select.onchange=draw;draw();
</script></html>"""
(out / "heatmap.html").write_text(html, encoding="utf-8")
