"""Build the standalone WebUI demo with Python 3.9+ using only public study data."""
import base64
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/XLasel/misis-article-webui"
REVISION = "main"


def read_data(root):
    def load(file):
        return json.loads((root / "results" / file).read_text(encoding="utf-8"))

    ranked = load("val-ranked/eval_ranked.json")
    assert ranked["split"] == "val" and ranked["sizes"]["clipped_content"] == 42
    assert sum(ranked["sizes"].values()) == 259
    metrics = {}
    for regime in ("remainder", "whole"):
        models = ("v2.1", "v2.2")
        pairs = [[ranked["by_model"][f"{model}_s{i}"][regime]["map50_95"]
                  for model in models] for i in range(3)]
        averages = [ranked["averages"][model][regime]["map50_95"] for model in models]
        delta = ranked["delta"][regime]["map50_95"]
        assert all(abs(mean(col) - avg) < 1e-12 for col, avg in zip(zip(*pairs), averages))
        assert abs(averages[1] - averages[0] - delta) < 1e-12
        assert all((a > b if regime == "remainder" else a < b) for a, b in pairs)
        metrics[regime] = dict(pairs=pairs, averages=averages, delta=delta)

    groups = {}
    for folder, count in (("box-rank", 16), ("text-overlap", 9)):
        data = load(folder + "/summary.json")
        assert len(data["sites_detail"]) == count == data["sites"]
        groups[folder] = []
        for method in ("ordered_light", "upper"):
            fields = ("hit", "reverse", "aligned")
            rows = [[site[method][key] for key in fields] for site in data["sites_detail"].values()]
            assert all(j == h * (1 - c) for h, c, j in rows)
            assert [sum(col) for col in zip(*rows)] == [data["counts"][method][k] for k in fields]
            groups[folder].append(rows)

    # Counts in the captions refer to the recorded series.
    assert [[tuple(map(sum, zip(*rows))) for rows in groups[name]]
            for name in ("box-rank", "text-overlap")] == [
                [(11, 9, 4), (8, 4, 6)], [(6, 2, 6), (0, 0, 0)]]

    with (root / "results/paired/challenge.csv").open(newline="", encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file) if r["model"] == "movement"]
    shift = load("shift-phase/summary.json")["all"]
    assert len({r["id"] for r in rows}) == len(rows) == shift["n"]
    assert sum(float(r["target"]) >= .03 for r in rows) == shift["contours"]["H"]
    assert sum(float(r["benign"]) >= .03 for r in rows) == shift["contours"]["C"]
    assert shift["phase_disambiguate"]["H"] > shift["contours"]["H"]
    assert shift["phase_disambiguate"]["J"] < shift["contours"]["J"]
    return dict(metrics=metrics, groups=groups, shift=shift)


PAGE = r"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>WebUI · Локализация визуальных дефектов</title>
<style>
*{box-sizing:border-box}
:root{--ink:#172e3b;--green:#00675e;--orange:#b44619;--dim:#485e67;--line:#cbd5d3;--pale:#e1f1eb}
body{margin:0;color:var(--ink);background:#f8f8f4;font:17px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1060px,93%);margin:0 auto;padding:20px 0}
header,nav,.line,.controls,.choice,.legend,footer,.metric{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
header,.line,.controls{justify-content:space-between}
header{padding-bottom:18px;font-size:15px}
.brand{font-family:Georgia,serif;font-size:27px;font-weight:bold}
.brand span{margin-left:10px;font:600 14px system-ui;letter-spacing:.04em}
a{color:var(--green);text-underline-offset:4px}
nav{border-bottom:1px solid var(--line);gap:24px}
button{color:var(--dim);font:inherit;font-weight:600;cursor:pointer;background:transparent;border:0}
nav button{padding:9px 0;border-bottom:3px solid transparent}
nav [aria-pressed=true]{border-color:var(--green);color:var(--green)}
button:focus-visible,a:focus-visible{outline:3px solid #e29b3d;outline-offset:3px}
button:hover{color:var(--ink);background:#e5eee7}
h1{font:normal clamp(30px,4vw,47px)/1.07 Georgia,serif;letter-spacing:-.03em;margin:24px 0 10px}
p{margin:9px 0 14px}
.lead{max-width:950px}
.controls{margin:21px 0 12px}
.choice{background:#e7ece9;border-radius:10px;padding:4px;gap:2px}
.choice button{padding:8px 14px;border-radius:7px;font-size:16px}
.choice [aria-pressed=true]{background:var(--ink);color:white}
.box{padding:20px 24px;border:1px solid var(--line);background:#fff;border-radius:13px}
.legend,.small,footer,figcaption{color:var(--dim);font-size:15px}
.legend span{display:inline-flex;align-items:center;gap:7px}
.legend i{height:14px;width:14px;border-radius:3px}
.a,.ok{background:var(--green)}
.b{background:var(--orange)}
.pair{display:grid;grid-template-columns:106px 1fr;align-items:center;gap:12px;padding:10px 0;border-bottom:1px solid #e5ece9}
.pair:last-child{border:0}
.track{display:grid;grid-template-columns:1fr 66px;align-items:center;gap:10px;line-height:1.28}
.track+ .track{margin-top:4px}
.track>div{background:#eef1ef;border-radius:2px}
.track i{display:block;height:14px;border-radius:2px}
#means{font-weight:bold;font-size:19px}
#means i{height:17px}
.summary{background:var(--pale);border-left:4px solid var(--green);padding:13px 17px;margin:14px 0 10px;font-size:18px}
.summary b{color:#004d45}
footer{padding:12px 0;gap:12px 24px;border-top:1px solid var(--line)}
.chips{display:grid;gap:5px;grid-template-columns:repeat(var(--sites),minmax(0,1fr));margin:6px 0 8px}
.chips i{display:block;height:32px;border-radius:4px}
.no{background:#e1e6e5}
.cut{background:repeating-linear-gradient(130deg,#b44619 0 3px,#ffe2cb 3px 7px)}
.count{font-size:25px;font-weight:bold;color:var(--green)}
.site+.site{margin-top:14px;padding-top:12px;border-top:1px solid var(--line)}
.metric{margin:14px 0;justify-content:space-around}
.metric b{font-size:19px}
figure{margin:18px 0 0}
#shift h2{font:normal clamp(24px,3vw,32px)/1.13 Georgia,serif;margin:24px 0 0}
.arm{display:grid;grid-template-columns:37% 1fr 54px 84px;gap:12px;align-items:center;padding:8px 0;font-size:16px}
.arm b{text-align:right}
.arm .strip{display:flex;overflow:hidden;height:14px;background:#eef1ef;border-radius:2px}
.arm.best{color:var(--green);font-weight:700}
.divider{margin-top:5px;border-top:1px solid var(--line);padding-top:9px}
@media(max-width:700px){
 .arm{grid-template-columns:1fr 36px 64px;gap:5px;font-size:14px}
 .arm .strip{grid-column:1/-1;grid-row:2}
 .arm .scale{display:none}
}
img{display:block;width:100%;height:auto;margin:0 auto 8px}
[hidden]{display:none!important}
@media(max-width:700px){
 body{font-size:16px}header,.controls{gap:8px}header{font-size:14px;padding-bottom:8px}
 nav{gap:5px;justify-content:space-between}nav button{font-size:14px}
 .choice{width:100%;flex-wrap:nowrap}.choice button{padding:9px 5px;flex:1;font-size:14px;overflow-wrap:anywhere}
 .box{padding:12px}.pair{grid-template-columns:68px 1fr;font-size:14px;gap:4px}
 .track{grid-template-columns:1fr 57px;gap:4px}#means{font-size:15px}
 .chips{gap:3px}.chips i{height:23px}.legend{gap:7px 12px}
 .summary{font-size:16px}.metric{justify-content:start}.metric b{font-size:16px}
}
</style>
</head>
<body>
<main>
<header>
<div class="brand">WebUI<span>НИТУ «МИСИС»</span></div>
<a href="@@REPO@@/blob/main/paper/WebUI-MISIS.pdf" target="_blank" rel="noopener">Статья в PDF ↗</a>
</header>
<nav aria-label="Эксперименты">
<button data-panel="bounds" aria-pressed="true" aria-controls="bounds">01 Границы</button>
<button data-panel="sites" aria-pressed="false" aria-controls="sites">02 Сайты</button>
<button data-panel="shift" aria-pressed="false" aria-controls="shift">03 Сдвиг</button>
</nav>
<noscript>Для показа диаграмм включите JavaScript в браузере.</noscript>
<section id="bounds">
<h1>Какую часть обрезанной надписи выделить?</h1>
<p class="lead">Мы зафиксировали прогнозы шести детекторов на 292 валидационных снимках. Для 42 из 259 объектов изменили границы эталона. Переключите разметку между видимой частью и расчётными границами элемента до обрезки.</p>
<div class="controls">
<div class="choice" role="group" aria-label="Эталонная рамка">
<button data-bounds="remainder" aria-pressed="true">Видимая часть</button>
<button data-bounds="whole" aria-pressed="false">Весь элемент</button>
</div>
<div class="legend"><span><i class="a"></i>YOLO26s на данных v2.1</span><span><i class="b"></i>YOLO26s на данных v2.2</span></div>
</div>
<div class="box">
<div class="line small"><b>Средняя точность mAP50–95 ↑</b><span>Шкала от 0 до 0,50</span></div>
<div id="bars"></div>
</div>
<div id="verdict" class="summary" aria-live="polite"></div>
<p class="small">В каждой паре совпадает номер запуска. Среднее рассчитано по трём запускам до округления. Метрика учитывает девять классов и десять порогов перекрытия. Пересчёт показывает влияние эталона при оценке. При обучении различались также состав выборок и выбранные эпохи.</p>
<footer><span>Раздел V.B</span><a href="@@SRC@@results/val-ranked/eval_ranked.json">Значения mAP</a><a href="@@SRC@@scripts/prepare_dataset_v2_2.py#L55-L64">Переразметка</a><a href="@@SRC@@scripts/score_ranked.py">Подсчёт</a></footer>
</section>
<section id="sites" hidden>
<h1>Что меняется, если учитывать лишние сигналы?</h1>
<p class="lead">На 25 из 48 сайтов мы дважды сузили окно с одинаковым шагом. При первом сужении надпись читалась — это контроль. При втором возникал дефект. Попадание засчитываем, если первая рамка перекрывает цель с IoU ≥ 0,50.</p>
<div class="controls">
<div class="choice" role="group" aria-label="Тип дефекта">
<button data-group="box-rank" aria-pressed="true">16 обрывов</button>
<button data-group="text-overlap" aria-pressed="false">9 наложений</button>
</div>
<div class="choice" role="group" aria-label="Критерий">
<button data-mode="hit" aria-pressed="true">Попадание H</button>
<button data-mode="joint" aria-pressed="false">Попадание без сигнала на контроле J</button>
</div>
</div>
<div class="box">
<div id="matrix"></div>
<div class="legend"><span>Одна ячейка — один сайт</span><span><i class="ok"></i>Зачтено</span><span><i class="no"></i>Промах</span><span id="excluded"><i class="cut"></i>Попадание с сигналом на контроле</span></div>
</div>
<div id="finding" class="summary" aria-live="polite"></div>
<p class="small">Гибрид без YOLO26s сопоставляет строки на двух снимках и использует нашу свёрточную сеть. Простое правило выбирает верхнюю строку у правого края на одном снимке. Сигнал в любом месте контрольного кадра исключает попадание из J. Он мог указывать на другой дефект. Эту пару методов выбрали после получения результатов.</p>
<footer><span>Таблица IX</span><a href="@@SRC@@results/box-rank/summary.json">Обрывы</a><a href="@@SRC@@results/text-overlap/summary.json">Наложения</a><a href="@@SRC@@scripts/line_net.py#L25-L32">Свёрточная сеть</a><a href="@@SRC@@scripts/local_order.py#L9-L30">Отбор рамок</a></footer>
</section>
<section id="shift" hidden>
<h1>Почему одного попадания мало?</h1>
<p class="lead">В одном сценарии Shift120 мы проверили две версии страницы относительно исходной. Детектор YOLO26n нашёл сдвиг кнопки «Новости» вниз на 30 пикселей. При допустимой замене заголовка он тоже подал сигнал.</p>
<figure class="box">
<img alt="Исходная страница, сдвиг кнопки и разрешённая правка заголовка. При правке детектор отметил заголовок." src="data:image/png;base64,@@PNG@@">
<figcaption>Рис. 2 из статьи. Сплошная рамка — эталон, пунктирная — прогноз по двум снимкам. Перекрытие рамок кнопки равно 0,939. Запуск 2, порог уверенности 0,03.</figcaption>
</figure>
<div class="metric"><b>Попадание H = 1</b><b>Сигнал на контроле C = 1</b><b>J = H × (1 − C) = 0</b></div>
<h2>Как работает проверка контуров?</h2>
<figure class="box"><img alt="Проверка сдвига кнопки и отклонение замены заголовка" src="data:image/png;base64,@@METHOD@@">
<figcaption>Рис. 3 из статьи. При смещении кнопки оба условия выполнены. При замене текста лучшее совпадение слабое.</figcaption></figure>
<p class="lead">Точность по 240 сравнениям — <strong>75,86 %</strong> (88 верных рамок из 116), полнота — <strong>73,33 %</strong> (88 найденных сдвигов из 120). Неточные рамки на 28 сдвигах уменьшают оба показателя. Ещё в четырёх случаях рамки нет.</p>
<h2>Как меняется лидер на Shift120?</h2>
<p class="lead">Сравним пять способов найти сдвиг на всём наборе Shift120. Засчитываем рамку, которая перекрывает новое положение всего элемента с IoU ≥ 0,50. В режиме J снимаем попадание, если при допустимой замене текста на той же странице появилась любая рамка.</p>
<div class="controls">
<div class="choice" role="group" aria-label="Критерий для сдвигов">
<button data-shift="H" aria-pressed="true" aria-controls="shift-bars">Попадание H</button>
<button data-shift="J" aria-pressed="false" aria-controls="shift-bars">Без сигнала на контроле J</button>
</div>
<div class="legend"><span><i class="ok"></i>Зачтено</span><span id="shift-cut" hidden><i class="cut"></i>Исключено из-за сигнала</span></div>
</div>
<div class="box">
<div id="shift-bars"></div>
<p class="small">C — число сценариев с сигналом на контроле, включая случаи, когда сдвиг пропущен. Жирным выделен лучший результат, в том числе при равенстве.</p>
</div>
<div class="summary" id="shift-verdict" aria-live="polite"></div>
<p class="small">Разведочный опыт на синтетических страницах. Первые три варианта сравнили на уже знакомых сценариях. Ещё два добавили после просмотра результатов. Область изменений и рамку строили одинаково. Различались оценка сдвига и правила отказа от сигнала. Фазовая корреляция из scikit-image оценивает сдвиг, а проверку дефекта выполняет весь алгоритм.</p>
<footer><span>Таблицы IV и V</span><a href="@@SRC@@results/paired/challenge.csv">Детекторы</a><a href="@@SRC@@results/shift-phase/README.md">Пять вариантов</a><a href="@@SRC@@results/shift-phase/cases.json">Рамки</a><a href="@@SRC@@scripts/run_phase.py">Расчёт</a><a href="@@SRC@@paper/figures/webui-shift.png">Рисунок крупно</a></footer>
</section>
</main>
<script>
"use strict";
const data = @@DATA@@;
const get = id => document.getElementById(id);
const fmt = x => Math.abs(x).toFixed(4).replace(".", ",");
function renderBounds(key) {
  const {pairs, averages, delta} = data.metrics[key];
  const track = (v, i) => '<div class="track" aria-label="Версия 2.'+(i+1)+'">'+
    '<div><i class="'+(i?"b":"a")+'" style="width:'+(v*200)+'%"></i></div><span>'+fmt(v)+'</span></div>';
  get("bars").innerHTML = [...pairs,averages].map((pair,i)=>
    '<div class="pair"'+(i===3?' id="means"':'')+'><span>'+(i===3?"Среднее":"Запуск "+i)+
    '</span><div>'+pair.map(track).join("")+'</div></div>').join("");
  get("verdict").innerHTML = "<b>Во всех трёх парах лидирует модель, обученная на v2."+(delta>0?"2":"1")+
    ".</b> Разница средних (v2.2 − v2.1) составляет "+(delta>0?"+":"−")+fmt(delta)+
    ".";
}
let group = "box-rank", mode = "hit";
function renderSites() {
  const joint = mode==="joint";
  const methods = ["Гибрид без YOLO26s","Верхняя строка у края"];
  const scores = [];
  get("matrix").innerHTML = data.groups[group].map((rows,i)=>{
    const total = field => rows.reduce((acc,r)=>acc+r[field],0);
    const good = total(joint?2:0);
    scores.push(good);
    const cells = rows.map(([h,c,j],n)=>'<i class="'+(!h?"no":joint&&!j?"cut":"ok")+
      '" title="Сайт '+(n+1)+' · H = '+h+' · C = '+c+' · J = '+j+'"></i>').join("");
    return '<div class="site"><div class="line"><strong>'+methods[i]+
      '</strong><span class="count">'+good+' из '+rows.length+'</span></div>'+
      '<div class="chips" style="--sites:'+rows.length+'">'+cells+'</div><div class="small">Сигнал на контрольном снимке у '+total(1)+
      ' из '+rows.length+' сайтов. Из них с попаданием — '+(total(0)-total(2))+'.</div></div>';
  }).join("");
  get("excluded").hidden=!joint;
  const winner=scores[0]>scores[1]?"гибрид":"правило верхней строки";
  get("finding").innerHTML="<b>При "+(group==="box-rank"?"обрывах текста":"наложениях текста")+
    " лидирует "+winner+".</b> "+(group==="box-rank"?
    "У гибрида 7 из 11 попаданий сопровождаются сигналом на контроле. У простого правила таких случаев 2 из 8.":
    "Все шесть попаданий гибрида сохраняются при учёте контроля. Оба сигнала на контроле пришлись на другие сайты.");
}
function renderShift(key) {
  const d = data.shift, joint = key==="J";
  const methods = [
    ["phase","Фазовая корреляция"],
    ["phase_disambiguate","Фазовая корреляция с уточнением"],
    ["contours","Корреляция контуров"],
    ["contours_no_thresholds","Контуры без проверки пика"],
    ["phase_disambiguate_verified","Фазовая корреляция с уточнением и проверкой по контурам"]
  ];
  const best = Math.max(...methods.map(([id])=>d[id][key]));
  const width = value => (100*value/d.n)+"%";
  get("shift-cut").hidden=!joint;
  get("shift-bars").innerHTML =
    '<div class="arm small"><span>Метод · '+d.n+' сценариев</span><span class="scale">От 0 до '+d.n+'</span><b>'+key+'</b><b title="Сигналы на контроле">C</b></div>'+
    methods.map(([id,title],i)=>{
      const row=d[id], value=row[key];
      return (i===3?'<div class="divider small">Дополнительная проверка</div>':'')+
        '<div class="arm'+(value===best?' best':'')+'"><span>'+title+'</span>'+
        '<div class="strip" aria-hidden="true"><i class="a" style="width:'+width(value)+'"></i>'+
        '<i class="cut" style="width:'+width(row.H-value)+'"></i></div>'+
        '<b>'+value+'</b><b>'+row.C+'</b></div>';
    }).join("");
  const p=d.phase_disambiguate, c=d.contours;
  get("shift-verdict").innerHTML=joint?
    '<b>При учёте контроля порядок меняется.</b> У корреляции контуров остаётся '+c.J+
    ' попаданий, у фазовой с уточнением — '+p.J+'. Среди '+p.H+' попаданий фазовой корреляции с уточнением '+
    (p.H-p.J)+' сопровождались сигналом на контроле.':
    '<b>По попаданиям фазовая корреляция с уточнением опережает корреляцию контуров.</b> '+
    p.H+' против '+c.H+'. Без проверки пика у корреляции контуров тоже '+d.contours_no_thresholds.H+' из '+d.n+'.';
}
function bind(key, handler) {
  const buttons = document.querySelectorAll("[data-"+key+"]");
  buttons.forEach(button => button.addEventListener("click",()=>{
    buttons.forEach(b=>b.setAttribute("aria-pressed",String(b===button)));
    handler(button.dataset[key]);
  }));
}
bind("panel",id=>["bounds","sites","shift"].forEach(name=>get(name).hidden=name!==id));
bind("bounds",renderBounds);
bind("group",v=>{group=v;renderSites()});
bind("mode",v=>{mode=v;renderSites()});
bind("shift",renderShift);
renderShift("H");
renderBounds("remainder");
renderSites();
</script>
</body>
</html>
"""


def build(destination):
    destination.parent.mkdir(exist_ok=True)
    data = read_data(ROOT)
    png = (ROOT / "paper/figures/webui-shift.png").read_bytes()
    html = (PAGE.replace("@@DATA@@", json.dumps(data, separators=(",", ":"), allow_nan=False))
            .replace("@@PNG@@", base64.b64encode(png).decode("ascii"))
            .replace("@@METHOD@@", base64.b64encode((ROOT / "paper/figures/webui-method.png").read_bytes()).decode())
            .replace("@@REPO@@", REPO).replace("@@SRC@@", f"{REPO}/blob/{REVISION}/"))
    assert "@@" not in html
    destination.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    path = ROOT / "build/WebUI-demo.html"
    build(path)
    print(path)
