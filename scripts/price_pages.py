"""Price288. Synthetic pages with paired changes to one price, rendered offline."""
import argparse
import hashlib
import io
import itertools
import json
import random
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SEED = 19122026
WIDTH, HEIGHT = 960, 640
SCALE = {"tight": 1.05, "medium": 1.45, "wide": 2.0}
FONTS = (20, 24, 29)
DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1))
KINDS = ("base", "edit", "shift", "both")
# Families are ordered by split. Each slot is 352 x 128 px, positioned inside
# its own panel. Layouts and values are fixed before any detectors are run.
FAMILIES = (
    "budget", "mobile", "cargo", "utilities", "clinic", "garage",
    "office", "ski", "insurance", "studio", "rewards", "taxi",
)


def design():
    rng = random.Random(SEED)
    used = set()
    rows = []
    for n, family in enumerate(FAMILIES):
        split = "train" if n < 4 else "val" if n < 6 else "test"
        # Within each (axis, sign, digit count), each width and font occurs
        # once. Across magnitudes, their joint 3 x 3 counts differ by at most 1.
        offsets = [(g + n) % 3 for g in range(8)]
        rng.shuffle(offsets)
        items = []
        for g, ((sx, sy), digits) in enumerate(itertools.product(DIRECTIONS, (1, 3))):
            for m, length in enumerate((12, 24, 36)):
                pad = tuple(SCALE)[(m + offsets[g]) % 3]
                size = FONTS[(m - offsets[g] + n) % 3]
                items.append((sx * length, sy * length, digits, pad, size))
        rng.shuffle(items)
        for i, (dx, dy, digits, pad, size) in enumerate(items):
            while True:
                left = str(rng.randrange(1000, 10000))
                right = list(left)
                for pos in rng.sample(range(4), digits):
                    right[pos] = rng.choice([str(d) for d in range(int(pos == 0), 10)
                                             if str(d) != left[pos]])
                right = "".join(right)
                if left not in used and right not in used:
                    used.update([left, right])
                    break
            rows.append(dict(id=f"{family}{i + 1:02d}", family=family, split=split,
                             dx=dx, dy=dy, digits=digits, padding=pad, font_px=size,
                             price_before=left[0]+" "+left[1:]+" ₽",
                             price_after=right[0]+" "+right[1:]+" ₽",
                             width=WIDTH, height=HEIGHT, seed=SEED))
    return rows


CSS = """
*{box-sizing:border-box}
body{margin:0;color:#182b3a;background:#f2f4f7;font:16px/1.35 Arial,sans-serif}
header{height:68px;background:white;display:flex;align-items:center;padding:0 40px;gap:32px;
 border-bottom:1px solid #e1e5eb;font-size:14px}
header b{font-size:21px;color:var(--ink);margin-right:auto;letter-spacing:-.4px}
header span{background:var(--wash);padding:8px 14px;border-radius:20px;color:var(--ink)}
section{position:absolute;background:white;padding:22px 24px;border-radius:18px;
 box-shadow:0 2px 6px #1231}
h1,h2,p{margin:0 0 11px}h1{font-size:30px;line-height:1.13;letter-spacing:-.9px}
h2{font-size:20px;letter-spacing:-.35px}p{opacity:.79;font-size:15px}
.dark{color:white;background:var(--ink)}.soft{background:var(--wash)}
.button{background:var(--ink);color:white;padding:13px 20px;border-radius:10px;
 font-size:16px;font-weight:bold;text-align:center;display:inline-block}
.dark .button{color:var(--ink);background:white}
.list div{padding:13px 0;border-bottom:1px solid #8898a840}
.chart{margin-top:20px;height:118px;display:flex;gap:12px;align-items:flex-end}
.chart i{flex:1;background:var(--ink);border-radius:8px 8px 0 0}
.chart i:nth-child(odd){opacity:.54}
.ring{margin:23px auto;border-radius:50%;width:162px;height:162px;
 background:conic-gradient(var(--ink) 0 67%,#fff 67%);display:grid;place-items:center}
.ring b{background:var(--wash);width:131px;line-height:131px;text-align:center;
 border-radius:50%;font-size:31px;color:var(--ink)}
.grid{display:grid;grid-template-columns:repeat(7,1fr);gap:8px;margin:17px 0}
.grid b{text-align:center;background:#f4f6f9;padding:9px 0;border-radius:6px;font-size:14px}
.grid b:nth-child(5n){background:var(--ink);color:white}
.map{position:relative;background:repeating-linear-gradient(45deg,#dce8df 0 46px,#fff 46px 52px,
 #e2e8ef 52px 100px,#fff 100px 107px);border-radius:14px;margin:20px 0;height:202px}
.map i{position:absolute;inset:30% 18%;border:5px solid var(--ink);border-top:none;border-right:none;
 transform:skew(-22deg) rotate(-8deg)}
.map i:before,.map i:after{content:'';position:absolute;border-radius:50%;width:16px;height:16px;
 background:var(--ink);box-shadow:0 0 0 5px white}
.map i:before{top:-3px;left:-10px}.map i:after{bottom:-10px;right:-5px}
.poster{background:radial-gradient(circle at 75% 73%,#f3c35c 0 18%,transparent 18.3%),
 radial-gradient(circle at 28% 80%,#fdfff355 0 32%,transparent 32.3%),var(--ink)}
#slot{contain:paint;isolation:isolate;width:352px;height:128px;position:absolute;display:grid;place-items:center}
#price{will-change:transform;font-family:Menlo,'Courier New',monospace;font-variant-numeric:tabular-nums;
 white-space:nowrap;line-height:1.25;font-weight:700;text-align:center}
"""


def render_html(family):
    def panel(x, y, w, h, content, style=""):
        return (f'<section class="{style}" style="left:{x}px;top:{y}px;width:{w}px;'
                f'height:{h}px">{content}</section>')

    def slot(x, y):
        return f'<div id="slot" style="left:{x}px;top:{y}px"><div id="price"></div></div>'

    def lines(*labels):
        return '<div class="list">'+''.join(f'<div>{v}</div>' for v in labels)+'</div>'

    def btn(text):
        return f'<div class="button">{text}</div>'

    def grid(labels):
        return '<div class="grid">'+''.join(f'<b>{v}</b>' for v in labels)+'</div>'

    def chart(levels):
        return '<div class="chart">'+''.join(f'<i style="height:{v}%"></i>' for v in levels)+'</div>'

    def ring(label):
        return f'<div class="ring"><b>{label}</b></div>'

    route = '<div class="map"><i></i></div>'
    cards = []
    add = lambda *args: cards.append(panel(*args))
    if family == "budget":
        title, ink, wash = "Семейный бюджет", "#1a5260", "#d9eee9"
        add(32,94,216,510, "<h2>Мои финансы</h2>"+lines("Обзор", "Расходы", "Сбережения", "Цели", "Отчёты"), "dark")
        add(268,94,400,200,"<h2>Осталось до конца месяца</h2>"+slot(24,56))
        add(684,94,244,200,"<h2>Декабрь</h2><p>До зарплаты 9 дней</p>"+btn("Задать лимит"),"soft")
        add(268,310,660,294,"<h2>Расходы по дням</h2><p>Последние две недели</p>"+chart([38,72,48,33,90,75,28,67,45,36,49,83,60,78]))
    elif family == "mobile":
        title, ink, wash = "Мобильная связь", "#674399", "#efe7fa"
        add(36,100,380,486,"<h1>Интернет</h1><p>Доступно до 1 января</p>"+ring("24 ГБ")+lines("Раздача интернета", "Подключённые устройства"),"soft")
        add(436,100,488,294,"<h2>Баланс номера</h2>"+slot(68,58)+'<div style="margin-top:150px">'+btn("Пополнить счёт")+'</div>',"dark")
        add(436,410,234,176,"<h1>430 мин</h1><p>Звонки по России</p>")
        add(686,410,238,176,"<h1>100 СМС</h1><p>Все операторы</p>")
    elif family == "cargo":
        title, ink, wash = "Межгород", "#984021", "#ffeadc"
        add(30,94,900,104,"<h1>Казань　 →　 Самара</h1><p>Автодоставка от двери до двери</p>","dark")
        add(30,216,452,388,"<h2>Маршрут · 358 км</h2>"+route+"<p>Заберём завтра с 9 до 12 часов</p>")
        add(500,216,430,168,"<h2>Параметры груза</h2>"+lines("Две коробки　 ·　 14 кг", "Стандартная упаковка"))
        add(500,400,430,204,"<h2>Стоимость перевозки</h2>"+slot(39,58),"soft")
    elif family == "utilities":
        title, ink, wash = "Дом и начисления", "#225ca5", "#e2effd"
        for j,(label,value) in enumerate([("Электричество","126 кВт·ч"),("Холодная вода","6 м³"),("Горячая вода","4 м³")]):
            add(32+304*j,102,288,148,f"<p>{label}</p><h1>{value}</h1><p>Показания приняты</p>","soft")
        add(32,270,896,122,"<h2>Квартира 48　 ·　 Нижний Новгород</h2><p>Начисления за ноябрь готовы к оплате</p>")
        add(32,412,896,180,'<h2 style="position:absolute;left:36px;top:76px">К оплате</h2><div style="position:absolute;right:36px;top:66px">'+btn("Оплатить")+'</div>'+slot(240,26),"dark")
    elif family == "clinic":
        title, ink, wash = "Запись к врачу", "#006c68", "#d8f3ec"
        add(32,96,424,316,"<h1>Офтальмолог</h1><p>Первичный приём · 45 минут</p>"+lines("Клиника на Садовой","Кабинет 305","Очная консультация"),"soft")
        add(32,428,424,186,"<h2>Стоимость приёма</h2>"+slot(36,52))
        add(474,96,454,518,"<h2>Декабрь · Выберите дату</h2>"+grid(range(1,32))+"<p>Свободное время</p>"+btn("09:30　 12:00　 17:30"))
    elif family == "garage":
        title, ink, wash = "Мой автосервис", "#334369", "#e3eaf9"
        add(32,102,896,202,"<div style=\"width:380px\"><p>Плановое обслуживание</p><h1>Замена масла</h1><p>Работа и материалы</p></div>"+slot(508,37),"dark")
        add(32,324,530,278,"<h2>Подготовка автомобиля</h2>"+lines("01　Подтвердите пробег","02　Выберите мастерскую","03　Согласуйте время"))
        add(580,324,348,278,"<h2>Ресурс масла</h2>"+ring("67 %"),"soft")
    elif family == "office":
        title, ink, wash = "Рабочие пространства", "#464487", "#ebebff"
        add(30,94,900,104,"<h1>Переговорная на набережной</h1><p>Санкт-Петербург　 ·　 Этаж 4</p>")
        add(30,215,394,210,"<h2>Аренда за день</h2>"+slot(21,62),"dark")
        add(30,441,394,160,"<h2>На 8 человек</h2><p>Экран, доска и видеосвязь</p>"+btn("Выбрать дату"))
        add(440,215,490,386,"<h2>Схема этажа</h2>"+grid([f"А{i}" for i in range(1,36)])+"<p>Цветом выделены доступные залы</p>")
    elif family == "ski":
        title, ink, wash = "Горный курорт", "#185581", "#ddf2ff"
        add(24,92,912,270,"<h1>Северный склон</h1><p>Открыто 12 трасс</p>"+lines("−8 °C　 ·　 Слабый ветер","Видимость 2 км"),"poster dark")
        add(24,380,486,226,"<h2>Дневной абонемент</h2><p>Все подъёмники с 09:00 до 17:00</p>"+slot(67,89),"soft")
        add(526,380,410,226,"<h2>Условия катания</h2>"+lines("Глубина снега　 62 см","Подъёмники　 5 из 6","Трассы для начинающих　 4"))
    elif family == "insurance":
        title, ink, wash = "Страхование жилья", "#6e423d", "#fae5dc"
        add(32,96,330,514,"<h1>Защита квартиры</h1><p>Шаг 3 из 4</p>"+lines("Объект страхования","Основные риски","Стоимость полиса","Подтверждение"),"dark")
        add(380,96,548,514,"<h2>Страховой взнос за год</h2>"+slot(98,58)+'<div style="margin-top:150px">'+lines("Включено возмещение ущерба соседям","Срок страхования　 12 месяцев","Электронный полис")+'</div><br>'+btn("Продолжить"))
    elif family == "studio":
        title, ink, wash = "Школа мастерства", "#8d374e", "#f7e0e6"
        add(34,98,416,502,"<h1>Керамика<br>для начинающих</h1><p>Мастерская на Арбате</p>","poster dark")
        add(468,98,456,110,"<h2>Занятие в субботу</h2><p>Начало в 11:00 · 3 часа</p>")
        add(468,224,456,212,"<h2>За одного участника</h2>"+slot(52,68),"soft")
        add(468,452,456,148,"<p>Включены материалы и обжиг</p>"+btn("Записаться в группу"))
    elif family == "rewards":
        title, ink, wash = "Программа лояльности", "#206353", "#dbf0e2"
        add(32,96,896,122,"<h1>Мои накопления</h1><p>Уровень «Постоянный гость»</p>")
        add(32,234,520,368,"<h2>Покупки за полгода</h2>"+chart([30,49,61,73,55,96])+"<br><p>Июль　 Август　 Сентябрь　 Октябрь　 Ноябрь　 Декабрь</p>"+btn("История начислений"))
        add(568,234,360,368,"<h2>Доступно для скидки</h2>"+slot(4,110)+'<p style="margin-top:220px">Срок действия до 31 марта</p>',"dark")
    elif family == "taxi":
        title, ink, wash = "Поездки по городу", "#344452", "#fcf0bd"
        add(32,92,388,512,"<h2>Поездка в аэропорт</h2>"+lines("Откуда　 ·　 Университет","Куда　 ·　 Терминал 1","Время подачи　 ·　 08:15")+"<br><h2>Стоимость поездки</h2>"+slot(18,272)+'<div style="margin-top:141px">'+btn("Заказать машину")+'</div>')
        add(436,92,492,360,"<h2>Новосибирск</h2>"+route+"<p>В пути около 45 минут</p>","soft")
        add(436,468,492,136,"<h2>Дополнительные услуги</h2><p>Место для багажа　 ·　 Встреча у подъезда</p>")
    else:
        raise ValueError(family)
    return (f'<!doctype html><html lang="ru"><meta charset="utf-8"><style>{CSS}</style>'
            f'<body style="--ink:{ink};--wash:{wash}"><header><b>{title}</b>'
            f'Помощь　　 Настройки<span>Личный кабинет</span></header>{"".join(cards)}</body></html>')


MEASURE = """([price, dx, dy, size, scale]) => {
 const p = document.getElementById("price");
 p.textContent = price;
 p.style.fontSize = size+"px";
 p.style.width = "max-content";
 p.style.transform = "translate("+dx+"px,"+dy+"px)";
 const range = document.createRange();
 range.selectNodeContents(p);
 p.style.width = (range.getBoundingClientRect().width * scale)+"px";
 const box = o => [o.x,o.y,o.width,o.height];
 const nodes = [...document.querySelectorAll("body *")].filter(n => n !== p);
 const all = nodes.map(n => box(n.getBoundingClientRect()));
 const neighbors = all.filter((_,i)=>!nodes[i].contains(p));
 return {bbox:box(p.getBoundingClientRect()),text:box(range.getBoundingClientRect()),
   lines:range.getClientRects().length,slot:box(p.parentElement.getBoundingClientRect()),
   panel:box(p.closest("section").getBoundingClientRect()), neighbors, all,
   size:[document.documentElement.scrollWidth,document.documentElement.scrollHeight]};
}"""


def require(ok, message):
    if not ok:
        raise ValueError(message)


def contains(outer, inner):
    x, y, w, h = outer
    a, b, c, d = inner
    return x <= a and y <= b and a+c <= x+w and b+d <= y+h


def check_geometry(m, base, tx, ty, scale):
    x, y, w, h = m["bbox"]
    require(m["lines"] == 1 and m["size"] == [WIDTH, HEIGHT], "wrap or viewport")
    require(contains([0, 0, WIDTH, HEIGHT], m["panel"]) and contains(m["panel"], m["slot"])
            and contains(m["slot"], m["bbox"]) and contains(m["bbox"], m["text"]), "clipping")
    require(abs(w - scale*m["text"][2]) < .02, "padding mismatch")
    for a, b, c, d in m["neighbors"]:
        require(x+w <= a or y+h <= b or a+c <= x or b+d <= y, f"neighbor overlap {x,y,w,h} vs {a,b,c,d}")
    require(m["all"] == base["all"], "neighbor moved")
    for field in ("bbox", "text"):
        a, b, c, d = base[field]
        require(m[field] == [a+tx, b+ty, c, d], "unexpected geometry")


def check_pixels(frames, geom):
    import math
    from PIL import ImageChops
    for a, b in itertools.combinations(KINDS, 2):
        diff = ImageChops.difference(frames[a], frames[b])
        require(diff.getbbox(), "duplicate pixels")
        for key in (a, b):
            x, y, w, h = geom[key]["bbox"]
            diff.paste((0, 0, 0), (math.floor(x), math.floor(y), math.ceil(x+w), math.ceil(y+h)))
        require(not diff.getbbox(), f"pixels outside target {a} {b} {diff.getbbox()} {geom[a]['bbox']}")


def capture(page, row, folder):
    from PIL import Image
    geom, images, hashes = {}, {}, {}
    for kind in KINDS:
        move = kind in ("shift", "both")
        dx, dy = (row["dx"], row["dy"]) if move else (0, 0)
        price = row["price_after"] if kind in ("edit", "both") else row["price_before"]
        scale = SCALE[row["padding"]]
        m = geom[kind] = page.evaluate(MEASURE, [price, dx, dy, row["font_px"], scale])
        check_geometry(m, geom["base"], dx, dy, scale)
        page.evaluate("() => new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r(0))))")
        raw = page.screenshot(type="png")
        with Image.open(io.BytesIO(raw)) as im:
            require(im.format == "PNG" and im.size == (WIDTH, HEIGHT), "image size")
            images[kind] = im.convert("RGB")
        dest = folder / f"{row['id']}_{kind}.png"
        dest.write_bytes(raw)
        hashes[kind] = hashlib.sha256(raw).hexdigest()
    check_pixels(images, geom)
    return dict(row, bbox=geom["shift"]["bbox"], text_bbox=geom["shift"]["text"],
                before_bbox=geom["base"]["bbox"], before_text_bbox=geom["base"]["text"],
                sha256=hashes)


def worker(args):
    from playwright.sync_api import sync_playwright
    rows, folder = args
    with sync_playwright() as pw:
        opts = {} if Path(pw.chromium.executable_path).exists() else {"channel": "chrome"}
        browser = pw.chromium.launch(headless=True, args=["--disable-background-networking",
                                     "--disable-sync"], **opts)
        context = browser.new_context(viewport={"width": WIDTH, "height": HEIGHT},
                                      device_scale_factor=1, locale="ru-RU", offline=True,
                                      service_workers="block")
        context.route("**/*", lambda route: route.abort())
        page = context.new_page()
        requests = []
        page.on("request", lambda req: requests.append(req.url))
        results = []
        for family, group in itertools.groupby(rows, key=lambda row: row["family"]):
            page.set_content(render_html(family))
            page.evaluate("() => new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r(0))))")
            for row in group:
                try:
                    results.append(capture(page, row, folder))
                except Exception as exc:
                    raise RuntimeError(f"{row['id']}: {exc}") from exc
        require(not requests, "unexpected network request")
        browser.close()
        return results


def generate(out, smoke=False):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = design()
    if smoke:
        rows = [next(r for r in rows if r["family"] == f and r["font_px"] == 29)
                for f in FAMILIES]
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".price-") as tmp:
        folder = Path(tmp) / "data"
        folder.mkdir()
        if smoke:
            results = worker((rows, folder))
        else:
            with ProcessPoolExecutor(max_workers=3) as pool:
                chunks = [(rows[i:i+96], folder) for i in range(0, len(rows), 96)]
                results = list(itertools.chain.from_iterable(pool.map(worker, chunks)))
        seen = set()
        for row in results:
            for kind, digest in row["sha256"].items():
                path = folder / f"{row['id']}_{kind}.png"
                require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, "hash mismatch")
                require(digest not in seen, "duplicate screenshot")
                seen.add(digest)
        require(len(seen) == 4*len(rows), "wrong number of frames")
        (folder / "manifest.json").write_text(json.dumps(results, ensure_ascii=False, indent=2)
                                               +"\n", encoding="utf-8")
        folder.rename(out)
    print(f"Verified {len(results)} pages and {len(seen)} PNGs in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="One page per layout in a separate directory")
    args = parser.parse_args()
    generate(args.out, args.smoke)

