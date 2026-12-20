"""Синтетические страницы и контроль изменений цены и её положения."""
from __future__ import annotations

import hashlib
import io

import numpy as np
from PIL import Image

SIZE = {"width": 1200, "height": 840}
SHIFTS = [(16, 0), (-30, 0), (0, 16), (0, -30)]
KINDS = ("base", "edit", "shift", "both")
PALETTE = [
    ("#235e57", "#d9ebe4", "#f0f5f2"),
    ("#49448c", "#e7e4f8", "#f3f3fa"),
    ("#974831", "#fae7da", "#faf5f1"),
    ("#295984", "#deedf9", "#f2f6fa"),
]
EXAMPLES = {
    "shop": [
        ("Хлопковый плед", "Домашний текстиль", "Шалфей", "3 490", "3 790"),
        ("Льняная скатерть", "Для кухни", "Лаванда", "2 680", "2 960"),
        ("Покрывало", "Для спальни", "Терракота", "6 450", "6 950"),
        ("Комплект полотенец", "Для ванной", "Небесный", "1 890", "1 590"),
    ],
    "plans": [
        ("Облачный диск", "Семейный", "До 6 пользователей", "1 290", "1 390"),
        ("Онлайн-занятия", "С наставником", "Две встречи в неделю", "4 720", "4 980"),
        ("Аренда офиса", "Свободный стол", "Пять дней в неделю", "8 490", "8 190"),
        ("Доставка продуктов", "Приоритетный", "До 30 доставок в месяц", "2 590", "2 790"),
    ],
    "ticket": [
        ("Поезд до Казани", "Москва → Казань", "Купе · Место 24", "5 620", "5 920"),
        ("Посещение музея", "Основная экспозиция", "Два взрослых", "1 480", "1 780"),
        ("Экскурсия по городу", "Исторический центр", "Группа до 8 человек", "3 290", "3 690"),
        ("Концерт", "Большой зал", "Партер · Ряд 6 · Место 8", "4 160", "4 810"),
    ],
}

CSS = """
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:#1f3038;font:18px/1.35 Arial,sans-serif}
header,nav,section,.line,.row,.tag{display:flex;align-items:center;justify-content:space-between}
header{height:82px;padding:0 74px;background:#fff;border-bottom:1px solid #dfe4e5}
header b{font-size:23px;color:var(--a)}
nav{gap:38px;font-size:16px}
main{width:1020px;margin:48px auto}
h1,h2,p{margin:0}
h1{font-size:36px;letter-spacing:-.7px}
h2{font-size:23px}
p,small,.muted{color:#5d6e78}
small{font-size:15px}
p{margin-top:8px}
.box{background:#fff;border:1px solid #dbe3e4;border-radius:20px;overflow:hidden}
.button{background:var(--a);color:white;display:inline-block;font-weight:bold;padding:14px 28px;border-radius:10px;font-size:17px;text-align:center}
.slot{position:relative;width:266px;height:120px;flex-shrink:0}
#price{position:absolute;left:48px;top:40px;width:170px;height:40px;line-height:40px;font:bold 29px/40px Menlo,monospace;font-variant-numeric:tabular-nums;white-space:nowrap;color:#162831;transform:translate(0px,0px)}
.shop{margin-top:24px;padding:32px;gap:46px}
.fabric{background:var(--pale);width:440px;height:438px;position:relative;display:grid;place-items:center;border-radius:14px;overflow:hidden}
.fabric div{width:252px;height:302px;border-radius:7px;box-shadow:0 12px 25px #0f233e29;background:repeating-linear-gradient(var(--angle),var(--a) 0px 15px,#ffffff54 15px 19px,var(--a) 19px 25px),var(--a);transform:rotate(-8deg)}
.description{flex:1}
.tag{width:max-content;background:var(--pale);color:var(--a);padding:7px 12px;border-radius:12px;font-size:15px;margin-bottom:16px}
.swatch{margin-top:18px;padding-bottom:19px;border-bottom:1px solid #e4e6e9}
.plans{margin-top:28px}
.row{display:grid;grid-template-columns:235px 1fr 266px 148px;padding:0 26px;min-height:120px;border-bottom:1px solid #e4e8eb}
.row.head{min-height:60px;background:#f8fafb;font-size:16px;color:#51616d}
.row.selected{background:var(--pale)}
.row .plain{padding-left:48px}
.row:last-child{border-bottom:none}
.ticket{width:710px;margin:35px auto;padding:32px 42px}
.ticket .line{min-height:48px}
.ticket h1{font-size:31px;margin:12px 0 15px}
.ticket .total{margin-top:16px;border-top:1px dashed #bdc9cd;border-bottom:1px dashed #bdc9cd}
.ticket .button{width:100%;margin-top:25px}
.foot{margin-top:20px;text-align:center}
"""

def markup(family, i, title, detail, note):
    accent, pale, bg = PALETTE[i]
    style = f"--a:{accent};--pale:{pale};--bg:{bg};--angle:{[45, 90, 135, 0][i]}deg"
    slot = '<div class="slot"><div id="price"></div></div>'
    if family == "shop":
        top, nav = "Товары для дома", ["Каталог", "Избранное", "Корзина"]
        page = f"""
        <small>Главная　/　Каталог　/　{detail}</small>
        <section class="shop box">
          <div class="fabric"><div></div></div>
          <div class="description">
            <div class="tag">В наличии</div>
            <h1>{title}</h1><p>{detail}</p>
            <div class="swatch">Цвет · {note}</div>
            {slot}
            <div class="button">Добавить в корзину</div>
            <p><small>Доставка по России · Самовывоз завтра</small></p>
          </div>
        </section>"""
    elif family == "plans":
        top, nav = "Тарифы и услуги", ["Возможности", "Поддержка", "Войти"]
        rows = [("Базовый", "Минимальный набор услуг", "790 ₽"),
                ("Расширенный", "Дополнительные опции", "9 490 ₽")]
        rows.insert([1, 0, 2, 1][i], (detail, note, None))
        body = ""
        for name, info, amount in rows:
            cls = "selected" if amount is None else ""
            price = slot if amount is None else f'<strong class="plain">{amount}</strong>'
            body += f'<div class="row {cls}"><b>{name}</b><small>{info}</small>{price}<div class="button">Выбрать</div></div>'
        page = f"""
        <h1>{title}</h1><p>Стоимость за месяц при оплате без подписки</p>
        <div class="box plans"><div class="row head"><span>Тариф</span><span>Условия</span><span class="plain">Стоимость</span><span>Подключение</span></div>{body}</div>
        <p><small>Тариф можно сменить в начале следующего месяца.</small></p>"""
    else:
        top, nav = "Бронирование", ["Мои заказы", "Помощь"]
        page = f"""
        <div class="box ticket">
          <div class="line"><small>Бронь № {84720+i}</small><div class="tag">Ожидает оплаты</div></div>
          <h1>{title}</h1>
          <div class="line"><small>Услуга</small><b>{detail}</b></div>
          <div class="line"><small>Билет</small><span>{note}</span></div>
          <div class="line"><small>Дата</small><span>{11+2*i} января</span></div>
          <div class="line total"><h2>К оплате</h2>{slot}</div>
          <div class="button">Перейти к оплате</div>
          <div class="foot"><small>Электронный билет появится в личном кабинете</small></div>
        </div>"""
    links = "".join(f"<span>{label}</span>" for label in nav)
    return f'<!doctype html><html lang="ru"><meta charset="utf-8"><style>{CSS}</style><body style="{style}"><header><b>{top}</b><nav>{links}</nav></header><main>{page}</main></body></html>'

MEASURE = """async ([price, dx, dy]) => {
 const p=document.getElementById('price');
 p.textContent=price;
 p.style.transform='translate('+dx+'px,'+dy+'px)';
 await document.fonts.ready;
 const r=document.createRange(); r.selectNodeContents(p);
 const box=o=>[o.x,o.y,o.width,o.height];
 const neighbors=Array.from(document.querySelectorAll('body *')).filter(n=>!n.contains(p));
 const rects=Array.from(r.getClientRects());
 return {bbox:box(p.getBoundingClientRect()),text:box(r.getBoundingClientRect()),
   lines:rects.length,slot:box(p.parentElement.getBoundingClientRect()),
   neighbors:neighbors.map(n=>box(n.getBoundingClientRect())),
   window:[innerWidth,innerHeight,document.documentElement.scrollWidth,document.documentElement.scrollHeight],
   all:Array.from(document.querySelectorAll('body *')).filter(n=>n!==p).map(n=>box(n.getBoundingClientRect()))};
}"""

def contains(outer, inner):
    x,y,w,h = outer
    a,b,c,d = inner
    return x <= a and y <= b and a+c <= x+w and b+d <= y+h

def separate(r,s):
    x,y,w,h=r
    a,b,c,d=s
    return x+w<=a or a+c<=x or y+h<=b or b+d<=y

def xy_shift(r,dx,dy):
    return [r[0]+dx,r[1]+dy,*r[2:]]

def pixels(buf, kind):
    with Image.open(io.BytesIO(buf)) as im:
        assert im.format == kind and im.size == (SIZE["width"],SIZE["height"])
        return np.asarray(im.convert("RGB"))

def check_changes(frames, boxes, pad):
    count = {}
    for a,b in (("base","edit"),("base","shift"),("edit","both"),("shift","both"),("base","both"),("edit","shift")):
        mask = np.any(frames[a]!=frames[b],axis=2)
        count[a+"_"+b]=int(mask.sum())
        assert count[a+"_"+b]>0
        for key in (a,b):
            x,y,w,h=boxes[key]["bbox"]
            mask[max(0,int(y)-pad):int(np.ceil(y+h))+pad,max(0,int(x)-pad):int(np.ceil(x+w))+pad]=False
        assert not mask.any(),(a,b,pad,'unexpected change')
    return count

def generate(page,family,i,example,folder):
    sid=f"{family}{i+1:02d}"
    title,detail,note,old,new=example
    dx,dy=SHIFTS[i]
    old+=" ₽"
    new+=" ₽"
    assert old!=new and len(old)==len(new)
    page.set_content(markup(family,i,title,detail,note))
    geom, png, jpg, hashes={},{},{},{}
    for kind in KINDS:
        move=kind in ("shift","both")
        price=new if kind in ("edit","both") else old
        tx,ty=(dx,dy) if move else (0,0)
        m=geom[kind]=page.evaluate(MEASURE,[price,tx,ty])
        assert m["lines"]==1 and m["window"]==[1200,840,1200,840], (sid,m["window"])
        assert contains(m["slot"],m["bbox"]) and contains(m["bbox"],m["text"]), (sid,m["bbox"],m["text"])
        assert contains([0,0,1200,840],m["slot"])
        assert all(separate(m["bbox"],n) for n in m["neighbors"]),sid
        assert m["all"]==geom["base"]["all"]
        for field in ("bbox","text"):
            assert m[field]==xy_shift(geom["base"][field],tx,ty),(sid,field,m[field],geom["base"][field])
        png[kind]=pixels(page.screenshot(type="png"),"PNG")
        buf=page.screenshot(type="jpeg",quality=94)
        jpg[kind]=pixels(buf,"JPEG")
        hashes[kind]=hashlib.sha256(buf).hexdigest()
        path=folder/f"{sid}_{kind}.jpg"
        path.write_bytes(buf)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[kind]
    exact=check_changes(png,geom,0)
    # Блоки сжатия JPEG могут затронуть пиксели рядом с целью.
    compressed=check_changes(jpg,geom,18)
    assert len(set(hashes.values()))==4
    return dict(id=sid,family=family,dx=dx,dy=dy,**SIZE,
                bbox=geom["shift"]["bbox"],text_bbox=geom["shift"]["text"],
                before_bbox=geom["base"]["bbox"],before_text_bbox=geom["base"]["text"],
                slot_bbox=geom["base"]["slot"],price_before=old,price_after=new,
                sha256=hashes,changed_pixels_png=exact,changed_pixels_jpeg=compressed)
