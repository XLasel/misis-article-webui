"""Reproducible, generated Cyrillic text crops with glyph-local supervision."""
from functools import lru_cache
import random

import cv2
import numpy as np
from PIL import Image, ImageFont, ImageDraw

H, W = 64, 96
FONTS = ['Arial', 'Arial Bold', 'Tahoma', 'Tahoma Bold', 'Arial Narrow',
         'Arial Black', 'Trebuchet MS', 'Trebuchet MS Bold', 'Times New Roman',
         'Times New Roman Bold', 'Verdana', 'Verdana Bold', 'Georgia', 'Courier New']
# Different faces for the synthetic validation set.
HOLDOUT = ['Arial Narrow Bold', 'Georgia Bold', 'Courier New Bold']
VOCAB = ('Войти Открыть Подробнее Стоимость Регионы Доставка Транспорт Магазин '
         'Поиск Меню Отзывы Продукция Обратная связь Самовывоз Телефон Личный кабинет '
         'Фестиваль Описание Москва Сотрудничество Культура Обучение Услуги Часы работы '
         'Документы Оформление Бесплатно Информация Пользователь Компания Вопросы '
         'Время Записаться Запись Проект Главная Контакты Фото Товары Мой раздел '
         'Сведения Центр Корзина Для вас Главная Новинки Вакансии Партнёры Наши '
         'Связаться Новости Встречи Библиотека Красный участок Образование Цена '
         'Просмотр Предприятие Для гостей Каталог Личный профиль Заполнить заявку '
         'Политика сайта Расписание Правила Согласие Договор Адрес Билеты').split()
XY = np.mgrid[0:H,0:W]


def bank(folder, seed, validation):
    r = random.Random(seed)
    chars = '0123456789'
    fonts = HOLDOUT if validation else FONTS

    @lru_cache(maxsize=384)
    def face(name, size):
        return ImageFont.truetype(str(folder/(name+'.ttf')), size)

    words = []
    for _ in range(768 if validation else 4096):
        label = ' '.join(r.choices(VOCAB, k=r.choice([1, 1, 1, 2, 3])))
        if r.random() < .28:
            label = label.upper()
        if r.random() < .23:
            a = ''.join(r.choices(chars, k=r.randint(3,12)))
            label = r.choice([a, a+' руб.', '+7 ('+a[:3]+') '+a[3:], a+' ₽'])
        scale = r.choice([1, 1, 2, 3])
        size = r.randint(11, r.choice([17, 19, 23, 28, 36, 43]))
        font = face(r.choice(fonts), scale*size)
        x,y,u,v = font.getbbox(label)
        img = Image.new('L', (u-x+2, v-y+2))
        ImageDraw.Draw(img).text((1-x,1-y), label, font=font, fill=255)
        glyph = np.asarray(img)
        if scale>1:
            glyph = cv2.resize(glyph, None, fx=1/scale, fy=1/scale, interpolation=cv2.INTER_AREA)
        x,y,w,h = cv2.boundingRect(glyph)
        if w>=18 and 6<=h<=42:
            words.append(glyph[y:y+h, x:x+w].copy())
    return words


def stamp(glyph, x, y):
    mask = np.zeros((H,W), np.uint8)
    l,t = max(0,x), max(0,y)
    u,v = min(W,x+glyph.shape[1]), min(H,y+glyph.shape[0])
    if u>l and v>t:
        mask[t:v,l:u] = glyph[t-y:v-y,l-x:u-x]
    return mask


def ink(r, dark):
    c = r.randint(0,110) if dark else r.randint(158,255)
    if r.random() < .63:
        return (c,)*3
    accent = [c]*3
    accent[r.randrange(3)] = r.randrange(256)
    return tuple(accent)


def paint(bg, mask, tone):
    x,y,w,h = cv2.boundingRect(mask)
    if not w:
        return
    patch = bg[y:y+h,x:x+w]
    alpha = mask[y:y+h,x:x+w,None].astype('float32') / 255.
    patch[:] = patch + (np.array(tone, np.float32)-patch) * alpha


def scene(r, words, index):
    # Positive boundary clips, intersecting text, and hard negatives.
    mode = index % 8
    clip = mode in (0,1,2)
    collision = mode in (3,4)
    view = mode in (0,1,5)
    right = r.random()<.75
    x = r.randint(34, W-19) if right else r.randint(19, W-34)
    if not right and x>50:
        x -= 12
    a = r.choice(words)
    y = r.randint(5,H-5-a.shape[0])
    dark = r.random()<.74
    base = r.randint(195,255) if dark else r.randint(0,60)
    bg = np.full((H,W,3), base, np.uint8)
    if r.random()<.43:
        # Smooth colour gradients, including low contrast and inverted UIs.
        tint = np.array(ink(r,not dark),np.float32)
        d = XY[r.randrange(2)] / W
        bg[:] = np.clip(base + d[...,None]*(tint-base),0,255)
    for _ in range(r.randint(0,2)):
        horizontal = r.random()<.5
        col = ink(r,r.random()<.4)
        width = r.choice([1,1,2,4,10])
        at = r.randint(0,H if horizontal else W)
        if horizontal:
            bg[at:at+width] = col
        else:
            bg[:,at:at+width] = col
    edge = W if right else 0
    label = np.zeros((H,W,2),np.uint8)
    top,bottom = y,y+a.shape[0]
    fg = ink(r,dark)
    if clip:
        if not right:
            a = np.ascontiguousarray(a[:,::-1])
        choices = np.flatnonzero((a[:,:-1]>85).any(axis=0) & (a[:,1:]>85).any(axis=0))
        choices = choices[(choices>=12) & (choices<a.shape[1]-2)]
        if len(choices):
            cut = int(r.choice(choices))+1
        else:
            cut = a.shape[1]//2
        a = a[:,:cut]
        if not right:
            a = np.ascontiguousarray(a[:,::-1])
        mask = stamp(a, x-a.shape[1] if right else x,y)
        # Kernel centred on the remaining stroke, not on all visible letters.
        xc = x-2 if right else x+2
        label[y:y+a.shape[0],xc-4:xc+4,0] = 255
        if not view and r.random()<.45:
            bg[:,x:x+2] = ink(r,r.random()<.55)
        paint(bg,mask,fg)
    elif collision or mode==6:
        b = r.choice(words)
        by = min(H-b.shape[0]-1,max(0,int(y+(a.shape[0]-b.shape[0])/2+r.uniform(-.6,.6)*min(a.shape[0],b.shape[0]))))
        overlap = r.randint(5,min(38,a.shape[1]-5,b.shape[1]-5)) if collision else -r.randint(1,13)
        m1 = stamp(a,x+overlap//2-a.shape[1],y)
        m2 = stamp(b,x+overlap//2-overlap,by)
        paint(bg,m1,fg)
        if collision and r.random()<.22:
            xx = max(0,x+overlap//2-overlap-3)
            bg[max(0,by-3):by+b.shape[0]+3,xx:] = ink(r,dark)
            txt = ink(r,not dark)
        else:
            txt = fg if r.random()<.35 else ink(r,dark)
        paint(bg,m2,txt)
        if collision:
            both = cv2.min(cv2.dilate(m1,np.ones((7,7),np.uint8)),
                           cv2.dilate(m2,np.ones((7,7),np.uint8)))
            label[:,:,1] = (both>64)*255
        top = min(y,by)
        bottom = max(bottom,by+b.shape[0])
    else:
        margin = r.choice([0,1,2,3,5,8,15])
        start = (x-margin-a.shape[1] if right else x+margin) if view else r.randrange(-a.shape[1]//2,W-16)
        paint(bg,stamp(a,start,y),fg)
    if view:
        edge = x
    # Extra lines cannot overlap the positive target.
    for sign in (-1,1):
        if r.random() < .68:
            b = r.choice(words)
            row = top-b.shape[0]-r.randint(1,8) if sign<0 else bottom+r.randint(1,8)
            start = r.randint(-b.shape[1]//2,W//2)
            if view:
                start = edge-r.randint(2,18)-b.shape[1] if right else edge+r.randint(2,18)
            paint(bg,stamp(b,start,row),r.choice([fg,ink(r,dark)]))
    if r.random()<.16:
        bg = cv2.GaussianBlur(bg,(3,3),r.uniform(.35,.8))
    rgba = cv2.cvtColor(bg,cv2.COLOR_RGB2RGBA)
    if view:
        if right: rgba[:,x:] = 0
        else: rgba[:,:x] = 0
    target = label.reshape(H//4,4,W//4,4,2).max(axis=(1,3))
    return rgba,target


def generate(folder, n, seed, validation):
    glyphs = bank(folder,seed,validation)
    r = random.Random(seed+1)
    x = np.empty((n,H,W,4),np.uint8)
    y = np.empty((n,H//4,W//4,2),np.uint8)
    for i in range(n):
        x[i],y[i] = scene(r,glyphs,i)
    return x,y
