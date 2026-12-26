"""Сводная картинка: 4 случая (0+0, 1+0, 0+1, 1+1) из рендеров r_case_*.png + общий вид.
python compose_preview.py -> preview.png"""
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = r"C:\Windows\Fonts\arialbd.ttf"
CROP = (110, 40, 750, 920)
CASES = (("00", "ничего не льём", "табло пустое = 0"),
         ("10", "льём в A", "S = 1  →  «1»"),
         ("01", "льём в B", "S = 1  →  «1»"),
         ("11", "льём в A и в B", "C = 1  →  «2»"))

tiles = []
f_big = ImageFont.truetype(FONT, 34)
f_small = ImageFont.truetype(FONT, 28)
for key, what, result in CASES:
    im = Image.open(os.path.join(HERE, f"r_case_{key}.png")).convert("RGB").crop(CROP)
    tile = Image.new("RGB", (im.width, im.height + 100), "white")
    tile.paste(im, (0, 100))
    d = ImageDraw.Draw(tile)
    d.text((im.width / 2, 30), f"A={key[0]}  B={key[1]}:  {what}", font=f_big, fill=(30, 30, 30), anchor="mm")
    d.text((im.width / 2, 74), result, font=f_small, fill=(20, 90, 200), anchor="mm")
    tiles.append(tile)
tw, th = tiles[0].size
whole = Image.open(os.path.join(HERE, "r_whole.png")).convert("RGB").crop(CROP)
whole = whole.resize((int(whole.width * 2 * th / whole.height), 2 * th))
sheet = Image.new("RGB", (2 * tw + whole.width + 20, 2 * th + 70), "white")
d = ImageDraw.Draw(sheet)
d.text((sheet.width / 2, 34), "Водяной сумматор 1 бит + 1 бит: струи сталкиваются -> перенос C, пролетают -> сумма S; "
       "табло показывает A+B цифрой", font=ImageFont.truetype(FONT, 30), fill=(0, 0, 0), anchor="mm")
sheet.paste(whole, (0, 70))
for i, t in enumerate(tiles):
    sheet.paste(t, (whole.width + 20 + (i % 2) * tw, 70 + (i // 2) * th))
sheet = sheet.resize((sheet.width * 2 // 3, sheet.height * 2 // 3), Image.LANCZOS)
out = os.path.join(HERE, "preview.png")
sheet.save(out)
print(out, sheet.size)
