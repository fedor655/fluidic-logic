"""Водяной калькулятор: A + B, где A и B — цифры 0..3. Результат 0..6 наливается водой в цифру на табло.
Одна деталь, без сборки и без движущихся частей. PETG, без поддержек.

Как пользоваться: выбери стаканчик с цифрой слева (число A) и справа (число B), лей в оба сразу,
чтобы из носиков перелива чуть бежало. Ноль — тоже стаканчик. На табло наливается цифра суммы.

Как работает (подробно — physics_calc.py):
  у каждого стаканчика своё сопло Ø3, бьёт горизонтально к центру камеры; сопла A — стопкой слева,
  B — стопкой справа, все в одной вертикальной плоскости. Высоты подобраны так (A_i на -(3-i)·δ,
  B_j на -j·δ), что струи A_i и B_j встречаются ровно над щелью номер i+j — это точное следствие
  того, что у обеих струй одна горизонтальная скорость и одно ускорение g. Горизонтальные импульсы
  встречных струй равны, поэтому слитая вода падает вертикально — в «свою» щель. Промахнуться пары
  не могут: всё в одной плоскости с силой тяжести.
  Щель -> лоток -> приёмник: большая часть воды уходит через дно приёмника в сливной туннель, часть —
  по узкой канавке в цифру-углубление; цифра стоит лужей, пока течёт, и стекает через щёлку спереди.

python make_water_calculator.py -> «3D печать/в очереди/водяной калькулятор/water_calculator.stl»,
                                   prev_model.npz (превью), drawing.png (сечения)
"""
import math
import os
from functools import reduce

import manifold3d as mf
import numpy as np
import trimesh
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

import physics_calc as PC

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = r"C:\Users\semin\OneDrive\Рабочий стол\3D печать\в очереди\водяной калькулятор"
NAME = "water_calculator"
SEG = 64

N, H, D, P, L = PC.N, PC.H, PC.D, PC.P, PC.L
XA, XB = PC.XA, PC.XB
# ---------------- камера и сопла ----------------
T = 2.0                       # стенки
TS = 1.6                      # стенки щелей, стаканчиков, лотков
DI = 20.0                     # камера: полуглубина по Y (лист слившейся струи ~±13 мм)
DO = DI + T
Z0 = 70.0                     # верхние сопла (A3 и B0)
Z_WALL = Z0 + 18.0            # верх стенок камеры (сверху открыта — видно струи)
L_BORE = 15.0                 # канал сопла Ø3 (L/D = 5)
PL_W, PL_WALL = 5.0, 2.5      # подводящий канал: ширина, высота стенок (+ двускатный потолок)
SETTLE = 7.0                  # прямой участок подвода перед соплом
# ---------------- стаканчики: по 4 на сторону, сеткой 2x2 ----------------
RC, TC = 8.0, 1.6
CUP_DX, CUP_Y = 21.0, 10.5
X1 = XA - L_BORE - SETTLE     # внутренний столбец (слева; справа — зеркально)
X2 = X1 - CUP_DX              # внешний столбец
WATER_COL = 20.0              # столб воды в стаканчике до перелива
FREE = 10.0                   # стаканчик выше перелива
NW = 10.0                     # ширина перелива
DS = 28.0                     # боковые блоки: полуглубина по Y (полоска под цифры у стаканчиков)
SPO = DS - CUP_Y - RC - TC + 2.0   # носик перелива выходит за грань блока на 2 мм
XO = -X2 + RC + TC + 1.0
Z_BLK = Z0 + PL_WALL + 6.0    # верх боковых блоков
# ---------------- щели, лотки ----------------
Z_SB_BACK, Z_SB_FRONT = 28.5, 25.5     # дно щелей сзади (y=+DI) и у передней стенки (y=-DI)
Y_TR_END = -42.0                       # устья лотков (передняя грань зоны лотков)
Z_TR_END = 23.5                        # дно лотков в устье
Z_TZ = 33.0                            # верх зоны лотков
Z_END = Z0 - 31.0                      # дно краевых жёлобов камеры (брызги -> назад наружу)
# ---------------- табло ----------------
PD = 15.0                              # шаг цифр (цифры 18 мм почти касаются — следующий шаг: 16 и 16)
X_D = (N + 0.5) * PD + 1.0             # полуширина табло
Z_WT, WT_W, WT_WALL = 2.0, 9.0, 4.0    # сливной туннель под приёмниками
Z_GF = Z_WT + WT_WALL + WT_W / 2 + 2.5 # дно приёмников и цифр
Z_DISP = 22.0                          # верх табло
Y_R1, Y_R0 = Y_TR_END, Y_TR_END - 10.0 # приёмники (по Y)
R_DRAIN = 4.0                          # дыра в дне приёмника в сливной туннель
FEED_W = 2.5                           # канавка приёмник -> цифра
GLYPH_H = 18.0
Y_G_TOP = Y_R0 - 3.0
SLIT = 1.5                             # щёлка сброса цифры
Y_FRONT = Y_G_TOP - GLYPH_H - 4.0
ENGR = 0.7


def z_a(i):
    return Z0 + PC.h_a(i)


def z_b(j):
    return Z0 + PC.h_b(j)


def cups():
    """(сторона, цифра, x, y, z сопла). Ряд спереди: 0 1 ... 0 1, сзади: 2 3 ... 2 3 (слева направо)."""
    out = []
    for d in range(N + 1):
        y = -CUP_Y if d < 2 else CUP_Y
        out.append(("A", d, X2 if d % 2 == 0 else X1, y, z_a(d)))
        out.append(("B", d, -X1 if d % 2 == 0 else -X2, y, z_b(d)))
    return out


def union(xs):
    return reduce(lambda a, b: a + b, xs)


def cyl(r0, z0, z1, r1=None, seg=SEG, x=0.0, y=0.0):
    return mf.Manifold.cylinder(z1 - z0, r0, r0 if r1 is None else r1, seg).translate((x, y, z0))


def box(x0, x1, y0, y1, z0, z1):
    return mf.Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def prism_xz(pts, y0, y1):
    cs = mf.CrossSection([np.asarray(pts, float)], mf.FillRule.NonZero)
    return cs.extrude(y1 - y0).rotate((90, 0, 0)).translate((0, y1, 0))


def prism_yz(pts, x0, x1):
    cs = mf.CrossSection([np.asarray(pts, float)], mf.FillRule.NonZero)
    return cs.extrude(x1 - x0).rotate((90, 0, 90)).translate((x0, 0, 0))


def house(c, w, hw, zf):
    return [(c - w / 2, zf), (c + w / 2, zf), (c + w / 2, zf + hw), (c, zf + hw + w / 2), (c - w / 2, zf + hw)]


def hull(*ms):
    return union(ms).hull()


def glyph_polys(s, height):
    tp = TextPath((0, 0), s, size=10, prop=FontProperties(family="DejaVu Sans", weight="bold"))
    polys = [p[:-1] if np.allclose(p[0], p[-1]) else p for p in tp.to_polygons() if len(p) >= 3]
    pts = np.vstack(polys)
    k = height / np.ptp(pts[:, 1])
    c = (pts.min(0) + pts.max(0)) / 2
    return [(p - c) * k for p in polys]


def text_top(s, size, x, y, z):
    polys = [p + [x, y] for p in glyph_polys(s, size)]
    return mf.CrossSection(polys, mf.FillRule.EvenOdd).extrude(ENGR + 1).translate((0, 0, z - ENGR))


def text_front(s, size, x, z, y_face):
    polys = [p + [x, z] for p in glyph_polys(s, size)]
    m = mf.CrossSection(polys, mf.FillRule.EvenOdd).extrude(ENGR + 1).rotate((90, 0, 0))
    return m.translate((0, y_face + ENGR, 0))


def digit_cells():
    """Цифры табло: (k, x центра, многоугольники цифры, верхняя точка, нижняя точка)."""
    cells = []
    for k in range(2 * N + 1):
        x = (k - N) * PD
        polys = [p + [x, Y_G_TOP - GLYPH_H / 2] for p in glyph_polys(str(k), GLYPH_H)]
        pts = np.vstack(polys)
        top = pts[np.argmax(pts[:, 1])]
        bot = pts[np.argmin(pts[:, 1])]
        cells.append((k, x, polys, top, bot))
    return cells


def build():
    # ---------- массивы ----------
    body = box(-XO, XA + 0.5, -DS, DS, 0, Z_BLK) + box(XB - 0.5, XO, -DS, DS, 0, Z_BLK)   # боковые блоки
    body += box(XA - T, XB + T, -DO, DO, 0, Z_WALL)                            # камера со стенками (и бортики выше блоков)
    body += box(-X_D - 0.5, X_D + 0.5, Y_TR_END, -DO + 1, 0, Z_TZ)            # зона лотков
    body += box(-X_D, X_D, Y_FRONT, Y_TR_END + 1, 0, Z_DISP)                   # табло

    # стаканчики и носики перелива (вперёд у передних, назад у задних)
    for side, d, x, y, zn in cups():
        z_ov = zn + H
        z_rim = z_ov + FREE
        body += cyl(RC + TC, Z_BLK - 1, z_rim, x=x, y=y)
        sy = -1 if y < 0 else 1
        y_in, y_tip = y + sy * (RC - 1.0), y + sy * (RC + TC + SPO)
        z_sp = z_ov - 2.0
        lo, hi = min(y_in, y_tip), max(y_in, y_tip)
        sp = box(x - NW / 2 - TC, x + NW / 2 + TC, lo, hi, z_sp, z_ov + 4.0)
        depth = abs(y_tip - y_in)
        y_w = y_tip - sy * 0.05                                                 # чуть внутри лотка: без общих граней
        sp += prism_yz([(y_in, z_sp + 1), (y_w, z_sp + 1), (y_w, z_sp + 0.05), (y_in, z_sp - depth)],
                       x - NW / 2 - TC + 0.05, x + NW / 2 + TC - 0.05)         # подпорка 45°
        body += sp

    # ---------- камера ----------
    z_top_max = max(Z0 + z for _, z in PC.wall_tops())
    body -= box(XA, XB, -DI, DI, z_top_max, Z_WALL + 5)                         # открытая сверху камера
    body -= box(XA + 0.01, XB - 0.01, -DI, DI, Z_BLK - 0.01, Z_WALL + 5)       # (бортики по краям остаются)
    # щели результата 0..2N: дно с уклоном вперёд, под передней стенкой — тоннели «домиком»
    w_in = P - TS
    for k in range(2 * N + 1):
        xs = PC.x_slot(k)
        sl = hull(box(xs - w_in / 2, xs + w_in / 2, DI - 0.01, DI, Z_SB_BACK, z_top_max + 1),
                  box(xs - w_in / 2, xs + w_in / 2, -DI, -DI + 0.01, Z_SB_FRONT, z_top_max + 1))
        tun = prism_xz(house(xs, w_in, 3.0, Z_SB_FRONT - 0.3), -DO - 0.6, -DI + 0.5)
        # лоток: от выхода из-под стенки к приёмнику своей цифры (веером с шагом PD)
        xd = (k - N) * PD

        def slab(xc, y, zf):
            return box(xc - w_in / 2, xc + w_in / 2, y - 0.005, y + 0.005, zf, Z_TZ + 1)
        tr = hull(slab(xs, -DO - 0.5, Z_SB_FRONT - 0.4), slab(xd, Y_TR_END - 0.5, Z_TR_END))
        body -= sl + tun + tr
    # гребни стенок между щелями — «крышей» (острый конёк на расчётной высоте)
    for xw, zt in PC.wall_tops():
        zt += Z0
        body -= prism_xz([(xw - TS / 2 - 0.02, zt - TS / 2), (xw, zt), (xw + TS / 2 + 0.02, zt - TS / 2),
                          (xw + TS / 2 + 0.02, z_top_max + 1), (xw - TS / 2 - 0.02, z_top_max + 1)], -DI, DI)
    # краевые жёлобы у сопел: брызги и «одинокие» струи -> назад наружу
    x_wall = PC.x_slot(2 * N) + P / 2 + TS / 2
    for sx in (-1, 1):
        g0, g1 = sorted((sx * x_wall, sx * XB))
        body -= hull(box(g0, g1, -DI, -DI + 0.01, Z_END + 2, z_top_max + 1),
                     box(g0, g1, DI - 0.01, DI, Z_END, z_top_max + 1))
        body -= prism_xz(house((g0 + g1) / 2, g1 - g0, 2.0, Z_END), DI - 0.5, DO + 1)   # выход назад «домиком»

    # ---------- сопла и подводы ----------
    for side, d, x, y, zn in cups():
        sx = -1 if side == "A" else 1                                           # A слева, B справа
        x_face = XA if side == "A" else XB
        x_bore0 = x_face + sx * L_BORE                                          # внешний конец канала сопла
        zf = zn - 2.0                                                           # пол подвода
        z_ov = zn + H
        z_cb = z_ov - WATER_COL
        ch = []
        ch.append(prism_xz(house(x, PL_W, PL_WALL, zf), min(y, 0) - PL_W / 2, max(y, 0) + PL_W / 2))   # вдоль Y
        x0, x1 = sorted((x + sx * PL_W / 2, x_bore0))
        ch.append(prism_yz(house(0, PL_W, PL_WALL, zf), x0, x1))               # вдоль X к соплу
        ch.append(cyl(2.0, zf + 1, z_cb + 0.5, x=x, y=y, seg=32))               # вертикальный подвод
        # сопло Ø3 горизонтально к центру камеры (на 1 мм в камеру — чистый срез)
        noz = cyl(D / 2, 0, L_BORE + 1.0, seg=40).rotate((0, 90, 0))           # вдоль +X от 0
        if sx > 0:
            noz = noz.mirror((1, 0, 0))                                         # вдоль -X
        ch.append(noz.translate((x_bore0, 0, zn)))
        # плавное сужение подвода 5 мм в канал Ø3 на длине 2 мм
        s0, s1 = sorted((x_bore0, x_bore0 + sx * 0.2))
        disk = cyl(D / 2, 0, 0.2, seg=40).rotate((0, 90, 0)).translate((x_bore0 - sx * 2.0 - (0.2 if sx > 0 else 0), 0, zn))
        ch.append(hull(prism_yz(house(0, PL_W, PL_WALL, zf), s0, s1), disk))
        # стаканчик: воронка 45° и столб воды, перелив и раструб носика
        ch.append(cyl(2.0, z_cb - (RC - 2.0), z_cb, r1=RC, x=x, y=y))
        ch.append(cyl(RC, z_cb - 0.01, z_ov + FREE + 1, x=x, y=y))
        sy = -1 if y < 0 else 1
        n0, n1 = sorted((y + sy * (RC - 0.5), y + sy * (RC + TC + SPO + 1)))
        ch.append(box(x - NW / 2, x + NW / 2, n0, n1, z_ov, z_ov + FREE + 1))
        body -= union(ch)

    # пустоты под боковыми блоками и под камерой (открыты к столу, потолок «домиком» 45°)
    for sx in (-1, 1):
        lo_x, hi_x = (-(XO - 2.0), XA - 2.5) if sx < 0 else (XB + 2.5, XO - 2.0)
        body -= prism_yz([(-DS + 2, -1), (DS - 2, -1), (DS - 2, z_a(0) - 3 - (DS - 2)), (0, z_a(0) - 3),
                          (-DS + 2, z_a(0) - 3 - (DS - 2))], lo_x, hi_x)
    body -= prism_yz([(-DI + 2, -1), (DI - 2, -1), (DI - 2, Z_SB_FRONT - 4 - (DI - 2)), (0, Z_SB_FRONT - 4),
                      (-DI + 2, Z_SB_FRONT - 4 - (DI - 2))], XA + 1, XB - 1)

    # ---------- табло ----------
    yr = (Y_R0 + Y_R1) / 2
    body -= prism_yz(house(yr, WT_W, WT_WALL, Z_WT), -X_D - 1, X_D + 1)       # сливной туннель (выход по бокам)
    for k, xd, polys, top, bot in digit_cells():
        body -= box(xd - 6.0, xd + 6.0, Y_R0, Y_R1 + 0.01, Z_GF, Z_DISP + 1)  # приёмник
        body -= cyl(R_DRAIN, Z_WT + 1, Z_GF + 0.5, x=xd, y=yr, seg=40)         # слив из приёмника
        body -= mf.CrossSection(polys, mf.FillRule.EvenOdd).extrude(Z_DISP + 1 - Z_GF).translate((0, 0, Z_GF))
        body -= box(top[0] - FEED_W / 2, top[0] + FEED_W / 2, top[1] - 0.8, Y_R0 + 0.5, Z_GF, Z_DISP + 1)
        body -= box(bot[0] - SLIT / 2, bot[0] + SLIT / 2, Y_FRONT - 1, bot[1] + 0.8, Z_GF, Z_DISP + 1)

    # ---------- надписи ----------
    body -= text_front("A+B=", 11, 0, (Z_TZ + Z_WALL) / 2 + 4, -DO)
    for side, d, x, y, zn in cups():
        sy = -1 if y < 0 else 1
        x_lab = x - math.copysign(NW / 2 + TC + 3.2, x)                        # со стороны камеры, мимо носика
        body -= text_top(str(d), 5.5, x_lab, sy * (DS - 3.6), Z_BLK)
    for side, sx in (("A", -1), ("B", 1)):
        body -= text_top(side, 9, sx * (abs(XA) + 6.5), 0, Z_BLK)
    return body


def tm(man):
    msh = man.to_mesh()
    return trimesh.Trimesh(np.asarray(msh.vert_properties)[:, :3], np.asarray(msh.tri_verts), process=False)


def overhang_area(mesh, zmin=0.3):
    nz = mesh.face_normals[:, 2]
    zc = mesh.triangles_center[:, 2]
    return mesh.area_faces[(nz < -0.71) & (zc > zmin)].sum()


def cutaway(man):
    """Для превью: срезать переднюю половину камеры и боковых блоков (y < 0) выше зоны лотков."""
    return man - box(-XO - 5, XO + 5, -DS - 15, 0, Z_TZ + 0.5, Z_WALL + 80)


def drawing(man, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as Poly

    def draw(ax, polys, title):
        for p in polys:
            ax.add_patch(Poly(p, closed=True, fc="#9fc2de", ec="#2b4a66", lw=0.5))
        allp = np.vstack(polys)
        ax.set_xlim(allp[:, 0].min() - 3, allp[:, 0].max() + 3)
        ax.set_ylim(allp[:, 1].min() - 3, allp[:, 1].max() + 3)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.3)

    def vsec_y(val):
        m = man.rotate((90, 0, 0))
        return [np.c_[p[:, 0], -p[:, 1]] for p in m.slice(val).to_polygons()]

    def vsec_x(val):
        m = man.rotate((0, 90, 0))
        return [np.c_[p[:, 1], p[:, 0]] for p in m.slice(-val).to_polygons()]

    fig = plt.figure(figsize=(17, 11), dpi=100)
    gs = fig.add_gridspec(3, 3)
    draw(fig.add_subplot(gs[0, :2]), vsec_y(0.0), "разрез по плоскости струй y = 0 (вид спереди): сопла, щели")
    draw(fig.add_subplot(gs[0, 2]), vsec_x(0.0), "разрез x = 0: щель 3, лоток, приёмник, цифра")
    draw(fig.add_subplot(gs[1, 0]), vsec_x(X1), f"разрез x = {X1:.0f}: подводы A (внутренний столбец)")
    draw(fig.add_subplot(gs[1, 1]), man.slice(z_a(0)).to_polygons(), f"z = {z_a(0):.1f}: нижние сопла и подводы")
    draw(fig.add_subplot(gs[1, 2]), man.slice(Z0 - 32).to_polygons(), f"z = {Z0 - 32:.1f}: щели 0..6 и жёлобы")
    draw(fig.add_subplot(gs[2, 0]), man.slice(Z_GF + 3).to_polygons(), f"z = {Z_GF + 3:.1f}: табло — приёмники и цифры")
    draw(fig.add_subplot(gs[2, 1]), man.slice(Z_WT + 3).to_polygons(), f"z = {Z_WT + 3:.1f}: сливной туннель, пустоты")
    draw(fig.add_subplot(gs[2, 2]), man.slice(Z_TZ - 4).to_polygons(), f"z = {Z_TZ - 4:.1f}: лотки веером к табло")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    man = build().simplify(1e-3)
    m = tm(man)
    ok = m.is_watertight and m.is_winding_consistent and m.volume > 0
    stl = os.path.join(OUT, f"{NAME}.stl")
    m.export(stl)
    half = tm(cutaway(man))
    np.savez(os.path.join(HERE, "prev_model.npz"), v=m.vertices, f=m.faces, hv=half.vertices, hf=half.faces,
             z_cut=Z_TZ + 0.5)
    drawing(man, os.path.join(HERE, "drawing.png"))
    print(f"STL: {stl}")
    print(f"габарит {np.round(m.extents, 1)} мм, объём {m.volume / 1000:.1f} см3, целая {ok}, "
          f"тел {len(m.split(only_watertight=False))}, нависания >45°: {overhang_area(m):.1f} мм2")
    print(f"сопла A: {', '.join(f'{z_a(i):.1f}' for i in range(N + 1))}; B: {', '.join(f'{z_b(j):.1f}' for j in range(N + 1))}")
    print(f"переливы: {', '.join(f'{s}{d}={zn + H:.0f}' for s, d, x, y, zn in cups())}; верх {max(zn for *_, zn in cups()) + H + FREE:.0f}")
