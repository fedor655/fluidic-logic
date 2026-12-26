"""Водяной сумматор 1 бит + 1 бит на сталкивающихся струях, с водяным табло: показывает сумму цифрой.
Одна деталь, без сборки и без движущихся частей. PETG, без поддержек.

Как работает:
  стаканчики A и B — входы: льёшь воду = 1. Перелив держит уровень H = 45 мм над соплами, поэтому
  любая подача «с запасом» даёт одинаковую стандартную струю.
  Сопла Ø3 смотрят вниз-к-центру под 40° от вертикали и лежат в одной вертикальной плоскости
  (вместе с силой тяжести), так что струи пересекаются при любой скорости:
     одна струя -> пролетает центр, перелетает кромку щели, падает на пол S -> сумма S = 1
     две струи  -> сталкиваются в 8 мм под соплами, горизонтальные импульсы гасятся, общая струя
                   падает вертикально в узкую щель C -> труба -> туннель под полом S -> перенос C = 1
  Табло спереди — канавки семисегментной цифры: S заливает канавку «1», C — канавки «2».
  Приёмник каждого выхода переливается через гребень за борт, поэтому цифра стоит ровной лужей,
  а щёлки внизу спереди сливают её за несколько секунд после того, как вход перекрыли.
     ничего -> пусто,  A или B -> «1»,  A и B -> «2».  (Подкрасьте воду — цифра будет яркой.)

Печать стоя как есть: PETG, 4 стенки, без поддержек. Нависаний круче 45° нет (кроме донышек
гравировки 0.7 мм): потолок камеры — двускатная крыша 50° (она же перпендикулярна соплам),
воронка щели — скаты 42°, туннель — «домиком» 45°. Окна спереди и сзади — смотреть на струи.

python make_water_adder.py -> «3D печать/в очереди/водяной сумматор/water_adder.stl»,
                              prev_model.npz (для превью), drawing.png (сечения)
"""
import math
import os
from functools import reduce

import manifold3d as mf
import numpy as np
import trimesh
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = r"C:\Users\semin\OneDrive\Рабочий стол\3D печать\в очереди\водяной сумматор"
NAME = "water_adder"
SEG = 96

# ---------------- струи (обоснование — physics.py) ----------------
H = 45.0          # напор: кромка перелива над центром среза сопла -> струя ~0.85 м/с, ~5 мл/с
D = 3.0           # диаметр сопла
TH = 40.0         # наклон сопел от вертикали (угол встречи струй 80°)
S = 6.0           # |x| центра среза сопла
L_B = 18.0        # длина канала сопла (L/D = 6 — струя ровная)
ZD = 22.0         # кромки щели C ниже среза сопел
W = 4.0           # полуширина щели C (щель 8 мм)
# ---------------- корпус ----------------
T = 2.0           # стенки камеры
TS = 1.6          # стенки щели C, трубы, стаканчиков (4 периметра)
RC = 10.0         # стаканчик: внутренний радиус
FLARE = 4.0       # раструб стаканчика сверху (удобно наливать)
FREE = 12.0       # стаканчик выше перелива
NW = 10.0         # ширина перелива стаканчика
SPO = 8.0         # вылет носика перелива (лишняя вода — мимо корпуса)
DI = 20.0         # камера: полуглубина по Y (лист слившейся струи ~±13 мм)
RP = 5.0          # труба C: внутренний радиус
Z_SF = 16.0       # пол S
PIPE_UP = 8.0     # труба C торчит над полом S
XW = 16.0         # окна: полуширина
ENGR = 0.7        # глубина гравировки
# ---------------- табло ----------------
Z_F = 3.0         # дно канавок табло и туннеля C
Z_CREST = 7.0     # гребень слива приёмников: в цифре стоит вода до него (+ напор над гребнем при потоке)
Z_D = 14.0        # верх полки табло
GW = 4.5          # ширина канавки-сегмента
SEG_L = 14.0      # длина сегмента
TW, TWH = 6.0, 3.5    # туннель C: ширина, высота стенок (+ двускатный потолок 45°)
SLIT = 2.0        # щёлки сброса табло
WEIR = 16.0       # длина гребня слива приёмника

SIN, COS = math.sin(math.radians(TH)), math.cos(math.radians(TH))
TAN_R = math.tan(math.radians(90 - TH))       # скат крыши 50° к горизонту — перпендикулярен соплам
XC = S + L_B * SIN                            # центры стаканчиков
XO = XC + RC + TS                             # наружные грани боков = наружный край стаканчиков
XI = XO - T
DO = DI + T
Z_FB = Z_SF + PIPE_UP                         # верх трубы C = низ воронки
ZC = Z_FB + (DO - RP - TS) / math.tan(math.radians(42))   # кромки щели: торцы воронки 42° от вертикали
ZN = ZC + ZD                                  # центр среза сопел
ZE = ZN + L_B * COS                           # вход в канал сопла
Z_CB = ZE + (RC - D / 2)                      # дно стаканчика (воронка 45°) = верх корпуса
Z_TOP = ZN + H + FREE
Z_APEX = ZN + S * TAN_R                       # конёк крыши камеры

# табло в плане (y < -DO — перед башней). Цифра «2» из сегментов a, b, g, e, d; «1» — колонка справа
Y_TOP = -DO - 3.0
X2_L, X2_R = -14.5, 8.5
X1_L = X2_R + 1.5
X1_R = X1_L + GW
Y_A0, Y_A1 = Y_TOP - GW, Y_TOP
Y_G1 = Y_A0 - SEG_L
Y_G0 = Y_G1 - GW
Y_D1 = Y_G0 - SEG_L
Y_D0 = Y_D1 - GW
Y_FRONT = Y_D0 - 3.0
H_X = 16.5                                    # приёмники C (слева) и S (справа): |x| от H_X до XO-1.5
H_Y0 = -DO - 20.0
X_S = (H_X + XO - 1.5) / 2                    # выход S из башни — прямо над приёмником S


def roof_z(x):
    return ZN + (S - abs(x)) * TAN_R


def union(xs):
    return reduce(lambda a, b: a + b, xs)


def cyl(r0, z0, z1, r1=None, seg=SEG, x=0.0, y=0.0):
    return mf.Manifold.cylinder(z1 - z0, r0, r0 if r1 is None else r1, seg).translate((x, y, z0))


def box(x0, x1, y0, y1, z0, z1):
    return mf.Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def prism_xz(pts, y0, y1):
    """Многоугольник в плоскости XZ, вытянутый по Y от y0 до y1."""
    cs = mf.CrossSection([np.asarray(pts, float)], mf.FillRule.NonZero)
    return cs.extrude(y1 - y0).rotate((90, 0, 0)).translate((0, y1, 0))


def house(cx, w, hw, zf):
    """Сечение «домиком»: стенки hw, двускатный потолок 45° — печатается без мостов."""
    return [(cx - w / 2, zf), (cx + w / 2, zf), (cx + w / 2, zf + hw), (cx, zf + hw + w / 2), (cx - w / 2, zf + hw)]


def hull(*ms):
    return union(ms).hull()


def mirror_x(m):
    return m.mirror((1, 0, 0))


def rect(x0, x1, y0, y1):
    return mf.CrossSection.square((x1 - x0, y1 - y0)).translate((x0, y0))


def display_sections():
    """Канавки табло в плане: сеть «2» (перенос C, с приёмником слева) и сеть «1» (сумма S, приёмник справа)."""
    two = union([rect(X2_L, X2_R, Y_A0, Y_A1),                        # a
                 rect(X2_R - GW, X2_R, Y_G1 - 0.01, Y_A0 + 0.01),        # b
                 rect(X2_L, X2_R, Y_G0, Y_G1),                          # g
                 rect(X2_L, X2_L + GW, Y_D1 - 0.01, Y_G0 + 0.01),        # e
                 rect(X2_L, X2_R, Y_D0, Y_D1),                          # d
                 rect(-H_X - 0.01, X2_L + 0.01, Y_A0, Y_A1),            # перемычка к приёмнику C
                 rect(-(XO - 1.5), -H_X, H_Y0, -DO)])                   # приёмник C
    one = union([rect(X1_L, X1_R, Y_D0, Y_A1),                        # b + c
                 rect(X1_R - 0.01, H_X + 0.01, Y_A0, Y_A1),             # перемычка к приёмнику S
                 rect(H_X, XO - 1.5, H_Y0, -DO)])                       # приёмник S
    return two, one


def glyphs(s, size):
    tp = TextPath((0, 0), s, size=10, prop=FontProperties(family="DejaVu Sans", weight="bold"))
    polys = [p[:-1] if np.allclose(p[0], p[-1]) else p for p in tp.to_polygons() if len(p) >= 3]
    pts = np.vstack(polys)
    k = size / np.ptp(pts[:, 1]) if s not in "+=" else size / np.ptp(pts[:, 0])
    c = (pts.min(0) + pts.max(0)) / 2
    return [(p - c) * k for p in polys]


def text_front(s, size, x, z, face=-1):
    """Гравировка на грани y = face*DO (face=-1 — перед, +1 — зад), читается снаружи."""
    polys = [p * [1 if face < 0 else -1, 1] + [x, z] for p in glyphs(s, size)]
    m = mf.CrossSection(polys, mf.FillRule.EvenOdd).extrude(ENGR + 1).rotate((90, 0, 0))   # y от -(ENGR+1) до 0
    return m.translate((0, -DO + ENGR, 0)) if face < 0 else m.mirror((0, 1, 0)).translate((0, DO - ENGR, 0))


def text_top(s, size, x, y, z):
    polys = [p + [x, y] for p in glyphs(s, size)]
    return mf.CrossSection(polys, mf.FillRule.EvenOdd).extrude(ENGR + 1).translate((0, 0, z - ENGR))


def build():
    body = box(-XO, XO, -DO, DO, 0, Z_CB)
    body += box(-XO, XO, Y_FRONT, -DO + 1, 0, Z_D)                         # полка табло
    # камера: стены, пол S, крыша-двускатка через срезы сопел
    cavity = [(-XI, Z_SF), (XI, Z_SF), (XI, roof_z(XI)), (0, Z_APEX), (-XI, roof_z(XI))]
    body -= prism_xz(cavity, -DI, DI)

    # щель C: воронка (по X — щель 2W, по Y — во всю глубину камеры) + труба вниз сквозь пол S
    body += hull(box(-W - TS, W + TS, -DO, DO, ZC - 0.01, ZC), cyl(RP + TS, Z_FB - 0.01, Z_FB))
    body += cyl(RP + TS, Z_SF - 1, Z_FB)

    # стаканчики A (слева) и B (справа): раструб сверху, носик перелива наружу
    for sx in (-1, 1):
        body += cyl(RC + TS, Z_CB - 1, Z_TOP - 5, x=sx * XC)
        body += cyl(RC + TS, Z_TOP - 5, Z_TOP, r1=RC + TS + FLARE, x=sx * XC)
        x_in = XC + RC - 1.0
        z_sp = ZN + H - 2.0
        spout = box(x_in, XO + SPO, -(NW / 2 + TS), NW / 2 + TS, z_sp, ZN + H + 4.0)
        # подпорка 45° (верх на 1 мм заходит в лоток: касание гранями manifold не сливает)
        spout += prism_xz([(x_in, z_sp + 1), (XO + SPO, z_sp + 1), (XO + SPO, z_sp),
                           (x_in, z_sp - (XO + SPO - x_in))], -(NW / 2 + TS), NW / 2 + TS)
        body += spout if sx > 0 else mirror_x(spout)

    # ---------------- вычитания ----------------
    # щель C изнутри (верх открыт в камеру) + труба до туннеля
    body -= hull(box(-W, W, -DI, DI, ZC - 0.01, ZC + 10), cyl(RP, Z_FB - 0.01, Z_FB))
    body -= cyl(RP, Z_F + 0.5, Z_FB + 0.01)
    # острые кромки щели: снаружи фаска 45° (вода снаружи кромки уходит в S, внутри — в C)
    bev = prism_xz([(W, ZC + 0.01), (W + TS + 2, ZC + 0.01), (W + TS + 2, ZC - TS - 2)], -DI, DI)
    body -= bev + mirror_x(bev)

    # туннель C под полом S: от трубы вперёд, в верхний сегмент «a» цифры «2» (ниже уровня табло)
    def slab(y):
        return prism_xz(house(0, TW, TWH, Z_F), y - 0.005, y + 0.005)
    body -= hull(slab(RP + 1.0), slab(Y_A0 + 1.0))
    # выход S сквозь переднюю стенку башни — над приёмником S
    body -= prism_xz(house(X_S, 9.0, 5.0, Z_SF), -DO - 1, -DI + 0.5)

    # табло: канавки цифр и приёмники, гребни сливов за борт, щёлки сброса спереди
    two, one = display_sections()
    body -= (two + one).extrude(Z_D + 1 - Z_F).translate((0, 0, Z_F))
    weir = box(XO - 2.5, XO + 1, H_Y0 + 2, H_Y0 + 2 + WEIR, Z_CREST, Z_D + 1)
    body -= weir + mirror_x(weir)
    for xs in ((X1_L + X1_R) / 2, (X2_L + X2_R) / 2):
        body -= box(xs - SLIT / 2, xs + SLIT / 2, Y_FRONT - 1, Y_D0 + 0.5, Z_F, Z_CREST - 1.0)

    # сопла: канал Ø3 от воронки стаканчика до среза на скате крыши (перпендикулярно скату)
    for sx in (-1, 1):
        axis = cyl(D / 2, -1.0, L_B + 0.3, seg=48).rotate((0, sx * TH, 0)).translate((sx * S, 0, ZN))
        mouth = cyl(D / 2, L_B - 0.2, L_B, seg=48).rotate((0, sx * TH, 0)).translate((sx * S, 0, ZN))
        body -= axis + hull(mouth, cyl(RC, Z_CB, Z_CB + 0.01, x=sx * XC))
        body -= cyl(RC, Z_CB, Z_TOP - 5, x=sx * XC) + cyl(RC, Z_TOP - 5, Z_TOP + 0.01, r1=RC + FLARE, x=sx * XC)
        notch = box(XC + RC - 0.5, XO + SPO + 1, -NW / 2, NW / 2, ZN + H, Z_TOP + 1)
        body -= notch if sx > 0 else mirror_x(notch)

    # окна (верх — по скату крыши, без мостов). Сзади — большое, от кромок щели: свет на струи.
    # Спереди — треугольник над точкой столкновения: видно сопла и встречу струй, а брызги «листа»
    # (он раскрывается ниже, поперёк — к этим стенкам) не летят наружу на табло
    win = [(-XW, ZC + 3), (XW, ZC + 3), (XW, roof_z(XW) - 1), (0, Z_APEX - 1), (-XW, roof_z(XW) - 1)]
    z_wf = ZN - 11.0
    x_wf = S + (ZN - 1 - z_wf) / TAN_R
    win_f = [(-x_wf, z_wf), (x_wf, z_wf), (0, Z_APEX - 1)]
    body -= prism_xz(win_f, -DO - 1, -DI + 0.5) + prism_xz(win, DI - 0.5, DO + 1)

    # надписи: A + B на башне, C и S у приёмников табло, 1+1=10 сзади
    z_ab = Z_CB - 7
    for s, size, x in (("A", 8, -XC), ("+", 6, 0), ("B", 8, XC)):
        body -= text_front(s, size, x, z_ab)
    body -= text_front("1+1=10", 6, 0, (Z_SF + ZC) / 2, face=1)
    y_lab = (H_Y0 + Y_D0) / 2
    x_lab = (H_X + XO - 1.5) / 2
    body -= text_top("C", 7, -x_lab, y_lab, Z_D) + text_top("S", 7, x_lab, y_lab, Z_D)
    return body


def tm(man):
    msh = man.to_mesh()
    return trimesh.Trimesh(np.asarray(msh.vert_properties)[:, :3], np.asarray(msh.tri_verts), process=False)


def overhang_area(mesh):
    nz = mesh.face_normals[:, 2]
    zc = mesh.triangles_center[:, 2]
    return mesh.area_faces[(nz < -0.71) & (zc > 0.3)].sum()


def cutaway(man, z_cut):
    """Для превью: срезать переднюю половину башни (y от -DO до 0) выше z_cut — видны струи, щель и труба."""
    return man - box(-XO - SPO - 2, XO + SPO + 2, -DO, 0, z_cut, Z_TOP + 5)


def drawing(man, path):
    """Сечения: вертикальные по y = 0 и x = 0 плюс горизонтальные на ключевых высотах."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as Poly

    def draw(ax, polys, title):
        for p in polys:
            ax.add_patch(Poly(p, closed=True, fc="#9fc2de", ec="#2b4a66", lw=0.6))
        allp = np.vstack(polys)
        ax.set_xlim(allp[:, 0].min() - 3, allp[:, 0].max() + 3)
        ax.set_ylim(allp[:, 1].min() - 3, allp[:, 1].max() + 3)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.3)

    def vsec(normal_axis, val):
        if normal_axis == "y":
            m = man.rotate((90, 0, 0))                   # (x, y, z) -> (x, -z, y): плоскость y=val -> z=val
            return [np.c_[p[:, 0], -p[:, 1]] for p in m.slice(val).to_polygons()]
        m = man.rotate((0, 90, 0))                       # (x, y, z) -> (z, y, -x): плоскость x=val -> z=-val
        return [np.c_[p[:, 1], p[:, 0]] for p in m.slice(-val).to_polygons()]

    fig = plt.figure(figsize=(16, 9.5), dpi=110)
    gs = fig.add_gridspec(2, 4)
    ax1 = fig.add_subplot(gs[:, 0])
    draw(ax1, vsec("y", 0.0), "разрез по плоскости струй (y = 0), вид спереди")
    for sx in (-1, 1):
        ax1.annotate("", xy=(0, ZN - 8), xytext=(sx * S, ZN),
                     arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.5))
    draw(fig.add_subplot(gs[:, 1]), vsec("x", 0.0), "разрез x = 0 (щель C, труба, туннель в «2»), вид слева")
    for (r, c), (z, t) in zip(((0, 2), (0, 3), (1, 2), (1, 3)),
                              ((Z_F + 2, "табло: канавки «2» и «1», приёмники, туннель C"),
                               (Z_D - 1, "табло под самым верхом"),
                               (Z_SF + 3, "над полом S: труба C, выход S"),
                               (ZC - 3, "под кромками: щель C"))):
        draw(fig.add_subplot(gs[r, c]), man.slice(z).to_polygons(), f"z = {z:.1f}: {t}")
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
    z_cut = Z_SF + 0.5
    half = tm(cutaway(man, z_cut))
    np.savez(os.path.join(HERE, "prev_model.npz"), v=m.vertices, f=m.faces, hv=half.vertices, hf=half.faces,
             z_cut=z_cut, y_front=Y_FRONT)
    drawing(man, os.path.join(HERE, "drawing.png"))
    print(f"STL: {stl}")
    print(f"габарит {np.round(m.extents, 1)} мм, объём {m.volume / 1000:.1f} см3, целая {ok}, "
          f"тел {man.num_vert() and len(m.split(only_watertight=False))}, нависания >45°: {overhang_area(m):.1f} мм2")
    print(f"высоты: табло дно {Z_F:g} / гребень {Z_CREST:g} / верх {Z_D:g}, пол S {Z_SF:g}, верх трубы C {Z_FB:.1f}, "
          f"кромки щели {ZC:.1f}, срез сопел {ZN:.1f}, конёк {Z_APEX:.1f}, дно стаканчиков {Z_CB:.1f}, "
          f"перелив {ZN + H:.1f}, верх {Z_TOP:.1f}")
    print(f"стаканчики x = ±{XC:.2f}; башня {2 * XO:.1f} x {2 * DO:.1f}; табло y от {Y_FRONT:.1f} до {-DO:.1f}; "
          f"цифра {X1_R - X2_L:.1f} x {Y_A1 - Y_D0:.1f} мм")
