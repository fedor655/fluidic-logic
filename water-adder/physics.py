"""Физика водяного полусумматора на сталкивающихся струях — подбор углов и размеров.

Две струи A и B вылетают из сопел в одной вертикальной плоскости XZ, наклонены к центру
на угол TH от вертикали. Обе лежат в одной плоскости вместе с силой тяжести, поэтому их
траектории обязаны пересечься при любой скорости (ни одна не может «промахнуться» мимо другой).
  одна струя  -> пролетает центр и падает за кромку щели       -> S (сумма)
  обе струи   -> сливаются, горизонтальные импульсы гасятся,
                 общая струя падает вниз в узкую щель по центру -> C (перенос)

Параметры берутся из make_water_adder.py (один источник правды).
python physics.py  ->  таблица в консоль + physics.png (траектории в разрезе) + prev_water.npz (вода для превью)
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import make_water_adder as M
from make_water_adder import D, H, S, TH, W, ZD

HERE = os.path.dirname(os.path.abspath(__file__))
G, RHO, SIGMA, NU = 9.81, 1000.0, 0.072, 1.0e-6
CV, CD = 0.90, 0.80          # коэффициенты скорости и расхода короткого печатного сопла (оценка)
V0 = CV * math.sqrt(2 * G * H / 1e3)


def jet(v, side, t, th=TH, s=S):
    """Координаты струи (мм, от центра среза сопел) во время t (с): side=-1 — сопло A слева, летит вправо."""
    thr = math.radians(th)
    x = side * s - side * v * math.sin(thr) * 1e3 * t
    z = -v * math.cos(thr) * 1e3 * t - 0.5 * G * 1e3 * t * t
    return x, z


def time_to_depth(vz0, depth):
    """Время падения на глубину depth (мм) при начальной скорости вниз vz0 (м/с)."""
    a, b, c = 0.5 * G * 1e3, vz0 * 1e3, -depth
    return (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)


def single_x_at(v, depth):
    return jet(v, -1, time_to_depth(v * math.cos(math.radians(TH)), depth))[0]


def collision(vA, vB, th=TH, s=S):
    """Точка пересечения траекторий A (слева) и B (справа) и скорости струй в ней (м/с)."""
    thr = math.radians(th)

    def zt(x, v, side):
        t = (side * s - x) / (side * v * math.sin(thr) * 1e3)
        return -v * math.cos(thr) * 1e3 * t - 0.5 * G * 1e3 * t * t, t

    lo, hi = -s + 1e-6, s - 1e-6
    for _ in range(80):
        mid = (lo + hi) / 2
        if zt(mid, vA, -1)[0] - zt(mid, vB, 1)[0] > 0:
            lo = mid
        else:
            hi = mid
    xc = (lo + hi) / 2
    (zc, tA), (_, tB) = zt(xc, vA, -1), zt(xc, vB, 1)
    velA = np.array([vA * math.sin(thr), -(vA * math.cos(thr) + G * tA)])
    velB = np.array([-vB * math.sin(thr), -(vB * math.cos(thr) + G * tB)])
    return xc, zc, velA, velB


def merged_x_at(vA, vB, depth, qA=1.0, qB=1.0):
    """Куда по x придёт центр масс слившейся струи на глубине depth под срезом сопел."""
    xc, zc, velA, velB = collision(vA, vB)
    vel = (qA * velA + qB * velB) / (qA + qB)
    t = time_to_depth(-vel[1], depth + zc)          # zc < 0: осталось пролететь depth - |zc|
    return xc + vel[0] * 1e3 * t


def report():
    Q = CD * math.pi * (D / 2) ** 2 * math.sqrt(2 * G * H / 1e3)      # мм2 * м/с = мл/с
    Re = V0 * D / 1e3 / NU
    We = RHO * V0 ** 2 * (D / 1e3) / SIGMA
    print(f"напор H={H:g} мм -> струя ~{V0:.2f} м/с, расход ~{Q:.1f} мл/с ({Q * 3.6:.0f} л/ч) на вход")
    print(f"Re={Re:.0f}, We={We:.0f}: струя цела на ~{13 * math.sqrt(We) * D:.0f} мм, до столкновения ~8 мм")
    xc, zc, _, _ = collision(V0, V0)
    print(f"столкновение: x={xc:+.1f}, на {-zc:.1f} мм ниже среза сопел")
    r_m = D / 2 * math.sqrt(2)
    print(f"\nодиночная струя на уровне кромок щели (на {ZD:g} мм ниже сопел), щель |x|<{W:g}:")
    print("  v, м/с   x центра   запас до кромки (за вычетом радиуса струи)")
    for v in (0.5, 0.6, 0.7, 0.8, V0, 1.0, 1.1, 1.2):
        x = single_x_at(v, ZD)
        print(f"  {v:5.2f}   {x:+7.2f}    {x - D / 2 - W:+6.2f} мм")
    print(f"\nслившаяся струя на уровне кромок (радиус ≲{r_m:.1f} мм) при неравных входах:")
    print("  импульс B/A   смещение центра   запас до кромки")
    for k in (0.6, 0.7, 0.8, 0.9, 1.0):
        xm = merged_x_at(V0, V0 * math.sqrt(k), ZD, 1.0, math.sqrt(k))
        print(f"  {k:9.2f}     {xm:+7.2f} мм        {W - abs(xm) - r_m:+5.2f} мм")
    # «лист» слившейся струи встаёт поперёк плоскости струй (в плоскости YZ): Хассон-Пек + Тейлор
    th = math.radians(TH)
    We_a = RHO * V0 ** 2 * (D / 2e3) / SIGMA
    phis = np.radians(np.linspace(1, 89, 400))
    R = We_a / 2 * (D / 2) * math.sin(th) ** 3 / (1 - np.cos(phis) * math.cos(th)) ** 2
    lat, dep = R * np.sin(phis), R * np.cos(phis)
    d0 = ZD + zc
    half_w = np.max(np.where(dep >= d0, d0 * np.tan(phis), lat))
    print(f"\nлист слившейся струи по Y: ~±{half_w:.0f} мм на уровне кромок, максимум ~±{lat.max():.0f} мм "
          f"(камера ±{M.DI:g}, щель C — во всю глубину)")


def figure():
    fig, ax = plt.subplots(figsize=(7.5, 6.6), dpi=130)
    xr = np.linspace(-M.XI, M.XI, 300)
    roof = np.array([M.roof_z(x) for x in xr]) - M.ZN
    ax.fill_between(xr, roof, 40, color="#c9d6e3")
    ax.plot(xr, roof, color="#4a6a8a", lw=1.2)
    zf = M.Z_SF - M.ZN
    for sx in (-1, 1):
        ax.plot([sx * W, sx * W], [-ZD, M.Z_FB - M.ZN], color="#4a6a8a", lw=2)
        ax.plot([sx * M.XI] * 2, [zf, 40], color="#4a6a8a", lw=2)
    ax.plot([-M.XI, M.XI], [zf, zf], color="#4a6a8a", lw=2)
    ax.text(0, -ZD - 12, "C", ha="center", va="center", fontsize=14, color="#b03a2e", weight="bold",
            bbox=dict(fc="white", ec="none", pad=1))
    for sx in (-1, 1):
        ax.text(sx * 17, zf + 3, "S", ha="center", fontsize=14, color="#1f6fb2", weight="bold")
    t = np.linspace(0, 0.08, 400)
    for v, lw, al in ((0.6, 1, 0.35), (V0, 2.2, 1.0), (1.1, 1, 0.35)):
        for side, col in ((-1, "#1f6fb2"), (1, "#2e8b57")):
            x, z = jet(v, side, t)
            m = z > zf
            ax.plot(x[m], z[m], color=col, lw=lw, alpha=al)
    xc, zc, velA, velB = collision(V0, V0)
    vel = (velA + velB) / 2
    tt = np.linspace(0, 0.05, 200)
    xm, zm = xc + vel[0] * 1e3 * tt, zc + vel[1] * 1e3 * tt - 0.5 * G * 1e3 * tt * tt
    m = zm > M.Z_FB - M.ZN
    ax.plot(xm[m], zm[m], color="#b03a2e", lw=4, alpha=0.8)
    ax.plot([xc], [zc], "o", color="#b03a2e")
    ax.text(-S - 4, 2, "A", fontsize=12, weight="bold", color="#1f6fb2")
    ax.text(S + 1.5, 2, "B", fontsize=12, weight="bold", color="#2e8b57")
    ax.set_aspect("equal")
    ax.set_xlim(-30, 30)
    ax.set_ylim(zf - 3, 20)
    ax.set_xlabel("x, мм")
    ax.set_ylabel("z от среза сопел, мм")
    ax.set_title(f"Разрез по плоскости струй: напор {H:g} мм, сопла Ø{D:g} под {TH:g}° от вертикали\n"
                 f"тонкие — одиночные струи при 0.6 и 1.1 м/с, толстые — при {V0:.2f} м/с; красная — A+B")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "physics.png"))
    plt.close(fig)


# ----------------------------------------------------------------- вода для превью
def tube(pts, rx, ry=None, seg=20, half=False):
    """Трубка вдоль ломаной pts (N,3); сечение — эллипс: rx поперёк в плоскости струи, ry — по Y.
    half=True — только задняя половина (y >= 0), для разреза."""
    pts = np.asarray(pts, float)
    n = len(pts)
    rx = np.broadcast_to(np.asarray(rx, float), (n,))
    ry = rx if ry is None else np.broadcast_to(np.asarray(ry, float), (n,))
    tg = np.gradient(pts, axis=0)
    tg /= np.linalg.norm(tg, axis=1, keepdims=True)
    ey = np.array([0.0, 1.0, 0.0])
    en = np.cross(tg, ey)
    bad = np.linalg.norm(en, axis=1) < 1e-6                       # трубка вдоль Y
    en[bad] = [1.0, 0.0, 0.0]
    en /= np.linalg.norm(en, axis=1, keepdims=True)
    eb = np.cross(en, tg)
    a = np.linspace(0, np.pi, seg) if half else np.linspace(0, 2 * np.pi, seg, endpoint=False)
    ring = (pts[:, None, :] + rx[:, None, None] * np.cos(a)[None, :, None] * en[:, None, :]
            + ry[:, None, None] * np.sin(a)[None, :, None] * eb[:, None, :])
    V = np.vstack([ring.reshape(-1, 3), pts[0], pts[-1]])
    F = []
    for i in range(n - 1):
        for j in range(seg):
            a0, a1 = i * seg + j, i * seg + (j + 1) % seg
            F += [(a0, a1, a1 + seg), (a0, a1 + seg, a0 + seg)]
    c0, c1 = n * seg, n * seg + 1
    for j in range(seg):
        F += [(c0, (j + 1) % seg, j), (c1, (n - 1) * seg + j, (n - 1) * seg + (j + 1) % seg)]
    return V, np.array(F)


def merge(parts):
    Vs, Fs, k = [], [], 0
    for V, F in parts:
        Vs.append(V)
        Fs.append(F + k)
        k += len(V)
    return np.vstack(Vs), np.vstack(Fs)


def fall(x0, y0, z0, vx, vy, z_end, n=40):
    """Струйка, вытекающая из носика со скоростью (vx, vy) м/с, падает до z_end."""
    t_end = math.sqrt(2 * max(z0 - z_end, 0.1) / (G * 1e3))
    t = np.linspace(0, t_end, n)
    return np.c_[x0 + vx * 1e3 * t, y0 + vy * 1e3 * t, z0 - 0.5 * G * 1e3 * t * t]


def cup_water(sx):
    """Вода в стаканчике до перелива + воронка + канал сопла (задняя половина — для разреза)
    + струйка из носика перелива."""
    parts = []
    zs = np.linspace(M.Z_CB, M.ZN + H, 2)
    parts.append(tube(np.c_[np.full(2, sx * M.XC), np.zeros(2), zs], M.RC - 0.15, seg=40, half=True))
    zf = np.linspace(M.ZE, M.Z_CB, 12)
    parts.append(tube(np.c_[np.full(12, sx * M.XC), np.zeros(12), zf],
                      np.linspace(D / 2 - 0.1, M.RC - 0.15, 12), seg=40, half=True))
    tt = np.linspace(0, M.L_B, 10)
    th = math.radians(TH)
    parts.append(tube(np.c_[sx * (S + tt * math.sin(th)), np.zeros(10), M.ZN + tt * math.cos(th)], D / 2 - 0.1))
    p = fall(sx * (M.XO + M.SPO), 0, M.ZN + H + 0.6, sx * 0.12, 0, 0.5, 30)
    parts.append(tube(p, 1.0))
    return merge(parts)


def jet_pts(side, z_stop, v=V0, n=60, t_max=0.2):
    t = np.linspace(0, t_max, 2000)
    x, z = jet(v, side, t)
    k = np.argmax(z < z_stop) if np.any(z < z_stop) else len(t)
    idx = np.linspace(0, k - 1, n).astype(int)
    return np.c_[x[idx], np.zeros(n), M.ZN + z[idx]]


def pool(cs, z_top):
    """Вода, стоящая в канавках табло (сечение в плане) от дна до z_top."""
    msh = cs.offset(-0.15, mf_join()).extrude(z_top - M.Z_F - 0.1).translate((0, 0, M.Z_F + 0.1)).to_mesh()
    return np.asarray(msh.vert_properties)[:, :3], np.asarray(msh.tri_verts)


def mf_join():
    return M.mf.JoinType.Miter


def spill(sx, z0):
    """Перелив приёмника за борт: плоская струя вдоль гребня по боковой стенке."""
    yc = M.H_Y0 + 2 + M.WEIR / 2
    p = fall(sx * (M.XO + 0.4), yc, z0, sx * 0.08, 0, 0.3, 30)
    return tube(p, 0.7, M.WEIR / 2 - 0.5, seg=24)


def water_cases():
    """Вода для 4 случаев: '00', '10' (A), '01' (B), '11' (A+B)."""
    two, one = M.display_sections()
    lvl_c = M.Z_CREST + 4.5                              # уровень в табло при потоке (над гребнем ~4-5 мм)
    lvl_s = M.Z_CREST + 3.0
    s_layer = tube(np.c_[np.linspace(-M.XI + 0.3, M.XI - 0.3, 2), [0, 0], [M.Z_SF + 0.6] * 2],
                   0.6, M.DI - 0.3, seg=40, half=True)
    s_pour = tube(fall(M.X_S, -M.DO - 0.8, M.Z_SF + 0.8, 0, -0.05, lvl_s, 12), 3.5, 0.7, seg=24)
    cases = {}
    for key in ("00", "10", "01", "11"):
        a, b = key[0] == "1", key[1] == "1"
        parts = []
        if a:
            parts.append(cup_water(-1))
        if b:
            parts.append(cup_water(1))
        if a and b:
            xc, zc, velA, velB = collision(V0, V0)
            parts.append(tube(jet_pts(-1, zc), D / 2))
            parts.append(tube(jet_pts(1, zc), D / 2))
            # слившаяся струя: лист поперёк плоскости струй (по Y), в щели — до трубы, по трубе — вниз
            zs = np.linspace(M.ZN + zc, M.ZC, 20)
            parts.append(tube(np.c_[np.zeros(20), np.zeros(20), zs], np.linspace(1.6, 1.3, 20),
                              np.linspace(1.6, 10.0, 20), half=True))
            zs2 = np.linspace(M.ZC, M.Z_FB + 1, 12)
            parts.append(tube(np.c_[np.zeros(12), np.zeros(12), zs2], 1.3, np.linspace(10.0, 3.5, 12), half=True))
            zs3 = np.linspace(M.Z_FB + 1, lvl_c, 10)
            parts.append(tube(np.c_[np.zeros(10), np.zeros(10), zs3], 2.0))
            parts += [pool(two, lvl_c), spill(-1, lvl_c)]
        elif a or b:
            side = -1 if a else 1
            parts.append(tube(jet_pts(side, M.Z_SF - M.ZN + 0.5), D / 2))
            parts += [s_layer, s_pour, pool(one, lvl_s), spill(1, lvl_s)]
        cases[key] = merge(parts) if parts else tube(np.array([[0, 0, -100], [0, 0, -99]]), 0.1)
    return cases


if __name__ == "__main__":
    report()
    figure()
    cases = water_cases()
    np.savez(os.path.join(HERE, "prev_water.npz"), **{f"v{k}": v for k, (v, f) in cases.items()},
             **{f"f{k}": f for k, (v, f) in cases.items()})
    print("рисунок physics.png, вода для превью prev_water.npz")
