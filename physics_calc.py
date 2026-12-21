"""Водяной калькулятор «таблица сложения из струй»: физика и раскладка сопел.

Слева — стопка сопел A0..A3, справа — B0..B3. Все в одной вертикальной плоскости XZ, бьют горизонтально
навстречу с одной скоростью u. Для пары A_i, B_j (полёт t и t'):
    t + t' = L/u = T                         (горизонтальные скорости постоянны)
    h_i - g_j = (t - t')(g T / 2)            (у обеих одно ускорение g)
=>  x_встречи = x_середины + (h_i - g_j) * u^2 / (g L)      — ТОЧНО линейно по разности высот.
Если поставить сопла A_i на высоте -(N-i)*δ, а B_j на -j*δ, то h_i - g_j = (i + j - N)*δ, и встреча
приходится ровно над щелью номер i + j (шаг щелей p = δ*u^2/(g L)). Горизонтальные импульсы
у встречных струй равны и противоположны в любой точке траектории, поэтому слитая вода падает
вертикально — в «свою» щель. Ни одна пара не может промахнуться: всё в одной плоскости с силой тяжести.

python physics_calc.py -> таблица + physics_calc.png
"""
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
G = 9.81

N = 3                 # цифры на входах: 0..N (результат 0..2N)
H = 60.0              # напор над срезом сопла, мм (перелив стаканчика)
D = 3.0               # сопло
CV, CD = 0.90, 0.80
P = 9.0               # шаг щелей результата
M_END = 12.0          # от крайней щели до среза сопел
L = 2 * N * P + 2 * M_END          # между срезами сопел A и B
V0 = CV * math.sqrt(2 * G * H / 1e3)           # м/с, бьют горизонтально: u = V0
DELTA = P * G * L / (V0 ** 2 * 1e3)            # шаг сопел по высоте, мм
XA, XB = -L / 2, L / 2
R_JET = D / 2
CLEAR = 3.0           # зазор: низ струи над гребнем стенки между щелями


def h_a(i):
    return -(N - i) * DELTA


def h_b(j):
    return -j * DELTA


def x_slot(k):
    return (k - N) * P


def pos(side, h0, t, u=V0):
    """side=-1 — сопло A (слева, летит вправо), +1 — B. Координаты в мм от середины / от верхнего сопла."""
    return (XA + u * 1e3 * t) if side < 0 else (XB - u * 1e3 * t), h0 - 0.5 * G * 1e3 * t * t


def crossing(i, j, uA=V0, uB=V0):
    """Встреча струй A_i и B_j при заданных скоростях: (x, z, tA, tB). Решение бисекцией по tA."""
    def f(t):
        tb = (L - uA * 1e3 * t) / (uB * 1e3)
        return (h_a(i) - 0.5 * G * 1e3 * t * t) - (h_b(j) - 0.5 * G * 1e3 * tb * tb), tb
    lo, hi = 0.0, L / (uA * 1e3)
    for _ in range(100):
        mid = (lo + hi) / 2
        if f(lo)[0] * f(mid)[0] <= 0:
            hi = mid
        else:
            lo = mid
    t = (lo + hi) / 2
    tb = f(t)[1]
    x, z = pos(-1, h_a(i), t, uA)
    return x, z, t, tb


def merged_at(i, j, z_level, uA=V0, uB=V0):
    """Где центр масс слившейся воды пересечёт уровень z_level (расход сопла ~ скорости)."""
    x, z, ta, tb = crossing(i, j, uA, uB)
    qa, qb = uA, uB
    vx = (qa * uA - qb * uB) / (qa + qb)
    vz = (qa * G * ta + qb * G * tb) / (qa + qb)               # вниз, м/с
    d = z - z_level
    a, b = 0.5 * G * 1e3, vz * 1e3
    t = (-b + math.sqrt(b * b + 4 * a * d)) / (2 * a)
    return x + vx * 1e3 * t


def lowest_at_slot():
    """Самая низкая точка встречи над каждой щелью."""
    low = {}
    for i in range(N + 1):
        for j in range(N + 1):
            k = i + j
            z = crossing(i, j)[1]
            low[k] = min(low.get(k, 1e9), z)
    return low


def wall_tops():
    """Гребни стенок между щелями (и крайних): ниже самых низких встреч соседних щелей на CLEAR + радиус."""
    low = lowest_at_slot()
    tops = []
    for w in range(2 * N + 2):                 # стенка w — слева от щели w (последняя — справа от 2N)
        ks = [k for k in (w - 1, w) if 0 <= k <= 2 * N]
        tops.append((x_slot(0) - P / 2 + w * P, min(low[k] for k in ks) - R_JET - CLEAR))
    return tops


def check_paths(tops):
    """Каждая струя до точки встречи проходит над всеми гребнями: минимальный зазор (мм)."""
    worst = 1e9
    for i in range(N + 1):
        for j in range(N + 1):
            x, z, ta, tb = crossing(i, j)
            for xw, zw in tops:
                if XA < xw < x:                       # A пролетает над этой стенкой
                    t = (xw - XA) / (V0 * 1e3)
                    worst = min(worst, pos(-1, h_a(i), t)[1] - R_JET - zw)
                if x < xw < XB:                       # B пролетает над этой стенкой
                    t = (XB - xw) / (V0 * 1e3)
                    worst = min(worst, pos(1, h_b(j), t)[1] - R_JET - zw)
    return worst


def collision_angle(i, j):
    x, z, ta, tb = crossing(i, j)
    va = np.array([V0, -G * ta])
    vb = np.array([-V0, -G * tb])
    c = va @ vb / np.linalg.norm(va) / np.linalg.norm(vb)
    return math.degrees(math.acos(c))


def report():
    Q = CD * math.pi * (D / 2) ** 2 * math.sqrt(2 * G * H / 1e3)
    print(f"N={N}: входы 0..{N}, результат 0..{2 * N}; струя {V0:.2f} м/с, {Q:.1f} мл/с на сопло")
    print(f"между срезами сопел L={L:.0f} мм, шаг щелей {P:g} мм -> шаг сопел по высоте δ={DELTA:.2f} мм, "
          f"стопка {N * DELTA:.1f} мм")
    print("\nпары: точка встречи (x от центра, z от верхнего сопла) и отклонение от оси щели i+j:")
    worst_dx = 0
    for i in range(N + 1):
        row = []
        for j in range(N + 1):
            x, z, _, _ = crossing(i, j)
            worst_dx = max(worst_dx, abs(x - x_slot(i + j)))
            row.append(f"{i}+{j}: x={x:+6.1f} z={z:6.1f}")
        print("   " + " | ".join(row))
    print(f"  наибольшее отклонение от оси щели: {worst_dx:.3f} мм (физика даёт ровно 0)")
    tops = wall_tops()
    print("\nгребни стенок (x, z):", ", ".join(f"({x:+.0f},{z:.1f})" for x, z in tops))
    print(f"запас струй над гребнями до встречи: {check_paths(tops):.2f} мм")
    angs = [collision_angle(i, j) for i in range(N + 1) for j in range(N + 1)]
    print(f"угол встречи струй: {min(angs):.0f}..{max(angs):.0f}°")

    half = P / 2 - 0.8                       # полуширина щели (стенка 1.6)
    print(f"\nкуда падает слитая вода на уровне гребней (щель ±{half:.1f} мм от оси), худший случай по всем парам:")
    for name, ua, ub in (("номинал", V0, V0), ("A быстрее на 3%", V0 * 1.03, V0), ("B быстрее на 3%", V0, V0 * 1.03),
                         ("обе быстрее на 5%", V0 * 1.05, V0 * 1.05), ("обе медленнее на 5%", V0 * 0.95, V0 * 0.95)):
        worst = 0.0
        for i in range(N + 1):
            for j in range(N + 1):
                k = i + j
                zt = min(z for x, z in tops if abs(x - x_slot(k)) < P)
                worst = max(worst, abs(merged_at(i, j, zt, ua, ub) - x_slot(k)))
        print(f"  {name:22s} смещение до {worst:4.1f} мм -> {'в щели' if worst < half - 1.0 else 'РИСК'}")


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=120)
    cols = plt.cm.viridis(np.linspace(0, 0.9, 2 * N + 1))
    tops = wall_tops()
    zfloor = min(z for _, z in tops) - 12
    for xw, zw in tops:
        ax.plot([xw, xw], [zfloor, zw], color="#4a6a8a", lw=2)
    for k in range(2 * N + 1):
        ax.text(x_slot(k), zfloor + 3, str(k), ha="center", fontsize=13, weight="bold", color=cols[k])
    for i in range(N + 1):
        for j in range(N + 1):
            x, z, ta, tb = crossing(i, j)
            t = np.linspace(0, ta, 40)
            xa, za = pos(-1, h_a(i), t)
            t2 = np.linspace(0, tb, 40)
            xb, zb = pos(1, h_b(j), t2)
            ax.plot(xa, za, color="#1f6fb2", lw=0.6, alpha=0.5)
            ax.plot(xb, zb, color="#2e8b57", lw=0.6, alpha=0.5)
            ax.plot([x, x], [z, zfloor + 6], color=cols[i + j], lw=1, alpha=0.35, ls=":")
            ax.plot([x], [z], "o", color=cols[i + j], ms=6)
    for i in range(N + 1):
        ax.text(XA - 2, h_a(i), f"A{i}", ha="right", va="center", fontsize=10, color="#1f6fb2", weight="bold")
        ax.text(XB + 2, h_b(i), f"B{i}", ha="left", va="center", fontsize=10, color="#2e8b57", weight="bold")
    ax.axvline(XA, color="#888", lw=3)
    ax.axvline(XB, color="#888", lw=3)
    ax.set_aspect("equal")
    ax.set_xlabel("x, мм")
    ax.set_ylabel("z от верхнего сопла, мм")
    ax.set_title(f"Таблица сложения из струй: все {(N + 1) ** 2} пар A_i + B_j встречаются над щелью i+j "
                 f"(сопла через {DELTA:.1f} мм, щели через {P:g} мм)")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "physics_calc.png"))
    plt.close(fig)


if __name__ == "__main__":
    report()
    figure()
