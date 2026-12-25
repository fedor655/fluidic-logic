"""Водяная «таблица сложения»: точность формулы и её слабое место.

Струи слева z = h_i - (x + L/2)^2 / (4H'), справа z = g_j - (L/2 - x)^2 / (4H'), где H' = Cv^2 * H.
Это одна и та же парабола, сдвинутая и отражённая, поэтому квадраты сокращаются:
    x_встречи = 2 * H' * (h_i - g_j) / L
Ускорение g и плотность не входят. Зато входит Cv — коэффициент скорости напечатанного сопла.

python calc/water_table.py
"""
import math
import random

N, H, L, PITCH, WALL = 3, 60.0, 78.0, 9.0, 1.6      # как в water-calculator
CV_DESIGN = 0.90                                       # ПРИНЯТО при проектировании, не измерено
DELTA = PITCH * L / (2 * CV_DESIGN ** 2 * H)


def formula(dh, cv=CV_DESIGN, h=H, l=L):
    return 2 * cv ** 2 * h * dh / l


def by_integration(dh, cv, h, l, g, dt=2e-6):
    """Независимая проверка: летим шагами по времени, ищем пересечение траекторий."""
    u = cv * math.sqrt(2 * g * h * 1e-3) * 1e3

    def path(x0, z0, sign):
        pts, t, vz, z, x = [], 0.0, 0.0, z0, x0
        while abs(x - x0) <= l:
            pts.append((x, z))
            z += vz * dt - 0.5 * g * 1e3 * dt * dt
            vz -= g * 1e3 * dt
            x += sign * u * dt
        return pts

    a, b = path(-l / 2, dh, 1), path(l / 2, 0.0, -1)[::-1]
    n = min(len(a), len(b))
    for k in range(1, n):
        d0, d1 = a[k - 1][1] - b[k - 1][1], a[k][1] - b[k][1]
        if d0 * d1 <= 0:
            return a[k - 1][0] + (a[k][0] - a[k - 1][0]) * d0 / (d0 - d1)
    return float("nan")


if __name__ == "__main__":
    random.seed(1)
    worst = 0.0
    for _ in range(40):
        cv, h, l = random.uniform(0.7, 1.0), random.uniform(30, 90), random.uniform(50, 100)
        g = random.choice((1.62, 3.71, 9.81, 24.8))
        dh = random.uniform(-0.45, 0.45) * l * l / (2 * cv ** 2 * h)
        worst = max(worst, abs(by_integration(dh, cv, h, l, g, 1e-5) - formula(dh, cv, h, l)))
    print(f"формула против пошагового полёта: 40 случайных установок, g от Луны до Юпитера -> расхождение до {worst:.4f} мм")

    half = PITCH / 2 - WALL / 2
    print(f"\nшаг сопел {DELTA:.2f} мм, щель ±{half:.1f} мм от своей оси. Где окажутся суммы, если Cv не {CV_DESIGN}:")
    for cv in (0.78, 0.82, 0.84, 0.86, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98):
        got = []
        for k in range(2 * N + 1):
            x = formula((k - N) * DELTA, cv) / PITCH + N
            near = round(x)
            got.append(str(near) if abs(x - near) * PITCH < half else "ребро")
        shift = abs(formula(N * DELTA, cv) - N * PITCH)
        ok = got == [str(k) for k in range(2 * N + 1)]
        print(f"   Cv={cv:.2f}: 0..6 -> {' '.join(got):28s} сдвиг крайних {shift:4.1f} мм  {'верно' if ok else 'ОШИБКИ'}")
    lo = CV_DESIGN * math.sqrt(1 - half / (N * PITCH))
    hi = CV_DESIGN * math.sqrt(1 + half / (N * PITCH))
    print(f"   работает только при Cv от {lo:.3f} до {hi:.3f} (струя без толщины)")

    u = CV_DESIGN * math.sqrt(2 * 9.81 * H * 1e-3)
    t = L * 1e-3 / u / 2
    th = math.atan2(u, 9.81 * t)                         # половина угла встречи
    v = math.hypot(u, 9.81 * t)
    we = 1000 * v * v * 1.5e-3 / 0.072
    f = lambda p: math.sin(th) ** 3 / (1 - math.cos(p) * math.cos(th)) ** 2
    n = 3600
    up = sum(f(2 * math.pi * k / n) for k in range(n) if n / 4 < k < 3 * n / 4) / sum(f(2 * math.pi * k / n) for k in range(n))
    print(f"\nлист при встрече под {2 * math.degrees(th):.0f}° (Hasson-Peck + Taylor, оценка): вверх {100 * up:.0f} % воды, "
          f"край листа: вверх {we / 2 * 1.5 * f(math.pi):.0f} мм, вбок {we / 2 * 1.5 * f(math.pi / 2):.0f} мм")
