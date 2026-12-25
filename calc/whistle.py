"""Обмер плоского двойного свистка по STL и оценка тона и давления.

Сама модель свистка в репозиторий не входит — путь к ней передаётся аргументом.
  python calc/whistle.py путь/к/Silfet.stl
Ожидается свисток, лежащий плашмя (толщина по Z), трубки вдоль Y, щели снизу.
"""
import math
import sys

import numpy as np
import trimesh

C_SND, RHO = 343.0, 1.2


def solid_runs(mesh, origin, direction, length):
    """Отрезки материала вдоль луча: [(от, до), ...] в мм от начала луча."""
    hits, _, _ = mesh.ray.intersects_location([origin], [direction], multiple_hits=True)
    d = np.unique(np.round(np.sort((hits - origin) @ np.asarray(direction, float)), 3)).tolist()
    return [(a, b) for a, b in zip(d[::2], d[1::2]) if b <= length + 1]


def gaps(runs):
    return [(round(a1, 2), round(b0, 2), round(b0 - a1, 2)) for (_, a1), (b0, _) in zip(runs, runs[1:])]


if __name__ == "__main__":
    m = trimesh.load(sys.argv[1])
    m.apply_translation(-(m.bounds[0] + m.bounds[1]) / 2)
    ex = [float(v) for v in m.extents]
    print("габарит", [round(v, 2) for v in ex])
    x0 = -ex[0] / 2 - 1

    def across(y):
        return [(a + x0, b + x0) for a, b in solid_runs(m, [x0, y, 0.013], [1, 0, 0], ex[0] + 2)]

    def along(x):
        y0 = -ex[1] / 2 - 1
        return [(a + y0, b + y0) for a, b in solid_runs(m, [x, y0, 0.013], [0, 1, 0], ex[1] + 2)]

    print("поперёк, у щелей   (y=-15): пустоты", gaps(across(-15.0)))
    print("поперёк, у трубок  (y=0):   пустоты", gaps(across(0.0)))
    left, right = along(-3.0), along(3.0)
    print("вдоль левой трубки  (x=-3): материал", [(round(a, 2), round(b, 2)) for a, b in left])
    print("вдоль правой трубки (x=+3): материал", [(round(a, 2), round(b, 2)) for a, b in right])
    wall = along(-6.6)
    print("вдоль боковой стенки (x=-6.6): материал", [(round(a, 2), round(b, 2)) for a, b in wall])
    z = solid_runs(m, [-3.0, 0.0, -ex[2]], [0, 0, 1], 3 * ex[2])
    print("толщина в трубке (по z): материал", [(round(a - ex[2], 2), round(b - ex[2], 2)) for a, b in z])

    slot = min(g[2] for g in gaps(across(-15.0)))
    depth = z[1][0] - z[0][1]
    mouth_lo = wall[0][1]
    lip = min(a for a, _ in along(-5.6)[1:])               # острая кромка губы — у самой трубки
    cut = lip - mouth_lo
    width = max(g[2] for g in gaps(across(0.0)))
    print(f"\nщель {slot:.2f} x {depth:.2f} мм, окно (щель -> губа) {cut:.2f} мм, трубка {width:.2f} x {depth:.2f} мм")
    corr = 2.3 * (width * depth / math.pi) / math.sqrt(depth * cut)          # Ingerslev, Frobenius (1947)
    tones = []
    for name, tube in (("левая", left), ("правая", right)):
        end = tube[1][0]
        lo = C_SND / (4 * (end - mouth_lo + corr) * 1e-3)
        hi = C_SND / (4 * (end - lip + corr) * 1e-3)
        tones.append((lo, hi))
        print(f"  {name}: до дна от щели {end - mouth_lo:.1f} мм, от губы {end - lip:.1f} мм -> {lo:.0f}..{hi:.0f} Гц")
    print(f"  разница тонов {abs(tones[1][0] - tones[0][0]):.0f}..{abs(tones[1][1] - tones[0][1]):.0f} Гц (трель)")
    print("  давление на щели по числу Изинга I = V/f*sqrt(h/W^3):")
    for f in (np.mean(tones[0]), 2000.0, 1500.0):
        row = []
        for i in (1.0, 2.0):
            v = i * f * math.sqrt((cut * 1e-3) ** 3 / (slot * 1e-3))
            row.append(f"I={i:.0f}: {0.5 * RHO * v * v:5.0f} Па, {v * slot * depth * 1e-6 * 6e4:4.1f} л/мин")
        print(f"    {f:5.0f} Гц  " + ";  ".join(row))
