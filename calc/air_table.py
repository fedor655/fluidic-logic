"""Пневматическая «таблица ответов»: хватит ли давления и воздуха.

Слой: сопла A бьют вдоль X, сопла B — вдоль Y, пара (A, B) встречается в своём узле, слитая струя
уходит по диагонали в приёмник. Вход — «сопло-заслонка»: дроссель -> камера -> отверстие под палец + сопло.
Открытое отверстие = вход выключен, но воздух через дроссель всё равно уходит.

Модель (не CFD):
  * отверстия — изоэнтропическое истечение с коэффициентом расхода C;
  * дальнее поле круглой турбулентной струи: Uc = K*sqrt(J/rho)/x, K = B*sqrt(4/pi), B = 6.0,
    полуширина r_1/2 = S*x, S = 0.096 (Pope, Turbulent Flows; Hussein и др. 1994);
  * встреча под 90°: импульс складывается векторно (sqrt(2)*J), дальше — такая же струя;
  * приёмник отдаёт свистку долю ETA динамического давления на оси (допущение).
Точность такой оценки — десятки процентов, выводы ниже держатся на разнице в разы.

python calc/air_table.py
"""
import math

GAMMA, R_AIR, T0, PA = 1.4, 287.0, 293.0, 101325.0
RHO = PA / (R_AIR * T0)
C = 0.85                      # расход отверстия (допущение)
B, S = 6.0, 0.096
K = B * math.sqrt(4 / math.pi)
ETA = 0.6                     # доля давления, доходящая до свистка (допущение)
HOLE = 5.0                    # отверстие под палец, мм
REST = 1.5                    # площадь дросселя / суммарная площадь сопел за ним


def area(d_mm):
    return math.pi * (d_mm * 1e-3) ** 2 / 4


def mdot(a, up, dn):
    """Массовый расход через отверстие (абсолютные давления, Па)."""
    if up <= dn:
        return 0.0
    r = max(dn / up, (2 / (GAMMA + 1)) ** (GAMMA / (GAMMA - 1)))
    f = 2 * GAMMA / ((GAMMA - 1) * R_AIR * T0) * (r ** (2 / GAMMA) - r ** ((GAMMA + 1) / GAMMA))
    return C * a * up * math.sqrt(f)


def thrust(a, up):
    """Поток импульса струи, Н."""
    r = max(PA / up, (2 / (GAMMA + 1)) ** (GAMMA / (GAMMA - 1)))
    u = math.sqrt(2 * GAMMA * R_AIR * T0 / (GAMMA - 1) * (1 - r ** ((GAMMA - 1) / GAMMA)))
    return mdot(a, up, PA) * u + max(r * up - PA, 0.0) * a


def chamber(a_rest, a_out, ps):
    """Давление в камере входа: дроссель a_rest кормит выходы суммарной площадью a_out."""
    lo, hi = PA, ps
    for _ in range(80):
        mid = (lo + hi) / 2
        if mdot(a_rest, ps, mid) > mdot(a_out, mid, PA):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def lpm(m):
    return m / RHO * 6e4


def signal(j_thrust, n, pitch, margin=1.0):
    """Динамическое давление слитой струи у самого дальнего приёмника (узел N, N)."""
    x = (margin + n - 1) * pitch + math.sqrt(2) * pitch / 2
    return 0.5 * K ** 2 * math.sqrt(2) * j_thrust / (x * 1e-3) ** 2


def leak(j_thrust, n, pitch, margin=1.0):
    """Худшая засветка приёмника одиночной струёй: он в pitch/2 от её оси и повёрнут на 45°."""
    worst = 0.0
    for k in range(n):
        x = (margin + k + 0.5) * pitch
        q = 0.5 * K ** 2 * j_thrust / (x * 1e-3) ** 2 * math.exp(-2 * math.log(2) * (0.5 * pitch / (S * x)) ** 2)
        worst = max(worst, 0.5 * q)
    return worst


def layer(d, ps_kpa, n, pitch, fan_a=1, rows_b=1):
    """fan_a — сколько сопел кормит одна кнопка A, rows_b — сколько рядов кнопок B под давлением."""
    ps, an, ah = PA + ps_kpa * 1e3, area(d), area(HOLE)
    p_on = chamber(REST * an, an, ps)                       # закрыто пальцем
    p_off = chamber(REST * an, an + ah, ps)                 # открыто
    j_on, j_off = thrust(an, p_on), thrust(an, p_off)
    m_on, m_off = mdot(REST * an, ps, p_on), mdot(REST * an, ps, p_off)
    active = (fan_a + 1) * m_on
    idle = ((n - 1) * fan_a + n * rows_b - 1) * m_off
    return dict(sig=ETA * signal(j_on, n, pitch), leak=ETA * leak(j_on, n, pitch), off=j_off / j_on,
                active=lpm(active), total=lpm(active + idle))


def min_nozzle(ps_kpa, n, pitch, need):
    lo, hi = 0.05, 8.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if layer(mid, ps_kpa, n, pitch)["sig"] < need else (lo, mid)
    return hi


if __name__ == "__main__":
    print("1) Что я обещал: куб 1-4, четыре слоя, сопла 1.2 мм, шаг 12 мм, 3-5 кПа, «20-30 л/мин»")
    for ps in (3, 4, 5):
        r = layer(1.2, ps, 4, 12.0, fan_a=4, rows_b=4)
        print(f"   {ps} кПа: у дальнего свистка {r['sig']:5.0f} Па; струи {r['active']:4.0f} л/мин, "
              f"со всеми открытыми отверстиями {r['total']:4.0f} л/мин")
    need = 500.0
    print(f"\n2) Сколько нужно, чтобы дать свистку {need:.0f} Па в самом дальнем узле (шаг 12 мм)")
    print("   N  питание  сопло   куб целиком (общий ряд A, 4 ряда B)   один слой со своим вводом")
    for n in (2, 3, 4, 5):
        for ps in (20, 50, 100):
            d = min_nozzle(ps, n, 12.0, need)
            cube, one = layer(d, ps, n, 12.0, 4, 4), layer(d, ps, n, 12.0)
            print(f"   {n}  {ps:4d} кПа  {d:4.2f} мм  {cube['total']:10.0f} л/мин {'':21s} {one['total']:5.0f} л/мин")
    print("\n3) Чужая струя против своей (отношение давлений, от сопла и питания не зависит)")
    for n in (2, 3, 4, 5, 6, 8):
        r = layer(1.0, 50, n, 12.0)
        print(f"   N={n}: сигнал/засветка = {r['sig'] / r['leak']:7.1f};  импульс при открытом отверстии {100 * r['off']:.1f} %")
    print("\n4) Один слой со своим вводом, питание 50 кПа, 500 Па у дальнего свистка: что даёт мелкий шаг")
    for n in (2, 3, 4):
        for pitch in (8.0, 10.0, 12.0):
            d = min_nozzle(50, n, pitch, need)
            r = layer(d, 50, n, pitch)
            print(f"   1..{n}, шаг {pitch:4.0f} мм: сопло {d:4.2f} мм, всего {r['total']:4.0f} л/мин, "
                  f"из них в струи {r['active']:3.0f}")
    print("\n5) Дроссель: общий расход при той же силе сигнала (1..4, шаг 12, 50 кПа)")
    for k in (0.7, 1.0, 1.5, 2.0, 3.0):
        REST = k
        print(f"   дроссель/сопло = {k:3.1f}: {layer(min_nozzle(50, 4, 12.0, need), 50, 4, 12.0)['total']:4.0f} л/мин")
