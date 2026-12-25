"""Сколько разных ответов бывает у четырёх действий и на что хватает «логарифмической» таблицы.

python calc/scope.py
"""
import math
from fractions import Fraction


def results(n):
    r = range(1, n + 1)
    return dict(add={a + b for a in r for b in r}, sub={a - b for a in r for b in r},
                mul={a * b for a in r for b in r}, div={a // b for a in r for b in r if a % b == 0},
                frac={Fraction(a, b) for a in r for b in r if a % b})


if __name__ == "__main__":
    print("Разные ответы (= разные ноты) для чисел 1..N")
    print("    N   сумм  разн.  произв.  целых частных | всего целых | дробных частных")
    for n in (3, 4, 5, 9, 50):
        q = results(n)
        ints = q["add"] | q["sub"] | q["mul"] | q["div"]
        print(f"   {n:2d}  {len(q['add']):4d}  {len(q['sub']):4d}  {len(q['mul']):5d}  {len(q['div']):8d}       "
              f"| {len(ints):6d}      | {len(q['frac']):5d}")
    print("   N=4, целые:", sorted(results(4)["add"] | results(4)["sub"] | results(4)["mul"] | results(4)["div"]))

    print("\nКлетки: «матрица» требует N*N приёмников на действие, «сумма по месту встречи» — 2N-1")
    for n in (4, 9, 50):
        print(f"   N={n}: {n * n} против {2 * n - 1}")

    print("\nУмножение через логарифмы: высота сопла ~ ln(числа), место встречи ~ ln(a*b)")
    for n in (3, 4, 5, 6):
        v = sorted({a * b for a in range(1, n + 1) for b in range(1, n + 1)})
        gaps = [(math.log(b / a), a, b) for a, b in zip(v, v[1:])]
        g, a, b = min(gaps)
        print(f"   1..{n}: теснее всего {a} и {b}; при 9 мм между ними весь ряд щелей займёт {9 * math.log(v[-1]) / g:4.0f} мм")
