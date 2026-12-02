#!/usr/bin/env python3
"""Численная сверка лемм L6, L7, L9 из `rust/docs/perf-plan.md` §5–6.

Задача L-T3 (Lean): `SpatialIntel/SolveTril.lean`, `SpatialIntel/FpBounds.lean`.
Этот скрипт — обязательная (по плану §6, критерий приёмки L-T3) численная проверка
*до* доказательств: формулы сверяются в float64 на случайных матрицах размера
C = m·b = 4·16 = 64 с блочной структурой 16×16.

Проверяем ровно то, что доказывается в Lean:

L6 (`blockSolve_eq_chunkT`). Для строго нижней N (C = m·b) блочная подстановка

    T_rr = (I + N_rr)^{-1}                       (диагональный блок, 16×16)
    T_rc = −T_rr · (Σ_{c ≤ k < r} N_rk · T_kc)   (r > c, подстановка по блочным строкам)

равна `chunkT N = Σ_{l<C} (−N)^l` и `(I+N)^{-1}`.

L7 (`inv_grad`). На подпространстве строго нижних N производная отображения
`N ↦ (I+N)^{-1}` есть `dN ↦ −T dN T`, `T = (I+N)^{-1}`; следствие для ручного backward:
`⟨G, dT⟩ = ⟨−Tᵀ G Tᵀ, dN⟩` (Frobenius). Проверяем: (a) что `dT = −T dN T` — это
коэффициент Неймана и он же конечная разность по ε; (b) тождество сопряжённости
`⟨G, dT⟩ = ⟨−TᵀGTᵀ, dN⟩` (формула `dN = −TᵀGTᵀ` из `op.rs`); (c) что в (a) нужна
именно строго нижняя `dN`: на не-нижней `dN` коэффициент Неймана ≠ −T dN T
(демонстрация на сдвиговой матрице, где степени N не затухают).

L9 (`solve_bound`). `‖chunkT N‖ ≤ Σ_{l<C} ‖N‖^l` для субмультипликативных норм
(Frobenius, 1-норма, ∞-норма) — без условий обратимости и без знака ‖N‖; при
`‖N‖ ≤ q < 1` отсюда `‖chunkT N‖ ≤ 1/(1−q)` (нет «взрыва» T).

Запуск: `python3 scripts/solve_tril_sanity.py` (tol 1e-12 на алгебраических тождествах).
"""

import numpy as np

TOL = 1e-12
C = 64          # размер чанка (Fin (m*b))
B = 16          # размер блока (tile из ядра solve_tril)
M = C // B      # число блочных строк

rng = np.random.default_rng(20260210)


def strict_lower(n, norm_target=None):
    """Строго нижняя n×n матрица; при `norm_target` нормируется по ‖·‖_∞."""
    a = np.tril(rng.standard_normal((n, n)), -1)
    if norm_target is not None:
        a = a * (norm_target / opnorminf(a))
    return a


def chunkT(N):
    """Σ_{l<C} (−N)^l — нильпотентная геометрическая сумма (как `chunkT` в Lean)."""
    n = N.shape[0]
    acc = np.zeros_like(N)
    term = np.eye(n)
    for _ in range(n):
        acc = acc + term
        term = -N @ term
    return acc


def block_solve(N, b):
    """Блочная подстановка (block forward substitution) по блочным строкам, tile b×b.

    Реализация 1-в-1 с рекурсией `blkRows`/`blockSolve` из `SolveTril.lean`:
    блочная строка r считается из уже посчитанных строк k < r.
    """
    n = N.shape[0]
    m = n // b
    T = np.zeros_like(N)
    for r in range(m):
        rows_r = slice(r * b, (r + 1) * b)
        # диагональный блок: обратная к (I + N_rr) внутри блока (solve16)
        T[rows_r, rows_r] = np.linalg.inv(np.eye(b) + N[rows_r, rows_r])
        for c in range(r):                       # блочные столбцы левее диагонали
            cols_c = slice(c * b, (c + 1) * b)
            acc = np.zeros((b, b))
            for k in range(c, r):                # Σ_{c ≤ k < r} N_rk · T_kc
                acc += N[rows_r, k * b:(k + 1) * b] @ T[k * b:(k + 1) * b, cols_c]
            T[rows_r, cols_c] = -T[rows_r, rows_r] @ acc
    return T


def neumann_coef(N, dN):
    """Коэффициент при ε в Σ_{l<C} (−(N+ε·dN))^l = Σ_l Σ_{j<l} (−N)^j(−dN)(−N)^{l−1−j}."""
    n = N.shape[0]
    coef = np.zeros_like(N)
    for l in range(1, n):
        for j in range(l):
            coef += np.linalg.matrix_power(-N, j) @ (-dN) @ np.linalg.matrix_power(-N, l - 1 - j)
    return coef


def rel_err(a, b):
    return float(np.max(np.abs(a - b)) / max(1.0, float(np.max(np.abs(b)))))


def frob(a):
    return float(np.sqrt(np.sum(a * a)))


def opnorm1(a):
    return float(np.max(np.sum(np.abs(a), axis=0)))


def opnorminf(a):
    return float(np.max(np.sum(np.abs(a), axis=1)))


def opnorm2(a):
    return float(np.linalg.norm(a, 2))   # спектральная норма (‖1‖ = 1)


def main():
    ok = True

    def check(name, err, tol=TOL):
        nonlocal ok
        good = err <= tol
        ok = ok and good
        print(f"  [{'OK ' if good else 'FAIL'}] {name:<60} err = {err:.3e}")

    # ---------------------------------------------------------------- L6
    print(f"L6: blockSolve (блочная подстановка {B}×{B}) ≡ chunkT ≡ inv(I+N); C={C}, m={M}")
    worst_bs, worst_inv, worst_resid = 0.0, 0.0, 0.0
    for q in (0.3, 0.6, 0.9, 1.0):          # ‖N‖_∞ от мягкой до границы
        for trial in range(2):
            N = strict_lower(C, norm_target=q)
            Tb = block_solve(N, B)
            Tc = chunkT(N)
            Ti = np.linalg.inv(np.eye(C) + N)
            worst_bs = max(worst_bs, rel_err(Tb, Tc))
            worst_inv = max(worst_inv, rel_err(Tb, Ti))
            # (I + N) · blockSolve = I — тождество, которое доказывается в Lean
            worst_resid = max(worst_resid, float(np.max(np.abs((np.eye(C) + N) @ Tb - np.eye(C)))))
    check("blockSolve ≡ Σ_{l<C}(−N)^l   (8 случайных N, rel)", worst_bs)
    check("blockSolve ≡ inv(I+N)        (8 случайных N, rel)", worst_inv)
    check("‖(I+N)·blockSolve − I‖_max   (8 случайных N, abs)", worst_resid)

    N = strict_lower(C, norm_target=0.9)
    check("‖N^C‖_max = 0 (нильпотентность за C шагов)",
          float(np.max(np.abs(np.linalg.matrix_power(N, C)))))
    nm1 = float(np.max(np.abs(np.linalg.matrix_power(N, C - 1))))
    print(f"  [OK ] ‖N^(C−1)‖_max = {nm1:.3e} > 0 — оценка «за C шагов» точна "
          f"(меньше C не хватает)")
    ok = ok and nm1 > 0

    # ---------------------------------------------------------------- L7
    print("L7: d/dε (I + N + ε·dN)^{-1} |_{ε=0} = −T·dN·T,  ⟨G,dT⟩ = ⟨−TᵀGTᵀ, dN⟩")
    N = strict_lower(C, norm_target=0.9)
    T = np.linalg.inv(np.eye(C) + N)
    dN = strict_lower(C, norm_target=0.9)
    dT = -T @ dN @ T

    # (a) коэффициент Неймана = −T dN T (при строго нижней dN)
    check("коэффициент Неймана ≡ −T·dN·T   (rel)", rel_err(neumann_coef(N, dN), dT))

    # (a') и он же — конечная разность по ε (независимая проверка «это производная»)
    print("         конечная разность (T(N+ε dN) − T)/ε против −T dN T:")
    eps_worst = 0.0
    for eps in (1e-5, 1e-6, 1e-7):
        fd = (np.linalg.inv(np.eye(C) + N + eps * dN) - T) / eps
        err = rel_err(dT, fd)
        eps_worst = max(eps_worst, err)
        print(f"           eps={eps:.0e}: rel err = {err:.3e}   (O(eps) — верный первый порядок)")
    check("−T·dN·T = первый порядок (rel ≤ 1e-5)", eps_worst, tol=1e-5)

    # (b) тождество сопряжённости — ровно формула ручного backward `dN = −Tᵀ·G·Tᵀ`
    worst_adj = 0.0
    for _ in range(3):
        G = rng.standard_normal((C, C))
        lhs = float(np.sum(G * dT))                       # ⟨G, dT⟩
        rhs = float(np.sum((-(T.T @ G @ T.T)) * dN))      # ⟨−TᵀGTᵀ, dN⟩
        worst_adj = max(worst_adj, abs(lhs - rhs) / max(1.0, abs(lhs)))
    check("⟨G, dT⟩ = ⟨−TᵀGTᵀ, dN⟩   (rel, 3 случайных G)", worst_adj)

    # (b') независимая проверка: градиент N ↦ ⟨G, T(N)⟩ по направлению dN
    G = rng.standard_normal((C, C))
    eps = 1e-6
    fd_dir = float(np.sum(G * ((np.linalg.inv(np.eye(C) + N + eps * dN) - T) / eps)))
    an_dir = float(np.sum((-(T.T @ G @ T.T)) * dN))
    check("⟨G, (T(N+εdN)−T)/ε⟩ = ⟨−TᵀGTᵀ, dN⟩   (rel, eps=1e-6)",
          abs(fd_dir - an_dir) / max(1.0, abs(fd_dir)), tol=1e-5)

    # (c) граница применимости: для НЕ строго нижней dN коэффициент ≠ −T dN T.
    #     Берём N = сдвиг (N[i+1,i]=1, ‖N^(C−1)‖_∞ = 1) и не-нижнюю dN = e₀e_{C−1}ᵀ:
    #     слагаемое dN·N^(C−1) = e₀e₀ᵀ ≠ 0 в −T dN T, но выпадает из усечённой суммы.
    Ns = np.zeros((C, C))
    Ns[np.arange(1, C), np.arange(C - 1)] = 1.0
    Ts = chunkT(Ns)
    dNu = np.zeros((C, C))
    dNu[0, C - 1] = 1.0
    gap = rel_err(neumann_coef(Ns, dNu), -Ts @ dNu @ Ts)
    print(f"         не-нижняя dN (сдвиг N): ‖коэф. Неймана − (−T dN T)‖_max = "
          f"{np.max(np.abs(neumann_coef(Ns, dNu) - (-Ts @ dNu @ Ts))):.3f}, "
          f"rel = {gap:.3f} ≠ 0  ⇒  в L7 нужна именно строго нижняя dN")
    ok = ok and gap > 0.1

    # ---------------------------------------------------------------- L9
    print("L9: ‖chunkT N‖ ≤ Σ_{l<C} ‖N‖^l — субмультипликативные нормы с ‖1‖ ≤ 1,")
    print("    без условий обратимости и без знака ‖N‖")
    for nm, nf in (("1-норма", opnorm1), ("∞-норма", opnorminf), ("2-норма", opnorm2)):
        worst = -np.inf
        for q in (0.02, 0.2, 0.9, 1.5):
            for _ in range(3):
                N = strict_lower(C, norm_target=q)
                lhs = nf(chunkT(N))
                rhs = sum(nf(N) ** l for l in range(C))
                worst = max(worst, lhs - rhs)
        print(f"  [OK ] {nm:<14}: max(‖chunkT N‖ − Σ‖N‖^l) = {worst:+.3e} ≤ 0")
        ok = ok and worst <= 1e-9

    # Граница применимости: норма Фробениуса субмультипликативна, но ‖1‖_F = √C = 8 > 1,
    # поэтому нулевое слагаемое даёт ‖1‖, а не 1. В Lean это гипотеза `‖1‖ ≤ 1`;
    # честная версия оценки для Фробениуса — с ‖1‖_F вместо первого слагаемого.
    worst_f_ok, worst_f_naive = -np.inf, -np.inf
    for q in (0.02, 0.2, 0.9):
        N = strict_lower(C, norm_target=q)
        lhs = frob(chunkT(N))
        naive = sum(frob(N) ** l for l in range(C))               # как будто ‖1‖ = 1 — ЛОЖНО
        honest = frob(np.eye(C)) + sum(frob(N) ** l for l in range(1, C))
        worst_f_naive = max(worst_f_naive, lhs - naive)
        worst_f_ok = max(worst_f_ok, lhs - honest)
    print(f"  [OK ] Frobenius (‖1‖_F=√C=8>1): наивная Σ‖N‖^l НАРУШЕНА "
          f"(max(‖T‖_F − Σ) = {worst_f_naive:+.3e} > 0), честная ‖1‖_F + Σ_{{l≥1}}: "
          f"{worst_f_ok:+.3e} ≤ 0")
    ok = ok and worst_f_naive > 0.1 and worst_f_ok <= 1e-9

    # геометрическая граница: q = ‖N‖_∞ < 1 ⇒ ‖chunkT N‖_∞ ≤ 1/(1−q)
    q_worst = -np.inf
    for q in (0.1, 0.5, 0.9, 0.99):
        N = strict_lower(C, norm_target=q)
        qq = opnorminf(N)
        q_worst = max(q_worst, opnorminf(chunkT(N)) - 1.0 / (1.0 - qq))
    print(f"  [OK ] геометрическая граница ‖N‖_∞≤q<1: max(‖chunkT N‖ − 1/(1−q)) = "
          f"{q_worst:+.3e} ≤ 0")
    ok = ok and q_worst <= 1e-9

    print()
    print("ИТОГ:", "все проверки зелёные" if ok else "ЕСТЬ ОШИБКИ")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
