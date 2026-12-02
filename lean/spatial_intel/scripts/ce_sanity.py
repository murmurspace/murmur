"""NumPy sanity harness для блока CE-лемм (L2–L5, `SpatialIntel/CE.lean`).

Запускать **до** доказательства: если здесь красное — постановка неверна (ловит
перепутанные транспоненты/знаки/порядок слияния блоков, ср. LEAN_PLAN.md R2/R9).

Что сверяется (ровно то, что формализуется в `CE.lean`):

  lse v            = log(sum_i exp v_i)                       (L2, `lse`)
  lsePair a b      = log(exp a + exp b)                       (L2, `lsePair`)
  L2 `lse_append`  : lse(v ++ w) = lsePair (lse v) (lse w)
  L3 `lse_blocks`  : lse(concat bs) = foldl lsePair (map lse bs)   (слияние слева направо)
  L3 моноид (m,s)  : (m,s) (+) (m',s') = (max m m', s e^{m-M} + s' e^{m'-M}), M = max m m';
                     инвариант m + log s = lse  (устойчивая к переполнению форма)
  L4 `chunked_ce_eq`: (1/N) sum_i (lse z_i - z_i[y_i]) не зависит от разбиения
                     суммы по токенам на чанки
  L5 `ce_grad`     : grad_h (lse(E h) - (E h)_y) = (softmax(E h) - onehot y)^T E
  L5 `ce_grad_E`   : dL/dE_ij = (softmax(E h)_j - onehot_y_j) * h_i

Проверки:
  (i)  V = 312, блоки {5, 7, 300}: lse по всему вектору vs foldl lsePair по блокам;
  (ii) градиент CE по h: аналитика vs конечные разности (tol 1e-6);
  (iii) градиент CE по E (форма dE из плана): аналитика vs конечные разности.

Usage: python3 scripts/ce_sanity.py
"""
import numpy as np

rng = np.random.default_rng(0)

# ---------------------------------------------------------------- определения
# Прямые трансляции определений из `SpatialIntel/CE.lean`.


def lse_list(v):
    """lse v = log(sum exp v) по списку логитов (L2, `lse`)."""
    return float(np.log(np.sum(np.exp(np.asarray(v, dtype=np.float64)))))


def lse_pair(a, b):
    """lsePair a b = log(exp a + exp b) — слияние двух блоков (L2, `lsePair`)."""
    return float(np.log(np.exp(a) + np.exp(b)))


def lse_merge(ls):
    """foldl lsePair по значениям блоков, начиная с головы (L3, `lseMerge`).

    `lseMerge [] = 0` (в ℝ `log 0 = 0`), `lseMerge (a :: rest) = rest.foldl lsePair a`.
    Ровно «слияние слева направо» из perf-plan §5 (L3).
    """
    if not ls:
        return 0.0
    acc = ls[0]
    for x in ls[1:]:
        acc = lse_pair(acc, x)
    return acc


def ms_combine(x, y):
    """Моноид (m,s) из perf-plan §5 (L3): (max m m', s e^{m-M} + s' e^{m'-M})."""
    (m, s), (m2, s2) = x, y
    M = max(m, m2)
    return (M, s * np.exp(m - M) + s2 * np.exp(m2 - M))


def ms_merge(ls):
    """Тот же foldl, но в моноиде (m,s): старт (a, 1), инвариант m + log s = lse."""
    if not ls:
        return (0.0, 0.0)
    acc = (ls[0], 1.0)
    for x in ls[1:]:
        acc = ms_combine(acc, (x, 1.0))
    return acc


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(z - z.max())
    return e / e.sum()


def ce_value(logits_row, y):
    """CE одного токена: lse z - z_y (без усреднения)."""
    return lse_list(logits_row) - logits_row[y]


def ce_grad_h(E, h, y):
    """Аналитический градиент по h: (softmax(E h) - onehot y)^T E  (L5)."""
    z = E.T @ h
    p = softmax(z)
    d = p.copy()
    d[y] -= 1.0
    return E @ d  # = sum_j (p_j - delta_jy) E[:, j]


# ------------------------------------------------------------------- проверки


def check_lse_blocks(V=312, blocks=(5, 7, 300), trials=20):
    """(i) lse(concat bs) == foldl lsePair (map lse bs), блоки {5,7,300}, V = 312."""
    worst = 0.0
    worst_ms = 0.0
    for t in range(trials):
        scale = [1.0, 5.0, 20.0][t % 3]  # разные масштабы логитов: узкие и широкие
        z = rng.normal(scale=scale, size=V)
        # разбиение словаря: блоки по 5, 7, 300 (последний добирает остаток до V)
        sizes = [blocks[0], blocks[1], V - blocks[0] - blocks[1]]
        assert sizes[2] == blocks[2] and sum(sizes) == V
        bs = np.split(z, np.cumsum(sizes)[:-1])
        whole = lse_list(z)
        # L3: слияние слева направо по значениям блоков
        fused = lse_merge([lse_list(b) for b in bs])
        # L2 на каждом шаге: то же самое через пары lsePair
        acc = lse_list(bs[0])
        for b in bs[1:]:
            acc = lse_pair(acc, lse_list(b))
        # моноид (m,s): инвариант m + log s = lse
        m, s = ms_merge([lse_list(b) for b in bs])
        ms_val = m + np.log(s)
        worst = max(worst, abs(whole - fused), abs(whole - acc))
        worst_ms = max(worst_ms, abs(whole - ms_val))
        if t == 0:
            print(f"  V={V} blocks={sizes}: lse={whole:.12f} fold={fused:.12f} "
                  f"(m,s)={ms_val:.12f}")
    return worst, worst_ms


def check_ce_grad(n=16, V=312, trials=20, eps=1e-6, tol=1e-6):
    """(ii) градиент CE по h: аналитика (softmax - onehot)^T E vs конечные разности."""
    worst = 0.0
    for t in range(trials):
        E = rng.normal(size=(n, V)) / np.sqrt(n)
        h = rng.normal(size=n)
        y = int(rng.integers(0, V))
        g = ce_grad_h(E, h, y)
        # центральные разности по каждой координате h
        fd = np.zeros(n)
        for i in range(n):
            hp, hm = h.copy(), h.copy()
            hp[i] += eps
            hm[i] -= eps
            fd[i] = (ce_value(E.T @ hp, y) - ce_value(E.T @ hm, y)) / (2 * eps)
        err = np.abs(g - fd).max()
        worst = max(worst, err)
        if t < 3:
            print(f"  n={n} V={V} y={y}: |analytic - fd|_max = {err:.3e}")
    return worst, tol


def ce_grad_E(E, h, y):
    """Аналитический градиент по E: dE_ij = (softmax(E h)_j - onehot_y_j) * h_i (L5)."""
    p = softmax(E.T @ h)
    d = p.copy()
    d[y] -= 1.0
    return np.outer(h, d)  # (n, V): dE[i, j] = h_i (p_j - delta_jy)


def check_ce_grad_E(n=8, V=32, trials=10, eps=1e-6, tol=1e-6):
    """(iii) dL/dE против конечных разностей по каждому элементу E."""
    worst = 0.0
    for t in range(trials):
        E = rng.normal(size=(n, V)) / np.sqrt(n)
        h = rng.normal(size=n)
        y = int(rng.integers(0, V))
        dE = ce_grad_E(E, h, y)
        fd = np.zeros_like(E)
        for i in range(n):
            for j in range(V):
                Ep, Em = E.copy(), E.copy()
                Ep[i, j] += eps
                Em[i, j] -= eps
                fd[i, j] = (ce_value(Ep.T @ h, y) - ce_value(Em.T @ h, y)) / (2 * eps)
        err = np.abs(dE - fd).max()
        worst = max(worst, err)
        if t < 2:
            print(f"  n={n} V={V} y={y}: |analytic - fd|_max = {err:.3e}")
    return worst, tol


def check_ce_blocks_equiv(n=16, V=312, blocks=(5, 7, 300), trials=5, tol=1e-9):
    """L4: (1/N) sum_i (lse z_i - z_i[y_i]) не зависит от порядка/разбиения суммы.

    Внешняя сумма по токенам переассоциируется по чанкам, внутри строки lse
    считается по блокам словаря (L3) — значение то же.
    """
    sizes = [blocks[0], blocks[1], V - blocks[0] - blocks[1]]
    worst = 0.0
    for _ in range(trials):
        Tlen = 32
        E = rng.normal(size=(n, V)) / np.sqrt(n)
        H = rng.normal(size=(Tlen, n))
        ys = rng.integers(0, V, size=Tlen)
        Z = H @ E  # (Tlen, V): z_i = E^T h_i
        flat = sum(ce_value(Z[i], ys[i]) for i in range(Tlen)) / Tlen
        # чанки по 8 токенов, внутри строки — блочное слияние словаря
        chunked = 0.0
        for t0 in range(0, Tlen, 8):
            acc = 0.0
            for i in range(t0, t0 + 8):
                parts = np.split(Z[i], np.cumsum(sizes)[:-1])
                blocksum = lse_merge([lse_list(b) for b in parts])
                acc += blocksum - Z[i, ys[i]]
            chunked += acc / Tlen
        worst = max(worst, abs(flat - chunked))
    return worst, tol


def main():
    ok = True

    print("(i) L2/L3: lse(concat bs) == foldl lsePair (map lse bs), V=312, blocks={5,7,300}")
    w, wms = check_lse_blocks()
    print(f"  max |err| = {w:.3e}; моноид (m,s): max |err| = {wms:.3e}")
    if w > 1e-12 or wms > 1e-12:
        ok = False
        print("  FAIL")

    print("(ii) L5: grad_h CE, аналитика vs конечные разности (tol 1e-6)")
    w, tol = check_ce_grad()
    print(f"  max |err| = {w:.3e} (tol {tol:.0e})")
    if w > tol:
        ok = False
        print("  FAIL")

    print("(iii) L5: grad_E CE (dE = (p - onehot) h^T), аналитика vs конечные разности")
    wE, tolE = check_ce_grad_E()
    print(f"  max |err| = {wE:.3e} (tol {tolE:.0e})")
    if wE > tolE:
        ok = False
        print("  FAIL")

    print("L4: chunked CE == full CE (переассоциация суммы по токенам + блоки словаря)")
    w4, tol4 = check_ce_blocks_equiv()
    print(f"  max |err| = {w4:.3e} (tol {tol4:.0e})")
    if w4 > tol4:
        ok = False
        print("  FAIL")

    print("ALL OK" if ok else "FAILURES DETECTED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
