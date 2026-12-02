"""NumPy sanity harness для T2.C (`ChunkEquiv.wy_chunk_outs`), C = 2, 3, 4.

Проверяется ровно тот statement, который доказан в Lean:

    chunkOuts c q S = (recurrent c S).tail.map (fun S' => readOut S' q)

то есть **один и тот же** запрос `q` на все позиции чанка (в отличие от
`gdn2_sanity.py`, где у каждой позиции свой `q_j`), и сравнение идёт не с
последним состоянием, а с **каждым** состоянием рекуррентного scan-а.

Запускать до/после доказательства: если тест красный, statement ложен
(ловит ошибки транспонирования/знака/ориентации, LEAN_PLAN.md R2/R9).

Уравнения — ровно те, что в `SpatialIntel/Chunk.lean`:

    sigma_i = sum_{l<=i} g_l          (cumDecay, включающая префиксная сумма)
    kt_i    = exp(-sigma_i) k_i       (chunkKt)
    ut_i    = exp( sigma_i) u_i       (chunkUt)
    A_ij    = ut_i . kt_j  (i>j)      (chunkA)
    T       = sum_{l<n} (-N)^l        (chunkT, N = tril(A,-1))
    W = T ut, U = T V                 (chunkWU)
    o_j     = exp(sigma_j) (S0^T q + sum_{i<=j} (kt_i . q)(U_i - W_i S0))   (chunkOut)
    S'      = exp(sigma_last) (S0 + kt^T (U - W S0))                       (chunkTransition)

Ориентация state: `S : (dK, dV)`, шаг `S = (I - k uᵀ)(e^g S) + k wvᵀ`, выход `o = Sᵀ q`.

Usage: python3 scripts/chunk_outs_sanity.py
"""
import numpy as np

rng = np.random.default_rng(20240607)


def recurrent_states(steps, S0):
    """Состояния рекуррентного scan-а (без начального, как `(recurrent c S).tail`)."""
    S = S0.copy()
    states = []
    for (k, u, g, wv) in steps:
        S = (np.eye(len(k)) - np.outer(k, u)) @ (np.exp(g) * S) + np.outer(k, wv)
        states.append(S.copy())
    return states


def chunked_chunk(ch, S0, q):
    """Chunked WY-форма одного чанка: (состояние после чанка, список выходов `chunkOut`)."""
    n = len(ch)
    if n == 0:
        return S0.copy(), []
    K = np.array([s[0] for s in ch])       # (n, dK) ключи
    Ue = np.array([s[1] for s in ch])      # (n, dK) erase-направления
    G = np.array([s[2] for s in ch])       # (n,)   скалярные decay-ы
    V = np.array([s[3] for s in ch])       # (n, dV) значения

    sig = np.cumsum(G)                     # cumDecay
    kt = np.exp(-sig)[:, None] * K         # chunkKt
    ut = np.exp(sig)[:, None] * Ue         # chunkUt

    A = np.zeros((n, n))                   # chunkA (i > j, иначе 0)
    for i in range(n):
        for j in range(n):
            if i > j:
                A[i, j] = ut[i] @ kt[j]

    N = np.tril(A, -1)                     # chunkN
    T = np.zeros((n, n))                   # chunkT = sum_{l<n} (-N)^l
    for l in range(n):
        T = T + np.linalg.matrix_power(-N, l)

    W = T @ ut                             # chunkW
    Uc = T @ V                             # chunkU

    S = np.exp(sig[-1]) * (S0 + kt.T @ (Uc - W @ S0))   # chunkTransition

    outs = []                              # chunkOut по каждой позиции, q общий
    for j in range(n):
        acc = S0.T @ q
        for i in range(n):
            if i <= j:
                acc = acc + (kt[i] @ q) * (Uc[i] - W[i] @ S0)
        outs.append(np.exp(sig[j]) * acc)
    return S, outs


def chunked_run(chunks, S0, q):
    """Выходы всего прогона (`chunkedOuts`): state прокидывается через `chunkTransition`."""
    S = S0.copy()
    outs_all = []
    for ch in chunks:
        S, outs = chunked_chunk(ch, S, q)
        outs_all.extend(outs)
    return S, outs_all


def check_single_chunk(C, trials, dK=4, dV=3, g_scale=0.15, tol=1e-11):
    """T2.C на одном чанке длины C: `chunkOuts` против `readOut` по состояниям scan-а."""
    worst = 0.0
    for _ in range(trials):
        steps = [
            (rng.normal(size=dK),
             rng.uniform(0, 1, size=dK) * rng.normal(size=dK),
             float(rng.normal(scale=g_scale)),
             rng.normal(size=dV))
            for _ in range(C)
        ]
        q = rng.normal(size=dK)
        S0 = rng.normal(size=(dK, dV)) * 0.1

        _, outs = chunked_chunk(steps, S0, q)
        states = recurrent_states(steps, S0)
        ref = [S.T @ q for S in states]
        assert len(outs) == len(ref) == C, (len(outs), len(ref), C)

        for j, (a, b) in enumerate(zip(outs, ref)):
            err = float(np.abs(a - b).max())
            worst = max(worst, err)
            if err > tol:
                raise SystemExit(f"C = {C}: FAIL на позиции {j}: |chunkOut − readOut| = {err:.3e}")
    return worst


def check_run(chunks_total, C, trials, dK=4, dV=3, g_scale=0.15, tol=1e-11):
    """T2.C для прогона (`chunked_outs_eq_recurrent`): несколько чанков, общий `q`."""
    worst = 0.0
    for _ in range(trials):
        steps = [
            (rng.normal(size=dK),
             rng.uniform(0, 1, size=dK) * rng.normal(size=dK),
             float(rng.normal(scale=g_scale)),
             rng.normal(size=dV))
            for _ in range(chunks_total * C)
        ]
        chunks = [steps[i * C:(i + 1) * C] for i in range(chunks_total)]
        q = rng.normal(size=dK)
        S0 = rng.normal(size=(dK, dV)) * 0.1

        _, outs = chunked_run(chunks, S0, q)
        ref = [S.T @ q for S in recurrent_states(steps, S0)]
        assert len(outs) == len(ref) == chunks_total * C, (len(outs), len(ref))

        for j, (a, b) in enumerate(zip(outs, ref)):
            err = float(np.abs(a - b).max())
            worst = max(worst, err)
            if err > tol:
                raise SystemExit(f"C = {C}, прогон: FAIL на позиции {j}: {err:.3e}")
    return worst


def main():
    ok = True
    print("T2.C: chunkOuts == readOut по рекуррентным состояниям (один q на чанк)")
    for C in (1, 2, 3, 4, 5, 6):
        try:
            worst = check_single_chunk(C, trials=25)
            print(f"  C = {C}: ok, max |Δ| = {worst:.2e}")
        except SystemExit as exc:
            ok = False
            print(f"  C = {C}: {exc}")

    print("T2.C для прогона (chunkedOuts по всем чанкам, общий q)")
    for C in (2, 3, 4):
        try:
            worst = check_run(chunks_total=4, C=C, trials=15)
            print(f"  C = {C} × 4 чанка: ok, max |Δ| = {worst:.2e}")
        except SystemExit as exc:
            ok = False
            print(f"  C = {C} × 4 чанка: {exc}")

    print("ALL OK" if ok else "FAILURES DETECTED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
