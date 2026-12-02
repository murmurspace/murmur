"""NumPy sanity harness: recurrent GDN-2 vs chunked WY form on random matrices.

Run BEFORE proving anything in Lean: if this test is red, the statement is false
(catches transpose/sign/orientation bugs, see LEAN_PLAN.md R2/R9).

Уравнения ниже — ровно те, что формализованы в `SpatialIntel/Chunk.lean`
(`chunkA/chunkN/chunkT/chunkWU/chunkTransition/chunkOuts`) и доказываются в
`SpatialIntel/ChunkEquiv.lean`. Ориентация state: `S : (dK, dV)`, шаг
`S = (I - k uᵀ)(e^g S) + k wvᵀ`, выход `o = Sᵀ q`.

Usage: python3 scripts/gdn2_sanity.py
"""
import numpy as np

rng = np.random.default_rng(0)


def recurrent(steps, S0, qs):
    """steps: list of (k, u, g, wv); S0: (dK, dV). Returns list of states and outputs."""
    S = S0.copy()
    states, outs = [], []
    for (k, u, g, wv), q in zip(steps, qs):
        S = (np.eye(len(k)) - np.outer(k, u)) @ (np.exp(g) * S) + np.outer(k, wv)
        states.append(S.copy())
        outs.append(S.T @ q)  # o = S^T q
    return states, outs


def chunked_chunk(ch, S0, qs):
    """Chunked WY form одного чанка (fla/ops/gdn2 chunk kernels, UT transform).

    sigma_i     = sum_{l<=i} g_l         (включающая префиксная сумма decay)
    kt_i        = exp(-sigma_i) k_i      (chunkKt)
    ut_i        = exp( sigma_i) u_i      (chunkUt)
    A_ij        = ut_i . kt_j  (i>j)     (chunkA)  ==  (u_i.k_j) exp(sigma_i - sigma_j)
    T           = (I + A)^{-1}           (chunkT через нильпотентную сумму)
    W           = T ut, U = T V          (chunkWU)
    S'          = exp(sigma_last) (S0 + kt^T (U - W S0))       (chunkTransition)
    o_j         = exp(sigma_j) (S0^T q_j + sum_{i<=j} (kt_i.q_j)(U_i - W_i S0))  (chunkOuts)
    """
    n = len(ch)
    if n == 0:
        return S0.copy(), []
    K = np.array([s[0] for s in ch])       # (n, dK) keys
    Ue = np.array([s[1] for s in ch])      # (n, dK) erase directions
    G = np.array([s[2] for s in ch])       # (n,)   scalar decay
    V = np.array([s[3] for s in ch])       # (n, dV) values

    sig = np.cumsum(G)
    kt = np.exp(-sig)[:, None] * K
    ut = np.exp(sig)[:, None] * Ue
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i > j:
                A[i, j] = ut[i] @ kt[j]
    N = np.tril(A, -1)
    T = np.zeros((n, n))
    for l in range(n):                     # T = sum_{l<n} (-N)^l  (нильпотентная сумма)
        T = T + np.linalg.matrix_power(-N, l)
    W = T @ ut
    Uc = T @ V
    S = np.exp(sig[-1]) * (S0 + kt.T @ (Uc - W @ S0))
    outs = []
    for j in range(n):
        acc = S0.T @ qs[j]
        for i in range(n):
            if i <= j:
                acc = acc + (kt[i] @ qs[j]) * (Uc[i] - W[i] @ S0)
        outs.append(np.exp(sig[j]) * acc)
    return S, outs


def chunked(steps, S0, qs, C=64):
    """Chunked scan: чанк за чанком, состояние пробрасывается."""
    S = S0.copy()
    outs_all = []
    for start in range(0, len(steps), C):
        ch = steps[start:start + C]
        cq = qs[start:start + C]
        S, outs = chunked_chunk(ch, S, cq)
        outs_all.extend(outs)
    return S, outs_all


def main():
    ok = True
    for trial in range(20):
        dK, dV, Tlen, C = 4, 3, 10, 4
        steps = [
            (rng.normal(size=dK), rng.uniform(0, 1, size=dK) * rng.normal(size=dK),
             float(rng.normal(scale=0.1)), rng.normal(size=dV))
            for _ in range(Tlen)
        ]
        qs = [rng.normal(size=dK) for _ in range(Tlen)]
        S0 = rng.normal(size=(dK, dV)) * 0.1
        rec_states, rec_outs = recurrent(steps, S0, qs)
        ch_S, ch_outs = chunked(steps, S0, qs, C=C)
        err_state = np.abs(rec_states[-1] - ch_S).max()
        err_outs = max(np.abs(a - b).max() for a, b in zip(rec_outs, ch_outs))
        if err_state > 1e-10 or err_outs > 1e-10:
            ok = False
            print(f"trial {trial}: FAIL state_err={err_state:.2e} out_err={err_outs:.2e}")
        else:
            print(f"trial {trial}: ok state_err={err_state:.2e} out_err={err_outs:.2e}")
    print("ALL OK" if ok else "FAILURES DETECTED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
