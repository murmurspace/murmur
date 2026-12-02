"""NumPy sanity harness: recurrent GDN-2 vs chunked WY form on random matrices.

Run BEFORE proving anything in Lean: if this test is red, the statement is false
(catches transpose/sign/orientation bugs, see LEAN_PLAN.md R2/R9).

Usage: python3 scripts/gdn2_sanity.py
"""
import numpy as np

rng = np.random.default_rng(0)


def recurrent(steps, S0):
    """steps: list of (k, u, g, wv); S0: (dK, dV). Returns list of states and outputs."""
    S = S0.copy()
    states, outs = [], []
    for k, u, g, wv in steps:
        S = (np.eye(len(k)) - np.outer(k, u)) @ (np.exp(g) * S) + np.outer(k, wv)
        states.append(S.copy())
        outs.append(S.T @ k)  # o = S^T q with q = k as a probe
    return states, outs


def chunked(steps, S0, C=64):
    """Chunked WY form (UT transform), mirroring fla/ops/gdn2 chunk kernels."""
    dK = len(steps[0][0])
    S = S0.copy()
    outs_all = []
    for start in range(0, len(steps), C):
        ch = steps[start:start + C]
        n = len(ch)
        K = np.array([s[0] for s in ch])          # (n, dK)
        U = np.array([s[1] for s in ch])          # (n, dK) erase dirs
        G = np.array([s[2] for s in ch])          # (n,) decay
        WV = np.array([s[3] for s in ch])         # (n, dV)
        # A_ij = (u_i . k_j) * exp(g_i - g_j) for i > j
        A = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i > j:
                    A[i, j] = np.dot(U[i], K[j]) * np.exp(G[i] - G[j])
        N = np.tril(-A, -1)
        T = np.linalg.inv(np.eye(n) + N)
        W = T @ K   # (n, dK)
        Uu = T @ WV  # (n, dV)
        # inter-chunk state update: S += (Uu - W @ S)^T ... orientation per fla chunk_delta_h
        # S' = S + K^T? -- canonical: S += (Uu - W @ S.T).T @ K  is dimensionally wrong;
        # correct (fla): S = S + (Uu - W @ S.T).T @ K is wrong; use S += (Uu - W S^T)^T K? No:
        # canonical: S_new = S + K^T (Uu - W S) is (dK,n)(n,dV) ok if S:(dK,dV)
        S = S + K.T @ (Uu - W @ S)
        # outputs: O = Q S^T + (QK^T * mask)(Uu - W S^T); with Q=K:
        # O = K @ S.T + (K @ K.T * causalmask) @ (Uu - W @ S.T)
        M = np.tril(np.ones((n, n)))
        O = K @ S.T + (K @ K.T * M) @ (Uu - W @ S.T)
        outs_all.extend([O[i] for i in range(n)])
    return S, outs_all


def main():
    ok = True
    for trial in range(20):
        dK, dV, T, C = 4, 3, 10, 4
        steps = [
            (rng.normal(size=dK), rng.uniform(0, 1, size=dK) * rng.normal(size=dK),
             float(rng.normal(scale=0.1)), rng.normal(size=dV))
            for _ in range(T)
        ]
        S0 = rng.normal(size=(dK, dV)) * 0.1
        rec_states, rec_outs = recurrent(steps, S0)
        ch_S, ch_outs = chunked(steps, S0, C=C)
        err_state = np.abs(rec_states[-1] - ch_S).max()
        err_outs = max(np.abs(a - b).max() for a, b in zip(rec_outs, ch_outs))
        if err_state > 1e-8 or err_outs > 1e-8:
            ok = False
            print(f"trial {trial}: FAIL state_err={err_state:.2e} out_err={err_outs:.2e}")
        else:
            print(f"trial {trial}: ok state_err={err_state:.2e} out_err={err_outs:.2e}")
    print("ALL OK" if ok else "FAILURES DETECTED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
