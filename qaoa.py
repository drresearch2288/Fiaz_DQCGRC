"""Feature selection with a constrained QAOA, simulated exactly as a state vector.

The 128 features are dealt into 8 blocks of 16 by relevance rank and 4 are chosen in each block, 32 in all.
Unlike the first version, the circuit starts in the equal superposition of all choices of exactly 4 features
and is driven by a ring XY mixer, which only swaps a chosen with an unchosen feature. Every measured result is
therefore a valid choice and no penalty term is needed (Hadfield et al., 2019, quantum alternating operator ansatz).
The true optimum of a block can be computed too, so the quality of the circuit is reported honestly."""
from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, mutual_info_classif


def relevance_redundancy(X, y, cfg, seed):
    X, y = _sub(X, y, cfg, seed)
    mi = mutual_info_classif(X, y, random_state=seed)
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    C = np.abs(Z.T @ Z) / len(Z)                # absolute correlation
    np.fill_diagonal(C, 0)
    return mi / (mi.max() + 1e-12), C


def make_blocks(mi, cfg):
    order, nb = np.argsort(-mi, kind="stable"), len(mi) // cfg["block_qubits"]
    return [np.sort(order[b::nb]) for b in range(nb)]


def choices(n, k):
    """All bit strings with exactly k ones, as a (number, n) table."""
    c = np.array(list(combinations(range(n), k)))
    bits = np.zeros((len(c), n), np.float64)
    np.put_along_axis(bits, c, 1.0, 1)
    return bits


def energies(mi, C, cfg, bits):
    """Relevance is rewarded and redundancy is punished (the QUBO without its penalty term)."""
    return -cfg["alpha1"] * bits @ mi + cfg["alpha2"] * 0.5 * np.einsum("ij,ij->i", bits @ C, bits)


class Circuit:
    def __init__(self, energy, bits):
        self.n = bits.shape[1]
        self.E, self.mean, self.sd = energy, energy.mean(), energy.std() + 1e-12
        self.H = (energy - self.mean) / self.sd          # angles are comparable between blocks and tasks
        code = (bits @ (1 << np.arange(self.n))).astype(np.int64)
        where = np.full(1 << self.n, -1, np.int32)
        where[code] = np.arange(len(code))
        self.pairs = []
        ring = [(q, (q + 1) % self.n) for q in list(range(0, self.n, 2)) + list(range(1, self.n, 2))]
        for a, b in ring:
            i = np.flatnonzero((bits[:, a] == 1) & (bits[:, b] == 0))
            self.pairs.append((i, where[code[i] ^ ((1 << a) | (1 << b))]))

    def state(self, p):
        half = len(p) // 2
        psi = np.full(len(self.E), len(self.E) ** -0.5, complex)
        for g, b in zip(p[:half], p[half:]):
            psi = psi * np.exp(-1j * g * self.H)
            c, s = np.cos(b), -1j * np.sin(b)
            for i, j in self.pairs:                       # exp(-i b (XX + YY) / 2) on neighbours
                u, v = psi[i], psi[j]
                psi[i], psi[j] = c * u + s * v, c * v + s * u
        return psi

    def expect(self, p):
        return float((np.abs(self.state(p)) ** 2) @ self.H)


def optimise(circ, p0, cfg):
    trace = []

    def f(p):
        trace.append(circ.expect(p))
        return trace[-1]

    r = minimize(f, p0, method="COBYLA", options=dict(maxiter=cfg["cobyla_maxiter"], rhobeg=0.3, tol=1e-3))
    best = np.minimum.accumulate(trace)
    need = int(np.argmax(best <= best[-1] + 0.01)) + 1   # first evaluation within 0.01 SD of the final value
    return r.x, dict(final=float(best[-1]), evals_to_converge=need, evals_total=len(trace), trace=best.tolist())


def _tables(cfg, n_blocks):
    return choices(cfg["block_qubits"], cfg["n_select"] // n_blocks)


def select_qaoa(mi, C, cfg, seed, warm=None):
    """warm: angles of the previous task, one set per block. Returns the features and a full record."""
    blocks = make_blocks(mi, cfg)
    bits, p = _tables(cfg, len(blocks)), cfg["qaoa_p"]
    rng = np.random.default_rng(5000 + seed)
    chosen, rec = [], []
    for b, idx in enumerate(blocks):
        E = energies(mi[idx], C[np.ix_(idx, idx)], cfg, bits)
        circ = Circuit(E, bits)
        cold = [optimise(circ, np.concatenate([rng.uniform(0, 0.6, p), rng.uniform(0, 0.6, p)]), cfg)
                for _ in range(cfg["cold_restarts"])]
        # Task 1 has nothing to start from: the best of the random starts is used.
        run = min(cold, key=lambda c: c[1]["final"]) if warm is None else optimise(circ, np.asarray(warm[b]), cfg)
        prob = np.abs(circ.state(run[0])) ** 2
        shots = rng.choice(len(prob), cfg["shots"], p=prob / prob.sum())
        rand = rng.integers(0, len(E), cfg["shots"])
        pick = shots[np.argmin(E[shots])]
        best = E <= E.min() + 1e-9
        chosen += idx[bits[pick] > 0].tolist()
        rec.append(dict(block=b, features=idx, angles=run[0], run=run[1], cold=[c[1] for c in cold],
                        energy_selected=E[pick], energy_optimal=E.min(), energy_mean=E.mean(), energy_random_shots=E[rand].min(),
                        probability_of_optimum=prob[best].sum(), probability_of_optimum_random=best.mean(),
                        found_optimum=bool(best[pick]), random_found_optimum=bool(best[rand].any())))
    return np.sort(chosen), rec


def select_exact(mi, C, cfg):
    blocks = make_blocks(mi, cfg)
    bits = _tables(cfg, len(blocks))
    return np.sort(np.concatenate([idx[bits[np.argmin(energies(mi[idx], C[np.ix_(idx, idx)], cfg, bits))] > 0] for idx in blocks]))


def select_greedy(mi, C, cfg):
    s = [int(np.argmax(mi))]
    while len(s) < cfg["n_select"]:
        gain = cfg["alpha1"] * mi - cfg["alpha2"] * C[:, s].sum(1)
        gain[s] = -np.inf
        s.append(int(np.argmax(gain)))
    return np.sort(s)


def select_rfe(X, y, cfg, seed):
    X, y = _sub(X, y, cfg, seed)
    rf = RandomForestClassifier(50, class_weight="balanced", n_jobs=-1, random_state=seed)
    return np.flatnonzero(RFE(rf, n_features_to_select=cfg["n_select"], step=8).fit(X, y).support_)


def select_random(n, cfg, seed):
    return np.sort(np.random.default_rng(7000 + seed).choice(n, cfg["n_select"], False))


def _sub(X, y, cfg, seed):
    i = np.sort(np.random.default_rng(seed).permutation(len(X))[: cfg["mi_samples"]])
    return X[i], y[i]
