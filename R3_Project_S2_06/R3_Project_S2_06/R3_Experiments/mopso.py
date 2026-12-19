"""MOPSO for the S2-06 six-unit placement problem (R2)."""
import numpy as np
from data_generator import load_instance
from objectives import ObjectiveEvaluator
from constraints import constraint_violation

TOL = 1e-9
N_PARTICLES = 30
N_ITERS = 99                       # 30 + 99 * 30 = 3000 evaluations
ARCHIVE_CAP = 100
CHECKPOINT_STEP = 300              # history snapshots at 300, 600, ..., 3000

instance = load_instance("instance.npz")
evaluator = ObjectiveEvaluator(instance)


def initial_positions(seed, n_particles=N_PARTICLES):
    """Shared starting swarm. MOPSO and MOGWO must both call this."""
    return np.random.default_rng(seed).uniform(0.0, 1.0, (n_particles, 12))


def dominates(fa, fb):
    return bool(np.all(fa <= fb) and np.any(fa < fb))


def better(fa, va, fb, vb, rng):
    """True if solution a beats solution b (feasibility first, then Pareto)."""
    a_ok, b_ok = va <= TOL, vb <= TOL
    if a_ok and not b_ok:
        return True
    if b_ok and not a_ok:
        return False
    if not a_ok and not b_ok:
        return va < vb
    if dominates(fa, fb):
        return True
    if dominates(fb, fa):
        return False
    return rng.random() < 0.5       # incomparable: random tie-break


def crowding_distance(Fmat):
    n, m = Fmat.shape
    dist = np.zeros(n)
    if n <= 2:
        dist[:] = np.inf
        return dist
    for k in range(m):
        order = np.argsort(Fmat[:, k])
        span = Fmat[order[-1], k] - Fmat[order[0], k]
        if span == 0:
            continue                # skip zero-range objectives
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        for pos in range(1, n - 1):
            gap = Fmat[order[pos + 1], k] - Fmat[order[pos - 1], k]
            dist[order[pos]] += gap / span
    return dist


class Archive:
    """Feasible non-dominated archive. cap=None means unlimited."""

    def __init__(self, cap=None, rng=None):
        self.cap = cap
        self.rng = rng
        self.x, self.F = [], []

    def try_add(self, xi, Fi, Vi):
        if Vi > TOL:
            return
        for Fa in self.F:
            if dominates(Fa, Fi) or np.array_equal(Fa, Fi):
                return
        keep = [k for k, Fa in enumerate(self.F) if not dominates(Fi, Fa)]
        self.x = [self.x[k] for k in keep] + [xi.copy()]
        self.F = [self.F[k] for k in keep] + [Fi.copy()]
        if self.cap is not None and len(self.F) > self.cap:
            self._prune()

    def _prune(self):
        while len(self.F) > self.cap:
            cd = crowding_distance(np.array(self.F))
            smallest = np.flatnonzero(cd == cd.min())
            k = int(self.rng.choice(smallest))     # random tie-break
            del self.x[k]
            del self.F[k]

    def select_leader(self, cd, rng):
        """Crowding-distance tournament between 2 different random members."""
        n = len(self.F)
        if n == 1:
            return self.x[0]
        i, j = rng.choice(n, size=2, replace=False)
        if cd[i] > cd[j]:
            return self.x[i]
        if cd[j] > cd[i]:
            return self.x[j]
        return self.x[int(rng.choice([i, j]))]


def run_mopso(seed, init_x=None, w=0.7, c1=1.5, c2=1.5, cap=ARCHIVE_CAP):
    rng = np.random.default_rng([seed, 1])          # separate from init stream
    archive = Archive(cap, rng)                     # capped: used for final HV
    history = Archive(None, rng)                    # uncapped: used for convergence
    snapshots = {}
    feasible_evals = 0

    def evaluate(xmat):
        pos = np.clip(xmat, 0.0, 1.0).reshape(-1, 6, 2)
        return evaluator.evaluate(pos), constraint_violation(pos, instance["forbidden"])

    x = initial_positions(seed) if init_x is None else np.array(init_x, dtype=float)
    n = x.shape[0]
    u = np.zeros_like(x)

    F, V = evaluate(x)
    evals = n
    feasible_evals += int((V <= TOL).sum())
    pbest_x, pbest_F, pbest_V = x.copy(), F.copy(), V.copy()
    for i in range(n):
        archive.try_add(x[i], F[i], V[i])
        history.try_add(x[i], F[i], V[i])

    for _ in range(N_ITERS):
        cd = crowding_distance(np.array(archive.F)) if archive.F else None
        for i in range(n):
            if archive.F:
                leader = archive.select_leader(cd, rng)
            else:
                leader = pbest_x[np.argmin(pbest_V)]    # least-violation fallback
            r1, r2 = rng.random(12), rng.random(12)
            u[i] = np.clip(w * u[i] + c1 * r1 * (pbest_x[i] - x[i])
                           + c2 * r2 * (leader - x[i]), -0.2, 0.2)
            x[i] = np.clip(x[i] + u[i], 0.0, 1.0)

        F, V = evaluate(x)
        evals += n
        feasible_evals += int((V <= TOL).sum())

        for i in range(n):
            if better(F[i], V[i], pbest_F[i], pbest_V[i], rng):
                pbest_x[i], pbest_F[i], pbest_V[i] = x[i].copy(), F[i].copy(), V[i]
            archive.try_add(x[i], F[i], V[i])
            history.try_add(x[i], F[i], V[i])

        if evals % CHECKPOINT_STEP == 0:
            snapshots[evals] = np.array(history.F).reshape(-1, 3).copy()

    return {
        "evals": evals,
        "archive": archive,                     # capped at 100
        "history": snapshots,                   # {300: (k,3) array, ..., 3000: ...}
        "feasible_fraction": feasible_evals / evals,
    }


if __name__ == "__main__":
    for s in range(5):
        res = run_mopso(s)
        print("seed", s, "| evals", res["evals"],
              "| archive", len(res["archive"].F),
              "| feasible fraction %.3f" % res["feasible_fraction"])