"""
PSO for the personal EV routing problem: minimise Time and TEC (battery energy).

Follows the pseudocode in "PSO_Psuedo code.docx":
    Encoding  : X = [p_1 .. p_n | y_1 .. y_n], every value in [0, 1]
                p_k = priority of station k   (higher = preferred next stop)
                y_k = charge fraction at k    (fraction of the EMPTY part of the battery)
    Decoding  : start at S, repeatedly move to the reachable neighbour with highest p
    Repair    : if no neighbour is reachable, charge more at the current station
    Fitness   : F = w1 * Time/T_ref + w2 * TEC/E_ref   (normalised weighted sum)

Usage:
    python pso_evrp.py instance1.json
    python pso_evrp.py datasets/inst_0002_medium.json --w1 0.3 --runs 10
"""
import argparse
import json
import time

import numpy as np

STOP_THRESHOLD = 0.30      # y below this = just drive through, no charging stop
PENALTY = 1e9              # fitness of an infeasible particle


# ======================================================================
# 1. LOAD THE PROBLEM
# ======================================================================
class Problem:
    def __init__(self, path):
        d = json.load(open(path))
        self.name = d["name"]
        v = d["vehicle"]
        self.C = v["C_kWh"]                 # battery capacity (kWh)
        self.q0 = v["alpha_soc"]            # initial state of charge (0-1)
        self.q_min = v["q_min"]             # reserve, never go below this
        self.n = len(d["nodes"])            # number of stations |V|

        self.adj = {int(k): v_ for k, v_ in d["adj"].items()}        # station -> next stations
        self.arcs = {tuple(map(int, k.split("-"))): a for k, a in d["arcs"].items()}
        self.src = {int(k): a for k, a in d["source_arcs"].items()}   # S -> station
        self.dst = {int(k): a for k, a in d["dest_arcs"].items()}     # station -> D
        self.st = d["stations"]

        self.T_ref, self.E_ref = self._reference_values()

    def _reference_values(self):
        """Lower bounds used only to put Time and TEC on the same scale:
        fastest possible driving time and lowest possible driving energy."""
        order = sorted(range(self.n), key=lambda i: self.st[i]["id"])
        best = {}
        for key in ("time_h", "TEC"):
            b = [np.inf] * self.n
            for s, a in self.src.items():
                b[s] = a[key]
            for u in order:
                for w in self.adj[u]:
                    b[w] = min(b[w], b[u] + self.arcs[(u, w)][key])
            best[key] = min(b[i] + a[key] for i, a in self.dst.items())
        return best["time_h"], best["TEC"]


# ======================================================================
# 2. DECODE A PARTICLE INTO A ROUTE  (DecodeToRoute + Repair)
# ======================================================================
def decode(X, P):
    """Turn particle X into a route. Returns a dict with route details,
    or None if the route is infeasible even after repair."""
    p, y = X[:P.n], X[P.n:]
    q = P.q0                                    # state of charge (fraction of C)
    route, stops = [], []                       # stations visited / charging stops
    T = E = 0.0                                 # total time (h) and energy (kWh)

    def drive(arc):
        nonlocal q, T, E
        q -= arc["TEC"] / P.C
        T += arc["time_h"]
        E += arc["TEC"]

    def can_reach(arc, q_now):
        return q_now - arc["TEC"] / P.C >= P.q_min

    # ---- leave S: choose among first-level stations
    cands = [k for k in P.src if can_reach(P.src[k], q)]
    if not cands:
        return None
    current = max(cands, key=lambda k: p[k])
    drive(P.src[current])
    route.append(current)

    while True:
        s = P.st[current]

        # ---- options from here (D, or next stations)
        if current in P.dst:
            options = [("D", P.dst[current])]
        else:
            options = sorted(((k, P.arcs[(current, k)]) for k in P.adj[current]),
                             key=lambda kv: -p[kv[0]])          # highest priority first

        # ---- charge at this station according to y
        stop = y[current] >= STOP_THRESHOLD
        q_after = q
        if stop:
            q_after = q - s["TEC_delta"] / P.C                  # drive the detour
            q_after += y[current] * (1 - q_after)               # charge y of the empty part

        # ---- REPAIR: if nothing is reachable, charge just enough for the best option
        if not any(can_reach(a, q_after) for _, a in options):
            q_arr = q - s["TEC_delta"] / P.C                    # we must stop now
            for _, a in options:                                # best priority first
                need = P.q_min + a["TEC"] / P.C + 1e-9          # SOC needed to make it
                if need <= 1.0:
                    stop, q_after = True, max(need, q_after)
                    break
            else:
                return None                                     # even 100% is not enough
            if q_arr < 0:
                return None                                     # cannot even reach charger

        # ---- book the stop (detour + waiting + charging)
        if stop:
            q_arr = q - s["TEC_delta"] / P.C
            added = q_after - q_arr                             # fraction of C added
            T += s["time_delta_h"] + s["w_h"] + added * P.C / s["L_kW"]
            E += s["TEC_delta"]
            stops.append((current, round(added * P.C, 2)))
        q = q_after

        # ---- move on
        reachable = [(k, a) for k, a in options if can_reach(a, q)]
        nxt, arc = reachable[0]                                 # highest priority reachable
        drive(arc)
        if nxt == "D":
            return {"route": ["S"] + route + ["D"], "stops": stops,
                    "time_h": T, "TEC_kWh": E, "final_soc": q}
        route.append(nxt)
        current = nxt


# ======================================================================
# 3. FITNESS
# ======================================================================
def fitness(X, P, w1):
    sol = decode(X, P)
    if sol is None:
        return PENALTY, None
    w2 = 1 - w1
    F = w1 * sol["time_h"] / P.T_ref + w2 * sol["TEC_kWh"] / P.E_ref
    return F, sol


# ======================================================================
# 4. PARTICLE SWARM OPTIMISATION
# ======================================================================
def pso(P, w1=0.5, n_particles=50, max_iter=300,w_max=0.9, w_min=0.4, c1=1.5, c2=1.5, v_max=0.2, seed=None):
    rng = np.random.default_rng(seed)
    dim = 2 * P.n

    # line 1: random positions in [0,1], zero velocities
    X = rng.random((n_particles, dim))
    V = np.zeros((n_particles, dim))

    # lines 2-5: evaluate, set personal bests and global best
    fit = np.array([fitness(x, P, w1)[0] for x in X])
    pbest, pbest_fit = X.copy(), fit.copy()
    g = int(np.argmin(pbest_fit))
    gbest, gbest_fit = pbest[g].copy(), pbest_fit[g]

    history = []                                        # best fitness per iteration
    for it in range(1, max_iter + 1):
        w = w_max - (w_max - w_min) * it / max_iter     # line 7: inertia 0.5 -> 0.1

        r1 = rng.random((n_particles, dim))             # line 10
        r2 = rng.random((n_particles, dim))
        V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)   # line 11
        V = np.clip(V, -v_max, v_max)                   # velocity clamp (stops explosion)
        X = np.clip(X + V, 0.0, 1.0)                    # lines 12-13

        for i in range(n_particles):                    # lines 14-16
            f = fitness(X[i], P, w1)[0]
            if f < pbest_fit[i]:
                pbest[i], pbest_fit[i] = X[i].copy(), f

        g = int(np.argmin(pbest_fit))                   # line 17
        if pbest_fit[g] < gbest_fit:
            gbest, gbest_fit = pbest[g].copy(), pbest_fit[g]
        history.append(gbest_fit)

    best_F, best_sol = fitness(gbest, P, w1)            # line 19
    return best_F, best_sol, history


# ======================================================================
# 5. RUN
# ======================================================================
def print_solution(F, sol):
    if sol is None:
        print("  No feasible route found.")
        return
    print(f"  Fitness     : {F:.4f}")
    print(f"  Route       : {' -> '.join(map(str, sol['route']))}")
    print(f"  Stops       : " + ", ".join(f"station {k} (+{e} kWh)" for k, e in sol["stops"]))
    print(f"  Total time  : {sol['time_h']:.2f} h")
    print(f"  Total energy: {sol['TEC_kWh']:.2f} kWh")
    print(f"  SOC at D    : {sol['final_soc']*100:.1f} %")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("instance")
    ap.add_argument("--w1", type=float, default=0.5, help="weight on time (energy gets 1-w1)")
    ap.add_argument("--particles", type=int, default=50)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--runs", type=int, default=1, help="independent runs")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--plot", action="store_true", help="save convergence plot")
    a = ap.parse_args()

    P = Problem(a.instance)
    print(f"{P.name}: {P.n} stations | T_ref={P.T_ref:.2f} h, E_ref={P.E_ref:.2f} kWh | w1={a.w1}")

    results = []
    for r in range(a.runs):
        t0 = time.time()
        F, sol, hist = pso(P, w1=a.w1, n_particles=a.particles, max_iter=a.iters,
                           seed=a.seed + r)
        cpu = time.time() - t0
        print(f"\nRun {r+1}  ({cpu:.1f} s)")
        print_solution(F, sol)
        results.append((F, sol, hist, cpu))

    if a.runs > 1:
        Fs = np.array([x[0] for x in results])
        print(f"\nOver {a.runs} runs: best {Fs.min():.4f}, mean {Fs.mean():.4f}, "
              f"std {Fs.std():.4f}, mean time {np.mean([x[3] for x in results]):.1f} s")

    if a.plot:
        import matplotlib.pyplot as plt
        for r, (_, _, hist, _) in enumerate(results):
            plt.plot(hist, label=f"run {r+1}")
        plt.xlabel("Iteration"); plt.ylabel("Best fitness"); plt.title(f"PSO convergence - {P.name}")
        if a.runs > 1:
            plt.legend()
        plt.tight_layout(); plt.savefig(f"convergence_{P.name}.png", dpi=150)
        print(f"\nSaved convergence_{P.name}.png")