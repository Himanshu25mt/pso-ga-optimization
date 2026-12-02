"""
Genetic Algorithm for the personal EV routing problem: minimise Time and TEC (battery energy).

Uses the SAME encoding, decoder, repair and fitness as pso_evrp.py, so GA and PSO
are compared fairly - only the search method is different.

    Chromosome : X = [p_1 .. p_n | y_1 .. y_n], every gene in [0, 1]
    Selection  : tournament (size 3)
    Crossover  : uniform crossover        (probability pc)
    Mutation   : Gaussian mutation        (each gene with probability pm)
    Elitism    : best individuals copied unchanged to next generation

Usage:
    python ga_evrp.py instance1.json
    python ga_evrp.py instance1.json --runs 10 --plot
"""
import argparse
import time

import numpy as np

from pso_evrp import Problem, fitness, print_solution    # shared with PSO


# ======================================================================
# GENETIC ALGORITHM
# ======================================================================
def ga(P, w1=0.5, pop_size=50, max_gen=300,
       pc=0.9, pm=None, sigma=0.3, tour_size=3, n_elite=2, seed=None):
    """
    P         : Problem (from pso_evrp)
    w1        : weight on time (energy gets 1 - w1)
    pop_size  : number of individuals (same as PSO particles)
    max_gen   : number of generations (same as PSO iterations)
    pc        : crossover probability
    pm        : mutation probability per gene (default 2/dim)
    sigma     : mutation step size (std of Gaussian noise)
    tour_size : tournament size for selection
    n_elite   : best individuals kept unchanged each generation
    """
    rng = np.random.default_rng(seed)
    dim = 2 * P.n
    if pm is None:
        pm = 2.0 / dim

    # ---- Step 1: random initial population in [0,1]
    pop = rng.random((pop_size, dim))
    fit = np.array([fitness(x, P, w1)[0] for x in pop])

    best_i = int(np.argmin(fit))
    best_x, best_f = pop[best_i].copy(), fit[best_i]
    history = []

    for gen in range(1, max_gen + 1):

        # ---- Step 2: elitism - keep the best n_elite unchanged
        elite_idx = np.argsort(fit)[:n_elite]
        new_pop = [pop[i].copy() for i in elite_idx]

        while len(new_pop) < pop_size:
            # ---- Step 3: tournament selection - pick 2 parents
            p1 = pop[tournament(fit, tour_size, rng)]
            p2 = pop[tournament(fit, tour_size, rng)]

            # ---- Step 4: uniform crossover - each gene from parent 1 or 2
            if rng.random() < pc:
                mask = rng.random(dim) < 0.5
                c1 = np.where(mask, p1, p2)
                c2 = np.where(mask, p2, p1)
            else:
                c1, c2 = p1.copy(), p2.copy()

            # ---- Step 5: Gaussian mutation - small random change to some genes
            for c in (c1, c2):
                genes = rng.random(dim) < pm
                c[genes] += rng.normal(0, sigma, genes.sum())
                np.clip(c, 0.0, 1.0, out=c)              # keep genes in [0,1]
                new_pop.append(c)

        # ---- Step 6: new generation replaces old, evaluate it
        pop = np.array(new_pop[:pop_size])
        fit = np.array([fitness(x, P, w1)[0] for x in pop])

        # ---- Step 7: remember the best ever
        i = int(np.argmin(fit))
        if fit[i] < best_f:
            best_x, best_f = pop[i].copy(), fit[i]
        history.append(best_f)

    best_F, best_sol = fitness(best_x, P, w1)
    return best_F, best_sol, history


def tournament(fit, k, rng):
    """Pick k random individuals, return the index of the best (lowest fitness)."""
    idx = rng.choice(len(fit), size=k, replace=False)
    return idx[np.argmin(fit[idx])]


# ======================================================================
# RUN
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("instance")
    ap.add_argument("--w1", type=float, default=0.5, help="weight on time (energy gets 1-w1)")
    ap.add_argument("--pop", type=int, default=50)
    ap.add_argument("--gens", type=int, default=300)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()

    P = Problem(a.instance)
    print(f"{P.name}: {P.n} stations | T_ref={P.T_ref:.2f} h, E_ref={P.E_ref:.2f} kWh | w1={a.w1}")

    results = []
    for r in range(a.runs):
        t0 = time.time()
        F, sol, hist = ga(P, w1=a.w1, pop_size=a.pop, max_gen=a.gens, seed=a.seed + r)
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
        plt.xlabel("Generation"); plt.ylabel("Best fitness"); plt.title(f"GA convergence - {P.name}")
        if a.runs > 1:
            plt.legend()
        plt.tight_layout(); plt.savefig(f"ga_convergence_{P.name}.png", dpi=150)
        print(f"\nSaved ga_convergence_{P.name}.png")