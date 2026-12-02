"""
Runs GA and PSO on the SAME 20 test cases (folder 'testcases'),
with the same iteration counts, population size and seeds.
Saves compare_results.csv and comparison graphs.

Usage:  python run_compare.py
(Run run_iterations.py once first, or it will create the test cases itself.)
"""
import os, csv, time
import numpy as np
import matplotlib.pyplot as plt
from pso_evrp import Problem, pso
from ga_evrp import ga
from run_iterations import make_testcases      # same 20 test cases (tc01..tc20)

# ============================================================ SETTINGS (change these)
ITERATIONS = [10, 25, 50, 100, 200, 300]   # iterations (PSO) = generations (GA)
RUNS       = 5        # runs per setting, seeds 1..RUNS (same seeds for both)
POP        = 50       # particles (PSO) = individuals (GA)
W1         = 0.5
ALGOS      = {"PSO": pso, "GA": ga}
COLORS     = {"PSO": "#2b6cb0", "GA": "#c05621"}


def run_all(files):
    rows, t0 = [], time.time()
    for path in files:
        P = Problem(path)
        for name, algo in ALGOS.items():
            for iters in ITERATIONS:
                Fs, Ts, Es, cpus, H = [], [], [], [], []
                for r in range(RUNS):
                    t = time.time()
                    if name == "PSO":
                        F, sol, hist = algo(P, w1=W1, n_particles=POP, max_iter=iters, seed=r + 1)
                    else:
                        F, sol, hist = algo(P, w1=W1, pop_size=POP, max_gen=iters, seed=r + 1)
                    cpus.append(time.time() - t)
                    Fs.append(F); Ts.append(sol["time_h"]); Es.append(sol["TEC_kWh"]); H.append(hist)
                rows.append({"case": P.name, "stations": P.n, "algo": name, "iterations": iters,
                             "best_F": min(Fs), "mean_F": np.mean(Fs), "std_F": np.std(Fs),
                             "time_h": np.mean(Ts), "energy_kWh": np.mean(Es),
                             "cpu_s": np.mean(cpus), "_hist": np.mean(H, axis=0)})
        print(f"  {P.name} ({P.n} stations) done   [{time.time() - t0:.0f} s]")

    with open("compare_results.csv", "w", newline="") as f:
        keys = [k for k in rows[0] if not k.startswith("_")]
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in keys})
    return rows


def get(rows, case, algo, iters=None):
    d = [r for r in rows if r["case"] == case and r["algo"] == algo]
    return d if iters is None else [r for r in d if r["iterations"] == iters][0]


def plot_and_summary(rows):
    cases = sorted({r["case"] for r in rows})
    final = max(ITERATIONS)

    # Graph A: fitness vs iterations, GA vs PSO, one panel per test case
    fig, axes = plt.subplots(4, 5, figsize=(16, 11), sharex=True)
    for ax, c in zip(axes.flat, cases):
        for a in ALGOS:
            d = get(rows, c, a)
            x = [r["iterations"] for r in d]
            m = np.array([r["mean_F"] for r in d]); s = np.array([r["std_F"] for r in d])
            ax.plot(x, m, "o-", color=COLORS[a], label=a, ms=4)
            ax.fill_between(x, m - s, m + s, color=COLORS[a], alpha=0.15)
        ax.set_title(f"{c} ({d[0]['stations']} stations)", fontsize=9)
        ax.set_xscale("log"); ax.grid(alpha=0.3)
        ax.ticklabel_format(axis="y", useOffset=False)
    axes[0, 0].legend(fontsize=8)
    for ax in axes[-1]: ax.set_xlabel("Iterations / generations")
    for ax in axes[:, 0]: ax.set_ylabel("Fitness (mean ± std)")
    fig.suptitle(f"GA vs PSO: fitness vs iterations ({RUNS} runs each, lower is better)")
    fig.tight_layout(); fig.savefig("compare1_fitness_each_case.png", dpi=150); plt.close(fig)

    # Graph B: average convergence curve over 20 cases (relative to PSO's final value)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for a in ALGOS:
        curves = []
        for c in cases:
            ref = get(rows, c, "PSO", final)["mean_F"]
            curves.append(100 * (get(rows, c, a, final)["_hist"] - ref) / ref)
        ax.plot(range(1, final + 1), np.mean(curves, axis=0), color=COLORS[a], lw=2.5, label=a)
    ax.axhline(0, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("Iteration / generation"); ax.set_ylabel("Fitness vs PSO final (%)")
    ax.set_title(f"Average convergence over {len(cases)} test cases ({final} iterations)")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig("compare2_convergence.png", dpi=150); plt.close(fig)

    # Graph C: CPU time vs iterations (average over 20 cases)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for a in ALGOS:
        cpu = [np.mean([get(rows, c, a, it)["cpu_s"] for c in cases]) for it in ITERATIONS]
        ax.plot(ITERATIONS, cpu, "o-", color=COLORS[a], label=a)
    ax.set_xlabel("Iterations / generations"); ax.set_ylabel("CPU time per run (s)")
    ax.set_title("Run time (average over test cases)"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig("compare3_cpu_time.png", dpi=150); plt.close(fig)

    # Graph D: final fitness per test case (bar chart)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    x = np.arange(len(cases)); wbar = 0.38
    for k, a in enumerate(ALGOS):
        m = [get(rows, c, a, final)["mean_F"] for c in cases]
        s = [get(rows, c, a, final)["std_F"] for c in cases]
        ax.bar(x + (k - 0.5) * wbar, m, wbar, yerr=s, color=COLORS[a], label=a, capsize=2)
    ax.set_xticks(x); ax.set_xticklabels(cases, rotation=45)
    lo = min(r["mean_F"] for r in rows if r["iterations"] == final)
    ax.set_ylim(lo - 0.05, None)
    ax.set_ylabel("Fitness (mean ± std)"); ax.set_title(f"Final fitness at {final} iterations (lower is better)")
    ax.grid(alpha=0.3, axis="y"); ax.legend()
    fig.tight_layout(); fig.savefig("compare4_final_fitness.png", dpi=150); plt.close(fig)

    # Summary table in terminal
    print(f"\nFinal results at {final} iterations (mean ± std over {RUNS} runs)")
    print(f"{'case':6}{'st.':>5}{'PSO':>18}{'GA':>18}{'better':>8}")
    wins = {"PSO": 0, "GA": 0, "tie": 0}
    for c in cases:
        p, g_ = get(rows, c, "PSO", final), get(rows, c, "GA", final)
        if abs(p["mean_F"] - g_["mean_F"]) < 1e-4: better = "tie"
        else: better = "PSO" if p["mean_F"] < g_["mean_F"] else "GA"
        wins[better] += 1
        print(f"{c:6}{p['stations']:>5}{p['mean_F']:>11.4f}±{p['std_F']:.4f}"
              f"{g_['mean_F']:>11.4f}±{g_['std_F']:.4f}{better:>8}")
    print(f"\nPSO better: {wins['PSO']}   GA better: {wins['GA']}   tie: {wins['tie']}")
    for a in ALGOS:
        print(f"{a}: mean CPU time at {final} iterations = "
              f"{np.mean([get(rows, c, a, final)['cpu_s'] for c in cases]):.2f} s")


if __name__ == "__main__":
    files = make_testcases()
    print(f"Running GA and PSO on {len(files)} test cases, iterations {ITERATIONS}, {RUNS} runs each ...")
    rows = run_all(files)
    plot_and_summary(rows)
    print("\nSaved: compare_results.csv, compare1_fitness_each_case.png, compare2_convergence.png,"
          " compare3_cpu_time.png, compare4_final_fitness.png")