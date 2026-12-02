"""
1. Creates 20 test cases (small -> large) in the folder 'testcases'
2. Runs PSO on each test case with different numbers of iterations
3. Saves results to iteration_results.csv and draws the graphs

Usage:  python run_iterations.py
"""
import os, csv, json, time
import numpy as np
import matplotlib.pyplot as plt
import generate_dataset as g
from pso_evrp import Problem, pso

# ============================================================ SETTINGS (change these)
N_CASES    = 20
ITERATIONS = [10, 25, 50, 100, 200, 300, 500]   # iteration counts to test
RUNS       = 5        # runs per setting (different seeds), results are averaged
PARTICLES  = 50
W1         = 0.5      # weight on time (energy gets 1 - W1)
FOLDER     = "testcases"


# ============================================================ fast feasibility check
def analyse_fast(inst):
    v, C = inst["vehicle"], inst["vehicle"]["C_kWh"]
    res, st, n = v["q_min"] * C, inst["stations"], len(inst["nodes"])
    adj = {int(k): x for k, x in inst["adj"].items()}
    order = sorted(range(n), key=lambda i: inst["nodes"][i]["level"])
    ok = [False] * n
    for s, a in inst["source_arcs"].items():
        if v["alpha_soc"] * C - a["TEC"] >= res: ok[int(s)] = True
    for u in order:
        if ok[u]:
            for w in adj[u]:
                if C - st[u]["TEC_delta"] - inst["arcs"][f"{u}-{w}"]["TEC"] >= res: ok[w] = True
    feasible = any(ok[int(d)] and C - st[int(d)]["TEC_delta"] - a["TEC"] >= res
                   for d, a in inst["dest_arcs"].items())
    return {"feasible": feasible, "n_stations": n}

g.analyse = analyse_fast


# ============================================================ STEP 1: create 20 test cases
def make_testcases():
    os.makedirs(FOLDER, exist_ok=True)
    files = []
    for k in range(1, N_CASES + 1):
        levels = 2 + (k - 1) // 2               # 2,2,3,3,4,4 ... 11,11  (grows with k)
        max_nodes = 4 + (k - 1) // 4            # 4 ... 8
        name = f"tc{k:02d}"
        path = os.path.join(FOLDER, name + ".json")
        if not os.path.exists(path):            # do not overwrite existing cases
            inst = g.make_instance(name, levels, max_nodes, p_edge=0.5, seed=1000 + k)
            json.dump(inst, open(path, "w"))
        files.append(path)
    return files


# ============================================================ STEP 2: run PSO
def run_all(files):
    rows = []
    t0 = time.time()
    for path in files:
        P = Problem(path)
        for iters in ITERATIONS:
            Fs, cpus, Ts, Es, H = [], [], [], [], []
            for r in range(RUNS):
                t = time.time()
                F, sol, hist = pso(P, w1=W1, n_particles=PARTICLES, max_iter=iters, seed=r + 1)
                H.append(hist)
                cpus.append(time.time() - t)
                Fs.append(F); Ts.append(sol["time_h"]); Es.append(sol["TEC_kWh"])
            rows.append({"case": P.name, "stations": P.n, "iterations": iters,
                         "best_F": min(Fs), "mean_F": np.mean(Fs), "std_F": np.std(Fs),
                         "time_h": np.mean(Ts), "energy_kWh": np.mean(Es),
                         "cpu_s": np.mean(cpus), "_hist": np.mean(H, axis=0)})
        print(f"  {P.name} ({P.n} stations) done   [{time.time() - t0:.0f} s]")
    with open("iteration_results.csv", "w", newline="") as f:
        keys = [k for k in rows[0] if not k.startswith("_")]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in keys})
    return rows


# ============================================================ STEP 3: graphs
def plot(rows):
    cases = sorted({r["case"] for r in rows})

    # Graph 1: fitness vs iterations for every test case (20 small panels)
    fig, axes = plt.subplots(4, 5, figsize=(16, 11), sharex=True)
    for ax, c in zip(axes.flat, cases):
        d = [r for r in rows if r["case"] == c]
        x = [r["iterations"] for r in d]
        m = np.array([r["mean_F"] for r in d]); s = np.array([r["std_F"] for r in d])
        ax.plot(x, m, "o-", color="#2b6cb0")
        ax.fill_between(x, m - s, m + s, color="#2b6cb0", alpha=0.2)
        ax.set_title(f"{c} ({d[0]['stations']} stations)", fontsize=9)
        ax.set_xscale("log"); ax.grid(alpha=0.3)
        ax.ticklabel_format(axis="y", useOffset=False)
    for ax in axes[-1]: ax.set_xlabel("Iterations")
    for ax in axes[:, 0]: ax.set_ylabel("Fitness (mean ± std)")
    fig.suptitle(f"PSO: fitness vs number of iterations ({RUNS} runs each)")
    fig.tight_layout(); fig.savefig("graph1_fitness_each_case.png", dpi=150); plt.close(fig)

    # Graph 2: average improvement over all test cases
    # (fitness relative to that case's result at the smallest iteration count)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    rel = []
    for c in cases:
        d = [r for r in rows if r["case"] == c]
        base = d[0]["mean_F"]
        rel.append([100 * (base - r["mean_F"]) / base for r in d])
    rel = np.array(rel)
    ax.plot(ITERATIONS, rel.mean(0), "o-", color="#c05621")
    ax.fill_between(ITERATIONS, rel.mean(0) - rel.std(0), rel.mean(0) + rel.std(0),
                    color="#c05621", alpha=0.2)
    ax.set_xscale("log"); ax.grid(alpha=0.3)
    ax.set_xlabel("Iterations"); ax.set_ylabel(f"Improvement over {ITERATIONS[0]} iterations (%)")
    ax.set_title(f"Average improvement across {len(cases)} test cases")
    fig.tight_layout(); fig.savefig("graph2_average_improvement.png", dpi=150); plt.close(fig)

    # Graph 3: CPU time vs iterations, by size
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for c in cases[::4] + [cases[-1]]:
        d = [r for r in rows if r["case"] == c]
        ax.plot([r["iterations"] for r in d], [r["cpu_s"] for r in d], "o-",
                label=f"{c} ({d[0]['stations']} st.)")
    ax.set_xlabel("Iterations"); ax.set_ylabel("CPU time per run (s)")
    ax.set_title("PSO run time vs iterations"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig("graph3_cpu_time.png", dpi=150); plt.close(fig)

    # Graph 4: convergence curve (best fitness at every iteration) of the longest runs,
    # shown as % above the final value so all 20 cases fit on one axis
    fig, ax = plt.subplots(figsize=(7, 4.5))
    curves = []
    for c in cases:
        h = [r for r in rows if r["case"] == c and r["iterations"] == max(ITERATIONS)][0]["_hist"]
        curve = 100 * (h - h[-1]) / h[-1]
        curves.append(curve)
        ax.plot(range(1, len(h) + 1), curve, color="grey", lw=0.7, alpha=0.5)
    ax.plot(range(1, len(curves[0]) + 1), np.mean(curves, axis=0), color="#2b6cb0", lw=2.5,
            label=f"average of {len(cases)} test cases")
    ax.set_xlabel("Iteration"); ax.set_ylabel("Fitness above final value (%)")
    ax.set_title(f"PSO convergence ({max(ITERATIONS)} iterations, mean of {RUNS} runs)")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig("graph4_convergence.png", dpi=150); plt.close(fig)


# ============================================================ MAIN
if __name__ == "__main__":
    files = make_testcases()
    print(f"{len(files)} test cases ready in '{FOLDER}'. Running PSO with iterations {ITERATIONS} ...")
    rows = run_all(files)
    plot(rows)
    print("\nSaved: iteration_results.csv, graph1_fitness_each_case.png, "
          "graph2_average_improvement.png, graph3_cpu_time.png, graph4_convergence.png")