"""
Run PSO on every dataset in the 'datasets' folder and save results to a CSV.
Usage:
    python run_all_pso.py                 # all 1000 datasets
    python run_all_pso.py --limit 30      # only the first 30 (quick test)
"""
import argparse, csv, glob, os, time
import numpy as np
from pso_evrp import Problem, pso

ap = argparse.ArgumentParser()
ap.add_argument("--folder", default="datasets")
ap.add_argument("--limit", type=int, default=None, help="only run the first N files")
ap.add_argument("--w1", type=float, default=0.5)
ap.add_argument("--particles", type=int, default=50)
ap.add_argument("--iters", type=int, default=300)
ap.add_argument("--out", default="pso_results.csv")
a = ap.parse_args()

files = sorted(glob.glob(os.path.join(a.folder, "inst_*.json")))[:a.limit]
print(f"Running PSO on {len(files)} datasets ...")

t_start = time.time()
rows = []
with open(a.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["file", "size", "stations", "fitness", "time_h", "energy_kWh",
                "n_stops", "route", "cpu_s"])
    for k, path in enumerate(files, 1):
        P = Problem(path)
        t0 = time.time()
        F, sol, _ = pso(P, w1=a.w1, n_particles=a.particles, max_iter=a.iters, seed=1)
        cpu = time.time() - t0
        size = os.path.basename(path).split("_")[-1].replace(".json", "")
        if sol is None:
            row = [os.path.basename(path), size, P.n, "", "", "", "", "INFEASIBLE", round(cpu, 2)]
        else:
            row = [os.path.basename(path), size, P.n, round(F, 4), round(sol["time_h"], 2),
                   round(sol["TEC_kWh"], 2), len(sol["stops"]),
                   " ".join(map(str, sol["route"])), round(cpu, 2)]
        w.writerow(row); f.flush()
        rows.append(row)
        if k % 10 == 0 or k == len(files):
            print(f"  {k}/{len(files)} done  ({time.time() - t_start:.0f} s)")

# ---------------- summary by size group
print("\nSummary (mean over datasets)")
print(f"{'size':8}{'count':>6}{'stations':>10}{'fitness':>9}{'time_h':>8}{'energy':>9}{'cpu_s':>7}")
for size in ("small", "medium", "large"):
    g = [r for r in rows if r[1] == size and r[3] != ""]
    if g:
        m = lambda i: np.mean([r[i] for r in g])
        print(f"{size:8}{len(g):>6}{m(2):>10.1f}{m(3):>9.3f}{m(4):>8.1f}{m(5):>9.1f}{m(8):>7.2f}")
print(f"\nResults saved to {a.out}  (total {time.time() - t_start:.0f} s)")