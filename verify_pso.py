"""
Checks that pso_evrp.py is working correctly.
Usage:  python verify_pso.py instance1.json
"""
import sys, json
import numpy as np
from pso_evrp import Problem, pso, fitness

path = sys.argv[1] if len(sys.argv) > 1 else "instance1.json"
P = Problem(path)
d = json.load(open(path))
ok_all = True

def result(name, ok, info=""):
    global ok_all
    ok_all &= ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {info}")

# ---------------------------------------------------------------- run PSO once
F, sol, hist = pso(P, w1=0.5, seed=1)
print(f"PSO route: {' -> '.join(map(str, sol['route']))} | "
      f"time {sol['time_h']:.2f} h | energy {sol['TEC_kWh']:.2f} kWh\n")

# ---------------------------------------------------------------- CHECK 1: route is valid in the graph
r = sol["route"][1:-1]                                   # stations only
valid = (str(r[0]) in d["source_arcs"] and str(r[-1]) in d["dest_arcs"]
         and all(f"{a}-{b}" in d["arcs"] for a, b in zip(r, r[1:])))
result("1. Route uses only real roads S -> ... -> D", valid)

# ---------------------------------------------------------------- CHECK 2: recompute time & energy by hand
stops = dict(sol["stops"])
legs = ([d["source_arcs"][str(r[0])]] + [d["arcs"][f"{a}-{b}"] for a, b in zip(r, r[1:])]
        + [d["dest_arcs"][str(r[-1])]])
E = sum(l["TEC"] for l in legs) + sum(d["stations"][k]["TEC_delta"] for k in stops)
T = sum(l["time_h"] for l in legs) + sum(
    d["stations"][k]["time_delta_h"] + d["stations"][k]["w_h"] + kwh / d["stations"][k]["L_kW"]
    for k, kwh in stops.items())
result("2. Time and energy recomputed from JSON match",
       abs(E - sol["TEC_kWh"]) < 0.1 and abs(T - sol["time_h"]) < 0.01,
       f"(by hand: {T:.2f} h, {E:.2f} kWh)")

# ---------------------------------------------------------------- CHECK 3: battery never below reserve / above full
C, reserve = P.C, P.q_min * P.C
b, lowest, highest = P.q0 * C, 1e9, 0
for i, leg in enumerate(legs):
    b -= leg["TEC"]; lowest = min(lowest, b)
    if i < len(r) and r[i] in stops:
        b -= d["stations"][r[i]]["TEC_delta"]; b += stops[r[i]]; highest = max(highest, b)
result("3. Battery always between reserve and 100%",
       lowest >= reserve - 0.05 and highest <= C + 0.05,
       f"(lowest {lowest:.1f} kWh, reserve {reserve:.1f}, highest {highest:.1f}, capacity {C})")

# ---------------------------------------------------------------- CHECK 4: PSO beats random search
rng = np.random.default_rng(0)
n_eval = 50 * 301                                        # same number of evaluations as PSO
rand_best = min(fitness(rng.random(2 * P.n), P, 0.5)[0] for _ in range(n_eval))
result("4. PSO is at least as good as random search (same budget)",
       F <= rand_best + 1e-9, f"(PSO {F:.4f} vs random {rand_best:.4f})")

# ---------------------------------------------------------------- CHECK 5: convergence never gets worse
result("5. Best fitness never increases over iterations",
       all(b <= a + 1e-12 for a, b in zip(hist, hist[1:])),
       f"(start {hist[0]:.4f} -> end {hist[-1]:.4f})")

# ---------------------------------------------------------------- CHECK 6: weights behave correctly
_, s_time, _ = pso(P, w1=1.0, seed=1)
_, s_energy, _ = pso(P, w1=0.0, seed=1)
result("6. w1=1 gives faster route, w1=0 gives lower-energy route",
       s_time["time_h"] <= s_energy["time_h"] + 1e-6 and s_energy["TEC_kWh"] <= s_time["TEC_kWh"] + 1e-6,
       f"\n      time-only  : {s_time['time_h']:.2f} h, {s_time['TEC_kWh']:.2f} kWh"
       f"\n      energy-only: {s_energy['time_h']:.2f} h, {s_energy['TEC_kWh']:.2f} kWh")

print("\nALL CHECKS PASSED - PSO is working." if ok_all else "\nSOME CHECKS FAILED - send me the output.")