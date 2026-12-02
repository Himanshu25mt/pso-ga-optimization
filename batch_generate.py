import os, json, random, time, csv
import generate_dataset as g

# fast checks (no path enumeration) -> works for big graphs too
def analyse_fast(inst):
    v, C = inst["vehicle"], inst["vehicle"]["C_kWh"]
    res, st = v["q_min"] * C, inst["stations"]
    n = len(inst["nodes"])
    adj = {int(k): vs for k, vs in inst["adj"].items()}
    order = sorted(range(n), key=lambda i: inst["nodes"][i]["level"])   # topological order
    # count S->D paths with dynamic programming
    ways = [0] * n
    for s in inst["source_arcs"]: ways[int(s)] = 1
    for u in order:
        for w in adj[u]: ways[w] += ways[u]
    n_paths = sum(ways[int(d)] for d in inst["dest_arcs"])
    # feasibility (full charge at every stop): each leg must fit in one battery
    ok = [False] * n
    for s, a in inst["source_arcs"].items():
        if v["alpha_soc"] * C - a["TEC"] >= res: ok[int(s)] = True
    for u in order:
        if not ok[u]: continue
        for w in adj[u]:
            if C - st[u]["TEC_delta"] - inst["arcs"][f"{u}-{w}"]["TEC"] >= res: ok[w] = True
    feasible = any(ok[int(d)] and C - st[int(d)]["TEC_delta"] - a["TEC"] >= res
                   for d, a in inst["dest_arcs"].items())
    # minimum driving energy S->D (DP shortest path)
    best = [float("inf")] * n
    for s, a in inst["source_arcs"].items(): best[int(s)] = a["TEC"]
    for u in order:
        for w in adj[u]: best[w] = min(best[w], best[u] + inst["arcs"][f"{u}-{w}"]["TEC"])
    min_tec = min(best[int(d)] + a["TEC"] for d, a in inst["dest_arcs"].items())
    return {"n_stations": n,
            "n_arcs": len(inst["arcs"]) + len(inst["source_arcs"]) + len(inst["dest_arcs"]),
            "n_paths": n_paths, "feasible": feasible,
            "min_driving_TEC_kWh": round(min_tec, 2),
            "charging_required": min_tec > (v["alpha_soc"] - v["q_min"]) * C,
            "trip_km_straight": inst["destination"]["x_km"]}

g.analyse = analyse_fast            # replace the slow checker

# ------------------------------------------------ settings (change these)
N = 1000                    # how many datasets
OUT = "datasets"            # output folder
SIZES = {                   # name: (levels range, max nodes/level range, p_edge range)
    "small":  ((2, 4),   (3, 5),  (0.5, 0.7)),
    "medium": ((5, 8),   (4, 7),  (0.4, 0.6)),
    "large":  ((9, 14),  (6, 10), (0.3, 0.5)),
}
MASTER_SEED = 2026          # same seed -> same 1000 datasets every time

os.makedirs(OUT, exist_ok=True)
rng = random.Random(MASTER_SEED)
t0 = time.time()
with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["file", "size", "levels", "max_nodes", "p_edge", "seed", "stations",
                "arcs", "paths", "trip_km", "min_TEC_kWh", "charging_required"])
    for k in range(N):
        size = list(SIZES)[k % 3]                     # equal small / medium / large
        (l1, l2), (m1, m2), (p1, p2) = SIZES[size]
        levels, maxn = rng.randint(l1, l2), rng.randint(m1, m2)
        p_edge, seed = round(rng.uniform(p1, p2), 2), rng.randint(0, 10**8)
        name = f"inst_{k+1:04d}_{size}"
        inst = g.make_instance(name, levels, maxn, p_edge, seed=seed)
        with open(os.path.join(OUT, name + ".json"), "w") as jf:
            json.dump(inst, jf)
        m = inst["meta"]
        w.writerow([name + ".json", size, levels, maxn, p_edge, m["seed_used"], m["n_stations"],
                    m["n_arcs"], m["n_paths"], round(m["trip_km_straight"]), m["min_driving_TEC_kWh"],
                    m["charging_required"]])
        if (k + 1) % 100 == 0:
            print(f"{k+1}/{N} done  ({time.time()-t0:.1f}s)")
print("All done. Files in", OUT)