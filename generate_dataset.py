"""
Instance generator for the personal EV routing problem (Time vs TEC).

Graph structure follows Rajesh, Jain & Kotecha (2022), Algorithm 1:
a layered DAG built from (number of levels, max nodes per level, edge probability).
Energy follows Zhang et al. (2018):
    E_ij = eff * [ alpha_ij * m * D_ij + beta * V_ij^2 * D_ij ]
    alpha_ij = a_ij + g*sin(theta_ij) + g*Cr*cos(theta_ij)
    beta     = 0.5 * Cd * A * rho
which in your reduced form is  TEC_ij = k1_ij * D_ij + k2 * D_ij * V_ij^2,
with k1_ij = eff*m*alpha_ij  (arc-specific!)  and  k2 = eff*beta  (vehicle constant).

Units in the output JSON:
    distance km | speed km/h | time h | energy kWh | charging rate kW | elevation m

Usage:
    python generate_dataset.py                 # builds the 4 default instances
    python generate_dataset.py --levels 5 --max-nodes 6 --p-edge 0.5 --seed 7 --out my.json
"""
import argparse
import json
import math
import random

# ---------------------------------------------------------------- vehicle (edit here)
VEHICLE = {
    "C_kWh": 60.0,        # battery capacity
    "alpha_soc": 0.9,     # initial state of charge (fraction of C)
    "mass_kg": 1900.0,    # fixed vehicle mass m (car + driver)
    "Cd": 0.29,           # drag coefficient
    "A_m2": 2.3,          # frontal area
    "Cr": 0.010,          # rolling resistance coefficient
    "rho": 1.225,         # air density kg/m^3
    "g": 9.81,
    "eff": 1.25 * 1.11,   # Zhang: motor factor * battery-discharge factor
    "regen": 0.60,        # fraction of negative (downhill) energy recovered
    "q_min": 0.10,        # reserve: never go below 10% SOC
}

ROAD_TYPES = {
    #            speed range km/h   effective accel m/s^2 (stop-go penalty)
    "highway": ((80, 110), (0.00, 0.02)),
    "state":   ((55, 80),  (0.02, 0.05)),
    "urban":   ((30, 50),  (0.05, 0.10)),
}
ROAD_PROBS = {"highway": 0.45, "state": 0.40, "urban": 0.15}

CHARGERS = {
    #          kW     waiting time range (min) - faster chargers have longer queues
    "AC22":  (22.0,  (0, 10)),
    "DC50":  (50.0,  (5, 25)),
    "DC150": (150.0, (10, 45)),
}
CHARGER_PROBS = {"AC22": 0.3, "DC50": 0.45, "DC150": 0.25}

KWH_PER_J = 1.0 / 3.6e6


# ---------------------------------------------------------------- physics
def arc_energy(D_km, V_kmh, theta_rad, a, veh):
    """Battery energy (kWh) to drive D_km at V_kmh on grade theta with accel a.
    Returns (TEC_kWh, k1 [kWh/km], k2 [kWh/(km*(km/h)^2)])."""
    m, g = veh["mass_kg"], veh["g"]
    alpha = a + g * math.sin(theta_rad) + g * veh["Cr"] * math.cos(theta_rad)   # m/s^2
    beta = 0.5 * veh["Cd"] * veh["A_m2"] * veh["rho"]                             # kg/m
    # convert to per-km, km/h units so TEC = k1*D + k2*D*V^2 works with D[km], V[km/h]
    k1 = veh["eff"] * m * alpha * 1000 * KWH_PER_J                   # kWh/km
    k2 = veh["eff"] * beta * 1000 * KWH_PER_J / (3.6 ** 2)           # kWh/(km*(km/h)^2)
    tec = k1 * D_km + k2 * D_km * V_kmh ** 2
    if tec < 0:                       # net downhill: only part of it comes back
        tec *= veh["regen"]
    return tec, k1, k2


def pick(probs, rng):
    r, acc = rng.random(), 0.0
    for k, p in probs.items():
        acc += p
        if r <= acc:
            return k
    return k


# ---------------------------------------------------------------- graph
def level_sizes(levels, max_nodes, total, rng):
    """Random nodes-per-level (Rajesh: randi(1, D)); if total given, force that sum."""
    if total is None:
        return [rng.randint(1, max_nodes) for _ in range(levels)]
    assert levels <= total <= levels * max_nodes, "total nodes impossible"
    sizes = [1] * levels
    while sum(sizes) < total:
        i = rng.randrange(levels)
        if sizes[i] < max_nodes:
            sizes[i] += 1
    return sizes


def make_instance(name, levels, max_nodes, p_edge, seed, total_nodes=None,
                  spacing_km=(110, 160), p_skip=0.10, veh=VEHICLE, max_tries=200):
    for attempt in range(max_tries):
        rng = random.Random(seed + attempt)
        inst = _build(name, levels, max_nodes, p_edge, rng, total_nodes,
                      spacing_km, p_skip, veh)
        if inst["meta"]["feasible"]:
            inst["meta"]["seed_used"] = seed + attempt
            return inst
    raise RuntimeError(f"{name}: no feasible instance in {max_tries} tries")


def _build(name, levels, max_nodes, p_edge, rng, total_nodes, spacing_km, p_skip, veh):
    sizes = level_sizes(levels, max_nodes, total_nodes, rng)

    # --- coordinates: level l sits at x_l along the trip, nodes spread in y
    xs, x = [], 0.0
    for _ in range(levels):
        x += rng.uniform(*spacing_km)
        xs.append(x)
    x_dest = x + rng.uniform(*spacing_km)

    nodes, level_of, by_level = [], [], []
    for l, n in enumerate(sizes):
        ids = []
        for _ in range(n):
            nid = len(nodes)
            nodes.append({
                "id": nid,
                "level": l,
                "x_km": round(xs[l] + rng.uniform(-15, 15), 2),
                "y_km": round(rng.uniform(-60, 60), 2),
                "elev_m": round(rng.uniform(50, 900), 1),
            })
            level_of.append(l)
            ids.append(nid)
        by_level.append(ids)
    S = {"x_km": 0.0, "y_km": 0.0, "elev_m": round(rng.uniform(50, 900), 1)}
    Dn = {"x_km": round(x_dest, 2), "y_km": 0.0, "elev_m": round(rng.uniform(50, 900), 1)}

    def road_dist(p, q):
        e = math.hypot(p["x_km"] - q["x_km"], p["y_km"] - q["y_km"])
        return round(e * rng.uniform(1.15, 1.35), 2)          # circuity factor

    def arc(p, q):
        D = road_dist(p, q)
        rtype = pick(ROAD_PROBS, rng)
        (vlo, vhi), (alo, ahi) = ROAD_TYPES[rtype]
        V = round(rng.uniform(vlo, vhi), 1)
        a = round(rng.uniform(alo, ahi), 3)
        theta = math.atan((q["elev_m"] - p["elev_m"]) / (D * 1000))   # from elevations
        tec, k1, k2 = arc_energy(D, V, theta, a, veh)
        return {"D": D, "V": V, "theta_deg": round(math.degrees(theta), 4), "a": a,
                "road": rtype, "k1": round(k1, 6), "k2": k2,
                "time_h": round(D / V, 4), "TEC": round(tec, 4)}

    # --- edges: Rajesh Algorithm 1 (level l -> l+1 with prob p_edge) + optional skips
    edges = {}
    for l in range(levels - 1):
        for i in by_level[l]:
            for j in by_level[l + 1]:
                if rng.random() <= p_edge:
                    edges[(i, j)] = None
        # guarantee: every node has >=1 out-edge and every next-level node >=1 in-edge
        for i in by_level[l]:
            if not any((i, j) in edges for j in by_level[l + 1]):
                edges[(i, rng.choice(by_level[l + 1]))] = None
        for j in by_level[l + 1]:
            if not any((i, j) in edges for i in by_level[l]):
                edges[(rng.choice(by_level[l]), j)] = None
        if l + 2 < levels and p_skip > 0:                     # bypass a level
            for i in by_level[l]:
                for j in by_level[l + 2]:
                    if rng.random() <= p_skip:
                        edges[(i, j)] = None
    arcs = {f"{i}-{j}": arc(nodes[i], nodes[j]) for (i, j) in edges}

    # source connects to level 0, last level connects to destination
    src_arcs = {str(i): arc(S, nodes[i]) for i in by_level[0]}
    dst_arcs = {str(i): arc(nodes[i], Dn) for i in by_level[-1]}

    # --- station attributes
    stations = []
    for nd in nodes:
        ctype = pick(CHARGER_PROBS, rng)
        L, (wlo, whi) = CHARGERS[ctype]
        delta = round(rng.uniform(0.5, 6.0), 2)               # detour km (round trip)
        v_det = round(rng.uniform(30, 45), 1)                 # detour driven at urban speed
        tec_d, _, _ = arc_energy(delta, v_det, 0.0, 0.07, veh)
        stations.append({
            "id": nd["id"], "charger": ctype, "L_kW": L,
            "w_h": round(rng.uniform(wlo, whi) / 60, 4),
            "delta_km": delta, "V_detour": v_det,
            "time_delta_h": round(delta / v_det, 4),
            "TEC_delta": round(tec_d, 4),
        })

    inst = {
        "name": name,
        "vehicle": veh,
        "params": {"levels": levels, "max_nodes": max_nodes, "p_edge": p_edge,
                   "p_skip": p_skip, "level_sizes": sizes},
        "source": S, "destination": Dn,
        "nodes": nodes, "stations": stations,
        "arcs": arcs, "source_arcs": src_arcs, "dest_arcs": dst_arcs,
        "adj": {str(i): sorted(j for (a_, j) in edges if a_ == i) for i in range(len(nodes))},
    }
    inst["meta"] = analyse(inst)
    return inst


# ---------------------------------------------------------------- checks
def enumerate_paths(inst):
    """All S->D paths (list of station ids). Fine for small instances."""
    adj = {int(k): v for k, v in inst["adj"].items()}
    dests = {int(k) for k in inst["dest_arcs"]}
    out = []

    def dfs(u, path):
        if u in dests:
            out.append(path[:])
        for v in adj[u]:
            path.append(v); dfs(v, path); path.pop()

    for s in inst["source_arcs"]:
        dfs(int(s), [int(s)])
    return out


def path_feasible_full_charge(inst, path):
    """Feasible if charging to 100% at every station on the path is enough."""
    v, C = inst["vehicle"], inst["vehicle"]["C_kWh"]
    st = inst["stations"]
    reserve = v["q_min"] * C
    e = v["alpha_soc"] * C - inst["source_arcs"][str(path[0])]["TEC"]
    if e < reserve:
        return False
    for k, i in enumerate(path):
        e = C - st[i]["TEC_delta"]                              # detour, then charge full
        nxt = (inst["dest_arcs"][str(i)]["TEC"] if k == len(path) - 1
               else inst["arcs"][f"{i}-{path[k + 1]}"]["TEC"])
        e -= nxt
        if e < reserve:
            return False
    return True


def analyse(inst):
    paths = enumerate_paths(inst)
    feas = [p for p in paths if path_feasible_full_charge(inst, p)]
    v = inst["vehicle"]
    usable = (v["alpha_soc"] - v["q_min"]) * v["C_kWh"]
    # shortest-energy direct "no charging" check: is any path doable without charging?
    def tec_path(p):
        t = inst["source_arcs"][str(p[0])]["TEC"] + inst["dest_arcs"][str(p[-1])]["TEC"]
        t += sum(inst["arcs"][f"{a}-{b}"]["TEC"] for a, b in zip(p, p[1:]))
        return t
    min_tec = min(tec_path(p) for p in paths) if paths else None
    return {
        "n_stations": len(inst["nodes"]),
        "n_arcs": len(inst["arcs"]) + len(inst["source_arcs"]) + len(inst["dest_arcs"]),
        "n_paths": len(paths),
        "n_feasible_paths": len(feas),
        "feasible": len(feas) > 0,
        "min_driving_TEC_kWh": round(min_tec, 2) if min_tec else None,
        "charging_required": bool(min_tec and min_tec > usable),
        "trip_km_straight": inst["destination"]["x_km"],
    }


# ---------------------------------------------------------------- main
DEFAULT_INSTANCES = [
    # name, levels, max nodes/level, p_edge, total nodes  (sizes mirror Rajesh et al.)
    ("instance1", 2, 6, 0.6, 10),
    ("instance2", 4, 4, 0.6, 12),
    ("instance3", 6, 6, 0.5, 28),
    ("instance4", 8, 5, 0.5, 26),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int)
    ap.add_argument("--max-nodes", type=int, default=5)
    ap.add_argument("--p-edge", type=float, default=0.5)
    ap.add_argument("--total", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="custom.json")
    args = ap.parse_args()

    jobs = ([(args.out.replace(".json", ""), args.levels, args.max_nodes, args.p_edge, args.total)]
            if args.levels else DEFAULT_INSTANCES)
    for k, (name, lv, mx, pe, tot) in enumerate(jobs):
        inst = make_instance(name, lv, mx, pe, seed=args.seed + 100 * k, total_nodes=tot)
        with open(f"{name}.json", "w") as f:
            json.dump(inst, f, indent=1)
        m = inst["meta"]
        print(f"{name}: {m['n_stations']} stations, {m['n_arcs']} arcs, "
              f"{m['n_paths']} paths ({m['n_feasible_paths']} feasible), "
              f"trip ~{m['trip_km_straight']:.0f} km, min driving TEC {m['min_driving_TEC_kWh']} kWh, "
              f"charging required: {m['charging_required']}")
