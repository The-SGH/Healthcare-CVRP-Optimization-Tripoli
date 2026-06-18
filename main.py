"""
TRIPOLI HEALTHCARE CVRP — FULL PIPELINE
========================================
Phase 1: Ambient model  — 15 trucks, 6,000 units each, ambient demand
Phase 2: Cold chain model — 5 reefers, 2,200 units each, cold demand
         No-overlap constraint uses Phase 1 arrival times.

Run:  python cvrp_pipeline.py
      → Phase 1 solves and prints results
      → Prompt asks whether to continue to Phase 2
"""

from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp

# ─────────────────────────────────────────────────────────────────────────────
# SHARED DATA
# ─────────────────────────────────────────────────────────────────────────────

NODE_NAMES = [
    "MSO Depot",             # 0
    "Hattin HC",             # 1
    "Al-Ghiran HC",          # 2
    "Al-Qurqani HC",         # 3
    "20 August HC",          # 4
    "Hay Dimashq HC",        # 5
    "Agricultural Project",  # 6
    "Airport Road Complex",  # 7
    "Fashloum HC",           # 8
    "Zawiya Street HC",      # 9
    "Arada HC",              # 10
]

# Ambient demand (units) — Sheet 4
AMBIENT_DEMAND = [0, 4290, 3280, 4100, 3360, 3360, 1800, 3010, 2940, 1720, 3690]

# Cold demand (units) — Sheet 4
COLD_DEMAND = [0, 1210, 720, 900, 640, 640, 200, 490, 560, 280, 810]

# Travel time matrix (min) — congestion baked into urban-core OD pairs
TIME_MATRIX = [
    [ 0, 23, 26,  5, 15, 13, 23, 16, 19, 13, 14],
    [23,  0, 13, 22, 26, 14, 22, 11, 23, 13, 20],
    [31, 14,  0, 24, 29, 16, 18, 13, 23, 17, 22],
    [25, 28, 31,  0, 17, 17, 26, 21, 23, 14, 17],
    [15, 25, 30, 15,  0, 27, 36, 26, 32, 25, 15],
    [14, 13, 19, 19, 27,  0, 14, 10, 20, 14, 14],
    [24, 20, 16, 29, 31, 14,  0, 14, 25, 18, 24],
    [22,  9, 14, 27, 38, 20, 17,  0, 21, 10, 22],
    [24, 28, 34, 27, 38, 27, 33, 26,  0, 12, 16],
    [20, 17, 22, 24, 36, 14, 23, 13, 13,  0, 21],
    [17, 22, 29, 21, 20, 16, 29, 16, 13, 18,  0],
]

# Distance matrix (km) — Sheet 9
DIST_MATRIX = [
    [  0,   15,   20,  2.3,  7.1, 5.5,  11,  10,  8.3,  9,  7.7],
    [ 16,    0,  7.5,   15,   18, 9.4,  13,   7,   15, 7.4,  16],
    [ 20,  8.9,    0,   20,   22,  14,  14,  13,   15,  13,  20],
    [ 18,   16,   21,    0,  7.9, 7.7,  12,  13,   12,  13,  11],
    [5.5,   20,   25,  4.9,    0,  11,  16,  17,   10,  11, 9.3],
    [6.9,  8.7,   14,  9.1,   11,   0, 6.6, 5.6,  4.9, 4.4, 8.9],
    [ 12,   14,   12,   13,   16, 6.5,   0, 9.7,   14,  12,  14],
    [ 12,  5.6,   11,   13,   16, 5.5,  12,   0,    6, 4.2,  14],
    [  7,  9.1,   16,  8.2,   10, 4.8,  11, 5.7,    0, 2.2, 5.7],
    [7.6,   10,   16,  9.8,   11, 4.1, 9.3, 4.4,    3,   0, 8.4],
    [  6,   14,   20,  7.3,  7.7,   8,  14,  11,  4.2, 6.8,   0],
]

N_LOCATIONS   = 11
DEPOT         = 0
DEPOT_OPEN    = 360    # 06:00 in minutes from midnight
MAX_ROUTE_MIN = 720    # 12h horizon
COST_PER_KM   = 0.80
COST_PER_MIN  = 0.30


def format_time(minutes):
    h, m = divmod(int(minutes), 60)
    return f"{h:02d}:{m:02d}"


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 1 — AMBIENT MODEL
# ─────────────────────────────────────────────────────────────────────────────

def run_phase1():
    """
    Solve the ambient CVRP.
    Returns arrival_times dict {node: minutes_from_midnight} if solved,
    or None if no solution found.
    """

    N_AMB_VEHICLES  = 15
    AMBIENT_CAP     = 6000
    UNSERVED_PENALTY = 1_000_000

    vehicle_caps = [AMBIENT_CAP] * N_AMB_VEHICLES

    # ── Model setup ──
    manager = pywrapcp.RoutingIndexManager(N_LOCATIONS, N_AMB_VEHICLES, DEPOT)
    routing = pywrapcp.RoutingModel(manager)

    # Cost callback
    def cost_cb(fi, ti):
        i, j = manager.IndexToNode(fi), manager.IndexToNode(ti)
        return int(DIST_MATRIX[i][j] * COST_PER_KM * 100
                 + TIME_MATRIX[i][j] * COST_PER_MIN * 100)

    routing.SetArcCostEvaluatorOfAllVehicles(
        routing.RegisterTransitCallback(cost_cb)
    )

    # Capacity dimension
    def demand_cb(fi, ti):
        return AMBIENT_DEMAND[manager.IndexToNode(ti)]

    routing.AddDimensionWithVehicleCapacity(
        routing.RegisterTransitCallback(demand_cb),
        0, vehicle_caps, True, "AmbientCap",
    )
    cap_dim = routing.GetDimensionOrDie("AmbientCap")

    # Time dimension (pure travel — CumulVar = arrival time)
    def time_cb(fi, ti):
        return TIME_MATRIX[manager.IndexToNode(fi)][manager.IndexToNode(ti)]

    routing.AddDimension(
        routing.RegisterTransitCallback(time_cb),
        30, MAX_ROUTE_MIN, False, "Time",
    )
    time_dim = routing.GetDimensionOrDie("Time")

    # ── Shift constraint: depart at 06:00, return by 18:00 (max 720 min from midnight) ──
    # CumulVar at Start = absolute clock minutes from midnight; depot opens at 360 (06:00).
    # We pin departure to exactly 360 and cap return at DEPOT_OPEN + MAX_ROUTE_MIN.
    SHIFT_END = DEPOT_OPEN + MAX_ROUTE_MIN   # 360 + 720 = 1080 → 18:00
    for v in range(N_AMB_VEHICLES):
        time_dim.CumulVar(routing.Start(v)).SetRange(DEPOT_OPEN, DEPOT_OPEN)
        time_dim.CumulVar(routing.End(v)).SetMax(SHIFT_END)

    # Unserved penalty
    for node in range(1, N_LOCATIONS):
        routing.AddDisjunction([manager.NodeToIndex(node)], UNSERVED_PENALTY)

    # Search parameters
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    params.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    params.time_limit.seconds = 30
    params.log_search = False   # suppress solver log for cleaner output

    # ── Solve ──
    print("=" * 65)
    print("PHASE 1 — AMBIENT MODEL")
    print(f"  Fleet    : {N_AMB_VEHICLES} trucks × {AMBIENT_CAP:,} units ambient cap")
    print(f"  Demand   : {sum(AMBIENT_DEMAND):,} units / {N_AMB_VEHICLES * AMBIENT_CAP:,} capacity")
    print(f"  Shift    : depart {format_time(DEPOT_OPEN)} → must return by {format_time(SHIFT_END)}  [CONSTRAINT ACTIVE]")
    print("  Solving  : 30 s limit …")
    print("=" * 65)

    solution = routing.SolveWithParameters(params)

    if not solution:
        print(f"\n✗ No solution found (status {routing.status()})")
        return None

    print(f"\n✓ Solved  |  Objective: ${solution.ObjectiveValue()/100:,.2f}")

    arrival_times  = {}
    total_dist     = 0.0
    vehicle_stats  = []   # [{id, load, cap, dist, depart_min, return_min, stops}]

    for v in range(N_AMB_VEHICLES):
        idx = routing.Start(v)
        if routing.IsEnd(solution.Value(routing.NextVar(idx))):
            continue   # vehicle unused

        route_load   = 0
        route_dist   = 0.0
        stops        = []
        depart_min   = solution.Value(time_dim.CumulVar(routing.Start(v)))

        print(f"\nVehicle A-{v+1:02d}:")

        while not routing.IsEnd(idx):
            node = manager.IndexToNode(idx)
            arr  = solution.Value(time_dim.CumulVar(idx))
            cap  = solution.Value(cap_dim.CumulVar(idx))

            if node != DEPOT:
                route_load += AMBIENT_DEMAND[node]
                arrival_times[node] = arr
                stops.append(node)
                print(f"  → {NODE_NAMES[node]:<30}  arr={format_time(arr)}  "
                      f"load={cap:>5,}/{AMBIENT_CAP:,}")
            else:
                print(f"  Depot {NODE_NAMES[node]:<26}  dep={format_time(arr)}")

            nxt = solution.Value(routing.NextVar(idx))
            if not routing.IsEnd(nxt):
                i, j = manager.IndexToNode(idx), manager.IndexToNode(nxt)
                route_dist += DIST_MATRIX[i][j]
            idx = nxt

        ret = solution.Value(time_dim.CumulVar(idx))
        print(f"  → {NODE_NAMES[DEPOT]:<30}  ret={format_time(ret)}")
        print(f"     {route_dist:.1f} km  |  {route_load:,}/{AMBIENT_CAP:,} units")
        total_dist += route_dist

        vehicle_stats.append({
            "id":          f"A-{v+1:02d}",
            "load":        route_load,
            "cap":         AMBIENT_CAP,
            "dist":        route_dist,
            "depart_min":  depart_min,
            "return_min":  ret,
            "stops":       stops,
        })

    print(f"\n{'─'*65}")
    print(f"Total distance : {total_dist:.1f} km")

    # ── Dropped shipments ──
    served   = set(arrival_times.keys())
    unserved = [n for n in range(1, N_LOCATIONS) if n not in served]
    print(f"\n── DROPPED SHIPMENTS ──────────────────────────────────────")
    if unserved:
        dropped_units = sum(AMBIENT_DEMAND[n] for n in unserved)
        print(f"  ⚠  {len(unserved)} node(s) unserved — {dropped_units:,} ambient units NOT delivered:")
        for n in unserved:
            print(f"     Node {n}  {NODE_NAMES[n]:<28}  {AMBIENT_DEMAND[n]:,} units")
    else:
        print(f"  ✓  0 shipments dropped — all 10 nodes served")

    # ── Utilisation per truck ──
    print(f"\n── UTILISATION PER TRUCK ──────────────────────────────────")
    print(f"  {'Vehicle':<10} {'Load':>7} {'Cap':>6}  {'Util':>6}  {'Stops'}")
    print(f"  {'─'*50}")
    for vs in vehicle_stats:
        util = vs['load'] / vs['cap'] * 100
        stop_names = ", ".join(NODE_NAMES[s] for s in vs['stops'])
        print(f"  {vs['id']:<10} {vs['load']:>7,} {vs['cap']:>6,}  {util:>5.1f}%  {stop_names}")
    fleet_util = sum(vs['load'] for vs in vehicle_stats) / (len(vehicle_stats) * AMBIENT_CAP) * 100 if vehicle_stats else 0
    print(f"  {'─'*50}")
    print(f"  {'Fleet avg':<10} {sum(vs['load'] for vs in vehicle_stats):>7,} "
          f"{len(vehicle_stats)*AMBIENT_CAP:>6,}  {fleet_util:>5.1f}%")

    # ── Hours driven per truck ──
    print(f"\n── HOURS DRIVEN PER TRUCK ─────────────────────────────────")
    print(f"  {'Vehicle':<10} {'Depart':>8} {'Return':>8}  {'Drive time':>12}  Shift OK?")
    print(f"  {'─'*55}")
    for vs in vehicle_stats:
        drive_min = vs['return_min'] - vs['depart_min']
        drive_hrs = drive_min / 60
        shift_ok  = "✓" if vs['return_min'] <= SHIFT_END else f"✗ BREACH ({format_time(vs['return_min'])})"
        print(f"  {vs['id']:<10} {format_time(vs['depart_min']):>8} {format_time(vs['return_min']):>8}  "
              f"{drive_min:>5} min ({drive_hrs:.2f}h)  {shift_ok}")

    # ── Shift constraint summary ──
    breaches = [vs for vs in vehicle_stats if vs['return_min'] > SHIFT_END]
    print(f"\n── SHIFT CONSTRAINT ({format_time(DEPOT_OPEN)}–{format_time(SHIFT_END)}) ───────────────────────")
    print(f"  Shift window    : {format_time(DEPOT_OPEN)} → {format_time(SHIFT_END)}  (max {MAX_ROUTE_MIN} min / "
          f"{MAX_ROUTE_MIN/60:.0f}h per driver)")
    print(f"  Constraint type : Hard upper-bound on CumulVar(End)")
    if breaches:
        print(f"  ⚠  {len(breaches)} vehicle(s) breached shift window:")
        for vs in breaches:
            print(f"     {vs['id']}  returned {format_time(vs['return_min'])}")
    else:
        print(f"  ✓  All {len(vehicle_stats)} active vehicles returned within shift window")

    print(f"\nArrival times for Phase 2:")
    print(f"  {'Node':<5} {'Facility':<30} {'Arrival'}")
    print(f"  {'─'*50}")
    for node in sorted(arrival_times):
        print(f"  {node:<5} {NODE_NAMES[node]:<30} {format_time(arrival_times[node])}")

    return arrival_times


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 2 — COLD CHAIN MODEL
# ─────────────────────────────────────────────────────────────────────────────

def run_phase2(ambient_arrivals):
    """
    Solve the cold-chain CVRP using Phase 1 arrival times for no-overlap.
    ambient_arrivals: dict {node: minutes_from_midnight}
    """

    N_REEF_VEHICLES  = 5
    COLD_CAP         = 2200
    NO_OVERLAP_GAP   = 15   # minutes
    UNSERVED_PENALTY = 1_000_000

    vehicle_caps = [COLD_CAP] * N_REEF_VEHICLES

    # ── Model setup ──
    manager = pywrapcp.RoutingIndexManager(N_LOCATIONS, N_REEF_VEHICLES, DEPOT)
    routing = pywrapcp.RoutingModel(manager)

    # Cost callback
    def cost_cb(fi, ti):
        i, j = manager.IndexToNode(fi), manager.IndexToNode(ti)
        return int(DIST_MATRIX[i][j] * COST_PER_KM * 100
                 + TIME_MATRIX[i][j] * COST_PER_MIN * 100)

    routing.SetArcCostEvaluatorOfAllVehicles(
        routing.RegisterTransitCallback(cost_cb)
    )

    # Cold capacity dimension
    def cold_demand_cb(fi, ti):
        return COLD_DEMAND[manager.IndexToNode(ti)]

    routing.AddDimensionWithVehicleCapacity(
        routing.RegisterTransitCallback(cold_demand_cb),
        0, vehicle_caps, True, "ColdCap",
    )
    cold_dim = routing.GetDimensionOrDie("ColdCap")

    # Time dimension (pure travel — CumulVar = arrival time)
    def time_cb(fi, ti):
        return TIME_MATRIX[manager.IndexToNode(fi)][manager.IndexToNode(ti)]

    routing.AddDimension(
        routing.RegisterTransitCallback(time_cb),
        30, MAX_ROUTE_MIN, False, "Time",
    )
    time_dim = routing.GetDimensionOrDie("Time")

    # Shift constraint: depart at 06:00, return by 18:00
    SHIFT_END = DEPOT_OPEN + MAX_ROUTE_MIN
    for v in range(N_REEF_VEHICLES):
        time_dim.CumulVar(routing.Start(v)).SetRange(DEPOT_OPEN, DEPOT_OPEN)
        time_dim.CumulVar(routing.End(v)).SetMax(SHIFT_END)

    # No-overlap constraint
    print("\nApplying no-overlap constraints (±15 min around each ambient arrival):")
    for node, amb_arr in ambient_arrivals.items():
        node_idx = manager.NodeToIndex(node)
        lo = amb_arr - NO_OVERLAP_GAP
        hi = amb_arr + NO_OVERLAP_GAP
        if lo >= 0 and hi < MAX_ROUTE_MIN:
            time_dim.CumulVar(node_idx).RemoveInterval(lo, hi)
            print(f"  Node {node:2d} {NODE_NAMES[node]:<25} "
                  f"forbidden [{format_time(lo)}–{format_time(hi)}]")

    # Unserved penalty
    for node in range(1, N_LOCATIONS):
        routing.AddDisjunction([manager.NodeToIndex(node)], UNSERVED_PENALTY)

    # Search parameters
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    params.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    params.time_limit.seconds = 60
    params.log_search = False

    # ── Solve ──
    print("\n" + "=" * 65)
    print("PHASE 2 — COLD CHAIN MODEL")
    print(f"  Fleet    : {N_REEF_VEHICLES} reefers × {COLD_CAP:,} units cold cap")
    print(f"  Demand   : {sum(COLD_DEMAND):,} units / {N_REEF_VEHICLES * COLD_CAP:,} capacity")
    print(f"  Shift    : depart {format_time(DEPOT_OPEN)} → must return by {format_time(SHIFT_END)}  [CONSTRAINT ACTIVE]")
    print("  Solving  : 60 s limit …")
    print("=" * 65)

    solution = routing.SolveWithParameters(params)

    if not solution:
        print(f"\n✗ No solution found (status {routing.status()})")
        print("  Try reducing NO_OVERLAP_GAP or increasing MAX_ROUTE_MIN.")
        return

    print(f"\n✓ Solved  |  Objective: ${solution.ObjectiveValue()/100:,.2f}")

    reefer_names    = ["R-01", "R-02", "R-03", "R-04", "R-05"]
    total_dist      = 0.0
    reefer_arrivals = {}   # {node: reefer_arrival_min}
    vehicle_stats   = []   # [{id, load, cap, dist, depart_min, return_min, stops}]

    for v in range(N_REEF_VEHICLES):
        idx = routing.Start(v)
        if routing.IsEnd(solution.Value(routing.NextVar(idx))):
            continue

        route_load  = 0
        route_dist  = 0.0
        stops       = []
        depart_min  = solution.Value(time_dim.CumulVar(routing.Start(v)))

        print(f"\nVehicle {reefer_names[v]}:")

        while not routing.IsEnd(idx):
            node = manager.IndexToNode(idx)
            arr  = solution.Value(time_dim.CumulVar(idx))
            cap  = solution.Value(cold_dim.CumulVar(idx))

            if node != DEPOT:
                route_load += COLD_DEMAND[node]
                reefer_arrivals[node] = arr
                stops.append(node)
                amb = ambient_arrivals.get(node)
                gap_str = f"  Δ={arr - amb:+d} min" if amb else ""
                print(f"  → {NODE_NAMES[node]:<30}  arr={format_time(arr)}  "
                      f"load={cap:>5,}/{COLD_CAP:,}{gap_str}")
            else:
                print(f"  Depot {NODE_NAMES[node]:<26}  dep={format_time(arr)}")

            nxt = solution.Value(routing.NextVar(idx))
            if not routing.IsEnd(nxt):
                i, j = manager.IndexToNode(idx), manager.IndexToNode(nxt)
                route_dist += DIST_MATRIX[i][j]
            idx = nxt

        ret = solution.Value(time_dim.CumulVar(idx))
        print(f"  → {NODE_NAMES[DEPOT]:<30}  ret={format_time(ret)}")
        print(f"     {route_dist:.1f} km  |  {route_load:,}/{COLD_CAP:,} units")
        total_dist += route_dist

        vehicle_stats.append({
            "id":          reefer_names[v],
            "load":        route_load,
            "cap":         COLD_CAP,
            "dist":        route_dist,
            "depart_min":  depart_min,
            "return_min":  ret,
            "stops":       stops,
        })

    print(f"\n{'─'*65}")
    print(f"Total distance : {total_dist:.1f} km")

    # ── No-overlap verification ──
    print(f"\nNo-overlap verification:")
    print(f"  {'Node':<5} {'Facility':<25} {'Ambient':<9} {'Reefer':<9} {'Gap':<8} Status")
    print(f"  {'─'*60}")
    violations = []
    for node in range(1, N_LOCATIONS):
        amb  = ambient_arrivals.get(node, "—")
        reef = reefer_arrivals.get(node)
        if reef is None:
            print(f"  {node:<5} {NODE_NAMES[node]:<25} {format_time(amb):<9} {'UNSERVED'}")
            continue
        diff = abs(reef - amb)
        ok   = "✓" if diff > NO_OVERLAP_GAP else "✗ VIOLATION"
        if diff <= NO_OVERLAP_GAP:
            violations.append(node)
        print(f"  {node:<5} {NODE_NAMES[node]:<25} {format_time(amb):<9} "
              f"{format_time(reef):<9} {diff:>4} min  {ok}")

    print()
    if violations:
        print(f"⚠  Violations at: {[NODE_NAMES[n] for n in violations]}")
    else:
        print("✓  All no-overlap constraints respected")

    # ── Dropped shipments ──
    unserved_cold = [n for n in range(1, N_LOCATIONS) if n not in reefer_arrivals]
    print(f"\n── DROPPED SHIPMENTS ──────────────────────────────────────")
    if unserved_cold:
        dropped_units = sum(COLD_DEMAND[n] for n in unserved_cold)
        print(f"  ⚠  {len(unserved_cold)} node(s) unserved — {dropped_units:,} cold units NOT delivered:")
        for n in unserved_cold:
            print(f"     Node {n}  {NODE_NAMES[n]:<28}  {COLD_DEMAND[n]:,} units")
    else:
        print(f"  ✓  0 shipments dropped — all 10 nodes served by reefers")

    # ── Utilisation per truck ──
    print(f"\n── UTILISATION PER TRUCK ──────────────────────────────────")
    print(f"  {'Vehicle':<10} {'Load':>7} {'Cap':>6}  {'Util':>6}  {'Stops'}")
    print(f"  {'─'*50}")
    for vs in vehicle_stats:
        util = vs['load'] / vs['cap'] * 100
        stop_names = ", ".join(NODE_NAMES[s] for s in vs['stops'])
        print(f"  {vs['id']:<10} {vs['load']:>7,} {vs['cap']:>6,}  {util:>5.1f}%  {stop_names}")
    fleet_util = sum(vs['load'] for vs in vehicle_stats) / (len(vehicle_stats) * COLD_CAP) * 100 if vehicle_stats else 0
    print(f"  {'─'*50}")
    print(f"  {'Fleet avg':<10} {sum(vs['load'] for vs in vehicle_stats):>7,} "
          f"{len(vehicle_stats)*COLD_CAP:>6,}  {fleet_util:>5.1f}%")

    # ── Hours driven per truck ──
    print(f"\n── HOURS DRIVEN PER TRUCK ─────────────────────────────────")
    print(f"  {'Vehicle':<10} {'Depart':>8} {'Return':>8}  {'Drive time':>12}  Shift OK?")
    print(f"  {'─'*55}")
    for vs in vehicle_stats:
        drive_min = vs['return_min'] - vs['depart_min']
        drive_hrs = drive_min / 60
        shift_ok  = "✓" if vs['return_min'] <= SHIFT_END else f"✗ BREACH ({format_time(vs['return_min'])})"
        print(f"  {vs['id']:<10} {format_time(vs['depart_min']):>8} {format_time(vs['return_min']):>8}  "
              f"{drive_min:>5} min ({drive_hrs:.2f}h)  {shift_ok}")

    # ── Shift constraint summary ──
    breaches = [vs for vs in vehicle_stats if vs['return_min'] > SHIFT_END]
    print(f"\n── SHIFT CONSTRAINT ({format_time(DEPOT_OPEN)}–{format_time(SHIFT_END)}) ───────────────────────")
    print(f"  Shift window    : {format_time(DEPOT_OPEN)} → {format_time(SHIFT_END)}  (max {MAX_ROUTE_MIN} min / "
          f"{MAX_ROUTE_MIN/60:.0f}h per driver)")
    print(f"  Constraint type : Hard upper-bound on CumulVar(End)")
    if breaches:
        print(f"  ⚠  {len(breaches)} vehicle(s) breached shift window:")
        for vs in breaches:
            print(f"     {vs['id']}  returned {format_time(vs['return_min'])}")
    else:
        print(f"  ✓  All {len(vehicle_stats)} active reefers returned within shift window")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN — sequential pipeline with prompt
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # ── Phase 1 ──
    arrival_times = run_phase1()

    if arrival_times is None:
        print("\nPhase 1 failed — cannot continue to Phase 2.")
        raise SystemExit(1)

    # ── Prompt ──
    print("\n" + "=" * 65)
    while True:
        answer = input("Continue to Phase 2 (cold chain)? [y/n]: ").strip().lower()
        if answer in ("y", "yes"):
            break
        if answer in ("n", "no"):
            print("Stopping after Phase 1.")
            raise SystemExit(0)
        print("  Please enter y or n.")

    # ── Phase 2 ──
    run_phase2(arrival_times)

    print("\n" + "=" * 65)
    print("PIPELINE COMPLETE")
    print("=" * 65)