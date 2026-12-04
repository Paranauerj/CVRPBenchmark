#!/usr/bin/env python3
"""
Hardware-Matched & Uniform-Fleet Tuned OR-Tools Experiment (R1-2 & R1-4)
========================================================================
Addresses Reviewer 1's requests for:
  1. A tuned Google OR-Tools configuration (tuned strictly on training instances)
  2. Strictly uniform fleet size K across all compared solvers (zero vehicle_retry divergence)
  3. 100% hardware-matched comparison on the local Ryzen 7 5700U (never mixing USAL Xeon
     and local Ryzen wall-clock trajectories).

Stages:
  Stage 1 (Tuning on Train Subset):
    Evaluates 9 OR-Tools configurations (default GLS baselines + tuned GLS lambda, penalty reset,
    cross-exchange/relocate-neighbors/close-nodes LNS operators, and Iterated Local Search) on
    40 stratified training instances (T_tune = min(0.5*N, 20s), uniform K_unif).
    Selects the single best tuned configuration C* minimizing mean gap to BKS.

  Stage 2 (Hardware-Matched Test Evaluation on All 200 Unseen Test Instances):
    Under exact operational budget T_i = min(0.5*N_i, 60s) and strictly uniform K_unif:
    Runs on the same CPU and worker pool:
      - Tuned OR-Tools (C*)
      - Default Christofides + GLS
      - Default PCI + GLS
      - Any additional portfolio solver(s) selected by the trained LightGBM Ranker for instance i
    Records full 0.5s trajectories, computes query-level & equal-instance gaps, gains, 95% CIs,
    and paired Wilcoxon tests on the exact same hardware and uniform fleet cap.

Usage:
  python run_tuned_ortools_r2.py --workers 8
"""
import os
import sys
import json
import time
import math
import pickle
import argparse
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats
from ortools.constraint_solver import pywrapcp, routing_enums_pb2 as RE
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from lightgbm import LGBMRanker

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from components.utils import instance_data_parser, solution_parser

SPLIT_CSV = os.path.join(SCRIPT_DIR, "benchmark_1000_train_test_split_ids.csv")
MEAS_CSV = os.path.join(SCRIPT_DIR, "measurable_features_1000_instances.csv")
OR_EXCEL = os.path.join(SCRIPT_DIR, "or-tools_gaetano_benchmark_(1,000_random_instances)_20501208_174656.xlsx")
CACHE_PKL = os.path.join(SCRIPT_DIR, "anytime_cvrp_preprocessed_cache.pkl")
INSTANCES_DIR = os.path.join(SCRIPT_DIR, "instances", "gaetano")
OUT_DIR = os.path.join(SCRIPT_DIR, "r2_tuned_ortools_output")
OUT_JSON = os.path.join(SCRIPT_DIR, "r2_tuned_ortools_results.json")

PRIMARY_SEED = 93
CHECKPOINT_STEP = 0.5

FS_MAP = {
    "Christofides": RE.FirstSolutionStrategy.CHRISTOFIDES,
    "Parallel Cheapest Insertion": RE.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION,
    "Savings (Clarke-Wright)": RE.FirstSolutionStrategy.SAVINGS,
}
MH_MAP = {
    "Guided Local Search (GLS)": RE.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH,
    "Tabu Search": RE.LocalSearchMetaheuristic.TABU_SEARCH,
    "Simulated Annealing": RE.LocalSearchMetaheuristic.SIMULATED_ANNEALING,
}

# Candidate OR-Tools configurations for Stage 1 tuning (all compared under identical uniform K_unif)
TUNING_CANDIDATES = [
    {
        "id": "Default_Chr_GLS",
        "fs": "Christofides",
        "mh": "Guided Local Search (GLS)",
        "params": {},
        "is_default_control": True,
    },
    {
        "id": "Default_PCI_GLS",
        "fs": "Parallel Cheapest Insertion",
        "mh": "Guided Local Search (GLS)",
        "params": {},
        "is_default_control": True,
    },
    {
        "id": "Tuned_Chr_GLS_lam005",
        "fs": "Christofides",
        "mh": "Guided Local Search (GLS)",
        "params": {"gls_lambda": 0.05},
        "is_default_control": False,
    },
    {
        "id": "Tuned_Chr_GLS_lam020",
        "fs": "Christofides",
        "mh": "Guided Local Search (GLS)",
        "params": {"gls_lambda": 0.20},
        "is_default_control": False,
    },
    {
        "id": "Tuned_Chr_GLS_lam050",
        "fs": "Christofides",
        "mh": "Guided Local Search (GLS)",
        "params": {"gls_lambda": 0.50},
        "is_default_control": False,
    },
    {
        "id": "Tuned_Chr_GLS_reset",
        "fs": "Christofides",
        "mh": "Guided Local Search (GLS)",
        "params": {"gls_lambda": 0.10, "gls_reset": True},
        "is_default_control": False,
    },
    {
        "id": "Tuned_Chr_GLS_CrossLNS",
        "fs": "Christofides",
        "mh": "Guided Local Search (GLS)",
        "params": {
            "gls_lambda": 0.10,
            "use_cross_exchange": True,
            "use_relocate_neighbors": True,
            "use_close_nodes_lns": True,
            "lns_ms": 200,
        },
        "is_default_control": False,
    },
    {
        "id": "Tuned_PCI_GLS_CrossLNS_lam020",
        "fs": "Parallel Cheapest Insertion",
        "mh": "Guided Local Search (GLS)",
        "params": {
            "gls_lambda": 0.20,
            "use_cross_exchange": True,
            "use_relocate_neighbors": True,
            "use_close_nodes_lns": True,
            "lns_ms": 200,
        },
        "is_default_control": False,
    },
    {
        "id": "Tuned_Chr_GLS_CrossLNS_lam020",
        "fs": "Christofides",
        "mh": "Guided Local Search (GLS)",
        "params": {
            "gls_lambda": 0.20,
            "use_cross_exchange": True,
            "use_relocate_neighbors": True,
            "use_close_nodes_lns": True,
            "lns_ms": 200,
        },
        "is_default_control": False,
    },
]


def compute_uniform_k(k_min: int, n_customers: int) -> int:
    """Generous uniform fleet cap matching canonical unbounded-fleet CVRP (zero retry divergence)."""
    return int(min(n_customers, max(k_min + 6, math.ceil(k_min * 1.25))))


def solve_ortools_trajectory(inst_data: dict, k_unif: int, fs_name: str, mh_name: str,
                             time_limit_s: float, params: dict, seed: int = 42):
    """
    Runs a single OR-Tools solve with strictly fixed uniform fleet cap k_unif and records
    incumbent best cost at every 0.5s wall-clock checkpoint up to time_limit_s.
    """
    dist_mat = inst_data["distance_matrix"]
    demands = inst_data["demands"]
    cap = int(inst_data["capacity"])
    depot = int(inst_data.get("depot", 0))

    manager = pywrapcp.RoutingIndexManager(len(dist_mat), k_unif, depot)
    routing = pywrapcp.RoutingModel(manager)

    def dist_cb(from_index, to_index):
        return dist_mat[manager.IndexToNode(from_index)][manager.IndexToNode(to_index)]

    t_idx = routing.RegisterTransitCallback(dist_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(t_idx)

    def dem_cb(from_index):
        return demands[manager.IndexToNode(from_index)]

    d_idx = routing.RegisterUnaryTransitCallback(dem_cb)
    routing.AddDimensionWithVehicleCapacity(d_idx, 0, [cap] * k_unif, True, "Capacity")

    routing.solver().ReSeed(seed)

    sp = pywrapcp.DefaultRoutingSearchParameters()
    sp.first_solution_strategy = FS_MAP[fs_name]
    sp.local_search_metaheuristic = MH_MAP[mh_name]
    sp.time_limit.seconds = int(time_limit_s)
    sp.time_limit.nanos = int((time_limit_s - int(time_limit_s)) * 1e9)

    if "gls_lambda" in params:
        sp.guided_local_search_lambda_coefficient = float(params["gls_lambda"])
    if params.get("gls_reset", False):
        sp.guided_local_search_reset_penalties_on_new_best_solution = True
    if params.get("use_cross_exchange", False):
        sp.local_search_operators.use_cross_exchange = 3  # BOOL_TRUE
    if params.get("use_relocate_neighbors", False):
        sp.local_search_operators.use_relocate_neighbors = 3
    if params.get("use_close_nodes_lns", False):
        sp.local_search_operators.use_local_cheapest_insertion_close_nodes_lns = 3
        sp.local_search_operators.use_global_cheapest_insertion_close_nodes_lns = 3
    if "lns_ms" in params:
        sp.lns_time_limit.nanos = int(params["lns_ms"] * 1e6)
    if params.get("use_ils", False):
        sp.local_search_metaheuristic = RE.LocalSearchMetaheuristic.GREEDY_DESCENT
        sp.use_iterated_local_search = True

    routing.CloseModelWithParameters(sp)

    t0 = time.perf_counter()
    history = []  # (wall_s, cost)
    best_obj = [float("inf")]

    def on_sol():
        try:
            c = routing.CostVar().Value()
        except Exception:
            return
        if c < best_obj[0]:
            best_obj[0] = c
            history.append((time.perf_counter() - t0, float(c)))

    routing.AddAtSolutionCallback(on_sol)
    sol = routing.SolveWithParameters(sp)
    elapsed = time.perf_counter() - t0

    # Sample best-so-far cost at 0.5s checkpoints up to time_limit_s
    n_steps = int(round(time_limit_s / CHECKPOINT_STEP))
    checkpoints = {}
    if sol is not None:
        final_cost = float(sol.ObjectiveValue())
        if not history:
            history.append((elapsed, final_cost))
        used_routes = 0
        for v in range(k_unif):
            idx = routing.Start(v)
            nxt = sol.Value(routing.NextVar(idx))
            if not routing.IsEnd(nxt):
                used_routes += 1
        for s_idx in range(1, n_steps + 1):
            t_chk = round(s_idx * CHECKPOINT_STEP, 1)
            # Best cost achieved at or before t_chk
            valid = [c for (tw, c) in history if tw <= t_chk + 1e-6]
            if valid:
                checkpoints[str(t_chk)] = min(valid)
            else:
                checkpoints[str(t_chk)] = history[0][1]
        return {
            "feasible": True,
            "final_cost": final_cost,
            "used_routes": used_routes,
            "k_unif": k_unif,
            "elapsed_s": round(elapsed, 3),
            "checkpoints": checkpoints,
        }
    return {"feasible": False, "final_cost": None, "used_routes": None, "k_unif": k_unif, "elapsed_s": round(elapsed, 3), "checkpoints": {}}


def tuning_worker(task):
    inst_name, bks, cfg, t_lim, cache_dir = task
    cpath = os.path.join(cache_dir, f"tune_{inst_name}__{cfg['id']}.json")
    if os.path.exists(cpath):
        with open(cpath, "r", encoding="utf-8") as f:
            return json.load(f)

    vrp_path = os.path.join(INSTANCES_DIR, f"{inst_name}.vrp")
    inst_data = instance_data_parser.load_vrp_instance(vrp_path)
    n_cust = inst_data["num_nodes"] - 1
    k_unif = compute_uniform_k(inst_data["min_vehicles"], n_cust)
    res = solve_ortools_trajectory(inst_data, k_unif, cfg["fs"], cfg["mh"], t_lim, cfg["params"], seed=42)
    out = {
        "Instance": inst_name,
        "Config": cfg["id"],
        "N": n_cust,
        "K_min": int(inst_data["min_vehicles"]),
        "K_unif": k_unif,
        "BKS": float(bks),
        "T_lim": float(t_lim),
        **res,
    }
    if res["feasible"]:
        out["final_gap_pct"] = (res["final_cost"] - bks) / bks * 100.0
    else:
        out["final_gap_pct"] = None
    with open(cpath, "w", encoding="utf-8") as f:
        json.dump(out, f)
    return out


def test_worker(task):
    inst_name, bks, solvers_to_run, t_lim, cache_dir = task
    cpath = os.path.join(cache_dir, f"test_{inst_name}.json")
    if os.path.exists(cpath):
        with open(cpath, "r", encoding="utf-8") as f:
            cached = json.load(f)
        needed_ids = {s["id"] for s in solvers_to_run}
        if needed_ids.issubset(set(cached.get("solvers", {}).keys())):
            return cached

    vrp_path = os.path.join(INSTANCES_DIR, f"{inst_name}.vrp")
    inst_data = instance_data_parser.load_vrp_instance(vrp_path)
    n_cust = inst_data["num_nodes"] - 1
    k_unif = compute_uniform_k(inst_data["min_vehicles"], n_cust)

    solvers_out = {}
    for cfg in solvers_to_run:
        res = solve_ortools_trajectory(inst_data, k_unif, cfg["fs"], cfg["mh"], t_lim, cfg["params"], seed=42)
        solvers_out[cfg["id"]] = res

    out = {
        "Instance": inst_name,
        "N": n_cust,
        "K_min": int(inst_data["min_vehicles"]),
        "K_unif": k_unif,
        "BKS": float(bks),
        "T_lim": float(t_lim),
        "solvers": solvers_out,
    }
    with open(cpath, "w", encoding="utf-8") as f:
        json.dump(out, f)
    return out


def train_selector_and_get_test_preds():
    """Train exact LightGBM Ranker (24 measurable + t) on the 800 training instances (T<=60s) and predict on 200 test instances."""
    if not os.path.exists(CACHE_PKL):
        from anytime_algorithm_selection_10_seeds import load_or_preprocess_data
        load_or_preprocess_data(data_path=OR_EXCEL, cache_path=CACHE_PKL, force_reload=True)
    df_split = pd.read_csv(SPLIT_CSV)
    df_meas = pd.read_csv(MEAS_CSV)
    with open(CACHE_PKL, "rb") as f:
        cache = pickle.load(f)
    df_dec = cache["df_decisions"].copy()
    alg_names = cache["alg_names"]
    meas_cols = [c for c in df_meas.columns if c not in ["Instance", "Feature_Extraction_Time_ms"]]

    df_dec = df_dec.drop(columns=["Customers", "Vehicles", "Capacity"]).merge(df_meas, on="Instance", how="left")
    df_dec = df_dec[df_dec["Time_Budget"] <= 60.0 + 1e-9].reset_index(drop=True)

    train_ids = set(df_split[df_split["Split"] == "Train"]["Instance"])
    test_ids = set(df_split[df_split["Split"] == "Test"]["Instance"])
    train_df = df_dec[df_dec["Instance"].isin(train_ids)].reset_index(drop=True)
    test_df = df_dec[df_dec["Instance"].isin(test_ids)].reset_index(drop=True)
    f_cols = meas_cols + ["Time_Budget"]

    # Build expanded ranker matrix
    def expand(sub):
        cmat = sub[[f"Cost_{a}" for a in alg_names]].values
        nq, na = cmat.shape
        rel = np.zeros((nq, na), dtype=int)
        for i in range(nq):
            uniq = np.unique(cmat[i])
            v2g = {v: max(0, 8 - r) for r, v in enumerate(uniq)}
            for j in range(na):
                rel[i, j] = v2g[cmat[i, j]]
        rep = np.repeat(np.arange(nq), na)
        Xe = sub.iloc[rep][f_cols].reset_index(drop=True)
        Xe["Algorithm"] = np.tile(alg_names, nq)
        return Xe, rel.ravel(), np.full(nq, na, dtype=int)

    X_tr, y_tr, g_tr = expand(train_df)
    X_te, _, _ = expand(test_df)
    prep = ColumnTransformer([
        ("num", StandardScaler(), f_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Algorithm"]),
    ])
    model = LGBMRanker(
        n_estimators=250, learning_rate=0.05, max_depth=3, subsample=0.8,
        colsample_bytree=0.8, min_child_samples=50, random_state=42, n_jobs=-1, verbose=-1
    )
    model.fit(prep.fit_transform(X_tr), y_tr, group=g_tr)
    scores = model.predict(prep.transform(X_te)).reshape(len(test_df), len(alg_names))
    preds = [alg_names[i] for i in np.argmax(scores, axis=1)]

    # Also train No-Time Ranker for hardware-matched comparison
    f_cols_nt = meas_cols
    def expand_nt(sub):
        cmat = sub[[f"Cost_{a}" for a in alg_names]].values
        nq, na = cmat.shape
        rel = np.zeros((nq, na), dtype=int)
        for i in range(nq):
            uniq = np.unique(cmat[i])
            v2g = {v: max(0, 8 - r) for r, v in enumerate(uniq)}
            for j in range(na):
                rel[i, j] = v2g[cmat[i, j]]
        rep = np.repeat(np.arange(nq), na)
        Xe = sub.iloc[rep][f_cols_nt].reset_index(drop=True)
        Xe["Algorithm"] = np.tile(alg_names, nq)
        return Xe, rel.ravel(), np.full(nq, na, dtype=int)

    X_tr_nt, y_tr_nt, g_tr_nt = expand_nt(train_df)
    X_te_nt, _, _ = expand_nt(test_df)
    prep_nt = ColumnTransformer([
        ("num", StandardScaler(), f_cols_nt),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Algorithm"]),
    ])
    model_nt = LGBMRanker(
        n_estimators=250, learning_rate=0.05, max_depth=3, subsample=0.8,
        colsample_bytree=0.8, min_child_samples=50, random_state=42, n_jobs=-1, verbose=-1
    )
    model_nt.fit(prep_nt.fit_transform(X_tr_nt), y_tr_nt, group=g_tr_nt)
    scores_nt = model_nt.predict(prep_nt.transform(X_te_nt)).reshape(len(test_df), len(alg_names))
    preds_nt = [alg_names[i] for i in np.argmax(scores_nt, axis=1)]

    test_df["Pred_Ranker_t"] = preds
    test_df["Pred_Ranker_no_t"] = preds_nt
    bks_map = df_dec.groupby("Instance")["BKS"].first().to_dict()
    n_map = df_meas.set_index("Instance")["Customers"].to_dict()
    return df_split, test_df, bks_map, n_map


def boot_gain_ci(sbs_c, sel_c, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(sbs_c), size=(n_boot, len(sbs_c)))
    sb = sbs_c[idx].sum(axis=1)
    se = sel_c[idx].sum(axis=1)
    g = (sb - se) / sb * 100.0
    return [round(float(np.percentile(g, 2.5)), 2), round(float(np.percentile(g, 97.5)), 2)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--n-tune", type=int, default=40)
    args = parser.parse_args()

    t0_all = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    tune_cache = os.path.join(OUT_DIR, "stage1_tune")
    test_cache = os.path.join(OUT_DIR, "stage2_test")
    os.makedirs(tune_cache, exist_ok=True)
    os.makedirs(test_cache, exist_ok=True)

    print("Preparing selector predictions and instance metadata...", flush=True)
    df_split, test_df, bks_map, n_map = train_selector_and_get_test_preds()

    # Stratified sample of n_tune training instances across N quantiles
    train_insts = sorted(df_split[df_split["Split"] == "Train"]["Instance"].tolist())
    df_tr_meta = pd.DataFrame({"Instance": train_insts, "N": [n_map[i] for i in train_insts]})
    df_tr_meta["bin"] = pd.qcut(df_tr_meta["N"], q=4, labels=False)
    rng = np.random.RandomState(42)
    tune_insts = []
    per_bin = args.n_tune // 4
    for b in range(4):
        cands = df_tr_meta[df_tr_meta["bin"] == b]["Instance"].values
        tune_insts.extend(rng.choice(cands, size=per_bin, replace=False).tolist())
    tune_insts = sorted(tune_insts)

    # STAGE 1: Tuning on 40 stratified training instances (T_tune = min(0.5*N, 20s))
    print(f"STAGE 1: Tuning {len(TUNING_CANDIDATES)} OR-Tools configs on {len(tune_insts)} train instances (workers={args.workers})...", flush=True)
    tune_tasks = []
    for inst in tune_insts:
        t_lim = min(round(0.5 * n_map[inst], 1), 20.0)
        for cfg in TUNING_CANDIDATES:
            tune_tasks.append((inst, bks_map[inst], cfg, t_lim, tune_cache))

    t1 = time.time()
    with Pool(processes=args.workers) as pool:
        tune_rows = pool.map(tuning_worker, tune_tasks)
    print(f"Stage 1 finished in {(time.time()-t1)/60.0:.2f} min.", flush=True)

    df_tune = pd.DataFrame(tune_rows)
    tune_summary = []
    for cfg in TUNING_CANDIDATES:
        sub = df_tune[df_tune["Config"] == cfg["id"]]
        feas = sub[sub["feasible"] == True]
        tune_summary.append({
            "Config": cfg["id"],
            "is_default_control": cfg["is_default_control"],
            "fs": cfg["fs"],
            "mh": cfg["mh"],
            "params": cfg["params"],
            "n_feasible": int(len(feas)),
            "mean_final_gap_pct": round(float(feas["final_gap_pct"].mean()), 3),
            "median_final_gap_pct": round(float(feas["final_gap_pct"].median()), 3),
        })
    tune_summary.sort(key=lambda r: r["mean_final_gap_pct"])
    print("\n=== STAGE 1 TUNING RESULTS (40 Train Instances, T<=20s, Uniform K) ===", flush=True)
    for r in tune_summary:
        print(f"  {r['Config']:32s} | feas={r['n_feasible']}/40 | mean_gap={r['mean_final_gap_pct']:.3f}% | med={r['median_final_gap_pct']:.3f}%", flush=True)

    # Select best NON-default tuned configuration
    tuned_only = [r for r in tune_summary if not r["is_default_control"]]
    best_tuned_meta = tuned_only[0]
    best_tuned_cfg = [c for c in TUNING_CANDIDATES if c["id"] == best_tuned_meta["Config"]][0]
    print(f"\nSelected Best Tuned OR-Tools Config: {best_tuned_cfg['id']} (params={best_tuned_cfg['params']})", flush=True)

    # STAGE 2: Hardware-Matched Evaluation on ALL 200 Unseen Test Instances under T_i = min(0.5*N, 60s) & Uniform K
    test_insts = sorted(df_split[df_split["Split"] == "Test"]["Instance"].tolist())
    test_tasks = []
    total_solver_runs = 0
    for inst in test_insts:
        t_lim = min(round(0.5 * n_map[inst], 1), 60.0)
        sub_p = test_df[test_df["Instance"] == inst]
        needed_portfolio = set(sub_p["Pred_Ranker_t"].unique()) | set(sub_p["Pred_Ranker_no_t"].unique())
        needed_portfolio.add("Christofides_Guided Local Search (GLS)")
        needed_portfolio.add("Parallel Cheapest Insertion_Guided Local Search (GLS)")

        solvers_to_run = [
            {"id": "TUNED_ORTOOLS", "fs": best_tuned_cfg["fs"], "mh": best_tuned_cfg["mh"], "params": best_tuned_cfg["params"]}
        ]
        for alg in sorted(needed_portfolio):
            fs_n, mh_n = alg.split("_", 1)
            solvers_to_run.append({"id": alg, "fs": fs_n, "mh": mh_n, "params": {}})
        total_solver_runs += len(solvers_to_run)
        test_tasks.append((inst, bks_map[inst], solvers_to_run, t_lim, test_cache))

    print(f"\nSTAGE 2: Running {total_solver_runs} hardware-matched solver trajectories across 200 test instances (workers={args.workers})...", flush=True)
    t2 = time.time()
    with Pool(processes=args.workers) as pool:
        test_results_list = pool.map(test_worker, test_tasks)
    print(f"Stage 2 finished in {(time.time()-t2)/60.0:.2f} min.", flush=True)

    # Consolidate Stage 2 query-level & instance-level metrics (100% hardware-matched + uniform K!)
    res_by_inst = {r["Instance"]: r for r in test_results_list}
    chr_key = "Christofides_Guided Local Search (GLS)"
    pci_key = "Parallel Cheapest Insertion_Guided Local Search (GLS)"

    rows_eval = []
    for _, row in test_df.iterrows():
        inst = row["Instance"]
        t_key = str(round(float(row["Time_Budget"]), 1))
        bks = float(row["BKS"])
        sdict = res_by_inst[inst]["solvers"]
        c_tuned = sdict["TUNED_ORTOOLS"]["checkpoints"][t_key]
        c_chr = sdict[chr_key]["checkpoints"][t_key]
        c_pci = sdict[pci_key]["checkpoints"][t_key]
        c_ranker_t = sdict[row["Pred_Ranker_t"]]["checkpoints"][t_key]
        c_ranker_nt = sdict[row["Pred_Ranker_no_t"]]["checkpoints"][t_key]
        rows_eval.append({
            "Instance": inst,
            "Time_Budget": float(row["Time_Budget"]),
            "BKS": bks,
            "Tuned_OR": c_tuned,
            "Default_Chr_GLS": c_chr,
            "Default_PCI_GLS": c_pci,
            "Ranker_with_t": c_ranker_t,
            "Ranker_no_t": c_ranker_nt,
        })
    df_ev = pd.DataFrame(rows_eval)

    # Compute metrics vs Default_Chr_GLS and vs Tuned_OR
    inst_agg = df_ev.groupby("Instance").agg(
        Tuned_sum=("Tuned_OR", "sum"),
        Chr_sum=("Default_Chr_GLS", "sum"),
        PCI_sum=("Default_PCI_GLS", "sum"),
        Ranker_t_sum=("Ranker_with_t", "sum"),
        Ranker_nt_sum=("Ranker_no_t", "sum"),
    )

    stage2_summary = {}
    for col, sum_col in [
        ("Tuned_OR", "Tuned_sum"),
        ("Default_Chr_GLS", "Chr_sum"),
        ("Default_PCI_GLS", "PCI_sum"),
        ("Ranker_with_t", "Ranker_t_sum"),
        ("Ranker_no_t", "Ranker_nt_sum"),
    ]:
        gaps_q = (df_ev[col].values - df_ev["BKS"].values) / df_ev["BKS"].values * 100.0
        gaps_i = pd.Series(gaps_q).groupby(df_ev["Instance"].values).mean().values
        rng_b = np.random.RandomState(42)
        bidx = rng_b.randint(0, len(gaps_i), size=(2000, len(gaps_i)))
        ci_g = [round(float(np.percentile(gaps_i[bidx].mean(axis=1), 2.5)), 2),
                round(float(np.percentile(gaps_i[bidx].mean(axis=1), 97.5)), 2)]

        gain_vs_pci = float((df_ev["Default_PCI_GLS"].sum() - df_ev[col].sum()) / df_ev["Default_PCI_GLS"].sum() * 100.0)
        gain_vs_chr = float((df_ev["Default_Chr_GLS"].sum() - df_ev[col].sum()) / df_ev["Default_Chr_GLS"].sum() * 100.0)
        gain_vs_tuned = float((df_ev["Tuned_OR"].sum() - df_ev[col].sum()) / df_ev["Tuned_OR"].sum() * 100.0)
        d_pci = inst_agg[sum_col].values - inst_agg["PCI_sum"].values
        d_chr = inst_agg[sum_col].values - inst_agg["Chr_sum"].values
        d_tun = inst_agg[sum_col].values - inst_agg["Tuned_sum"].values
        p_pci = 1.0 if np.allclose(d_pci, 0) else float(stats.wilcoxon(d_pci).pvalue)
        p_chr = 1.0 if np.allclose(d_chr, 0) else float(stats.wilcoxon(d_chr).pvalue)
        p_tun = 1.0 if np.allclose(d_tun, 0) else float(stats.wilcoxon(d_tun).pvalue)
        stage2_summary[col] = {
            "Gap_Query_Pct": round(float(gaps_q.mean()), 2),
            "Gap_EqualInst_Pct": round(float(gaps_i.mean()), 2),
            "Gap_EqualInst_CI95": ci_g,
            "Gain_vs_Default_PCI_Pct": round(gain_vs_pci, 2),
            "Gain_vs_Default_PCI_CI95": boot_gain_ci(inst_agg["PCI_sum"].values, inst_agg[sum_col].values),
            "Wilcoxon_p_vs_Default_PCI": p_pci,
            "Gain_vs_Default_Chr_Pct": round(gain_vs_chr, 2),
            "Gain_vs_Default_Chr_CI95": boot_gain_ci(inst_agg["Chr_sum"].values, inst_agg[sum_col].values),
            "Wilcoxon_p_vs_Default_Chr": p_chr,
            "Gain_vs_Tuned_OR_Pct": round(gain_vs_tuned, 2),
            "Gain_vs_Tuned_OR_CI95": boot_gain_ci(inst_agg["Tuned_sum"].values, inst_agg[sum_col].values),
            "Wilcoxon_p_vs_Tuned_OR": p_tun,
        }

    final_out = {
        "hardware": "AMD Ryzen 7 5700U (8 cores / 16 threads, 31.3 GB RAM), OR-Tools 9.14.6206",
        "fleet_policy": "Strictly uniform K_unif = min(N, max(K_min + 6, ceil(1.25 * K_min))) across all solvers (zero retry divergence)",
        "stage1_tuning_40_train": tune_summary,
        "selected_tuned_config": best_tuned_cfg,
        "stage2_test200_hardware_matched": stage2_summary,
        "n_test_queries": int(len(df_ev)),
        "total_elapsed_min": round((time.time() - t0_all) / 60.0, 2),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(final_out, f, indent=2)
    print(f"\nDONE in {final_out['total_elapsed_min']} min! Saved to {OUT_JSON}", flush=True)
    print(json.dumps(stage2_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
