#!/usr/bin/env python3
"""
Master Reproducible Analysis Pipeline for Revision 2 (COMPELECENG-D-26-08714R2)
==============================================================================
Generates EVERY numerical table, ablation, fixed-cohort analysis, statistical test,
published AAS baseline (Jesus et al. 2020; Huerta et al. 2020), fleet-uniformity audit,
overhead analysis, and CVRPLIB Set X evaluation strictly from the raw released files under:
  - Hard operational budget: T_i = min(0.5 * N_i, 60 s) (95,635 total queries; 76,630 train; 19,005 test)
  - Exact instance split: benchmark_1000_train_test_split_ids.csv (800 train / 200 test)
  - Pure pre-execution measurable features: measurable_features_1000_instances.csv
    (using true K_min = ceil(sum(q_i)/Q) computed strictly before solver execution)

Outputs: r2_master_results.json
"""
import os
import re
import json
import time
import pickle
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    ExtraTreesRegressor,
    BaggingClassifier,
)
from sklearn.multioutput import MultiOutputClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from lightgbm import LGBMRanker

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SPLIT_CSV = os.path.join(SCRIPT_DIR, "benchmark_1000_train_test_split_ids.csv")
MEAS_CSV = os.path.join(SCRIPT_DIR, "measurable_features_1000_instances.csv")
CACHE_PKL = os.path.join(SCRIPT_DIR, "anytime_cvrp_preprocessed_cache.pkl")
OR_EXCEL = os.path.join(SCRIPT_DIR, "or-tools_gaetano_benchmark_(1,000_random_instances)_20501208_174656.xlsx")
HGS_REF_EXCEL = os.path.join(SCRIPT_DIR, "hgs_gaetano_benchmark_20500913_125057.xlsx")
EXPA_CSV = os.path.join(SCRIPT_DIR, "server_output", "review_expA_uchoa_cvrplib_results.csv")
EXPB_CSV = os.path.join(SCRIPT_DIR, "server_output", "review_expB_gaetano_test200_hgs_and_default.csv")
OUT_JSON = os.path.join(SCRIPT_DIR, "r2_master_results.json")

PRIMARY_SEED = 93
N_BOOT = 2000


def ensure_cache_exists():
    """Build anytime_cvrp_preprocessed_cache.pkl from the archived Excel workbook if missing (fresh clone support)."""
    if not os.path.exists(CACHE_PKL):
        print(f"Cache '{CACHE_PKL}' not found; building once from '{OR_EXCEL}'...")
        import sys
        if SCRIPT_DIR not in sys.path:
            sys.path.insert(0, SCRIPT_DIR)
        from anytime_algorithm_selection_10_seeds import load_or_preprocess_data
        load_or_preprocess_data(data_path=OR_EXCEL, cache_path=CACHE_PKL, force_reload=True)


def abbr(name: str) -> str:
    return (
        name.replace("Parallel Cheapest Insertion", "PCI")
        .replace("Guided Local Search (GLS)", "GLS")
        .replace("Tabu Search", "TS")
        .replace("Simulated Annealing", "SA")
        .replace("Savings (Clarke-Wright)", "Savings")
        .replace("_", " + ")
    )


def boot_mean_ci(arr: np.ndarray, n_boot: int = N_BOOT, seed: int = 42):
    rng = np.random.RandomState(seed)
    n = len(arr)
    idx = rng.randint(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def boot_gain_ci(sbs_inst_costs: np.ndarray, sel_inst_costs: np.ndarray, n_boot: int = N_BOOT, seed: int = 42):
    rng = np.random.RandomState(seed)
    n = len(sbs_inst_costs)
    idx = rng.randint(0, n, size=(n_boot, n))
    sbs_b = sbs_inst_costs[idx].sum(axis=1)
    sel_b = sel_inst_costs[idx].sum(axis=1)
    gains = (sbs_b - sel_b) / sbs_b * 100.0
    return float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))


def holm_bonferroni(p_dict: dict) -> dict:
    """Apply Holm-Bonferroni correction to a dict of {name: p_value}."""
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[k] = float(running_max)
    return adjusted


def parse_ldg_meta(inst_name: str) -> dict:
    parts = inst_name.split("_")
    n = int(parts[0].replace("LDG", ""))
    code = parts[1]
    depot_map = {"1": "Random", "2": "Center", "3": "Corner"}
    cust_map = {"1": "Uniform Random", "2": "Clustered", "3": "Mixed"}
    route_map = {
        "1": "Very Short (3-5)",
        "2": "Short (5-8)",
        "3": "Medium (8-12)",
        "4": "Long (12-16)",
        "5": "Very Long (16-25)",
        "6": "Ultra Long (25-50)",
    }
    return {
        "N_parsed": n,
        "Depot_Parsed": depot_map.get(code[0], code[0]),
        "Cust_Parsed": cust_map.get(code[1], code[1]),
        "Demand_Parsed": f"Type {code[2]}",
        "Route_Parsed": route_map.get(code[3], code[3]),
        "Climate_Parsed": parts[2],
    }


def make_preprocessor(feature_list, cat_cols, include_alg=False):
    c_cols = [c for c in cat_cols if c in feature_list]
    if include_alg:
        c_cols = c_cols + ["Algorithm"]
    n_cols = [c for c in feature_list if c not in cat_cols]
    transformers = [("num", StandardScaler(), n_cols)]
    if c_cols:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), c_cols))
    return ColumnTransformer(transformers=transformers)


def build_ranker_df(df_sub, feature_cols, alg_names):
    """Expand query dataframe into 9 rows per (Instance, Time_Budget) with dense integer relevance 0..8."""
    cost_cols = [f"Cost_{a}" for a in alg_names]
    cost_mat = df_sub[cost_cols].values  # shape (Q, 9)
    n_q, n_a = cost_mat.shape

    # Compute dense relevance 0 (worst/highest cost) to 8 (best/lowest cost) per query
    # Tied algorithms receive the same highest relevance grade
    rel_mat = np.zeros((n_q, n_a), dtype=int)
    for i in range(n_q):
        row = cost_mat[i]
        # Rank descending by cost -> lowest cost gets highest rank
        order = np.argsort(row)
        # Assign dense grades: best gets 8, ties at best get 8, etc.
        sorted_vals = row[order]
        # Map unique ascending costs to grades 8, 7, ...
        uniq_vals = np.unique(sorted_vals)
        # Best (smallest) -> 8, worst -> max(0, 8 - (len-1))
        val_to_grade = {v: max(0, 8 - rank_idx) for rank_idx, v in enumerate(uniq_vals)}
        for j in range(n_a):
            rel_mat[i, j] = val_to_grade[row[j]]

    rep_idx = np.repeat(np.arange(n_q), n_a)
    X_exp = df_sub.iloc[rep_idx][feature_cols].reset_index(drop=True)
    X_exp["Algorithm"] = np.tile(alg_names, n_q)
    y_rel = rel_mat.ravel()
    y_cost = cost_mat.ravel()
    groups = np.full(n_q, n_a, dtype=int)
    return X_exp, y_rel, y_cost, groups


def evaluate_predictions(test_df, pred_algs, alg_names, sbs_primary, sbs_secondary, inst_order=None):
    """Compute query-level and equal-instance metrics, bootstrap CIs, regret, and per-instance vectors."""
    pred_algs = np.asarray(pred_algs)
    alg_to_idx = {a: i for i, a in enumerate(alg_names)}
    cost_cols = [f"Cost_{a}" for a in alg_names]
    cost_mat = test_df[cost_cols].values
    bks_vec = test_df["BKS"].values
    best_cost_vec = test_df["Best_Cost"].values

    pred_idx = np.array([alg_to_idx[a] for a in pred_algs])
    sel_cost = cost_mat[np.arange(len(test_df)), pred_idx]
    sbs1_cost = test_df[f"Cost_{sbs_primary}"].values
    sbs2_cost = test_df[f"Cost_{sbs_secondary}"].values

    exact_match = (pred_algs == test_df["Best_Algorithm"].values).mean() * 100.0
    vbs_match = np.isclose(sel_cost, best_cost_vec, rtol=1e-5, atol=1e-2).mean() * 100.0

    gap_vec = (sel_cost - bks_vec) / bks_vec * 100.0
    regret_vec = (sel_cost - best_cost_vec) / bks_vec * 100.0

    # Per-instance aggregations (strictly aligned by inst_order)
    tmp = pd.DataFrame({
        "Instance": test_df["Instance"].values,
        "sel_cost": sel_cost,
        "sbs1_cost": sbs1_cost,
        "sbs2_cost": sbs2_cost,
        "gap": gap_vec,
        "regret": regret_vec,
    })
    inst_agg = tmp.groupby("Instance").agg(
        sel_cost_sum=("sel_cost", "sum"),
        sbs1_cost_sum=("sbs1_cost", "sum"),
        sbs2_cost_sum=("sbs2_cost", "sum"),
        sel_cost_mean=("sel_cost", "mean"),
        sbs1_cost_mean=("sbs1_cost", "mean"),
        sbs2_cost_mean=("sbs2_cost", "mean"),
        gap_mean=("gap", "mean"),
        regret_mean=("regret", "mean"),
    )
    if inst_order is not None:
        inst_agg = inst_agg.loc[inst_order]

    gain1 = (sbs1_cost.sum() - sel_cost.sum()) / sbs1_cost.sum() * 100.0
    gain2 = (sbs2_cost.sum() - sel_cost.sum()) / sbs2_cost.sum() * 100.0
    gain1_ci = boot_gain_ci(inst_agg["sbs1_cost_sum"].values, inst_agg["sel_cost_sum"].values)
    gain2_ci = boot_gain_ci(inst_agg["sbs2_cost_sum"].values, inst_agg["sel_cost_sum"].values)
    gap_eq_ci = boot_mean_ci(inst_agg["gap_mean"].values)

    # Instance-level paired Wilcoxon signed-rank tests (two-sided)
    diff1 = inst_agg["sel_cost_sum"].values - inst_agg["sbs1_cost_sum"].values
    diff2 = inst_agg["sel_cost_sum"].values - inst_agg["sbs2_cost_sum"].values
    p_vs_sbs1 = 1.0 if np.allclose(diff1, 0) else float(stats.wilcoxon(diff1).pvalue)
    p_vs_sbs2 = 1.0 if np.allclose(diff2, 0) else float(stats.wilcoxon(diff2).pvalue)

    wins = float((sel_cost < sbs1_cost - 1e-6).mean() * 100.0)
    ties = float((np.abs(sel_cost - sbs1_cost) <= 1e-6).mean() * 100.0)
    losses = float((sel_cost > sbs1_cost + 1e-6).mean() * 100.0)

    metrics = {
        "Exact_Match_Pct": round(float(exact_match), 2),
        "VBS_Match_Pct": round(float(vbs_match), 2),
        "Gap_Query_Pct": round(float(gap_vec.mean()), 2),
        "Gap_EqualInst_Pct": round(float(inst_agg["gap_mean"].mean()), 2),
        "Gap_EqualInst_CI95": [round(gap_eq_ci[0], 2), round(gap_eq_ci[1], 2)],
        "Gain_vs_SBS1_Pct": round(float(gain1), 2),
        "Gain_vs_SBS1_CI95": [round(gain1_ci[0], 2), round(gain1_ci[1], 2)],
        "Wilcoxon_p_vs_SBS1": p_vs_sbs1,
        "Gain_vs_SBS2_Pct": round(float(gain2), 2),
        "Gain_vs_SBS2_CI95": [round(gain2_ci[0], 2), round(gain2_ci[1], 2)],
        "Wilcoxon_p_vs_SBS2": p_vs_sbs2,
        "Regret_Mean_Pct": round(float(regret_vec.mean()), 2),
        "Regret_Median_Pct": round(float(np.median(regret_vec)), 2),
        "Regret_P90_Pct": round(float(np.percentile(regret_vec, 90)), 2),
        "Win_vs_SBS1_Pct": round(wins, 2),
        "Tie_vs_SBS1_Pct": round(ties, 2),
        "Loss_vs_SBS1_Pct": round(losses, 2),
    }
    return metrics, inst_agg, sel_cost, gap_vec


def evaluate_cost_vector(test_df, sel_cost, alg_names, sbs_primary, sbs_secondary, inst_order=None):
    """Evaluate a strategy specified directly by its achieved cost vector (e.g., Two-Solver Schedule)."""
    bks_vec = test_df["BKS"].values
    best_cost_vec = test_df["Best_Cost"].values
    sbs1_cost = test_df[f"Cost_{sbs_primary}"].values
    sbs2_cost = test_df[f"Cost_{sbs_secondary}"].values

    vbs_match = np.isclose(sel_cost, best_cost_vec, rtol=1e-5, atol=1e-2).mean() * 100.0
    gap_vec = (sel_cost - bks_vec) / bks_vec * 100.0
    regret_vec = (sel_cost - best_cost_vec) / bks_vec * 100.0

    tmp = pd.DataFrame({
        "Instance": test_df["Instance"].values,
        "sel_cost": sel_cost,
        "sbs1_cost": sbs1_cost,
        "sbs2_cost": sbs2_cost,
        "gap": gap_vec,
        "regret": regret_vec,
    })
    inst_agg = tmp.groupby("Instance").agg(
        sel_cost_sum=("sel_cost", "sum"),
        sbs1_cost_sum=("sbs1_cost", "sum"),
        sbs2_cost_sum=("sbs2_cost", "sum"),
        gap_mean=("gap", "mean"),
        regret_mean=("regret", "mean"),
    )
    if inst_order is not None:
        inst_agg = inst_agg.loc[inst_order]

    gain1 = (sbs1_cost.sum() - sel_cost.sum()) / sbs1_cost.sum() * 100.0
    gain2 = (sbs2_cost.sum() - sel_cost.sum()) / sbs2_cost.sum() * 100.0
    gain1_ci = boot_gain_ci(inst_agg["sbs1_cost_sum"].values, inst_agg["sel_cost_sum"].values)
    gain2_ci = boot_gain_ci(inst_agg["sbs2_cost_sum"].values, inst_agg["sel_cost_sum"].values)
    gap_eq_ci = boot_mean_ci(inst_agg["gap_mean"].values)

    diff1 = inst_agg["sel_cost_sum"].values - inst_agg["sbs1_cost_sum"].values
    diff2 = inst_agg["sel_cost_sum"].values - inst_agg["sbs2_cost_sum"].values
    p_vs_sbs1 = 1.0 if np.allclose(diff1, 0) else float(stats.wilcoxon(diff1).pvalue)
    p_vs_sbs2 = 1.0 if np.allclose(diff2, 0) else float(stats.wilcoxon(diff2).pvalue)

    wins = float((sel_cost < sbs1_cost - 1e-6).mean() * 100.0)
    ties = float((np.abs(sel_cost - sbs1_cost) <= 1e-6).mean() * 100.0)
    losses = float((sel_cost > sbs1_cost + 1e-6).mean() * 100.0)

    metrics = {
        "Exact_Match_Pct": None,
        "VBS_Match_Pct": round(float(vbs_match), 2),
        "Gap_Query_Pct": round(float(gap_vec.mean()), 2),
        "Gap_EqualInst_Pct": round(float(inst_agg["gap_mean"].mean()), 2),
        "Gap_EqualInst_CI95": [round(gap_eq_ci[0], 2), round(gap_eq_ci[1], 2)],
        "Gain_vs_SBS1_Pct": round(float(gain1), 2),
        "Gain_vs_SBS1_CI95": [round(gain1_ci[0], 2), round(gain1_ci[1], 2)],
        "Wilcoxon_p_vs_SBS1": p_vs_sbs1,
        "Gain_vs_SBS2_Pct": round(float(gain2), 2),
        "Gain_vs_SBS2_CI95": [round(gain2_ci[0], 2), round(gain2_ci[1], 2)],
        "Wilcoxon_p_vs_SBS2": p_vs_sbs2,
        "Regret_Mean_Pct": round(float(regret_vec.mean()), 2),
        "Regret_Median_Pct": round(float(np.median(regret_vec)), 2),
        "Regret_P90_Pct": round(float(np.percentile(regret_vec, 90)), 2),
        "Win_vs_SBS1_Pct": round(wins, 2),
        "Tie_vs_SBS1_Pct": round(ties, 2),
        "Loss_vs_SBS1_Pct": round(losses, 2),
    }
    return metrics, inst_agg, sel_cost, gap_vec


def jesus2020_predict(train_df, test_df, meas_cols, alg_names, m_neighbors=7, mode="point"):
    """
    Faithful implementation of Jesus, Liefooghe, Derbel & Paquete (GECCO 2020):
    Non-parametric m-NN empirical performance-profile selector with L1 distance on
    standardized instance features and normalized anytime quality q_a(i,t) = best(i)/cost_a(i,t).
    mode='point': point-budget utility at t_b -> mean neighbor quality at t_b (or closest available <= t_b).
    mode='auc': anytime interval utility [0, t_b] -> mean neighbor cumulative AUC up to t_b.
    """
    tr_inst = train_df.groupby("Instance")[meas_cols].first()
    te_inst = test_df.groupby("Instance")[meas_cols].first()

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(tr_inst.values)
    X_te = scaler.transform(te_inst.values)

    tr_names = tr_inst.index.values
    te_names = te_inst.index.values

    # Precompute quality profiles q_a(i, t) = BKS_i / Cost_a(i, t) in (0, 1] per train instance
    # Hold forward last known quality if a neighbor finished earlier than query t_b
    cost_cols = [f"Cost_{a}" for a in alg_names]
    tr_profiles = {}
    for inst, grp in train_df.groupby("Instance"):
        grp_s = grp.sort_values("Time_Budget")
        ts = grp_s["Time_Budget"].values
        bks = grp_s["BKS"].values[:, None]
        q_mat = np.clip(bks / grp_s[cost_cols].values, 0.0, 1.0)
        tr_profiles[inst] = (ts, q_mat)

    # For each test instance, find m nearest training instances by L1 distance
    te_neighbors = {}
    for idx_te, inst_te in enumerate(te_names):
        dists = np.abs(X_tr - X_te[idx_te]).sum(axis=1)
        nn_idx = np.argsort(dists)[:m_neighbors]
        te_neighbors[inst_te] = tr_names[nn_idx]

    preds = []
    for inst_te, t_q in zip(test_df["Instance"].values, test_df["Time_Budget"].values):
        nbs = te_neighbors[inst_te]
        scores = np.zeros(len(alg_names), dtype=float)
        for nb in nbs:
            ts, q_mat = tr_profiles[nb]
            # Index of largest checkpoint <= t_q
            pos = np.searchsorted(ts, t_q, side="right") - 1
            pos = max(0, min(pos, len(ts) - 1))
            if mode == "point":
                scores += q_mat[pos]
            else:
                scores += q_mat[: pos + 1].mean(axis=0)
        best_a = alg_names[int(np.argmax(scores))]
        preds.append(best_a)
    return np.array(preds)


def main():
    t_start = time.time()
    results = {"meta": {"T_max": 60.0, "primary_seed": PRIMARY_SEED, "n_boot": N_BOOT}}

    print("1. Loading raw split, measurable features, and preprocessed cache...")
    ensure_cache_exists()
    df_split = pd.read_csv(SPLIT_CSV)
    df_meas = pd.read_csv(MEAS_CSV)
    with open(CACHE_PKL, "rb") as f:
        cache = pickle.load(f)

    df_dec_all = cache["df_decisions"].copy()
    alg_names = cache["alg_names"]
    gen_feature_cols = cache["feature_cols"]
    cat_cols = cache["categorical_cols"]

    # STRICT FIX (R1-3 / Pre-execution purity):
    # Replace cache 'Vehicles' (which came from post-hoc Excel row) with true pre-execution K_min
    meas_feature_cols = [
        c for c in df_meas.columns if c not in ["Instance", "Feature_Extraction_Time_ms"]
    ]
    assert len(meas_feature_cols) == 24, f"Expected 24 measurable features, got {len(meas_feature_cols)}"

    # Drop cache Customers/Vehicles/Capacity before merging measurable features to guarantee 100% pure pre-execution values
    df_dec_all = df_dec_all.drop(columns=["Customers", "Vehicles", "Capacity"]).merge(
        df_meas, on="Instance", how="left"
    )

    # STRICT T_i = min(0.5 * N_i, 60 s) FILTER
    df_dec = df_dec_all[df_dec_all["Time_Budget"] <= 60.0 + 1e-9].copy().reset_index(drop=True)

    # Deterministic tie-breaking with PRIMARY_SEED for Best_Algorithm label
    best_algs = []
    for inst, tb, winners in zip(df_dec["Instance"], df_dec["Time_Budget"], df_dec["Tying_Winners"]):
        seed_val = int(abs(hash(f"{inst}_{tb}_{PRIMARY_SEED}")) % (2**31 - 1))
        rng = np.random.RandomState(seed_val)
        best_algs.append(rng.choice(winners))
    df_dec["Best_Algorithm"] = best_algs

    train_ids = set(df_split[df_split["Split"] == "Train"]["Instance"])
    test_ids = set(df_split[df_split["Split"] == "Test"]["Instance"])
    train_df = df_dec[df_dec["Instance"].isin(train_ids)].reset_index(drop=True)
    test_df = df_dec[df_dec["Instance"].isin(test_ids)].reset_index(drop=True)
    inst_order_test = sorted(list(test_ids))

    print(f"   Queries (T<=60s): total={len(df_dec)}, train={len(train_df)}, test={len(test_df)}")
    results["dataset_counts"] = {
        "total_instances": int(df_dec["Instance"].nunique()),
        "train_instances": int(len(train_ids)),
        "test_instances": int(len(test_ids)),
        "total_queries_T60": int(len(df_dec)),
        "train_queries_T60": int(len(train_df)),
        "test_queries_T60": int(len(test_df)),
        "n_measurable_features": len(meas_feature_cols),
        "measurable_feature_list": meas_feature_cols,
    }

    # Exact stratification from benchmark_1000_train_test_split_ids.csv (fixes Table S9!)
    parsed_meta = pd.DataFrame([parse_ldg_meta(s) for s in df_split["Instance"]])
    df_strat = pd.concat([df_split, parsed_meta], axis=1)
    strat_out = {}
    for col in ["Depot_Parsed", "Cust_Parsed", "Demand_Parsed", "Route_Parsed", "Climate_Parsed"]:
        ct = pd.crosstab(df_strat[col], df_strat["Split"], margins=True)
        strat_out[col] = {
            str(idx): {"Total": int(ct.loc[idx, "All"]), "Train": int(ct.loc[idx, "Train"]), "Test": int(ct.loc[idx, "Test"])}
            for idx in ct.index if idx != "All"
        }
    strat_out["N_stats"] = {
        "All_mean_sd": [round(float(df_strat["N_parsed"].mean()), 2), round(float(df_strat["N_parsed"].std(ddof=1)), 2)],
        "Train_mean_sd": [
            round(float(df_strat[df_strat["Split"] == "Train"]["N_parsed"].mean()), 2),
            round(float(df_strat[df_strat["Split"] == "Train"]["N_parsed"].std(ddof=1)), 2),
        ],
        "Test_mean_sd": [
            round(float(df_strat[df_strat["Split"] == "Test"]["N_parsed"].mean()), 2),
            round(float(df_strat[df_strat["Split"] == "Test"]["N_parsed"].std(ddof=1)), 2),
        ],
        "N_ge_60": {
            "Total": int((df_strat["N_parsed"] >= 60).sum()),
            "Train": int(((df_strat["N_parsed"] >= 60) & (df_strat["Split"] == "Train")).sum()),
            "Test": int(((df_strat["N_parsed"] >= 60) & (df_strat["Split"] == "Test")).sum()),
        },
        "N_ge_120": {
            "Total": int((df_strat["N_parsed"] >= 120).sum()),
            "Train": int(((df_strat["N_parsed"] >= 120) & (df_strat["Split"] == "Train")).sum()),
            "Test": int(((df_strat["N_parsed"] >= 120) & (df_strat["Split"] == "Test")).sum()),
        },
    }
    results["stratification_exact"] = strat_out

    # Descriptive stats of 24 measurable features (exact)
    feat_stats = {}
    for col in meas_feature_cols:
        feat_stats[col] = {
            "mean": round(float(df_meas[col].mean()), 2),
            "sd": round(float(df_meas[col].std(ddof=1)), 2),
            "min": round(float(df_meas[col].min()), 2),
            "max": round(float(df_meas[col].max()), 2),
        }
    results["measurable_feature_stats"] = feat_stats

    # 2. Fleet-size K audit from raw OR-Tools Excel (R1-2)
    print("2. Auditing fleet size K across all 9 OR-Tools solvers...")
    df_or_k = pd.read_excel(OR_EXCEL, usecols=["Instance", "First Solution", "Metaheuristic", "Vehicles", "Avg Cost", "Best Cost"])
    df_or_k["Alg"] = df_or_k["First Solution"] + "_" + df_or_k["Metaheuristic"]
    piv_k = df_or_k.pivot(index="Instance", columns="Alg", values="Vehicles")
    uniform_k_all = set(piv_k[piv_k.nunique(axis=1) == 1].index)
    uniform_k_test = sorted(list(test_ids & uniform_k_all))
    rel_rep_diff = ((df_or_k["Avg Cost"] - df_or_k["Best Cost"]) / df_or_k["Best Cost"]) * 100.0
    results["fleet_and_rep_audit"] = {
        "all_9_ortools_identical_K_total": int(len(uniform_k_all)),
        "all_9_ortools_identical_K_test": int(len(uniform_k_test)),
        "ortools_3rep_zero_diff_rows": int((df_or_k["Avg Cost"] == df_or_k["Best Cost"]).sum()),
        "ortools_3rep_total_rows": int(len(df_or_k)),
        "ortools_3rep_mean_avg_vs_best_pct": round(float(rel_rep_diff.mean()), 4),
        "ortools_3rep_median_avg_vs_best_pct": round(float(rel_rep_diff.median()), 4),
        "ortools_3rep_p95_avg_vs_best_pct": round(float(rel_rep_diff.quantile(0.95)), 4),
    }
    print(f"   Uniform-K instances: {len(uniform_k_all)}/1000 total, {len(uniform_k_test)}/200 test")

    # 3. Portfolio performance & Training-Set SBS Determination (R2-2)
    print("3. Computing portfolio performance (All 1000, Train 800, Test 200) under T <= 60s...")
    def portfolio_summary(sub_df):
        cost_cols = [f"Cost_{a}" for a in alg_names]
        cost_mat = sub_df[cost_cols].values
        bks = sub_df["BKS"].values[:, None]
        best = sub_df["Best_Cost"].values[:, None]
        is_win = np.isclose(cost_mat, best, rtol=1e-5, atol=1e-2)
        frac_win = is_win / is_win.sum(axis=1, keepdims=True)
        gaps = (cost_mat - bks) / bks * 100.0
        rows = []
        for idx, a in enumerate(alg_names):
            # Equal-instance gap
            g_inst = pd.Series(gaps[:, idx]).groupby(sub_df["Instance"].values).mean()
            ci_g = boot_mean_ci(g_inst.values)
            rows.append({
                "Algorithm_Raw": a,
                "Algorithm": abbr(a),
                "TimeStep_Dominance_Pct": round(float(frac_win[:, idx].mean() * 100.0), 2),
                "Mean_Gap_Query_Pct": round(float(gaps[:, idx].mean()), 2),
                "Mean_Gap_EqualInst_Pct": round(float(g_inst.mean()), 2),
                "Mean_Gap_EqualInst_CI95": [round(ci_g[0], 2), round(ci_g[1], 2)],
                "Mean_Cost_Query": round(float(cost_mat[:, idx].mean()), 2),
                "Total_Cost_Sum": round(float(cost_mat[:, idx].sum()), 2),
            })
        rows.sort(key=lambda r: r["Mean_Gap_Query_Pct"])
        return rows

    port_all = portfolio_summary(df_dec)
    port_train = portfolio_summary(train_df)
    port_test = portfolio_summary(test_df)
    results["portfolio_T60_all1000"] = port_all
    results["portfolio_T60_train800"] = port_train
    results["portfolio_T60_test200"] = port_test

    # Identify SBS on TRAINING SET ONLY by cost/gap criterion (R2-2!)
    sbs_by_total_cost = min(port_train, key=lambda r: r["Total_Cost_Sum"])["Algorithm_Raw"]
    sbs_by_query_gap = min(port_train, key=lambda r: r["Mean_Gap_Query_Pct"])["Algorithm_Raw"]
    sbs_by_eqinst_gap = min(port_train, key=lambda r: r["Mean_Gap_EqualInst_Pct"])["Algorithm_Raw"]
    sbs_by_dom = max(port_train, key=lambda r: r["TimeStep_Dominance_Pct"])["Algorithm_Raw"]
    results["sbs_training_selection"] = {
        "by_total_cost_train800": abbr(sbs_by_total_cost),
        "by_query_gap_train800": abbr(sbs_by_query_gap),
        "by_eqinst_gap_train800": abbr(sbs_by_eqinst_gap),
        "by_dominance_train800": abbr(sbs_by_dom),
    }
    print("   Training-set SBS:", results["sbs_training_selection"])

    # Use Christofides+GLS and PCI+GLS both explicitly (set primary SBS = lowest query gap or total cost on train)
    alg_chr = "Christofides_Guided Local Search (GLS)"
    alg_pci = "Parallel Cheapest Insertion_Guided Local Search (GLS)"
    sbs_primary = sbs_by_total_cost  # Strictly minimizes total routing cost on training set!
    sbs_secondary = alg_chr if sbs_primary == alg_pci else alg_pci
    results["sbs_reference_roles"] = {
        "SBS1_primary_min_train_cost": abbr(sbs_primary),
        "SBS2_secondary_runnerup": abbr(sbs_secondary),
    }

    # 4. Fixed-Cohort Time-Regime Analysis (Bloco 1: R4-2!)
    print("4. Running Fixed-Cohort time-regime analyses with 95% CIs...")
    def fixed_cohort_regimes(sub_df, cohort_name, bins):
        out = {"cohort": cohort_name, "n_instances": int(sub_df["Instance"].nunique()), "regimes": []}
        cost_cols = [f"Cost_{a}" for a in alg_names]
        for label, t_lo, t_hi in bins:
            r_df = sub_df[(sub_df["Time_Budget"] > t_lo) & (sub_df["Time_Budget"] <= t_hi)]
            cost_mat = r_df[cost_cols].values
            bks = r_df["BKS"].values[:, None]
            best = r_df["Best_Cost"].values[:, None]
            is_win = np.isclose(cost_mat, best, rtol=1e-5, atol=1e-2)
            frac_win = is_win / is_win.sum(axis=1, keepdims=True)
            gaps = (cost_mat - bks) / bks * 100.0
            solvers_info = []
            for idx, a in enumerate(alg_names):
                g_inst = pd.Series(gaps[:, idx]).groupby(r_df["Instance"].values).mean()
                ci = boot_mean_ci(g_inst.values)
                solvers_info.append({
                    "Algorithm": abbr(a),
                    "Mean_Gap_Pct": round(float(g_inst.mean()), 2),
                    "CI95": [round(ci[0], 2), round(ci[1], 2)],
                    "Dominance_Pct": round(float(frac_win[:, idx].mean() * 100.0), 2),
                })
            solvers_info.sort(key=lambda x: x["Mean_Gap_Pct"])
            out["regimes"].append({
                "label": label,
                "n_instances": int(r_df["Instance"].nunique()),
                "n_queries": int(len(r_df)),
                "best_by_gap": solvers_info[0]["Algorithm"],
                "best_by_dom": max(solvers_info, key=lambda x: x["Dominance_Pct"])["Algorithm"],
                "solvers": solvers_info,
            })
        return out

    # Cohort A: ALL 1000 instances on t <= 15s (every instance has T_i >= 15s since N >= 30)
    cohort_all1000 = df_dec[df_dec["Time_Budget"] <= 15.0 + 1e-9]
    bins_15 = [
        ("Ultra-Short (0.5-2s)", 0.0, 2.0),
        ("Early (2.5-5s)", 2.0, 5.0),
        ("Short (5.5-10s)", 5.0, 10.0),
        ("Standard (10.5-15s)", 10.0, 15.0),
    ]
    # Cohort B: Fixed 463 instances with N >= 120 on t <= 60s (every instance active through 60s!)
    inst_ge120 = set(df_dec[df_dec["Customers"] >= 120]["Instance"].unique())
    cohort_463 = df_dec[df_dec["Instance"].isin(inst_ge120)]
    bins_60 = [
        ("Ultra-Short (0.5-2s)", 0.0, 2.0),
        ("Early (2.5-5s)", 2.0, 5.0),
        ("Short (5.5-20s)", 5.0, 20.0),
        ("Medium (20.5-40s)", 20.0, 40.0),
        ("Large (40.5-60s)", 40.0, 60.0),
    ]
    # Fixed checkpoints on Cohort B (t = 0.5, 1, 2, 5, 10, 15, 20, 30, 40, 60s)
    slices_463 = []
    for t_s in [0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 60.0]:
        s_df = cohort_463[np.isclose(cohort_463["Time_Budget"], t_s)]
        row_s = {"t": t_s, "n_instances": int(len(s_df)), "solvers": {}}
        for a in alg_names:
            g = ((s_df[f"Cost_{a}"] - s_df["BKS"]) / s_df["BKS"] * 100.0).values
            ci = boot_mean_ci(g)
            row_s["solvers"][abbr(a)] = {"gap": round(float(g.mean()), 2), "ci95": [round(ci[0], 2), round(ci[1], 2)]}
        slices_463.append(row_s)

    results["fixed_cohorts"] = {
        "cohort_all1000_0_to_15s": fixed_cohort_regimes(cohort_all1000, "All 1000 Instances (t <= 15s)", bins_15),
        "cohort_463_Nge120_0_to_60s": fixed_cohort_regimes(cohort_463, "Fixed 463 Instances (N >= 120, t <= 60s)", bins_60),
        "cohort_463_exact_slices": slices_463,
    }

    # 5. Train & Evaluate All ML Models + Ablations + Published AAS Baselines (strict T <= 60s)
    print("5. Training ML models, feature/time ablations, and published AAS baselines (strict T <= 60s)...")
    f_meas_t = meas_feature_cols + ["Time_Budget"]
    f_meas_no_t = meas_feature_cols
    f_gen_t = gen_feature_cols + ["Time_Budget"]
    f_comb_t = gen_feature_cols + [c for c in meas_feature_cols if c not in gen_feature_cols] + ["Time_Budget"]
    f_scale_t = ["Customers", "Vehicles", "Capacity", "Time_Budget"]
    f_scale_no_t = ["Customers", "Vehicles", "Capacity"]

    train_all_df = train_df.explode("Tying_Winners").rename(columns={"Tying_Winners": "Target_Alg"}).reset_index(drop=True)

    # Helper to train & predict LightGBM Ranker
    def fit_predict_ranker(tr_df, te_df, feat_cols, seed=42):
        X_tr_r, y_tr_r, _, g_tr = build_ranker_df(tr_df, feat_cols, alg_names)
        X_te_r, _, _, _ = build_ranker_df(te_df, feat_cols, alg_names)
        prep = make_preprocessor(feat_cols, cat_cols, include_alg=True)
        X_tr_p = prep.fit_transform(X_tr_r)
        X_te_p = prep.transform(X_te_r)
        model = LGBMRanker(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=50,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(X_tr_p, y_tr_r, group=g_tr)
        t_inf0 = time.perf_counter()
        scores = model.predict(X_te_p).reshape(len(te_df), len(alg_names))
        inf_ms_per_query = (time.perf_counter() - t_inf0) * 1000.0 / len(te_df)
        preds = np.array([alg_names[i] for i in np.argmax(scores, axis=1)])
        return preds, model, prep, inf_ms_per_query

    preds_dict = {}
    metrics_dict = {}
    inst_aggs = {}

    # 5a. LightGBM Ranker variants (main + ablations)
    ranker_configs = [
        ("LightGBM Ranker (24 Measurable + t)", f_meas_t),
        ("LightGBM Ranker (24 Measurable, No t)", f_meas_no_t),
        ("LightGBM Ranker (Generator + t)", f_gen_t),
        ("LightGBM Ranker (Combined + t)", f_comb_t),
        ("LightGBM Ranker (Scale N,K,Q + t)", f_scale_t),
        ("LightGBM Ranker (Scale N,K,Q, No t)", f_scale_no_t),
    ]
    main_ranker_model = None
    main_ranker_prep = None
    main_inf_ms = None
    for name, fcols in ranker_configs:
        print(f"   Fitting {name}...")
        preds, mdl, prep, inf_ms = fit_predict_ranker(train_df, test_df, fcols)
        if name == "LightGBM Ranker (24 Measurable + t)":
            main_ranker_model, main_ranker_prep, main_inf_ms = mdl, prep, inf_ms
        preds_dict[name] = preds
        m, ia, _, _ = evaluate_predictions(test_df, preds, alg_names, sbs_primary, sbs_secondary, inst_order_test)
        metrics_dict[name] = m
        inst_aggs[name] = ia

    # 5b. Standard ML architectures on 24 measurable + t
    prep_meas = make_preprocessor(f_meas_t, cat_cols, include_alg=False)
    X_tr_clf = prep_meas.fit_transform(train_all_df[f_meas_t])
    y_tr_clf = train_all_df["Target_Alg"].values
    X_te_clf = prep_meas.transform(test_df[f_meas_t])

    # GBC (Measurable + t) and GBC (No t) for comparison
    print("   Fitting Gradient Boosting Classifier (24 Measurable + t)...")
    gbc = GradientBoostingClassifier(
        n_estimators=250, learning_rate=0.05, max_depth=3, subsample=0.8, max_features=0.8, random_state=42
    )
    gbc.fit(X_tr_clf, y_tr_clf)
    p_gbc = gbc.predict(X_te_clf)
    preds_dict["Gradient Boosting Classifier"] = p_gbc
    metrics_dict["Gradient Boosting Classifier"], inst_aggs["Gradient Boosting Classifier"], _, _ = evaluate_predictions(
        test_df, p_gbc, alg_names, sbs_primary, sbs_secondary, inst_order_test
    )

    print("   Fitting Random Forest Classifier (24 Measurable + t)...")
    rf = RandomForestClassifier(n_estimators=150, max_depth=6, min_samples_leaf=50, random_state=42, n_jobs=-1)
    rf.fit(X_tr_clf, y_tr_clf)
    p_rf = rf.predict(X_te_clf)
    preds_dict["Random Forest Classifier"] = p_rf
    metrics_dict["Random Forest Classifier"], inst_aggs["Random Forest Classifier"], _, _ = evaluate_predictions(
        test_df, p_rf, alg_names, sbs_primary, sbs_secondary, inst_order_test
    )

    # Feature importance from RF on 24 measurable + t
    rf_imp = {f: round(float(v * 100.0), 2) for f, v in zip(f_meas_t, rf.feature_importances_)}
    results["rf_feature_importance_T60_pct"] = dict(sorted(rf_imp.items(), key=lambda kv: -kv[1]))

    print("   Fitting MLP Classifier (24 Measurable + t)...")
    mlp = MLPClassifier(hidden_layer_sizes=(16, 8), activation="relu", alpha=0.01, max_iter=250, random_state=42)
    mlp.fit(X_tr_clf, y_tr_clf)
    p_mlp = mlp.predict(X_te_clf)
    preds_dict["Multi-Layer Perceptron (MLP)"] = p_mlp
    metrics_dict["Multi-Layer Perceptron (MLP)"], inst_aggs["Multi-Layer Perceptron (MLP)"], _, _ = evaluate_predictions(
        test_df, p_mlp, alg_names, sbs_primary, sbs_secondary, inst_order_test
    )

    print("   Fitting Gradient Boosting Regressor (24 Measurable + t)...")
    X_tr_reg, _, y_tr_cost, _ = build_ranker_df(train_df, f_meas_t, alg_names)
    X_te_reg, _, _, _ = build_ranker_df(test_df, f_meas_t, alg_names)
    prep_reg = make_preprocessor(f_meas_t, cat_cols, include_alg=True)
    gbr = GradientBoostingRegressor(
        n_estimators=250, learning_rate=0.05, max_depth=3, subsample=0.8, max_features=0.8, random_state=42
    )
    gbr.fit(prep_reg.fit_transform(X_tr_reg), y_tr_cost)
    gbr_scores = gbr.predict(prep_reg.transform(X_te_reg)).reshape(len(test_df), len(alg_names))
    p_gbr = np.array([alg_names[i] for i in np.argmin(gbr_scores, axis=1)])
    preds_dict["Gradient Boosting Regressor"] = p_gbr
    metrics_dict["Gradient Boosting Regressor"], inst_aggs["Gradient Boosting Regressor"], _, _ = evaluate_predictions(
        test_df, p_gbr, alg_names, sbs_primary, sbs_secondary, inst_order_test
    )

    # 5c. PUBLISHED AAS BASELINE 1: Jesus et al. (GECCO 2020) — m-NN Performance-Profile Utility Selector
    print("   Running Published AAS Baseline 1: Jesus et al. (2020) m-NN Performance-Profile Selector...")
    # Tune m in {5, 7, 10} via 5-fold grouped CV on training instances
    gkf = GroupKFold(n_splits=5)
    tr_groups = train_df["Instance"].values
    best_m = 7
    best_cv_gap = float("inf")
    jesus_cv = {}
    for m_cand in [5, 7, 10]:
        fold_gaps = []
        for tr_i, va_i in gkf.split(train_df, groups=tr_groups):
            p_va = jesus2020_predict(train_df.iloc[tr_i], train_df.iloc[va_i], meas_feature_cols, alg_names, m_neighbors=m_cand, mode="point")
            alg_to_i = {a: idx for idx, a in enumerate(alg_names)}
            cmat = train_df.iloc[va_i][[f"Cost_{a}" for a in alg_names]].values
            sc = cmat[np.arange(len(va_i)), [alg_to_i[a] for a in p_va]]
            bks_va = train_df.iloc[va_i]["BKS"].values
            fold_gaps.append(((sc - bks_va) / bks_va * 100.0).mean())
        mean_cv_g = float(np.mean(fold_gaps))
        jesus_cv[m_cand] = round(mean_cv_g, 4)
        if mean_cv_g < best_cv_gap:
            best_cv_gap = mean_cv_g
            best_m = m_cand
    results["jesus2020_cv_m"] = {"cv_gaps": jesus_cv, "selected_m": best_m}

    p_jesus_pt = jesus2020_predict(train_df, test_df, meas_feature_cols, alg_names, m_neighbors=best_m, mode="point")
    preds_dict[f"Jesus et al. (2020) m-NN Point (m={best_m})"] = p_jesus_pt
    metrics_dict[f"Jesus et al. (2020) m-NN Point (m={best_m})"], inst_aggs[f"Jesus et al. (2020) m-NN Point (m={best_m})"], _, _ = evaluate_predictions(
        test_df, p_jesus_pt, alg_names, sbs_primary, sbs_secondary, inst_order_test
    )
    p_jesus_auc = jesus2020_predict(train_df, test_df, meas_feature_cols, alg_names, m_neighbors=best_m, mode="auc")
    preds_dict[f"Jesus et al. (2020) m-NN AUC (m={best_m})"] = p_jesus_auc
    metrics_dict[f"Jesus et al. (2020) m-NN AUC (m={best_m})"], inst_aggs[f"Jesus et al. (2020) m-NN AUC (m={best_m})"], _, _ = evaluate_predictions(
        test_df, p_jesus_auc, alg_names, sbs_primary, sbs_secondary, inst_order_test
    )

    # 5d. PUBLISHED AAS BASELINE 2: Huerta et al. (ESWA 2020) — Per-Solver ExtraTreesRegressor on optimality ratio BKS/Cost
    print("   Running Published AAS Baseline 2: Huerta et al. (2020) Per-Solver ExtraTreesRegressor...")
    prep_h20 = StandardScaler()
    X_tr_h20 = prep_h20.fit_transform(train_df[f_meas_t].values)
    X_te_h20 = prep_h20.transform(test_df[f_meas_t].values)
    h20_preds_mat = np.zeros((len(test_df), len(alg_names)), dtype=float)
    for idx_a, a in enumerate(alg_names):
        y_ratio = (train_df["BKS"].values / train_df[f"Cost_{a}"].values)
        etr = ExtraTreesRegressor(n_estimators=100, max_depth=12, min_samples_leaf=20, random_state=42, n_jobs=-1)
        etr.fit(X_tr_h20, y_ratio)
        h20_preds_mat[:, idx_a] = etr.predict(X_te_h20)
    p_huerta_etr = np.array([alg_names[i] for i in np.argmax(h20_preds_mat, axis=1)])
    preds_dict["Huerta et al. (2020) Per-Solver ETR"] = p_huerta_etr
    metrics_dict["Huerta et al. (2020) Per-Solver ETR"], inst_aggs["Huerta et al. (2020) Per-Solver ETR"], _, _ = evaluate_predictions(
        test_df, p_huerta_etr, alg_names, sbs_primary, sbs_secondary, inst_order_test
    )

    # 5e. Static, Simple Rule-Based, Equal-Resource Schedule, Random, and VBS Baselines
    print("   Evaluating static, rule-based, two-solver schedule, random, and VBS baselines...")
    # Static SBS1 & SBS2
    for label_s, alg_s in [(f"Static SBS1 ({abbr(sbs_primary)})", sbs_primary), (f"Static SBS2 ({abbr(sbs_secondary)})", sbs_secondary)]:
        p_s = np.full(len(test_df), alg_s)
        preds_dict[label_s] = p_s
        metrics_dict[label_s], inst_aggs[label_s], _, _ = evaluate_predictions(
            test_df, p_s, alg_names, sbs_primary, sbs_secondary, inst_order_test
        )

    # Regime-SBS learned strictly on training set (by mean cost in Short <=20, Med 20-40, Large 40-60)
    regime_map = {}
    for reg_name, lo, hi in [("short", 0, 20), ("med", 20, 40), ("large", 40, 60)]:
        sub_r = train_df[(train_df["Time_Budget"] > lo) & (train_df["Time_Budget"] <= hi)]
        best_r = min(alg_names, key=lambda a: sub_r[f"Cost_{a}"].sum())
        regime_map[reg_name] = best_r
    p_regime = np.array([
        regime_map["short"] if t <= 20 else (regime_map["med"] if t <= 40 else regime_map["large"])
        for t in test_df["Time_Budget"].values
    ])
    preds_dict["Regime-SBS Lookup (by t)"] = p_regime
    metrics_dict["Regime-SBS Lookup (by t)"], inst_aggs["Regime-SBS Lookup (by t)"], _, _ = evaluate_predictions(
        test_df, p_regime, alg_names, sbs_primary, sbs_secondary, inst_order_test
    )
    results["regime_sbs_train_map"] = {k: abbr(v) for k, v in regime_map.items()}

    # Size-SBS learned strictly on training set (N <= 100 vs N > 100)
    best_small = min(alg_names, key=lambda a: train_df[train_df["Customers"] <= 100][f"Cost_{a}"].sum())
    best_large = min(alg_names, key=lambda a: train_df[train_df["Customers"] > 100][f"Cost_{a}"].sum())
    p_size = np.array([best_small if n <= 100 else best_large for n in test_df["Customers"].values])
    preds_dict["Size-SBS Lookup (by N)"] = p_size
    metrics_dict["Size-SBS Lookup (by N)"], inst_aggs["Size-SBS Lookup (by N)"], _, _ = evaluate_predictions(
        test_df, p_size, alg_names, sbs_primary, sbs_secondary, inst_order_test
    )
    results["size_sbs_train_map"] = {"N<=100": abbr(best_small), "N>100": abbr(best_large)}

    # Shallow Decision Tree (depth=2 on N, t)
    dt2 = DecisionTreeClassifier(max_depth=2, random_state=42)
    dt2.fit(train_all_df[["Customers", "Time_Budget"]], train_all_df["Target_Alg"])
    p_dt2 = dt2.predict(test_df[["Customers", "Time_Budget"]])
    preds_dict["Shallow Decision Tree (depth 2 on N, t)"] = p_dt2
    metrics_dict["Shallow Decision Tree (depth 2 on N, t)"], inst_aggs["Shallow Decision Tree (depth 2 on N, t)"], _, _ = evaluate_predictions(
        test_df, p_dt2, alg_names, sbs_primary, sbs_secondary, inst_order_test
    )

    # Equal-Resource Two-Solver Schedule (t/2 PCI+GLS + t/2 Christofides+GLS)
    lookup_cost = test_df.set_index(["Instance", "Time_Budget"])[[f"Cost_{alg_pci}", f"Cost_{alg_chr}"]].to_dict("index")
    sched_costs = []
    for inst, t_q in zip(test_df["Instance"].values, test_df["Time_Budget"].values):
        t_half = max(0.5, np.floor((t_q / 2.0) * 2.0) / 2.0)
        row_h = lookup_cost.get((inst, t_half), lookup_cost[(inst, 0.5)])
        sched_costs.append(min(row_h[f"Cost_{alg_pci}"], row_h[f"Cost_{alg_chr}"]))
    sched_costs = np.array(sched_costs)
    metrics_dict["Equal-Resource Two-Solver Schedule (t/2)"], inst_aggs["Equal-Resource Two-Solver Schedule (t/2)"], _, _ = evaluate_cost_vector(
        test_df, sched_costs, alg_names, sbs_primary, sbs_secondary, inst_order_test
    )

    # Uniform Random Selection (exact expectation across 9 solvers per query)
    cost_mat_test = test_df[[f"Cost_{a}" for a in alg_names]].values
    rand_mean_cost = cost_mat_test.mean(axis=1)
    metrics_dict["Uniform Random Selection (1/9)"], inst_aggs["Uniform Random Selection (1/9)"], _, _ = evaluate_cost_vector(
        test_df, rand_mean_cost, alg_names, sbs_primary, sbs_secondary, inst_order_test
    )
    # Exact expected exact/VBS match for uniform random
    metrics_dict["Uniform Random Selection (1/9)"]["Exact_Match_Pct"] = round(100.0 / 9.0, 2)
    metrics_dict["Uniform Random Selection (1/9)"]["VBS_Match_Pct"] = round(float(test_df["Num_Winners"].mean() / 9.0 * 100.0), 2)

    # Virtual Best Solver (Oracle) — evaluated directly on exact Best_Cost to avoid 1e-2 tie tolerance artifacts
    vbs_costs = test_df["Best_Cost"].values
    metrics_dict["Virtual Best Solver (Oracle)"], inst_aggs["Virtual Best Solver (Oracle)"], _, _ = evaluate_cost_vector(
        test_df, vbs_costs, alg_names, sbs_primary, sbs_secondary, inst_order_test
    )
    metrics_dict["Virtual Best Solver (Oracle)"]["Exact_Match_Pct"] = 100.0
    metrics_dict["Virtual Best Solver (Oracle)"]["VBS_Match_Pct"] = 100.0

    results["test200_T60_evaluation"] = metrics_dict

    # 6. Rigorous Head-to-Head Paired Wilcoxon + Holm-Bonferroni + Friedman (R4-3!)
    print("6. Computing direct head-to-head paired tests, Holm-Bonferroni corrections, and Friedman test...")
    main_key = "LightGBM Ranker (24 Measurable + t)"
    main_costs = inst_aggs[main_key]["sel_cost_sum"].values
    main_gaps = inst_aggs[main_key]["gap_mean"].values

    # 6a. Holm-Bonferroni over main comparisons vs SBS1 (Table 4 ML models + baselines)
    vs_sbs1_keys = [
        "LightGBM Ranker (24 Measurable + t)",
        "Gradient Boosting Classifier",
        "Random Forest Classifier",
        "Multi-Layer Perceptron (MLP)",
        "Gradient Boosting Regressor",
        f"Jesus et al. (2020) m-NN Point (m={best_m})",
        "Huerta et al. (2020) Per-Solver ETR",
        "Equal-Resource Two-Solver Schedule (t/2)",
        "Shallow Decision Tree (depth 2 on N, t)",
        "Size-SBS Lookup (by N)",
        "Regime-SBS Lookup (by t)",
    ]
    raw_p_sbs1 = {k: metrics_dict[k]["Wilcoxon_p_vs_SBS1"] for k in vs_sbs1_keys}
    adj_p_sbs1 = holm_bonferroni(raw_p_sbs1)
    raw_p_sbs2 = {k: metrics_dict[k]["Wilcoxon_p_vs_SBS2"] for k in vs_sbs1_keys}
    adj_p_sbs2 = holm_bonferroni(raw_p_sbs2)

    # 6b. Direct paired tests: LightGBM Ranker vs EVERY competitor / baseline!
    direct_comp_keys = [
        f"Static SBS1 ({abbr(sbs_primary)})",
        f"Static SBS2 ({abbr(sbs_secondary)})",
        "Gradient Boosting Classifier",
        "Random Forest Classifier",
        "Multi-Layer Perceptron (MLP)",
        "Gradient Boosting Regressor",
        f"Jesus et al. (2020) m-NN Point (m={best_m})",
        "Huerta et al. (2020) Per-Solver ETR",
        "Equal-Resource Two-Solver Schedule (t/2)",
        "Shallow Decision Tree (depth 2 on N, t)",
        "Size-SBS Lookup (by N)",
        "Regime-SBS Lookup (by t)",
        "LightGBM Ranker (Scale N,K,Q + t)",
        "LightGBM Ranker (24 Measurable, No t)",
    ]
    direct_raw_p = {}
    direct_details = {}
    for k in direct_comp_keys:
        other_costs = inst_aggs[k]["sel_cost_sum"].values
        other_gaps = inst_aggs[k]["gap_mean"].values
        diff_c = main_costs - other_costs  # negative = Ranker cheaper
        p_c = 1.0 if np.allclose(diff_c, 0) else float(stats.wilcoxon(diff_c).pvalue)
        diff_g = main_gaps - other_gaps
        p_g = 1.0 if np.allclose(diff_g, 0) else float(stats.wilcoxon(diff_g).pvalue)
        gain_over_other = float((other_costs.sum() - main_costs.sum()) / other_costs.sum() * 100.0)
        gain_ci = boot_gain_ci(other_costs, main_costs)
        direct_raw_p[k] = p_c
        direct_details[k] = {
            "Ranker_Gain_Over_Other_Pct": round(gain_over_other, 2),
            "Gain_CI95": [round(gain_ci[0], 2), round(gain_ci[1], 2)],
            "Wilcoxon_p_Cost_Raw": p_c,
            "Wilcoxon_p_Gap_Raw": p_g,
        }
    direct_adj_p = holm_bonferroni(direct_raw_p)
    for k in direct_comp_keys:
        direct_details[k]["Wilcoxon_p_Cost_Holm"] = direct_adj_p[k]

    # Friedman test across the 5 ML architectures + SBS1 on 200 instances
    fried_keys = [
        "LightGBM Ranker (24 Measurable + t)",
        "Gradient Boosting Classifier",
        "Random Forest Classifier",
        "Multi-Layer Perceptron (MLP)",
        "Gradient Boosting Regressor",
        f"Static SBS1 ({abbr(sbs_primary)})",
    ]
    fried_stat, fried_p = stats.friedmanchisquare(*[inst_aggs[k]["sel_cost_sum"].values for k in fried_keys])
    results["statistical_tests_T60"] = {
        "unit": "200 unseen test instances (paired two-sided Wilcoxon signed-rank)",
        "holm_bonferroni_vs_SBS1": adj_p_sbs1,
        "holm_bonferroni_vs_SBS2": adj_p_sbs2,
        "direct_ranker_vs_baselines": direct_details,
        "friedman_6_methods_200_instances": {"chi2": round(float(fried_stat), 3), "p_value": float(fried_p)},
    }

    # 7. Time-Input Ablation Across Time-Budget Ranges & Fixed Cohorts (R1-1, R2-1, R4-2!)
    print("7. Running Time-Input Ablation (With t vs Without t) across time slices and fixed cohorts...")
    p_with_t = preds_dict["LightGBM Ranker (24 Measurable + t)"]
    p_no_t = preds_dict["LightGBM Ranker (24 Measurable, No t)"]
    test_ge120_mask = test_df["Customers"].values >= 120

    def compare_with_without_t(mask, label):
        sub = test_df[mask].reset_index(drop=True)
        i_ord = sorted(sub["Instance"].unique().tolist())
        m_w, ia_w, _, _ = evaluate_predictions(sub, p_with_t[mask], alg_names, sbs_primary, sbs_secondary, i_ord)
        m_n, ia_n, _, _ = evaluate_predictions(sub, p_no_t[mask], alg_names, sbs_primary, sbs_secondary, i_ord)
        diff = ia_w["sel_cost_sum"].values - ia_n["sel_cost_sum"].values
        p_val = 1.0 if np.allclose(diff, 0) else float(stats.wilcoxon(diff).pvalue)
        return {
            "label": label,
            "n_instances": len(i_ord),
            "n_queries": len(sub),
            "with_t_gap": m_w["Gap_Query_Pct"],
            "without_t_gap": m_n["Gap_Query_Pct"],
            "with_t_gain_SBS1": m_w["Gain_vs_SBS1_Pct"],
            "without_t_gain_SBS1": m_n["Gain_vs_SBS1_Pct"],
            "wilcoxon_p_with_vs_without": p_val,
        }

    time_ablation_slices = [
        compare_with_without_t(test_df["Time_Budget"].values <= 2.0, "All 200 Test: Ultra-Short (0.5-2s)"),
        compare_with_without_t((test_df["Time_Budget"].values > 2.0) & (test_df["Time_Budget"].values <= 5.0), "All 200 Test: Early (2.5-5s)"),
        compare_with_without_t((test_df["Time_Budget"].values > 5.0) & (test_df["Time_Budget"].values <= 15.0), "All 200 Test: Short (5.5-15s)"),
        compare_with_without_t((test_df["Time_Budget"].values > 15.0) & (test_df["Time_Budget"].values <= 40.0), "Active Test: Medium (15.5-40s)"),
        compare_with_without_t((test_df["Time_Budget"].values > 40.0) & (test_df["Time_Budget"].values <= 60.0), "Active Test: Large (40.5-60s)"),
        compare_with_without_t(test_df["Time_Budget"].values <= 15.0, "Fixed Cohort All 200 Test (0.5-15s)"),
        compare_with_without_t(test_ge120_mask, "Fixed Cohort N>=120 Test (0.5-60s)"),
        compare_with_without_t(test_ge120_mask & (test_df["Time_Budget"].values <= 2.0), "Fixed Cohort N>=120 Test (0.5-2s)"),
        compare_with_without_t(test_ge120_mask & (test_df["Time_Budget"].values > 2.0) & (test_df["Time_Budget"].values <= 5.0), "Fixed Cohort N>=120 Test (2.5-5s)"),
        compare_with_without_t(test_ge120_mask & (test_df["Time_Budget"].values > 5.0) & (test_df["Time_Budget"].values <= 20.0), "Fixed Cohort N>=120 Test (5.5-20s)"),
        compare_with_without_t(test_ge120_mask & (test_df["Time_Budget"].values > 20.0) & (test_df["Time_Budget"].values <= 60.0), "Fixed Cohort N>=120 Test (20.5-60s)"),
    ]
    results["time_input_ablation_slices"] = time_ablation_slices

    # 8. Strictly-Uniform-K Sensitivity Check on Test Set (R1-2!)
    print("8. Running Strictly-Uniform-K Sensitivity Check on 156/200 test instances...")
    unif_mask = test_df["Instance"].isin(set(uniform_k_test)).values
    sub_u = test_df[unif_mask].reset_index(drop=True)
    m_u_ranker, _, _, _ = evaluate_predictions(sub_u, p_with_t[unif_mask], alg_names, sbs_primary, sbs_secondary, uniform_k_test)
    m_u_not, _, _, _ = evaluate_predictions(sub_u, p_no_t[unif_mask], alg_names, sbs_primary, sbs_secondary, uniform_k_test)
    m_u_sbs1, _, _, _ = evaluate_predictions(sub_u, np.full(len(sub_u), sbs_primary), alg_names, sbs_primary, sbs_secondary, uniform_k_test)
    m_u_sbs2, _, _, _ = evaluate_predictions(sub_u, np.full(len(sub_u), sbs_secondary), alg_names, sbs_primary, sbs_secondary, uniform_k_test)
    results["uniform_K_sensitivity_test156"] = {
        "n_instances": len(uniform_k_test),
        "n_queries": len(sub_u),
        "LightGBM_Ranker_with_t": m_u_ranker,
        "LightGBM_Ranker_no_t": m_u_not,
        "SBS1": m_u_sbs1,
        "SBS2": m_u_sbs2,
    }

    # 9. Repeated 20-Split Stability Spread (Report SPREAD, NO invalid overlapping p-value! R4-3!)
    print("9. Running 20-split repeated stability check (spread only, no invalid overlapping p-value)...")
    all_inst_unique = sorted(df_dec["Instance"].unique().tolist())
    def run_one_split(seed_i):
        tr_i, te_i = train_test_split(all_inst_unique, test_size=0.2, random_state=seed_i)
        tr_s = df_dec[df_dec["Instance"].isin(set(tr_i))].reset_index(drop=True)
        te_s = df_dec[df_dec["Instance"].isin(set(te_i))].reset_index(drop=True)
        p_r, _, _, _ = fit_predict_ranker(tr_s, te_s, f_meas_t, seed=seed_i)
        p_r_nt, _, _, _ = fit_predict_ranker(tr_s, te_s, f_meas_no_t, seed=seed_i)
        # GBC
        tr_ex = tr_s.explode("Tying_Winners").rename(columns={"Tying_Winners": "Target_Alg"})
        prep_s = make_preprocessor(f_meas_t, cat_cols, include_alg=False)
        gbc_s = GradientBoostingClassifier(n_estimators=250, learning_rate=0.05, max_depth=3, subsample=0.8, max_features=0.8, random_state=seed_i)
        gbc_s.fit(prep_s.fit_transform(tr_ex[f_meas_t]), tr_ex["Target_Alg"].values)
        p_g = gbc_s.predict(prep_s.transform(te_s[f_meas_t]))
        # Compute gaps and gains vs sbs_primary
        alg_to_i = {a: idx for idx, a in enumerate(alg_names)}
        cmat = te_s[[f"Cost_{a}" for a in alg_names]].values
        bks = te_s["BKS"].values
        sbs_c = te_s[f"Cost_{sbs_primary}"].values
        out_s = {}
        for tag, pr in [("Ranker_t", p_r), ("Ranker_no_t", p_r_nt), ("GBC_t", p_g)]:
            sc = cmat[np.arange(len(te_s)), [alg_to_i[a] for a in pr]]
            out_s[f"{tag}_gap"] = float(((sc - bks) / bks * 100.0).mean())
            out_s[f"{tag}_gain"] = float((sbs_c.sum() - sc.sum()) / sbs_c.sum() * 100.0)
        out_s["SBS1_gap"] = float(((sbs_c - bks) / bks * 100.0).mean())
        return out_s

    split_seeds = list(range(100, 120))
    split_res = Parallel(n_jobs=4)(delayed(run_one_split)(s) for s in split_seeds)
    df_sp = pd.DataFrame(split_res)
    spread_summary = {}
    for col in df_sp.columns:
        v = df_sp[col].values
        spread_summary[col] = {
            "mean": round(float(v.mean()), 2),
            "sd": round(float(v.std(ddof=1)), 2),
            "median": round(float(np.median(v)), 2),
            "iqr": [round(float(np.percentile(v, 25)), 2), round(float(np.percentile(v, 75)), 2)],
            "min_max": [round(float(v.min()), 2), round(float(v.max()), 2)],
        }
    results["repeated_20_splits_spread"] = spread_summary

    # 10. Selection Overhead Analysis Including Ultra-Short 0.5s Checkpoints (R2-4!)
    print("10. Computing overhead impact across short and full checkpoints (0.5s to 60s)...")
    feat_ms = df_meas["Feature_Extraction_Time_ms"].values
    overhead_mean_ms = float(feat_ms.mean() + main_inf_ms)
    overhead_med_ms = float(np.median(feat_ms) + main_inf_ms)
    overhead_p95_ms = float(np.percentile(feat_ms, 95) + main_inf_ms)
    # Conservative sensitivity: what if deducting 19ms/36ms shifts the incumbent by 1 full 0.5s step?
    # And what is the exact fraction of budget at t = 0.5, 1.0, 2.0, 5.0, 15.0, 60.0s?
    lookup_all = test_df.set_index(["Instance", "Time_Budget"])[[f"Cost_{a}" for a in alg_names]].to_dict("index")
    overhead_by_t = []
    for t_chk in [0.5, 1.0, 2.0, 5.0, 15.0, 60.0]:
        m_chk = np.isclose(test_df["Time_Budget"].values, t_chk)
        sub_c = test_df[m_chk].reset_index(drop=True)
        pr_c = p_with_t[m_chk]
        alg_to_i = {a: idx for idx, a in enumerate(alg_names)}
        cmat_c = sub_c[[f"Cost_{a}" for a in alg_names]].values
        sel_c = cmat_c[np.arange(len(sub_c)), [alg_to_i[a] for a in pr_c]]
        sbs_c = sub_c[f"Cost_{sbs_primary}"].values
        bks_c = sub_c["BKS"].values
        # Worst-case 0.5s step-back penalty (for t >= 1.0s)
        if t_chk >= 1.0:
            prev_c = np.array([lookup_all[(inst, t_chk - 0.5)][f"Cost_{a}"] for inst, a in zip(sub_c["Instance"], pr_c)])
            # Interpolated linear approximation of deducting 19ms (3.8% of a 0.5s step)
            interp_19ms = sel_c + (prev_c - sel_c) * (overhead_mean_ms / 500.0)
            interp_p95 = sel_c + (prev_c - sel_c) * (overhead_p95_ms / 500.0)
            gap_19 = float(((interp_19ms - bks_c) / bks_c * 100.0).mean())
            gap_p95 = float(((interp_p95 - bks_c) / bks_c * 100.0).mean())
            gap_stepback = float(((prev_c - bks_c) / bks_c * 100.0).mean())
            gain_19 = float((sbs_c.sum() - interp_19ms.sum()) / sbs_c.sum() * 100.0)
        else:
            gap_19 = gap_p95 = gap_stepback = gain_19 = None
        overhead_by_t.append({
            "t_sec": t_chk,
            "n_instances": int(len(sub_c)),
            "overhead_mean_pct_of_t": round(overhead_mean_ms / (t_chk * 1000.0) * 100.0, 3),
            "overhead_p95_pct_of_t": round(overhead_p95_ms / (t_chk * 1000.0) * 100.0, 3),
            "nominal_ranker_gap": round(float(((sel_c - bks_c) / bks_c * 100.0).mean()), 2),
            "nominal_sbs1_gap": round(float(((sbs_c - bks_c) / bks_c * 100.0).mean()), 2),
            "nominal_gain_pct": round(float((sbs_c.sum() - sel_c.sum()) / sbs_c.sum() * 100.0), 2),
            "interp_19ms_gap": round(gap_19, 2) if gap_19 is not None else None,
            "interp_19ms_gain_pct": round(gain_19, 2) if gain_19 is not None else None,
            "interp_p95_gap": round(gap_p95, 2) if gap_p95 is not None else None,
            "full_500ms_stepback_gap": round(gap_stepback, 2) if gap_stepback is not None else None,
        })
    results["overhead_analysis"] = {
        "feature_extraction_ms": {
            "mean": round(float(feat_ms.mean()), 2),
            "median": round(float(np.median(feat_ms)), 2),
            "p95": round(float(np.percentile(feat_ms, 95)), 2),
            "max": round(float(feat_ms.max()), 2),
        },
        "ranker_inference_ms_per_query": round(float(main_inf_ms), 3),
        "total_mean_ms": round(overhead_mean_ms, 2),
        "total_median_ms": round(overhead_med_ms, 2),
        "total_p95_ms": round(overhead_p95_ms, 2),
        "by_checkpoint": overhead_by_t,
    }

    # 11. External Baselines (Exp B: HGS-CVRP & OR-Tools Default on 200 Test Instances) + Explicit Decomposition (R4-1!)
    print("11. Auditing Exp B (HGS-CVRP & OR-Tools Default on 200 test instances)...")
    df_expB = pd.read_csv(EXPB_CSV)
    expB_out = {}
    for s_name in df_expB["Solver"].unique():
        sub = df_expB[df_expB["Solver"] == s_name].copy()
        # Check overlap with test_ids
        sub_t = sub[sub["Instance"].isin(test_ids)].copy()
        gaps = sub_t["Avg Gap (%)"].values
        ci = boot_mean_ci(gaps)
        zero_var = int((sub_t["Avg Cost"] == sub_t["Best Cost"]).sum())
        rep_var = float(((sub_t["Avg Cost"] - sub_t["Best Cost"]) / sub_t["Best Cost"] * 100.0).mean())
        expB_out[s_name] = {
            "n_instances_matched_test200": int(len(sub_t)),
            "mean_avg_gap_pct": round(float(gaps.mean()), 3),
            "median_avg_gap_pct": round(float(np.median(gaps)), 3),
            "ci95_avg_gap": [round(ci[0], 3), round(ci[1], 3)],
            "mean_best_gap_pct": round(float(sub_t["Best Gap (%)"].mean()), 3),
            "exact_bks_match_pct": round(float((sub_t["Best Gap (%)"] <= 1e-6).mean() * 100.0), 1),
            "mean_runtime_s": round(float(sub_t["Avg Time (s)"].mean()), 2),
            "zero_rep_var_count": zero_var,
            "mean_rep_var_pct": round(rep_var, 4),
        }
    # Explicit decomposition requested by R4-1 (evaluated at FINAL budget T_i = min(0.5N, 60s) on the 200 test instances!)
    # Compare Default (at its final cost) vs SBS1 at final budget T_i vs Ranker at final budget T_i!
    test_final = test_df.sort_values("Time_Budget").groupby("Instance").tail(1).reset_index(drop=True)
    # Predict on test_final with main_ranker_model
    X_tf_r, _, _, _ = build_ranker_df(test_final, f_meas_t, alg_names)
    sc_tf = main_ranker_model.predict(main_ranker_prep.transform(X_tf_r)).reshape(len(test_final), len(alg_names))
    p_tf = np.array([alg_names[i] for i in np.argmax(sc_tf, axis=1)])
    alg_to_i = {a: idx for idx, a in enumerate(alg_names)}
    cmat_tf = test_final[[f"Cost_{a}" for a in alg_names]].values
    sel_tf_cost = cmat_tf[np.arange(len(test_final)), [alg_to_i[a] for a in p_tf]]
    bks_tf = test_final["BKS"].values
    sbs1_tf_gap = ((test_final[f"Cost_{sbs_primary}"].values - bks_tf) / bks_tf * 100.0)
    sbs2_tf_gap = ((test_final[f"Cost_{sbs_secondary}"].values - bks_tf) / bks_tf * 100.0)
    ranker_tf_gap = ((sel_tf_cost - bks_tf) / bks_tf * 100.0)
    vbs_tf_gap = ((test_final["Best_Cost"].values - bks_tf) / bks_tf * 100.0)
    results["expB_external_and_decomposition"] = {
        "expB_solvers": expB_out,
        "final_budget_Ti_test200": {
            "OR_Tools_Default_Gap": expB_out.get("OR-Tools", {}).get("mean_avg_gap_pct"),
            "SBS1_final_gap": round(float(sbs1_tf_gap.mean()), 2),
            "SBS1_final_CI95": [round(x, 2) for x in boot_mean_ci(sbs1_tf_gap)],
            "SBS2_final_gap": round(float(sbs2_tf_gap.mean()), 2),
            "Ranker_final_gap": round(float(ranker_tf_gap.mean()), 2),
            "Ranker_final_CI95": [round(x, 2) for x in boot_mean_ci(ranker_tf_gap)],
            "VBS_final_gap": round(float(vbs_tf_gap.mean()), 2),
            "HGS_matched_gap": expB_out.get("HGS-CVRP", {}).get("mean_avg_gap_pct"),
        },
        "query_level_vs_default_decomposition": {
            "OR_Tools_Default_Gap": expB_out.get("OR-Tools", {}).get("mean_avg_gap_pct"),
            "SBS1_query_gap": metrics_dict[f"Static SBS1 ({abbr(sbs_primary)})"]["Gap_Query_Pct"],
            "Ranker_query_gap": metrics_dict[main_key]["Gap_Query_Pct"],
            "Gain_from_running_static_MH_full_budget_pp": round(
                expB_out.get("OR-Tools", {}).get("mean_avg_gap_pct", 0)
                - metrics_dict[f"Static SBS1 ({abbr(sbs_primary)})"]["Gap_Query_Pct"],
                2,
            ),
            "Gain_from_ML_selection_over_SBS1_pp": round(
                metrics_dict[f"Static SBS1 ({abbr(sbs_primary)})"]["Gap_Query_Pct"]
                - metrics_dict[main_key]["Gap_Query_Pct"],
                2,
            ),
        },
    }

    # 12. Cross-Benchmark Generalization on CVRPLIB Set X (22 instances) WITH 95% CIs & Wilcoxon (R4-3 + R1-2!)
    print("12. Evaluating CVRPLIB Set X (22 instances) with 95% CIs, paired Wilcoxon, and uniform-K check...")
    df_expA = pd.read_csv(EXPA_CSV)
    # Compute measurable features directly from the 22 CVRPLIB .vrp files
    from extract_measurable_features import compute_measurable_features_from_vrp
    uchoa_dir = os.path.join(SCRIPT_DIR, "instances", "uchoa")
    if not os.path.exists(uchoa_dir):
        # Find where X-n101-k25.vrp lives
        for root, _, files in os.walk(os.path.join(SCRIPT_DIR, "instances")):
            if "X-n101-k25.vrp" in files:
                uchoa_dir = root
                break

    uchoa_insts = sorted(df_expA["Instance"].unique().tolist())
    uchoa_rows = []
    uchoa_feats_list = []
    for inst in uchoa_insts:
        vrp_p = os.path.join(uchoa_dir, f"{inst}.vrp")
        feats, _ = compute_measurable_features_from_vrp(vrp_p)
        feats["Instance"] = inst
        N_u = feats["Customers"]
        feats["Time_Budget"] = min(round(0.5 * N_u, 1), 60.0)
        uchoa_feats_list.append(feats)
    df_u_feats = pd.DataFrame(uchoa_feats_list)

    # Build cost matrix at final budget T_i = min(0.5*N, 60s) from df_expA
    # Use Avg Cost (which is at T_i = min(0.5*N, 60s))
    df_expA_or = df_expA[(df_expA["Solver"] == "OR-Tools") & (df_expA["First Solution"] != "Default (AUTOMATIC)")].copy()
    df_expA_or["Alg"] = df_expA_or["First Solution"] + "_" + df_expA_or["Metaheuristic"]
    piv_u_cost = df_expA_or.pivot(index="Instance", columns="Alg", values="Avg Cost").loc[uchoa_insts]
    piv_u_veh = df_expA_or.pivot(index="Instance", columns="Alg", values="Vehicles").loc[uchoa_insts]
    u_bks = df_expA.groupby("Instance")["BKS Cost"].first().loc[uchoa_insts].values
    u_def = df_expA[df_expA["First Solution"] == "Default (AUTOMATIC)"].set_index("Instance").loc[uchoa_insts]["Avg Cost"].values
    u_hgs = df_expA[df_expA["Solver"] == "HGS-CVRP"].set_index("Instance").loc[uchoa_insts]["Avg Cost"].values

    # Predict with LightGBM Ranker (24 measurable + t), LightGBM Ranker (No t), GBC, Jesus 2020
    # Expand df_u_feats for Ranker (with t)
    n_u = len(uchoa_insts)
    rep_u = np.repeat(np.arange(n_u), len(alg_names))
    X_u_r = df_u_feats.iloc[rep_u][f_meas_t].reset_index(drop=True)
    X_u_r["Algorithm"] = np.tile(alg_names, n_u)
    sc_u = main_ranker_model.predict(main_ranker_prep.transform(X_u_r)).reshape(n_u, len(alg_names))
    pred_u_ranker = [alg_names[i] for i in np.argmax(sc_u, axis=1)]

    # GBC prediction on CVRPLIB
    pred_u_gbc = gbc.predict(prep_meas.transform(df_u_feats[f_meas_t]))

    # Compute gaps for each strategy on the 22 CVRPLIB instances
    u_ranker_cost = np.array([piv_u_cost.loc[inst, a] for inst, a in zip(uchoa_insts, pred_u_ranker)])
    u_gbc_cost = np.array([piv_u_cost.loc[inst, a] for inst, a in zip(uchoa_insts, pred_u_gbc)])
    u_pci_cost = piv_u_cost[alg_pci].values
    u_chr_cost = piv_u_cost[alg_chr].values
    u_vbs_cost = piv_u_cost[alg_names].min(axis=1).values

    def u_stats(costs, ref_pci, ref_chr):
        gaps = (costs - u_bks) / u_bks * 100.0
        ci = boot_mean_ci(gaps)
        d_pci = costs - ref_pci
        d_chr = costs - ref_chr
        p_pci = 1.0 if np.allclose(d_pci, 0) else float(stats.wilcoxon(d_pci).pvalue)
        p_chr = 1.0 if np.allclose(d_chr, 0) else float(stats.wilcoxon(d_chr).pvalue)
        g_pci = float((ref_pci.sum() - costs.sum()) / ref_pci.sum() * 100.0)
        g_pci_ci = boot_gain_ci(ref_pci, costs)
        return {
            "mean_gap_pct": round(float(gaps.mean()), 2),
            "ci95_gap": [round(ci[0], 2), round(ci[1], 2)],
            "gain_vs_PCI_pct": round(g_pci, 2),
            "ci95_gain_vs_PCI": [round(g_pci_ci[0], 2), round(g_pci_ci[1], 2)],
            "wilcoxon_p_vs_PCI": p_pci,
            "wilcoxon_p_vs_Chr": p_chr,
        }

    # Check CVRPLIB uniform-K subset (instances where all 9 OR-Tools solvers used identical Vehicles)
    u_unif_mask = (piv_u_veh[alg_names].nunique(axis=1) == 1).values
    u_per_inst = []
    for idx_i, inst in enumerate(uchoa_insts):
        u_per_inst.append({
            "Instance": inst,
            "N": int(df_u_feats.loc[idx_i, "Customers"]),
            "K_min": int(df_u_feats.loc[idx_i, "Vehicles"]),
            "Q": int(df_u_feats.loc[idx_i, "Capacity"]),
            "OR9_Uniform_K": bool(u_unif_mask[idx_i]),
            "Ranker_Alg": abbr(pred_u_ranker[idx_i]),
            "Ranker_Gap": round(float((u_ranker_cost[idx_i] - u_bks[idx_i]) / u_bks[idx_i] * 100.0), 2),
            "GBC_Gap": round(float((u_gbc_cost[idx_i] - u_bks[idx_i]) / u_bks[idx_i] * 100.0), 2),
            "PCI_GLS_Gap": round(float((u_pci_cost[idx_i] - u_bks[idx_i]) / u_bks[idx_i] * 100.0), 2),
            "Chr_GLS_Gap": round(float((u_chr_cost[idx_i] - u_bks[idx_i]) / u_bks[idx_i] * 100.0), 2),
            "Default_Gap": round(float((u_def[idx_i] - u_bks[idx_i]) / u_bks[idx_i] * 100.0), 2),
            "HGS_Gap": round(float((u_hgs[idx_i] - u_bks[idx_i]) / u_bks[idx_i] * 100.0), 2),
            "VBS_Gap": round(float((u_vbs_cost[idx_i] - u_bks[idx_i]) / u_bks[idx_i] * 100.0), 2),
        })

    results["cvrplib_setX_22"] = {
        "n_instances": n_u,
        "n_uniform_K_across_9_ortools": int(u_unif_mask.sum()),
        "LightGBM_Ranker": u_stats(u_ranker_cost, u_pci_cost, u_chr_cost),
        "GBC": u_stats(u_gbc_cost, u_pci_cost, u_chr_cost),
        "PCI_GLS": u_stats(u_pci_cost, u_pci_cost, u_chr_cost),
        "Christofides_GLS": u_stats(u_chr_cost, u_pci_cost, u_chr_cost),
        "OR_Tools_Default": u_stats(u_def, u_pci_cost, u_chr_cost),
        "HGS_CVRP": u_stats(u_hgs, u_pci_cost, u_chr_cost),
        "VBS": u_stats(u_vbs_cost, u_pci_cost, u_chr_cost),
        "uniform_K_subset_gaps": {
            "n": int(u_unif_mask.sum()),
            "Ranker": round(float(((u_ranker_cost[u_unif_mask] - u_bks[u_unif_mask]) / u_bks[u_unif_mask] * 100.0).mean()), 2),
            "PCI_GLS": round(float(((u_pci_cost[u_unif_mask] - u_bks[u_unif_mask]) / u_bks[u_unif_mask] * 100.0).mean()), 2),
            "Chr_GLS": round(float(((u_chr_cost[u_unif_mask] - u_bks[u_unif_mask]) / u_bks[u_unif_mask] * 100.0).mean()), 2),
        },
        "per_instance": u_per_inst,
    }

    # Audit partial 10-minute HGS reference log (492-instance workbook) for full repository provenance
    if os.path.exists(HGS_REF_EXCEL):
        df_hgs_ref = pd.read_excel(HGS_REF_EXCEL)
        ref_rel = ((df_hgs_ref["Avg Cost"] - df_hgs_ref["Best Cost"]) / df_hgs_ref["Best Cost"]) * 100.0
        ref_zero = int((df_hgs_ref["Avg Cost"] == df_hgs_ref["Best Cost"]).sum())
        all_tcvrp_ids = set(df_split["Instance"].unique())
        ov_ref = df_hgs_ref[df_hgs_ref["Instance"].isin(all_tcvrp_ids)]
        ov_rel = ((ov_ref["Avg Cost"] - ov_ref["Best Cost"]) / ov_ref["Best Cost"]) * 100.0
        ov_zero = int((ov_ref["Avg Cost"] == ov_ref["Best Cost"]).sum())
        results["hgs_10min_ref_log_audit"] = {
            "source_file": os.path.basename(HGS_REF_EXCEL),
            "total_rows": int(len(df_hgs_ref)),
            "zero_diff_rows": ref_zero,
            "zero_diff_pct": round(ref_zero / len(df_hgs_ref) * 100.0, 2),
            "mean_avg_vs_best_pct": round(float(ref_rel.mean()), 5),
            "overlap_with_tcvrp_1000": int(len(ov_ref)),
            "overlap_zero_diff_rows": ov_zero,
            "overlap_zero_diff_pct": round(ov_zero / len(ov_ref) * 100.0, 2) if len(ov_ref) else 0.0,
            "overlap_mean_avg_vs_best_pct": round(float(ov_rel.mean()), 5) if len(ov_ref) else 0.0,
        }

    results["meta"]["elapsed_seconds"] = round(time.time() - t_start, 2)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nDONE in {results['meta']['elapsed_seconds']}s! Saved to {OUT_JSON}")


if __name__ == "__main__":
    main()
