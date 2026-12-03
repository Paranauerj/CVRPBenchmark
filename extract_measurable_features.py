"""
Extracts measurable structural, spatial, and demand features directly from raw .vrp files
(without relying on synthetic generator labels) and measures exact per-instance extraction latency (ms).
Addresses Reviewer 1 (Comments 3.2, 10), Reviewer 2 (Comment 2), Reviewer 3 (Comments 6, 8), and Reviewer 4.
"""
import os
import time
import glob
import math
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
import vrplib


def compute_measurable_features_from_vrp(vrp_path: str):
    """
    Computes domain-standard measurable CVRP instance features directly from coordinates,
    demands, and vehicle capacity in a .vrp file.
    Returns (features_dict, elapsed_ms).
    """
    t0 = time.perf_counter()
    inst = vrplib.read_instance(vrp_path)
    coords = np.asarray(inst['node_coord'], dtype=float)
    demands = np.asarray(inst['demand'], dtype=float)
    capacity = float(inst['capacity'])

    depot_coord = coords[0]
    cust_coords = coords[1:]
    cust_demands = demands[1:]
    n_customers = len(cust_coords)

    # 1. Scale & Capacity Tightness features
    total_demand = float(np.sum(cust_demands))
    min_vehicles = int(math.ceil(total_demand / capacity))
    fleet_capacity_ratio = total_demand / (min_vehicles * capacity) if min_vehicles > 0 else 0.0
    avg_cust_per_route = n_customers / float(min_vehicles) if min_vehicles > 0 else float(n_customers)

    # 2. Demand distribution features
    demand_mean = float(np.mean(cust_demands))
    demand_std = float(np.std(cust_demands))
    demand_cv = demand_std / demand_mean if demand_mean > 0 else 0.0
    demand_min = float(np.min(cust_demands))
    demand_max = float(np.max(cust_demands))
    demand_norm_mean = demand_mean / capacity
    demand_norm_max = demand_max / capacity

    # 3. Depot-to-Customer spatial features
    depot_dists = np.linalg.norm(cust_coords - depot_coord, axis=1)
    depot_dist_mean = float(np.mean(depot_dists))
    depot_dist_std = float(np.std(depot_dists))
    depot_dist_cv = depot_dist_std / depot_dist_mean if depot_dist_mean > 0 else 0.0
    depot_dist_min = float(np.min(depot_dists))
    depot_dist_max = float(np.max(depot_dists))

    # Centroid of customers & depot eccentricity
    cust_centroid = np.mean(cust_coords, axis=0)
    span_x = float(np.max(coords[:, 0]) - np.min(coords[:, 0]))
    span_y = float(np.max(coords[:, 1]) - np.min(coords[:, 1]))
    diag_span = math.sqrt(span_x**2 + span_y**2) if (span_x > 0 or span_y > 0) else 1.0
    depot_to_centroid_dist = float(np.linalg.norm(depot_coord - cust_centroid))
    depot_eccentricity = depot_to_centroid_dist / diag_span

    # 4. Customer-to-Customer spatial dispersion & clustering features
    pairwise_dists = pdist(cust_coords, metric='euclidean')
    cust_pair_dist_mean = float(np.mean(pairwise_dists))
    cust_pair_dist_std = float(np.std(pairwise_dists))
    cust_pair_dist_cv = cust_pair_dist_std / cust_pair_dist_mean if cust_pair_dist_mean > 0 else 0.0

    dist_matrix = squareform(pairwise_dists)
    np.fill_diagonal(dist_matrix, np.inf)
    nn_dists = np.min(dist_matrix, axis=1)
    nn_dist_mean = float(np.mean(nn_dists))
    nn_dist_std = float(np.std(nn_dists))
    nn_dist_cv = nn_dist_std / nn_dist_mean if nn_dist_mean > 0 else 0.0
    nn_to_pair_ratio = nn_dist_mean / cust_pair_dist_mean if cust_pair_dist_mean > 0 else 0.0

    # Hopkins-like / Clark-Evans clustering index: ratio of observed mean NN distance to expected under CSR
    area = max(span_x * span_y, 1.0)
    expected_nn_csr = 0.5 / math.sqrt(n_customers / area)
    clark_evans_index = nn_dist_mean / expected_nn_csr if expected_nn_csr > 0 else 1.0

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    features = {
        'Customers': n_customers,
        'Vehicles': min_vehicles,
        'Capacity': capacity,
        'Total_Demand': total_demand,
        'Fleet_Capacity_Ratio': fleet_capacity_ratio,
        'Avg_Cust_Per_Route': avg_cust_per_route,
        'Demand_Mean': demand_mean,
        'Demand_Std': demand_std,
        'Demand_CV': demand_cv,
        'Demand_Norm_Mean': demand_norm_mean,
        'Demand_Norm_Max': demand_norm_max,
        'Depot_Dist_Mean': depot_dist_mean,
        'Depot_Dist_Std': depot_dist_std,
        'Depot_Dist_CV': depot_dist_cv,
        'Depot_Dist_Max': depot_dist_max,
        'Depot_Eccentricity': depot_eccentricity,
        'Cust_Pair_Dist_Mean': cust_pair_dist_mean,
        'Cust_Pair_Dist_Std': cust_pair_dist_std,
        'Cust_Pair_Dist_CV': cust_pair_dist_cv,
        'NN_Dist_Mean': nn_dist_mean,
        'NN_Dist_Std': nn_dist_std,
        'NN_Dist_CV': nn_dist_cv,
        'NN_To_Pair_Ratio': nn_to_pair_ratio,
        'Clark_Evans_Index': clark_evans_index,
        'Feature_Extraction_Time_ms': elapsed_ms
    }
    return features, elapsed_ms


def main():
    excel_path = 'or-tools_gaetano_benchmark_(1,000_random_instances)_20501208_174656.xlsx'
    print(f"Reading benchmark instance list from {excel_path}...")
    df_bench = pd.read_excel(excel_path, usecols=['Instance']).drop_duplicates()
    benchmark_instances = df_bench['Instance'].tolist()
    print(f"Found {len(benchmark_instances)} unique benchmark instances.")

    rows = []
    latencies = []
    for inst_name in benchmark_instances:
        vrp_path = os.path.join('instances', 'gaetano', f'{inst_name}.vrp')
        if not os.path.exists(vrp_path):
            print(f"WARNING: Missing {vrp_path}")
            continue
        feats, dt_ms = compute_measurable_features_from_vrp(vrp_path)
        feats['Instance'] = inst_name
        rows.append(feats)
        latencies.append(dt_ms)

    df_feats = pd.DataFrame(rows)
    out_csv = 'measurable_features_1000_instances.csv'
    df_feats.to_csv(out_csv, index=False)
    print(f"Saved {len(df_feats)} instances with {len(df_feats.columns)-2} measurable features to {out_csv}.")
    print(f"Feature extraction latency per instance: Mean = {np.mean(latencies):.3f} ms, "
          f"Median = {np.median(latencies):.3f} ms, P95 = {np.percentile(latencies, 95):.3f} ms, "
          f"Max = {np.max(latencies):.3f} ms")


if __name__ == '__main__':
    main()
