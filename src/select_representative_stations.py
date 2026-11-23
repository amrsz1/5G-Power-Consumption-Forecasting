# src/select_representative_stations.py — Stratified Selection of 15 Representative Base Stations for ARIMA/Prophet
import os
import json
import numpy as np
import pandas as pd
from src.config import ENTITY_COL, TIME_COL, TARGET_COL, RANDOM_SEED

READY_DIR = os.path.join("data", "processed", "ready")
CLUSTERS_CSV = os.path.join("reports", "station_clusters.csv")
MAPPING_JSON = os.path.join("reports", "categorical_mappings.json")
OUT_SAMPLE_JSON = os.path.join("reports", "arima_prophet_sample_stations.json")
OUT_SAMPLE_CSV = os.path.join("reports", "arima_prophet_sample_stations.csv")

N_SEEN_SAMPLE = 12     # 12 representative stations from Seen split (for Train/Val/Test comparison)
N_UNSEEN_SAMPLE = 3    # 3 representative stations from Unseen split (for out-of-sample evaluation)


def _load_ru_inverse_map() -> dict:
    if not os.path.exists(MAPPING_JSON):
        return {}
    with open(MAPPING_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {v: k for k, v in data.get("ru_type", {}).items()}


def _stratified_pick(station_meta: pd.DataFrame, n_target: int, seed: int) -> pd.DataFrame:
    """
    Performs proportional stratified sampling across (cluster, ru_type) strata,
    prioritizing stations with complete, long time series.
    """
    rng = np.random.default_rng(seed)
    station_meta = station_meta.copy()
    station_meta["stratum"] = station_meta["cluster"].astype(str) + "_RU" + station_meta["ru_type"].astype(str)

    # Keep stations with at least 80% of maximum available sequence length
    max_len = station_meta["n_hours"].max()
    eligible = station_meta[station_meta["n_hours"] >= 0.80 * max_len].copy()
    if len(eligible) < n_target:
        eligible = station_meta.copy()

    if len(eligible) <= n_target:
        return eligible.sort_values(["cluster", "mean_energy"]).reset_index(drop=True)

    # Proportional allocation per stratum
    strata_counts = eligible["stratum"].value_counts()
    allocations = np.maximum(1, np.round(strata_counts / strata_counts.sum() * n_target)).astype(int)

    # Adjust total allocations to match exact `n_target`
    while allocations.sum() > n_target:
        largest_stratum = allocations.idxmax()
        if allocations[largest_stratum] > 1:
            allocations[largest_stratum] -= 1
        else:
            break
    while allocations.sum() < n_target:
        largest_stratum = strata_counts.idxmax()
        allocations[largest_stratum] += 1

    picked_dfs = []
    for stratum_key, count in allocations.items():
        pool = eligible[eligible["stratum"] == stratum_key]
        take = min(count, len(pool))
        chosen_idx = rng.choice(pool.index.to_numpy(), size=take, replace=False)
        picked_dfs.append(pool.loc[chosen_idx])

    sampled = pd.concat(picked_dfs, ignore_index=True)
    # Fill any remainder if some strata had fewer items than allocated
    if len(sampled) < n_target:
        remaining = eligible[~eligible[ENTITY_COL].isin(sampled[ENTITY_COL])]
        extra = remaining.sample(n=min(n_target - len(sampled), len(remaining)), random_state=seed)
        sampled = pd.concat([sampled, extra], ignore_index=True)

    return sampled.head(n_target).sort_values(["cluster", "mean_energy"]).reset_index(drop=True)


def select_representative_stations():
    os.makedirs("reports", exist_ok=True)
    train_path = os.path.join(READY_DIR, "train.parquet")
    unseen_path = os.path.join(READY_DIR, "unseen_stations.parquet")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Ready train dataset not found at '{train_path}'. Run export_ready_datasets.py first.")

    train_df = pd.read_parquet(train_path)
    ru_inv_map = _load_ru_inverse_map()

    # Load precomputed K-Means clusters if available; otherwise compute quantile-based energy tiers
    cluster_lookup = {}
    if os.path.exists(CLUSTERS_CSV):
        cdf = pd.read_csv(CLUSTERS_CSV)
        cluster_lookup = dict(zip(cdf["bs_id"], cdf["cluster"]))

    def summarize_split_stations(df: pd.DataFrame, split_tag: str) -> pd.DataFrame:
        target_col = f"{TARGET_COL}_raw" if f"{TARGET_COL}_raw" in df.columns else TARGET_COL
        agg = df.groupby(ENTITY_COL, as_index=False).agg(
            n_hours=(TIME_COL, "count"),
            mean_energy=(target_col, "mean"),
            std_energy=(target_col, "std"),
            ru_type=("ru_type", "first") if "ru_type" in df.columns else (ENTITY_COL, lambda _: 0),
        )
        agg["split_group"] = split_tag
        agg["ru_type_label"] = agg["ru_type"].map(ru_inv_map).fillna(agg["ru_type"].astype(str))
        if cluster_lookup:
            agg["cluster"] = agg[ENTITY_COL].map(cluster_lookup).fillna(-1).astype(int)
        else:
            agg["cluster"] = pd.qcut(agg["mean_energy"], q=min(3, agg[ENTITY_COL].nunique()), labels=False, duplicates="drop")
        return agg

    seen_meta = summarize_split_stations(train_df, "seen")
    seen_sample = _stratified_pick(seen_meta, n_target=N_SEEN_SAMPLE, seed=RANDOM_SEED)

    samples_list = [seen_sample]
    if os.path.exists(unseen_path):
        unseen_df = pd.read_parquet(unseen_path)
        unseen_meta = summarize_split_stations(unseen_df, "unseen")
        unseen_sample = _stratified_pick(unseen_meta, n_target=N_UNSEEN_SAMPLE, seed=RANDOM_SEED + 1)
        samples_list.append(unseen_sample)

    final_sample_df = pd.concat(samples_list, ignore_index=True)
    final_sample_df["mean_energy"] = final_sample_df["mean_energy"].round(3)
    final_sample_df["std_energy"] = final_sample_df["std_energy"].round(3)

    # Save CSV and JSON for statistical modeling scripts
    cols_out = [ENTITY_COL, "split_group", "cluster", "ru_type", "ru_type_label", "n_hours", "mean_energy", "std_energy"]
    final_sample_df[cols_out].to_csv(OUT_SAMPLE_CSV, index=False)

    payload = {
        "random_seed": RANDOM_SEED,
        "total_selected": len(final_sample_df),
        "seen_station_ids": final_sample_df[final_sample_df["split_group"] == "seen"][ENTITY_COL].tolist(),
        "unseen_station_ids": final_sample_df[final_sample_df["split_group"] == "unseen"][ENTITY_COL].tolist(),
        "all_selected_ids": final_sample_df[ENTITY_COL].tolist(),
        "stations_detail": final_sample_df[cols_out].to_dict(orient="records"),
    }
    with open(OUT_SAMPLE_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("=" * 80)
    print(f"SELECTED {len(final_sample_df)} REPRESENTATIVE STATIONS FOR ARIMA / SARIMA / PROPHET")
    print("=" * 80)
    print(final_sample_df[cols_out].to_string(index=False))
    print(f"\n[SAVED] JSON station list : {OUT_SAMPLE_JSON}")
    print(f"[SAVED] CSV summary table : {OUT_SAMPLE_CSV}")


if __name__ == "__main__":
    select_representative_stations()