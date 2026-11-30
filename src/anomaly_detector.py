import os
import json
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd

ANOMALY_DIR = os.path.join("reports", "anomaly_detection")
RESULTS_DIR = "results"
METADATA_PARQUET = os.path.join("data", "processed", "clean.parquet")
RESIDUALS_NPZ = os.path.join(ANOMALY_DIR, "normal_residuals_all_splits.npz")
THRESHOLDS_JSON = os.path.join(ANOMALY_DIR, "calibrated_thresholds.json")

EVENTS_CSV = os.path.join(ANOMALY_DIR, "task_9_3_detected_anomaly_events.csv")
SUMMARY_CSV = os.path.join(ANOMALY_DIR, "task_9_3_detector_summary.csv")


def load_calibrated_thresholds(json_path: str = THRESHOLDS_JSON) -> dict:
    if not os.path.exists(json_path):
        raise FileNotFoundError(
            f"{json_path} not found. Run python -m src.calibrate_thresholds first."
        )
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_bounds_for_ru(th_entry: dict, method: str = "3sigma") -> Tuple[float, float, float, float]:
    mu = float(th_entry["mean_kwh"])
    sd = max(float(th_entry["std_kwh"]), 1e-6)
    if method == "p99":
        low = float(th_entry["low_p01"])
        high = float(th_entry["high_p99"])
    elif method == "mad":
        low = float(th_entry["low_mad_3_5"])
        high = float(th_entry["high_mad_3_5"])
    else:
        low = float(th_entry["low_3sigma"])
        high = float(th_entry["high_3sigma"])
    return low, high, mu, sd


def detect_anomalies(
    y_actual: np.ndarray,
    y_pred: np.ndarray,
    bs_ids: np.ndarray,
    start_times: np.ndarray,
    station_ru_map: Dict[str, str],
    thresholds_cfg: Optional[dict] = None,
    method: str = "3sigma",
) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Flag anomalous timestamps where residual = (actual - predicted) breaches
    hardware-adaptive thresholds calibrated on the validation split.
    """
    if thresholds_cfg is None:
        thresholds_cfg = load_calibrated_thresholds()

    by_ru = thresholds_cfg["by_ru_type"]
    global_th = thresholds_cfg["global_validation_thresholds"]

    residuals = y_actual - y_pred
    n_windows, horizon = residuals.shape
    anomaly_mask = np.zeros((n_windows, horizon), dtype=bool)
    z_scores = np.zeros((n_windows, horizon), dtype=np.float32)
    low_bounds = np.zeros(n_windows, dtype=np.float32)
    high_bounds = np.zeros(n_windows, dtype=np.float32)
    ru_list = np.array([station_ru_map.get(str(bs), "Unknown") for bs in bs_ids])

    for idx in range(n_windows):
        ru = ru_list[idx]
        th_entry = by_ru.get(ru, global_th)
        low, high, mu, sd = get_bounds_for_ru(th_entry, method=method)
        low_bounds[idx] = low
        high_bounds[idx] = high
        r_row = residuals[idx]
        anomaly_mask[idx] = (r_row < low) | (r_row > high)
        z_scores[idx] = (r_row - mu) / sd

    # Build structured event log for every flagged anomalous timestamp
    win_indices, step_indices = np.where(anomaly_mask)
    base_times = pd.to_datetime(start_times[win_indices])
    event_timestamps = base_times + pd.to_timedelta(step_indices, unit="h")

    res_vals = residuals[win_indices, step_indices]
    act_vals = y_actual[win_indices, step_indices]
    pred_vals = y_pred[win_indices, step_indices]
    z_vals = z_scores[win_indices, step_indices]
    low_vals = low_bounds[win_indices]
    high_vals = high_bounds[win_indices]

    anomaly_types = np.where(res_vals > high_vals, "POWER_SPIKE", "POWER_DROP")
    severities = np.where(np.abs(z_vals) > 4.5, "CRITICAL", "WARNING")

    events_df = pd.DataFrame(
        {
            "bs_id": bs_ids[win_indices],
            "ru_type": ru_list[win_indices],
            "timestamp": event_timestamps.astype(str),
            "horizon_step": step_indices + 1,
            "actual_kwh": np.round(act_vals, 4),
            "predicted_kwh": np.round(pred_vals, 4),
            "residual_kwh": np.round(res_vals, 4),
            "threshold_low_kwh": np.round(low_vals, 4),
            "threshold_high_kwh": np.round(high_vals, 4),
            "z_score": np.round(z_vals, 2),
            "anomaly_type": anomaly_types,
            "severity": severities,
        }
    )

    # Deduplicate overlapping rolling-window timestamps for unique station-hour alerts
    if not events_df.empty:
        events_df = (
            events_df.sort_values(by="z_score", key=np.abs, ascending=False)
            .drop_duplicates(subset=["bs_id", "timestamp"])
            .sort_values(by=["timestamp", "bs_id"])
            .reset_index(drop=True)
        )

    return anomaly_mask, events_df


def main():
    os.makedirs(ANOMALY_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    archive = np.load(RESIDUALS_NPZ, allow_pickle=True)
    thresholds_cfg = load_calibrated_thresholds(THRESHOLDS_JSON)

    meta_df = pd.read_parquet(METADATA_PARQUET)[["bs_id", "ru_type"]].drop_duplicates(subset=["bs_id"])
    station_ru_map = dict(zip(meta_df["bs_id"].astype(str), meta_df["ru_type"].astype(str)))

    all_events = []
    summary_rows = []

    for sp in ["val", "test_seen", "test_unseen"]:
        y_act = archive[f"{sp}_actual"]
        y_prd = archive[f"{sp}_pred"]
        bs_ids = archive[f"{sp}_bs_ids"].astype(str)
        st_times = archive[f"{sp}_start_times"].astype(str)

        mask, ev_df = detect_anomalies(
            y_actual=y_act,
            y_pred=y_prd,
            bs_ids=bs_ids,
            start_times=st_times,
            station_ru_map=station_ru_map,
            thresholds_cfg=thresholds_cfg,
            method="3sigma",
        )
        ev_df.insert(0, "split", sp)
        all_events.append(ev_df)

        n_spikes = int((ev_df["anomaly_type"] == "POWER_SPIKE").sum()) if not ev_df.empty else 0
        n_drops = int((ev_df["anomaly_type"] == "POWER_DROP").sum()) if not ev_df.empty else 0
        n_crit = int((ev_df["severity"] == "CRITICAL").sum()) if not ev_df.empty else 0

        summary_rows.append(
            {
                "split": sp,
                "total_window_steps": int(mask.size),
                "flagged_window_steps": int(mask.sum()),
                "unique_station_hour_alerts": int(len(ev_df)),
                "power_spikes": n_spikes,
                "power_drops": n_drops,
                "critical_alerts": n_crit,
                "flag_rate_pct": round(float(mask.mean() * 100.0), 2),
            }
        )

    combined_events = pd.concat(all_events, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows)

    combined_events.to_csv(EVENTS_CSV, index=False)
    combined_events.to_csv(os.path.join(RESULTS_DIR, "task_9_3_anomaly_events.csv"), index=False)
    summary_df.to_csv(SUMMARY_CSV, index=False)
    summary_df.to_csv(os.path.join(RESULTS_DIR, "task_9_3_detector_summary.csv"), index=False)

    print("=" * 88)
    print("TASK 9.3: RESIDUAL-BASED ANOMALY DETECTOR SUMMARY (3-SIGMA ADAPTIVE)")
    print("=" * 88)
    print(summary_df.to_string(index=False))

    print("\n" + "=" * 88)
    print("TOP 10 MOST SEVERE DETECTED EVENTS (BY |Z-SCORE|)")
    print("=" * 88)
    top10 = combined_events.reindex(
        combined_events["z_score"].abs().sort_values(ascending=False).index
    ).head(10)
    print(
        top10[
            ["split", "bs_id", "ru_type", "timestamp", "actual_kwh", "predicted_kwh", "residual_kwh", "z_score", "anomaly_type", "severity"]
        ].to_string(index=False)
    )
    print(f"\n[SAVED] Anomaly Events Log -> {EVENTS_CSV}")
    print(f"[SAVED] Detector Summary -> {SUMMARY_CSV}")


if __name__ == "__main__":
    main()