import os
import numpy as np
import pandas as pd

SAMPLE_DIR = os.path.join("data", "sample_demo")
SAMPLE_CSV = os.path.join(SAMPLE_DIR, "demo_5g_stations_7days.csv")


def main():
    os.makedirs(SAMPLE_DIR, exist_ok=True)

    configs = [
        ("BS_DEMO_MACRO_H", "Macro_RRU_High", "FDD", 12.5, 4.2),
        ("BS_DEMO_MACRO_L", "Macro_RRU_Low", "FDD", 8.2, 2.7),
        ("BS_DEMO_MMIMO", "Massive_MIMO_AAU", "TDD", 15.8, 5.4),
        ("BS_DEMO_MICRO", "Micro_Cell", "TDD", 4.1, 1.3),
    ]

    timestamps = pd.date_range("2026-08-01 00:00:00", periods=168, freq="h")
    rng = np.random.RandomState(42)
    rows = []

    for bs_id, ru_type, duplex, base_kwh, amp_kwh in configs:
        for ts in timestamps:
            hr = ts.hour
            diurnal = np.sin(2.0 * np.pi * (hr - 6) / 24.0)
            weekend_factor = 0.92 if ts.dayofweek >= 5 else 1.0
            load_val = np.clip((0.48 + 0.30 * diurnal) * weekend_factor + rng.normal(0, 0.025), 0.06, 0.96)
            energy_val = max(0.8, (base_kwh + amp_kwh * diurnal) * weekend_factor + rng.normal(0, 0.20))
            rows.append(
                {
                    "bs_id": bs_id,
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "energy_kwh": round(float(energy_val), 4),
                    "ru_type": ru_type,
                    "duplex_mode": duplex,
                    "load": round(float(load_val), 4),
                }
            )

    df_sample = pd.DataFrame(rows)
    df_sample.to_csv(SAMPLE_CSV, index=False)
    size_kb = os.path.getsize(SAMPLE_CSV) / 1024.0
    print(f"[SAVED] Demo dataset -> {SAMPLE_CSV} ({len(df_sample)} rows, {size_kb:.1f} KB)")


if __name__ == "__main__":
    main()