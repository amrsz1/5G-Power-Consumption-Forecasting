import os
import re

PAGES_DIR = "pages"

PAGE_TIPS = {
    "0_Overview_and_EDA.py": (
        "**Overview & EDA Guide:**\\n"
        "- Filter stations by **RU Hardware Type** or **Duplex Mode** in the sidebar.\\n"
        "- Hover over any Plotly chart to inspect exact kWh values, quartiles, and diurnal peaks."
    ),
    "1_Forecasting_and_Benchmark.py": (
        "**24h Forecast Guide:**\\n"
        "- Choose a **Station Group** (`test_unseen` / `test_seen`), **Base Station**, and **Model**.\\n"
        "- Toggle the **90% / 95% / 99% Prediction Interval** and download the 24-hour CSV."
    ),
    "2_Anomaly_Detection.py": (
        "**Anomaly Inspector Guide:**\\n"
        "- Select a station and switch between **±3σ** and **P01/P99** calibrated thresholds.\\n"
        "- Enable **Inject Synthetic Test Anomaly** to preview live spike/drop root-cause diagnostics."
    ),
    "3_Energy_Saving_Simulator.py": (
        "**Energy Simulator Guide:**\\n"
        "- Select a station, **3GPP Mode (0–3)**, active hours, and local **Tariff / CO₂ factor**.\\n"
        "- Check the top banner for **QoS High-Load Warnings** before applying Deep Sleep."
    ),
    "4_Sleep_Schedule_and_Audit.py": (
        "**Sleep Schedule & Audit Guide:**\\n"
        "- Review automated lowest-load sleep windows across all 80 base stations.\\n"
        "- Inspect the **EDA Sanity Audit (`CHK-01` to `CHK-06`)** verifying physical consistency."
    ),
    "5_Upload_and_Validate_CSV.py": (
        "**CSV Validation Guide:**\\n"
        "- Upload any `.csv` file with `bs_id`, `timestamp`, `energy_kwh`, and `ru_type`.\\n"
        "- Download the **72h Sample CSV** template to test schema validation and instant forecasting."
    ),
    "6_Model_Comparison.py": (
        "**Model Comparison Guide:**\\n"
        "- Multi-select models in the sidebar to compare **RMSE, MAE, sMAPE, R²** and **CPU Latency**.\\n"
        "- Inspect the **Accuracy vs. Latency Pareto chart** and parity scatter plot."
    ),
    "7_Retrain_and_Adapt.py": (
        "**Incremental Retraining Guide:**\\n"
        "- Upload new data (≥ 84 rows) or use the built-in **Simulated Drift Week**.\\n"
        "- Run **LightGBM Incremental** or **PyTorch Fine-Tune** to compare Before vs. After error."
    ),
    "8_Explainability_SHAP_Attention.py": (
        "**Explainability Guide:**\\n"
        "- Pick any forecast horizon step (`t+1` to `t+24`) in the sidebar.\\n"
        "- Inspect **Temporal Attention** over past hours and **SHAP / Feature Attribution** drivers."
    ),
}


def patch_page_file(filepath: str, filename: str) -> str:
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    if "apply_brand_theme" in content:
        return "ALREADY_PATCHED"

    tip_text = PAGE_TIPS.get(
        filename,
        "**Usage Tip:** Use the sidebar controls to adjust station parameters and refresh charts.",
    )

    import_line = "from src.ui_theme import apply_brand_theme\n"
    call_block = f'\napply_brand_theme("{tip_text}")\n'

    # Insert import after the last top-level import statement
    lines = content.splitlines(keepends=True)
    last_import_idx = 0
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("import ") or stripped.startswith("from "):
            last_import_idx = idx
        elif stripped.startswith("st.set_page_config"):
            break

    lines.insert(last_import_idx + 1, import_line)
    updated_content = "".join(lines)

    # Insert apply_brand_theme(...) immediately after st.set_page_config(...)
    pattern = re.compile(r"(st\.set_page_config\([^\)]*\))", re.DOTALL)
    if pattern.search(updated_content):
        updated_content = pattern.sub(r"\1" + call_block, updated_content, count=1)
    else:
        updated_content = import_line + call_block + updated_content

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(updated_content)

    return "PATCHED_OK"


def main():
    if not os.path.isdir(PAGES_DIR):
        print(f"[ERROR] Directory '{PAGES_DIR}' not found.")
        return

    for fname in sorted(os.listdir(PAGES_DIR)):
        if fname.endswith(".py"):
            fpath = os.path.join(PAGES_DIR, fname)
            status = patch_page_file(fpath, fname)
            print(f"  {fname:<38} -> {status}")


if __name__ == "__main__":
    main()