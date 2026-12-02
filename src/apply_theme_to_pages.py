import os
import re

PAGES_DIR = "pages"

PAGE_TIPS = {
    "0_Overview_and_EDA.py": (
        "**Overview & EDA Guide:**\n"
        "- Filter stations by **RU Hardware Type** or **Duplex Mode** in the sidebar.\n"
        "- Hover over any Plotly chart to inspect exact kWh values, quartiles, and diurnal peaks."
    ),
    "1_Forecasting_and_Benchmark.py": (
        "**24h Forecast Guide:**\n"
        "- Choose a **Station Group** (`test_unseen` / `test_seen`), **Base Station**, and **Model**.\n"
        "- Toggle the **90% / 95% / 99% Prediction Interval** and download the 24-hour CSV."
    ),
    "2_Anomaly_Detection.py": (
        "**Anomaly Inspector Guide:**\n"
        "- Select a station and switch between **±3σ** and **P01/P99** calibrated thresholds.\n"
        "- Enable **Inject Synthetic Test Anomaly** to preview live spike/drop root-cause diagnostics."
    ),
    "3_Energy_Saving_Simulator.py": (
        "**Energy Simulator Guide:**\n"
        "- Select a station, **3GPP Mode (0–3)**, active hours, and local **Tariff / CO₂ factor**.\n"
        "- Check the top banner for **QoS High-Load Warnings** before applying Deep Sleep."
    ),
    "4_Sleep_Schedule_and_Audit.py": (
        "**Sleep Schedule & Audit Guide:**\n"
        "- Review automated lowest-load sleep windows across all 80 base stations.\n"
        "- Inspect the **EDA Sanity Audit (`CHK-01` to `CHK-06`)** verifying physical consistency."
    ),
    "5_Upload_and_Validate_CSV.py": (
        "**CSV Validation Guide:**\n"
        "- Upload any `.csv` file with `bs_id`, `timestamp`, `energy_kwh`, and `ru_type`.\n"
        "- Download the **72h Sample CSV** template to test schema validation and instant forecasting."
    ),
    "6_Model_Comparison.py": (
        "**Model Comparison Guide:**\n"
        "- Multi-select models in the sidebar to compare **RMSE, MAE, sMAPE, R²** and **CPU Latency**.\n"
        "- Inspect the **Accuracy vs. Latency Pareto chart** and parity scatter plot."
    ),
    "7_Retrain_and_Adapt.py": (
        "**Incremental Retraining Guide:**\n"
        "- Upload new data (≥ 84 rows) or use the built-in **Simulated Drift Week**.\n"
        "- Run **LightGBM Incremental** or **PyTorch Fine-Tune** to compare Before vs. After error."
    ),
    "8_Explainability_SHAP_Attention.py": (
        "**Explainability Guide:**\n"
        "- Pick any forecast horizon step (`t+1` to `t+24`) in the sidebar.\n"
        "- Inspect **Temporal Attention** over past hours and **SHAP / Feature Attribution** drivers."
    ),
}


def find_matching_call_end(text: str, start_idx: int) -> int:
    """Find the exact closing parenthesis index matching the first '(' after start_idx."""
    open_pos = text.find("(", start_idx)
    if open_pos == -1:
        return -1
    depth = 0
    in_quote = None
    i = open_pos
    while i < len(text):
        ch = text[i]
        if in_quote:
            if ch == "\\" and i + 1 < len(text):
                i += 2
                continue
            if ch == in_quote:
                in_quote = None
        else:
            if ch in ("'", '"'):
                in_quote = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return i + 1
        i += 1
    return -1


def clean_previous_broken_patch(content: str) -> str:
    """Remove any prior broken or valid apply_brand_theme injection before re-applying cleanly."""
    content = content.replace("from src.ui_theme import apply_brand_theme\n", "")
    content = re.sub(r'\n?apply_brand_theme\(".*?"\)\n?', "", content, flags=re.DOTALL)
    content = re.sub(r'\n?apply_brand_theme\(""".*?"""\)\n?', "", content, flags=re.DOTALL)
    return content


def patch_page_file(filepath: str, filename: str) -> str:
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    # 1. Clean any broken injection from the previous run
    content = clean_previous_broken_patch(content)

    tip_text = PAGE_TIPS.get(
        filename,
        "**Usage Tip:** Use the sidebar controls to adjust station parameters and refresh charts.",
    )

    import_line = "from src.ui_theme import apply_brand_theme\n"
    call_block = f'\napply_brand_theme("""{tip_text}""")\n'

    # 2. Insert import after top-level imports
    lines = content.splitlines(keepends=True)
    last_import_idx = 0
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("import ") or stripped.startswith("from "):
            last_import_idx = idx
        elif stripped.startswith("st.set_page_config"):
            break

    lines.insert(last_import_idx + 1, import_line)
    updated = "".join(lines)

    # 3. Find exact end of st.set_page_config(...) using balanced parentheses
    cfg_pos = updated.find("st.set_page_config")
    if cfg_pos != -1:
        end_pos = find_matching_call_end(updated, cfg_pos)
        if end_pos != -1:
            updated = updated[:end_pos] + call_block + updated[end_pos:]
        else:
            updated = import_line + call_block + content
    else:
        updated = import_line + call_block + updated

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(updated)

    return "FIXED_AND_PATCHED_OK"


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