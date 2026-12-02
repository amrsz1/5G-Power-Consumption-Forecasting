import ast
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


def strip_all_theme_injections(content: str) -> str:
    """Remove any previous theme import or apply_brand_theme call cleanly."""
    cleaned_lines = []
    for line in content.splitlines(keepends=True):
        if line.strip() == "from src.ui_theme import apply_brand_theme":
            continue
        cleaned_lines.append(line)
    text = "".join(cleaned_lines)
    text = re.sub(r'\n?apply_brand_theme\(""".*?"""\)\n?', "\n", text, flags=re.DOTALL)
    text = re.sub(r'\n?apply_brand_theme\(".*?"\)\n?', "\n", text, flags=re.DOTALL)
    return text


def patch_page_file(filepath: str, filename: str) -> str:
    with open(filepath, "r", encoding="utf-8") as f:
        raw_content = f.read()

    clean_content = strip_all_theme_injections(raw_content)
    tree = ast.parse(clean_content, filename=filename)

    last_import_end_line = 0
    set_page_cfg_end_line = 0

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            last_import_end_line = max(last_import_end_line, getattr(node, "end_lineno", node.lineno))
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            func = node.value.func
            if isinstance(func, ast.Attribute) and func.attr == "set_page_config":
                set_page_cfg_end_line = getattr(node, "end_lineno", node.lineno)

    tip_text = PAGE_TIPS.get(
        filename,
        "**Usage Tip:** Use the sidebar controls to adjust station parameters and refresh charts.",
    )

    lines = clean_content.splitlines(keepends=True)
    import_stmt = "from src.ui_theme import apply_brand_theme\n"
    call_stmt = f'apply_brand_theme("""{tip_text}""")\n'

    # Insert call after st.set_page_config if present, otherwise after imports
    if set_page_cfg_end_line > 0 and set_page_cfg_end_line >= last_import_end_line:
        lines.insert(set_page_cfg_end_line, call_stmt)
        lines.insert(last_import_end_line, import_stmt)
    elif set_page_cfg_end_line > 0:
        # Some imports appear after st.set_page_config; place both after the later one
        target_line = max(last_import_end_line, set_page_cfg_end_line)
        lines.insert(target_line, import_stmt + call_stmt)
    else:
        lines.insert(last_import_end_line, import_stmt + call_stmt)

    final_code = "".join(lines)
    # Verify AST syntax before writing
    ast.parse(final_code, filename=filename)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(final_code)

    return "AST_VERIFIED_OK"


def main():
    for fname in sorted(os.listdir(PAGES_DIR)):
        if fname.endswith(".py"):
            fpath = os.path.join(PAGES_DIR, fname)
            status = patch_page_file(fpath, fname)
            print(f"  {fname:<38} -> {status}")


if __name__ == "__main__":
    main()