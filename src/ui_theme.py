import base64
import html
import json
import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

_PATCHED = False

print(f"[theme] loaded from: {__file__}")

VIBRANT_PALETTE = [
    "#0d9488",
    "#0284c7",
    "#f97316",
    "#8b5cf6",
    "#ef4444",
    "#10b981",
    "#f59e0b",
    "#ec4899",
]

CURRENCY_OPTIONS = [
    "EGP",
    "USD",
    "EUR",
    "SAR",
    "AED",
    "GBP",
]

CURRENCY_SVGS = {
    "EGP": '<svg width="22" height="15" viewBox="0 0 30 20" style="border-radius:2px;box-shadow:0 0 0 1px rgba(15,23,42,.22);flex-shrink:0;"><rect width="30" height="6.67" y="0" fill="#ce1126"/><rect width="30" height="6.67" y="6.67" fill="#ffffff"/><rect width="30" height="6.67" y="13.33" fill="#000000"/><polygon points="15,7.4 13.3,12.4 16.7,12.4" fill="#c09300"/></svg>',
    "USD": '<svg width="22" height="15" viewBox="0 0 30 20" style="border-radius:2px;box-shadow:0 0 0 1px rgba(15,23,42,.22);flex-shrink:0;"><rect width="30" height="20" fill="#b22234"/><rect width="30" height="2.8" y="2.8" fill="#ffffff"/><rect width="30" height="2.8" y="8.5" fill="#ffffff"/><rect width="30" height="2.8" y="14.2" fill="#ffffff"/><rect width="13" height="11" fill="#3c3b6e"/></svg>',
    "EUR": '<svg width="22" height="15" viewBox="0 0 30 20" style="border-radius:2px;box-shadow:0 0 0 1px rgba(15,23,42,.22);flex-shrink:0;"><rect width="30" height="20" fill="#003399"/><circle cx="15" cy="10" r="5.5" fill="none" stroke="#ffcc00" stroke-width="1.8" stroke-dasharray="1.5 1.8"/></svg>',
    "SAR": '<svg width="22" height="15" viewBox="0 0 30 20" style="border-radius:2px;box-shadow:0 0 0 1px rgba(15,23,42,.22);flex-shrink:0;"><rect width="30" height="20" fill="#006c35"/><rect x="7" y="7.5" width="16" height="2.5" rx="1" fill="#ffffff"/><line x1="8" y1="13" x2="22" y2="13" stroke="#ffffff" stroke-width="1.6"/></svg>',
    "AED": '<svg width="22" height="15" viewBox="0 0 30 20" style="border-radius:2px;box-shadow:0 0 0 1px rgba(15,23,42,.22);flex-shrink:0;"><rect width="30" height="6.67" y="0" fill="#00732f"/><rect width="30" height="6.67" y="6.67" fill="#ffffff"/><rect width="30" height="6.67" y="13.33" fill="#000000"/><rect width="7.5" height="20" x="0" y="0" fill="#ff0000"/></svg>',
    "GBP": '<svg width="22" height="15" viewBox="0 0 30 20" style="border-radius:2px;box-shadow:0 0 0 1px rgba(15,23,42,.22);flex-shrink:0;"><rect width="30" height="20" fill="#012169"/><path d="M0,0 L30,20 M30,0 L0,20" stroke="#ffffff" stroke-width="3.2"/><path d="M15,0 V20 M0,10 H30" stroke="#ffffff" stroke-width="5"/><path d="M15,0 V20 M0,10 H30" stroke="#c8102e" stroke-width="3"/></svg>',
}

CURRENCY_DATA_URIS = {
    code: "data:image/svg+xml;utf8," + svg.replace("#", "%23").replace('"', "'")
    for code, svg in CURRENCY_SVGS.items()
}


def extract_currency_code(selection: str) -> str:
    if not selection:
        return "EGP"
    for token in str(selection).split():
        clean = token.strip()
        if len(clean) == 3 and clean.isalpha() and clean.isupper():
            return clean
    return "EGP"


def _to_py(val: Any) -> Any:
    if isinstance(val, (pd.Timestamp, np.datetime64)):
        return str(val)[:19]
    if isinstance(val, pd.DatetimeIndex):
        return [str(v)[:19] for v in val]
    if isinstance(val, pd.Series):
        return _to_py(val.tolist())
    if isinstance(val, np.ndarray):
        if np.issubdtype(val.dtype, np.datetime64):
            return [str(v)[:19] for v in val]
        return [_to_py(v) for v in val.tolist()]
    if isinstance(val, (np.generic,)):
        return val.item()
    if isinstance(val, (list, tuple)):
        return [_to_py(v) for v in val]
    if isinstance(val, dict):
        return {k: _to_py(v) for k, v in val.items()}
    return val


def _build_logo_data_uri() -> str:
    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="240" height="58" viewBox="0 0 240 58"><defs><linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%"><stop offset="0%" stop-color="#071925"/><stop offset="55%" stop-color="#065f63"/><stop offset="100%" stop-color="#0284c7"/></linearGradient><linearGradient id="boltGrad" x1="0%" y1="0%" x2="0%" y2="100%"><stop offset="0%" stop-color="#fde047"/><stop offset="100%" stop-color="#f59e0b"/></linearGradient></defs><rect x="2" y="4" width="50" height="50" rx="13" fill="url(#bgGrad)"/><path d="M16 33 A13 13 0 0 1 38 33" fill="none" stroke="#67e8f9" stroke-width="2.4" stroke-linecap="round"/><path d="M11 28 A19 19 0 0 1 43 28" fill="none" stroke="#a5f3fc" stroke-width="2" stroke-linecap="round" opacity="0.8"/><line x1="27" y1="31" x2="27" y2="45" stroke="#ffffff" stroke-width="2.8" stroke-linecap="round"/><line x1="21" y1="45" x2="33" y2="45" stroke="#ffffff" stroke-width="2.8" stroke-linecap="round"/><circle cx="27" cy="30" r="3.2" fill="#facc15"/><polygon points="29,12 22,23 27,23 24,32 33,21 28,21" fill="url(#boltGrad)"/><text x="62" y="27" font-family="Segoe UI, Inter, Arial, sans-serif" font-size="16" font-weight="800" fill="#0f172a">Green-RAN 5G</text><text x="62" y="44" font-family="Segoe UI, Inter, Arial, sans-serif" font-size="11.5" font-weight="600" fill="#0284c7">AI Power Forecasting</text></svg>'
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


def _detect_page_theme(title: str) -> Dict[str, str]:
    t = (title or "").lower()
    if "eda" in t or "overview" in t or "dataset" in t:
        return {
            "icon": '<svg viewBox="0 0 64 64" class="hero-anim-svg"><rect x="8" y="8" width="48" height="48" rx="12" fill="rgba(255,255,255,0.14)" stroke="rgba(255,255,255,0.35)" stroke-width="1.5"/><rect class="anim-bar-1" x="17" y="28" width="7" height="20" rx="2" fill="#6ee7b7"/><rect class="anim-bar-2" x="28.5" y="20" width="7" height="28" rx="2" fill="#fde047"/><rect class="anim-bar-3" x="40" y="15" width="7" height="33" rx="2" fill="#7dd3fc"/><path class="anim-pulse-line" d="M15 26 L26 21 L35 24 L48 14" fill="none" stroke="#ffffff" stroke-width="2.4" stroke-linecap="round"/></svg>',
            "bg": '<svg viewBox="0 0 800 180" preserveAspectRatio="none" class="hero-bg-svg"><g opacity="0.16" stroke="#ffffff" fill="none"><rect class="bg-float-1" x="520" y="55" width="22" height="95" rx="4" fill="rgba(255,255,255,0.18)"/><rect class="bg-float-2" x="556" y="35" width="22" height="115" rx="4" fill="rgba(255,255,255,0.22)"/><rect class="bg-float-3" x="592" y="70" width="22" height="80" rx="4" fill="rgba(255,255,255,0.15)"/><rect class="bg-float-1" x="628" y="25" width="22" height="125" rx="4" fill="rgba(255,255,255,0.24)"/><rect class="bg-float-2" x="664" y="48" width="22" height="102" rx="4" fill="rgba(255,255,255,0.18)"/><path class="bg-wave-move" d="M460 120 Q530 40 600 85 T760 30" stroke-width="3"/></g></svg>',
        }
    if "anomaly" in t or "root-cause" in t:
        return {
            "icon": '<svg viewBox="0 0 64 64" class="hero-anim-svg"><rect x="8" y="8" width="48" height="48" rx="12" fill="rgba(255,255,255,0.14)" stroke="rgba(255,255,255,0.35)" stroke-width="1.5"/><circle class="anim-radar-ring" cx="32" cy="34" r="14" fill="none" stroke="#fda4af" stroke-width="2"/><path d="M32 16 L47 43 L17 43 Z" fill="rgba(251,113,133,0.35)" stroke="#fde047" stroke-width="2.4" stroke-linejoin="round"/><line x1="32" y1="25" x2="32" y2="33" stroke="#ffffff" stroke-width="2.8" stroke-linecap="round"/><circle cx="32" cy="38" r="1.8" fill="#ffffff"/></svg>',
            "bg": '<svg viewBox="0 0 800 180" preserveAspectRatio="none" class="hero-bg-svg"><g opacity="0.18" fill="none" stroke="#ffffff"><circle class="bg-radar-1" cx="650" cy="90" r="35" stroke-width="2"/><circle class="bg-radar-2" cx="650" cy="90" r="65" stroke-width="1.5"/><circle class="bg-radar-3" cx="650" cy="90" r="95" stroke-width="1"/><polyline class="bg-wave-move" points="430,95 490,95 510,55 530,135 550,35 570,120 590,95 780,95" stroke-width="2.8"/></g></svg>',
        }
    if "simulator" in t or "energy saving" in t:
        return {
            "icon": '<svg viewBox="0 0 64 64" class="hero-anim-svg"><rect x="8" y="8" width="48" height="48" rx="12" fill="rgba(255,255,255,0.14)" stroke="rgba(255,255,255,0.35)" stroke-width="1.5"/><rect x="21" y="18" width="22" height="32" rx="4" fill="none" stroke="#ffffff" stroke-width="2.4"/><rect x="28" y="14" width="8" height="4" rx="1.5" fill="#ffffff"/><rect class="anim-charge" x="24" y="25" width="16" height="22" rx="2" fill="#4ade80"/><polygon points="33,22 27,32 32,32 29,41 37,30 32,30" fill="#fde047"/></svg>',
            "bg": '<svg viewBox="0 0 800 180" preserveAspectRatio="none" class="hero-bg-svg"><g opacity="0.17" fill="none" stroke="#ffffff"><path class="bg-wave-move" d="M440 130 C510 130, 540 40, 620 40 C700 40, 720 120, 790 120" stroke-width="3"/><path class="bg-wave-move-slow" d="M440 145 C520 145, 550 65, 630 65 C710 65, 730 135, 790 135" stroke-width="2" stroke-dasharray="8 6"/><circle class="bg-float-1" cx="620" cy="40" r="7" fill="#6ee7b7"/></g></svg>',
        }
    if "sleep" in t or "audit" in t:
        return {
            "icon": '<svg viewBox="0 0 64 64" class="hero-anim-svg"><rect x="8" y="8" width="48" height="48" rx="12" fill="rgba(255,255,255,0.14)" stroke="rgba(255,255,255,0.35)" stroke-width="1.5"/><path class="anim-moon" d="M36 17 A15 15 0 1 0 47 41 A12 12 0 1 1 36 17 Z" fill="#fde047"/><circle class="anim-star" cx="44" cy="21" r="2.2" fill="#ffffff"/><circle class="anim-star-delay" cx="48" cy="29" r="1.6" fill="#a5f3fc"/></svg>',
            "bg": '<svg viewBox="0 0 800 180" preserveAspectRatio="none" class="hero-bg-svg"><g opacity="0.17" fill="none" stroke="#ffffff"><path class="bg-wave-move" d="M440 50 Q510 50 540 130 Q580 155 630 130 Q665 50 780 50" stroke-width="3"/><rect x="535" y="20" width="100" height="140" rx="8" fill="rgba(255,255,255,0.12)" stroke-dasharray="5 5"/></g></svg>',
        }
    if "upload" in t or "validate" in t or "csv" in t:
        return {
            "icon": '<svg viewBox="0 0 64 64" class="hero-anim-svg"><rect x="8" y="8" width="48" height="48" rx="12" fill="rgba(255,255,255,0.14)" stroke="rgba(255,255,255,0.35)" stroke-width="1.5"/><path d="M20 42 H44" stroke="#ffffff" stroke-width="2.8" stroke-linecap="round"/><g class="anim-upload-arrow"><line x1="32" y1="36" x2="32" y2="18" stroke="#fde047" stroke-width="3" stroke-linecap="round"/><polyline points="24,25 32,17 40,25" fill="none" stroke="#fde047" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/></g></svg>',
            "bg": '<svg viewBox="0 0 800 180" preserveAspectRatio="none" class="hero-bg-svg"><g opacity="0.16" stroke="#ffffff" fill="none"><rect x="510" y="30" width="230" height="24" rx="5" fill="rgba(255,255,255,0.15)"/><rect class="bg-float-1" x="510" y="64" width="230" height="24" rx="5"/><rect class="bg-float-2" x="510" y="98" width="230" height="24" rx="5"/><rect class="bg-float-3" x="510" y="132" width="230" height="24" rx="5"/></g></svg>',
        }
    if "comparison" in t or "multi-model" in t:
        return {
            "icon": '<svg viewBox="0 0 64 64" class="hero-anim-svg"><rect x="8" y="8" width="48" height="48" rx="12" fill="rgba(255,255,255,0.14)" stroke="rgba(255,255,255,0.35)" stroke-width="1.5"/><line x1="32" y1="16" x2="32" y2="48" stroke="#ffffff" stroke-width="2.6" stroke-linecap="round"/><line x1="22" y1="48" x2="42" y2="48" stroke="#ffffff" stroke-width="2.6" stroke-linecap="round"/><g class="anim-scale-beam"><line x1="16" y1="24" x2="48" y2="24" stroke="#fde047" stroke-width="2.6" stroke-linecap="round"/><circle cx="18" cy="31" r="4.5" fill="#6ee7b7"/><circle cx="46" cy="31" r="4.5" fill="#7dd3fc"/></g></svg>',
            "bg": '<svg viewBox="0 0 800 180" preserveAspectRatio="none" class="hero-bg-svg"><g opacity="0.17" stroke="#ffffff" fill="none"><line x1="480" y1="145" x2="750" y2="35" stroke-width="2.5" stroke-dasharray="6 6"/><circle class="bg-float-1" cx="530" cy="122" r="8" fill="#fde047"/><circle class="bg-float-2" cx="610" cy="90" r="10" fill="#6ee7b7"/><circle class="bg-float-3" cx="695" cy="56" r="9" fill="#7dd3fc"/></g></svg>',
        }
    if "retrain" in t or "adaptation" in t:
        return {
            "icon": '<svg viewBox="0 0 64 64" class="hero-anim-svg"><rect x="8" y="8" width="48" height="48" rx="12" fill="rgba(255,255,255,0.14)" stroke="rgba(255,255,255,0.35)" stroke-width="1.5"/><g class="anim-spin-slow"><path d="M32 17 A15 15 0 1 1 19 39" fill="none" stroke="#fde047" stroke-width="2.8" stroke-linecap="round"/><polyline points="27,13 33,17 28,22" fill="none" stroke="#fde047" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/></g><circle cx="32" cy="32" r="4" fill="#6ee7b7"/></svg>',
            "bg": '<svg viewBox="0 0 800 180" preserveAspectRatio="none" class="hero-bg-svg"><g opacity="0.17" stroke="#ffffff" fill="none"><circle class="bg-radar-1" cx="640" cy="90" r="42" stroke-width="2.5" stroke-dasharray="14 8"/><circle class="bg-radar-2" cx="640" cy="90" r="74" stroke-width="2" stroke-dasharray="10 10"/></g></svg>',
        }
    if "explainability" in t or "shap" in t or "attention" in t:
        return {
            "icon": '<svg viewBox="0 0 64 64" class="hero-anim-svg"><rect x="8" y="8" width="48" height="48" rx="12" fill="rgba(255,255,255,0.14)" stroke="rgba(255,255,255,0.35)" stroke-width="1.5"/><line x1="20" y1="22" x2="32" y2="32" stroke="#a5f3fc" stroke-width="2"/><line x1="20" y1="42" x2="32" y2="32" stroke="#a5f3fc" stroke-width="2"/><line x1="32" y1="32" x2="45" y2="22" stroke="#fde047" stroke-width="2.2"/><line x1="32" y1="32" x2="45" y2="42" stroke="#fde047" stroke-width="2.2"/><circle class="anim-node" cx="20" cy="22" r="4" fill="#6ee7b7"/><circle class="anim-node-delay" cx="20" cy="42" r="4" fill="#6ee7b7"/><circle class="anim-node" cx="32" cy="32" r="5.5" fill="#fde047"/><circle class="anim-node-delay" cx="45" cy="22" r="4" fill="#ffffff"/><circle class="anim-node" cx="45" cy="42" r="4" fill="#ffffff"/></svg>',
            "bg": '<svg viewBox="0 0 800 180" preserveAspectRatio="none" class="hero-bg-svg"><g opacity="0.18" stroke="#ffffff" fill="none"><line x1="490" y1="45" x2="610" y2="90" stroke-width="2"/><line x1="490" y1="135" x2="610" y2="90" stroke-width="2"/><line x1="610" y1="90" x2="740" y2="50" stroke-width="2.5"/><line x1="610" y1="90" x2="740" y2="130" stroke-width="2.5"/><circle class="bg-float-1" cx="490" cy="45" r="7" fill="#6ee7b7"/><circle class="bg-float-2" cx="490" cy="135" r="7" fill="#6ee7b7"/><circle class="bg-float-3" cx="610" cy="90" r="10" fill="#fde047"/><circle class="bg-float-1" cx="740" cy="50" r="8" fill="#ffffff"/><circle class="bg-float-2" cx="740" cy="130" r="8" fill="#ffffff"/></g></svg>',
        }
    return {
        "icon": '<svg viewBox="0 0 64 64" class="hero-anim-svg"><rect x="8" y="8" width="48" height="48" rx="12" fill="rgba(255,255,255,0.14)" stroke="rgba(255,255,255,0.35)" stroke-width="1.5"/><path class="anim-wave-inner" d="M21 36 A13 13 0 0 1 43 36" fill="none" stroke="#67e8f9" stroke-width="2.6" stroke-linecap="round"/><path class="anim-wave-outer" d="M15 30 A20 20 0 0 1 49 30" fill="none" stroke="#a5f3fc" stroke-width="2.2" stroke-linecap="round"/><line x1="32" y1="34" x2="32" y2="49" stroke="#ffffff" stroke-width="3" stroke-linecap="round"/><line x1="25" y1="49" x2="39" y2="49" stroke="#ffffff" stroke-width="3" stroke-linecap="round"/><circle cx="32" cy="33" r="3.4" fill="#facc15"/><polygon class="anim-bolt" points="34,13 26,25 32,25 29,35 39,23 33,23" fill="#fde047"/></svg>',
        "bg": '<svg viewBox="0 0 800 180" preserveAspectRatio="none" class="hero-bg-svg"><g opacity="0.18" fill="none" stroke="#ffffff"><circle class="bg-radar-1" cx="670" cy="90" r="38" stroke-width="2"/><circle class="bg-radar-2" cx="670" cy="90" r="72" stroke-width="1.6"/><circle class="bg-radar-3" cx="670" cy="90" r="108" stroke-width="1.2"/><path class="bg-wave-move" d="M430 125 Q510 55 590 95 T770 45" stroke-width="3"/><circle class="bg-float-1" cx="670" cy="90" r="6" fill="#fde047"/></g></svg>',
    }


def render_hero_banner(title: str, subtitle: str = "") -> None:
    clean_title = re.sub(r"^[^\w\s]+\s*", "", title or "").strip()
    theme = _detect_page_theme(clean_title)
    sub_html = f'<div class="green-hero-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    banner_html = f'<div class="green-hero-banner">{theme["bg"]}<div class="green-hero-content"><div class="green-hero-icon-wrap">{theme["icon"]}</div><div class="green-hero-text"><div class="green-hero-title">{html.escape(clean_title)}</div>{sub_html}</div></div></div>'
    st.markdown(banner_html, unsafe_allow_html=True)


def render_section_header(title: str, kind: str = "chart") -> None:
    clean_title = re.sub(r"^[^\w\s]+\s*", "", title or "").strip()
    if kind == "table":
        svg = '<svg viewBox="0 0 28 28" class="sec-anim-icon"><rect x="3" y="4" width="22" height="20" rx="4" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.8"/><line x1="3" y1="10" x2="25" y2="10" stroke="#0284c7" stroke-width="1.8"/><line class="sec-scan" x1="7" y1="15" x2="21" y2="15" stroke="#0d9488" stroke-width="2" stroke-linecap="round"/><line class="sec-scan-delay" x1="7" y1="19.5" x2="17" y2="19.5" stroke="#0284c7" stroke-width="2" stroke-linecap="round"/></svg>'
    elif kind == "registry":
        svg = '<svg viewBox="0 0 28 28" class="sec-anim-icon"><rect x="4" y="6" width="20" height="16" rx="4" fill="#ccfbf1" stroke="#0d9488" stroke-width="1.8"/><polyline class="sec-pulse" points="8,14 12,17 20,10" fill="none" stroke="#0f766e" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    else:
        svg = '<svg viewBox="0 0 28 28" class="sec-anim-icon"><rect x="3" y="4" width="22" height="20" rx="4" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.8"/><polyline class="sec-pulse" points="6,18 11,13 15,16 22,9" fill="none" stroke="#0d9488" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    st.markdown(
        f'<div class="sec-header-row"><span class="sec-icon-box">{svg}</span><h3 class="sec-header-text">{html.escape(clean_title)}</h3></div>',
        unsafe_allow_html=True,
    )


def render_styled_table(
    df: pd.DataFrame,
    center_all: bool = True,
    badge_cols: Optional[List[str]] = None,
    highlight_positive_cols: Optional[List[str]] = None,
) -> None:
    if df is None or df.empty:
        st.info("No records available to display.")
        return

    clean_df = df.dropna(how="all").copy()
    clean_df = clean_df.loc[:, ~clean_df.columns.astype(str).str.startswith("Unnamed")]
    badge_set = set(badge_cols or ["Sleep_Window_Active", "Status", "Severity", "Verdict", "Pass"])
    pos_set = set(highlight_positive_cols or ["Saved_kWh", "Saved_Cost_EGP", "Saved_CO2_kg"])

    align_cls = "tbl-center" if center_all else ""
    headers_html = "".join(f'<th class="{align_cls}">{html.escape(str(col))}</th>' for col in clean_df.columns)

    rows_html: List[str] = []
    for _, row in clean_df.iterrows():
        cells: List[str] = []
        for col in clean_df.columns:
            val = row[col]
            if pd.isna(val):
                cell_str = "—"
            elif isinstance(val, (float, np.floating)):
                cell_str = f"{val:.4f}".rstrip("0").rstrip(".") if val != 0 else "0"
            else:
                cell_str = str(val)

            esc_val = html.escape(cell_str)
            if col in badge_set:
                upper = cell_str.strip().upper()
                if upper in {"YES", "PASS", "PASSED", "OK", "NORMAL", "ACTIVE"}:
                    inner = f'<span class="tbl-pill tbl-pill-yes">{esc_val}</span>'
                elif upper in {"NO", "OFF", "INACTIVE"}:
                    inner = f'<span class="tbl-pill tbl-pill-no">{esc_val}</span>'
                else:
                    inner = f'<span class="tbl-pill tbl-pill-warn">{esc_val}</span>'
            elif col in pos_set:
                try:
                    num_v = float(val)
                    inner = f'<span class="tbl-pos-val">+{esc_val}</span>' if num_v > 0 else f'<span class="tbl-zero-val">{esc_val}</span>'
                except Exception:
                    inner = esc_val
            else:
                inner = esc_val

            cells.append(f'<td class="{align_cls}">{inner}</td>')
        rows_html.append(f"<tr>{''.join(cells)}</tr>")

    table_html = f'<div class="custom-tbl-wrap"><table class="custom-pro-tbl"><thead><tr>{headers_html}</tr></thead><tbody>{"".join(rows_html)}</tbody></table></div>'
    st.markdown(table_html, unsafe_allow_html=True)


def _enhance_plotly_figure(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        colorway=VIBRANT_PALETTE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.78)",
        font=dict(family="Segoe UI, Inter, sans-serif", color="#0f172a", size=12.5),
        margin=dict(t=95, b=88, l=68, r=36),
        hoverlabel=dict(
            bgcolor="#0f172a",
            font_size=12.5,
            font_family="Segoe UI, Inter, sans-serif",
            font_color="#ffffff",
            bordercolor="#38bdf8",
        ),
    )

    if fig.layout.title and fig.layout.title.text:
        fig.update_layout(
            title=dict(
                text=fig.layout.title.text,
                y=0.96,
                x=0.01,
                xanchor="left",
                yanchor="top",
                font=dict(size=15.5, color="#0f172a"),
            )
        )

    if fig.layout.legend and fig.layout.legend.orientation == "h":
        fig.update_layout(
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.03,
                xanchor="right",
                x=1.0,
                bgcolor="rgba(255,255,255,0.85)",
            )
        )

    fig.update_xaxes(
        automargin=True,
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikecolor="#0284c7",
        spikethickness=1.2,
        spikedash="dot",
    )
    fig.update_yaxes(automargin=True)
    return fig


def _render_animated_plotly(fig: go.Figure, key: Optional[str] = None) -> None:
    fig = _enhance_plotly_figure(fig)

    clean_traces: List[Dict[str, Any]] = []
    bar_palette = ["#94a3b8", "#0284c7", "#f97316", "#8b5cf6", "#0d9488", "#10b981"]
    for idx, tr in enumerate(fig.data):
        d = _to_py(tr.to_plotly_json())
        if hasattr(tr, "x") and tr.x is not None:
            d["x"] = _to_py(tr.x)
        if hasattr(tr, "y") and tr.y is not None:
            d["y"] = _to_py(tr.y)
        if hasattr(tr, "z") and tr.z is not None:
            d["z"] = _to_py(tr.z)
        if hasattr(tr, "text") and tr.text is not None:
            d["text"] = _to_py(tr.text)

        col = VIBRANT_PALETTE[idx % len(VIBRANT_PALETTE)]
        ttype = d.get("type", "scatter")

        if ttype in {"box", "violin"}:
            m = d.setdefault("marker", {})
            l = d.setdefault("line", {})
            m["color"] = col
            l["color"] = col
            l.setdefault("width", 2)
            d["fillcolor"] = col + "44"

        elif ttype == "bar":
            m = d.setdefault("marker", {})
            m.pop("coloraxis", None)
            m.pop("colorscale", None)
            if len(fig.data) == 1 and isinstance(d.get("x"), list):
                n_bars = len(d["x"])
                m["color"] = [bar_palette[i % len(bar_palette)] for i in range(n_bars)]
            else:
                m["color"] = bar_palette[idx % len(bar_palette)]
            m["line"] = dict(color="#ffffff", width=1.5)

        elif ttype in {"scatter", "scattergl", "scatter3d"}:
            l = d.setdefault("line", {})
            m = d.setdefault("marker", {})
            l["color"] = col
            m["color"] = col
            if d.get("fill") and d.get("fill") != "none":
                d["fillcolor"] = col + "33"

        clean_traces.append(d)

    clean_layout = _to_py(fig.layout.to_plotly_json())
    clean_layout["colorway"] = VIBRANT_PALETTE
    clean_layout.pop("template", None)
    clean_layout.pop("coloraxis", None)

    trace_types = {t.get("type", "scatter") for t in clean_traces}

    has_3d = bool({"scatter3d", "surface", "mesh3d"} & trace_types)
    has_line = any(
        t.get("type", "scatter") in {"scatter", "scattergl"}
        and "lines" in str(t.get("mode", "lines"))
        and isinstance(t.get("x"), list)
        and len(t.get("x", [])) >= 3
        for t in clean_traces
    )
    has_bar = "bar" in trace_types
    has_box = bool({"box", "violin"} & trace_types)
    has_scatter_only = any(
        t.get("type", "scatter") in {"scatter", "scattergl"}
        and str(t.get("mode", "")) == "markers"
        and isinstance(t.get("x"), list)
        and len(t.get("x", [])) >= 15
        for t in clean_traces
    )

    chart_mode = "static"
    if has_3d:
        chart_mode = "perspective_seq"
    elif has_bar and len(clean_traces) <= 8:
        chart_mode = "bar_seq"
    elif has_line and len(clean_traces) <= 8:
        chart_mode = "wave_seq"
    elif has_box and len(clean_traces) <= 8:
        chart_mode = "box_seq"
    elif has_scatter_only and len(clean_traces) <= 8:
        chart_mode = "scatter_seq"

    div_id = f"plt_{abs(hash(str(key) + str(len(clean_traces)) + str(clean_layout.get('title', '')))) % 10**9}"
    payload_json = json.dumps({"data": clean_traces, "layout": clean_layout}, default=str)

    html_code = """<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8"/>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    html, body {
      margin: 0;
      padding: 0;
      background: transparent;
      font-family: "Segoe UI", Inter, sans-serif;
      overflow: visible;
    }
    #__DIV_ID__ {
      width: 100%;
      height: 465px;
    }
    .modebar-btn {
      position: relative !important;
      transition: transform 0.2s ease !important;
    }
    .modebar-btn:hover {
      transform: scale(1.25) !important;
    }
    .modebar-btn:hover::after {
      content: attr(data-title);
      position: absolute;
      top: 130%;
      right: 0;
      background: #0f172a;
      color: #ffffff;
      font-size: 11px;
      font-weight: 600;
      padding: 4px 8px;
      border-radius: 6px;
      white-space: nowrap;
      z-index: 99999;
      pointer-events: none;
      box-shadow: 0 4px 12px rgba(0,0,0,0.2);
    }
  </style>
</head>
<body>
  <div id="__DIV_ID__"></div>
  <script>
    (function() {
      const rawFig = __PAYLOAD__;
      const mode = "__MODE__";
      const gd = document.getElementById("__DIV_ID__");
      const fullData = JSON.parse(JSON.stringify(rawFig.data || []));
      const layout = Object.assign({}, rawFig.layout || {}, {
        autosize: true,
        height: 460,
        colorway: ["#0d9488", "#0284c7", "#f97316", "#8b5cf6", "#ef4444", "#10b981", "#f59e0b", "#ec4899"]
      });
      const config = {
        responsive: true,
        displaylogo: false,
        modeBarButtonsToRemove: ["lasso2d", "select2d"]
      };

      let isHovered = false;
      let cycleTimer = null;

      function getMeanValue(arr) {
        const nums = (arr || []).map(Number).filter(v => !isNaN(v));
        if (!nums.length) return 0;
        return nums.reduce((a, b) => a + b, 0) / nums.length;
      }

      function attachInteractions() {
        gd.on("plotly_hover", function(evt) {
          isHovered = true;
          if (!evt || !evt.points || !evt.points.length) return;
          const pt = evt.points[0];
          const xVal = String(pt.x);
          const ticks = gd.querySelectorAll(".xtick text");
          ticks.forEach(t => {
            if (t.textContent.trim() === xVal.trim()) {
              t.style.transition = "all 0.2s ease";
              t.style.fill = "#0284c7";
              t.style.fontWeight = "800";
              t.style.fontSize = "14.5px";
            } else {
              t.style.fill = "#64748b";
              t.style.fontWeight = "400";
              t.style.fontSize = "11.5px";
            }
          });
        });
        gd.on("plotly_unhover", function() {
          isHovered = false;
          const ticks = gd.querySelectorAll(".xtick text");
          ticks.forEach(t => {
            t.style.fill = "";
            t.style.fontWeight = "";
            t.style.fontSize = "";
          });
        });
      }

      function scheduleNextLoop(fn, delayMs) {
        clearTimeout(cycleTimer);
        cycleTimer = setTimeout(() => {
          if (isHovered) {
            scheduleNextLoop(fn, 1500);
          } else {
            fn();
          }
        }, delayMs);
      }

      if (mode === "wave_seq") {
        const palette = ["#0d9488", "#0284c7", "#f97316", "#8b5cf6", "#ef4444", "#10b981"];
        const initData = fullData.map((tr, i) => {
          const c = Object.assign({}, tr);
          const xs = tr.x || [];
          c.x = [];
          c.y = [];
          c.fill = "none";
          const isLong = xs.length > 80;
          c.mode = isLong ? "lines" : "lines+markers";
          const baseColor = (tr.line && tr.line.color) || (tr.marker && tr.marker.color) || palette[i % palette.length];
          c.line = Object.assign({}, tr.line || {}, { color: baseColor, width: isLong ? 2.2 : 2.8 });
          if (!isLong) {
            c.marker = Object.assign({}, tr.marker || {}, {
              size: 7.5,
              color: baseColor,
              line: { color: "#ffffff", width: 1.5 }
            });
          }
          return c;
        });
        const leadDot = {
          x: [],
          y: [],
          mode: "markers",
          showlegend: false,
          hoverinfo: "skip",
          marker: {
            size: 13,
            color: "#0d9488",
            line: { color: "#ffffff", width: 2.5 }
          }
        };

        Plotly.newPlot(gd, initData.concat([leadDot]), layout, config).then(() => {
          attachInteractions();
          const leadIdx = fullData.length;

          function runWaveCycle() {
            fullData.forEach((_, idx) => {
              Plotly.restyle(gd, { x: [[]], y: [[]], fill: "none" }, [idx]);
            });
            Plotly.restyle(gd, { x: [[]], y: [[]] }, [leadIdx]);

            let wIdx = 0;
            let pIdx = 0;
            let sub = 0;

            function stepWave() {
              if (wIdx >= fullData.length) {
                fullData.forEach((tr, idx) => {
                  const isLong = (tr.x || []).length > 80;
                  Plotly.restyle(gd, {
                    x: [tr.x],
                    y: [tr.y],
                    fill: tr.fill || "none",
                    mode: isLong ? "lines" : (tr.mode || "lines+markers")
                  }, [idx]);
                });
                Plotly.restyle(gd, { x: [[]], y: [[]] }, [leadIdx]);
                scheduleNextLoop(runWaveCycle, 3500);
                return;
              }

              const tr = fullData[wIdx];
              const xs = tr.x || [];
              const ys = tr.y || [];
              if (xs.length === 0) {
                wIdx++;
                pIdx = 0;
                requestAnimationFrame(stepWave);
                return;
              }

              const curColor = (tr.line && tr.line.color) || (tr.marker && tr.marker.color) || palette[wIdx % palette.length];
              const isLong = xs.length > 80;
              const stepJump = isLong ? Math.max(1, Math.ceil(xs.length / 45)) : 1;
              const subSteps = isLong ? 1 : 3;

              if (pIdx === 0 && sub === 0) {
                Plotly.restyle(gd, { x: [[xs[0]]], y: [[ys[0]]] }, [wIdx]);
                Plotly.restyle(gd, { x: [[xs[0]]], y: [[ys[0]]], "marker.color": [curColor] }, [leadIdx]);
                pIdx = stepJump;
                setTimeout(stepWave, 24);
                return;
              }

              if (pIdx < xs.length) {
                sub++;
                const frac = sub / subSteps;
                const prevIdx = Math.max(0, pIdx - stepJump);
                const prevY = Number(ys[prevIdx]);
                const nextY = Number(ys[pIdx]);
                const interpY = isNaN(prevY) || isNaN(nextY) ? ys[pIdx] : prevY + (nextY - prevY) * frac;
                const curX = xs.slice(0, pIdx).concat([xs[pIdx]]);
                const curY = ys.slice(0, pIdx).concat([interpY]);

                Plotly.restyle(gd, { x: [curX], y: [curY] }, [wIdx]);
                Plotly.restyle(gd, { x: [[xs[pIdx]]], y: [[interpY]], "marker.color": [curColor] }, [leadIdx]);

                if (sub >= subSteps) {
                  sub = 0;
                  pIdx += stepJump;
                }
                setTimeout(stepWave, 16);
              } else {
                Plotly.restyle(gd, { x: [xs], y: [ys] }, [wIdx]);
                wIdx++;
                pIdx = 0;
                sub = 0;
                setTimeout(stepWave, 45);
              }
            }
            setTimeout(stepWave, 80);
          }

          runWaveCycle();
        });
      } else if (mode === "bar_seq") {
        let maxTarget = 0;
        const barList = [];
        const yAxisTitle = (layout.yaxis && layout.yaxis.title && layout.yaxis.title.text)
          ? String(layout.yaxis.title.text)
          : "";
        const unitMatch = yAxisTitle.match(/\(([^)]+)\)/);
        const axisUnit = unitMatch ? unitMatch[1].trim() : "";

        fullData.forEach((tr, tIdx) => {
          const ys = tr.y || [];
          const texts = tr.text || [];
          const tpl = tr.texttemplate ? String(tr.texttemplate) : "";
          const tplSuffix = tpl.replace(/%\{[^}]+\}/g, "").trim();

          ys.forEach((v, bIdx) => {
            const n = Number(v);
            if (!isNaN(n) && n > maxTarget) maxTarget = n;

            let baseTxt = (texts[bIdx] !== undefined && texts[bIdx] !== null && String(texts[bIdx]).trim() !== "")
              ? String(texts[bIdx]).trim()
              : (isNaN(n) ? "" : n.toFixed(2));

            let suffix = tplSuffix || axisUnit;
            if (suffix && baseTxt && !baseTxt.endsWith(suffix)) {
              baseTxt = suffix === "%" ? (baseTxt + "%") : (baseTxt + " " + suffix);
            }

            barList.push({
              tIdx: tIdx,
              bIdx: bIdx,
              target: isNaN(n) ? 0 : n,
              label: baseTxt
            });
          });
        });

        if (maxTarget > 0) {
          layout.yaxis = Object.assign({}, layout.yaxis || {}, {
            range: [0, maxTarget * 1.24],
            autorange: false
          });
        }

        const initBars = fullData.map(tr => {
          const c = Object.assign({}, tr);
          const ys = tr.y || [];
          c.y = ys.map(() => 0);
          c.text = ys.map(() => "");
          c.texttemplate = "%{text}";
          c.textposition = "outside";
          c.cliponaxis = false;
          c.textfont = { size: 12.5, color: "#0f172a", family: "Segoe UI, Inter, sans-serif" };
          return c;
        });

        const activeIndices = fullData.map((_, i) => i);

        Plotly.newPlot(gd, initBars, layout, config).then(() => {
          attachInteractions();

          function runBarCycle() {
            const curY = fullData.map(tr => (tr.y || []).map(() => 0));
            const curTxt = fullData.map(tr => (tr.y || []).map(() => ""));
            Plotly.restyle(gd, { y: curY, text: curTxt }, activeIndices);

            let idx = 0;
            let startTs = null;
            const durationMs = 1500;

            function frameStep(ts) {
              if (idx >= barList.length) {
                scheduleNextLoop(runBarCycle, 3800);
                return;
              }

              const item = barList[idx];
              if (item.target <= 0) {
                curY[item.tIdx][item.bIdx] = 0;
                curTxt[item.tIdx][item.bIdx] = item.label;
                Plotly.restyle(gd, {
                  y: curY.map(a => a.slice()),
                  text: curTxt.map(a => a.slice())
                }, activeIndices);
                idx++;
                startTs = null;
                setTimeout(() => requestAnimationFrame(frameStep), 300);
                return;
              }

              if (!startTs) startTs = ts;
              const ratio = Math.min(1, (ts - startTs) / durationMs);
              curY[item.tIdx][item.bIdx] = item.target * ratio;
              curTxt[item.tIdx][item.bIdx] = ratio >= 1 ? item.label : "";

              Plotly.restyle(gd, {
                y: curY.map(a => a.slice()),
                text: curTxt.map(a => a.slice())
              }, activeIndices);

              if (ratio >= 1) {
                idx++;
                startTs = null;
                setTimeout(() => requestAnimationFrame(frameStep), 350);
              } else {
                requestAnimationFrame(frameStep);
              }
            }

            setTimeout(() => requestAnimationFrame(frameStep), 250);
          }

          runBarCycle();
        });
      } else if (mode === "box_seq") {
        const orderedBoxes = fullData.map((tr, origIdx) => ({
          origIdx,
          tr,
          meanY: getMeanValue(tr.y)
        })).sort((a, b) => a.meanY - b.meanY);

        const initBoxes = fullData.map(tr => {
          const c = Object.assign({}, tr);
          const mid = getMeanValue(tr.y);
          c._mid = mid;
          c.y = (tr.y || []).map(() => mid);
          return c;
        });

        Plotly.newPlot(gd, initBoxes, layout, config).then(() => {
          attachInteractions();

          function runBoxCycle() {
            fullData.forEach((tr, idx) => {
              const mid = initBoxes[idx]._mid;
              Plotly.restyle(gd, { y: [(tr.y || []).map(() => mid)] }, [idx]);
            });

            let orderIdx = 0;
            let step = 0;
            const stepsPerBox = 12;

            function animateBoxes() {
              if (orderIdx >= orderedBoxes.length) {
                scheduleNextLoop(runBoxCycle, 3500);
                return;
              }
              step++;
              const ratio = Math.min(1, step / stepsPerBox);
              const ease = 1 - Math.pow(1 - ratio, 3);
              const item = orderedBoxes[orderIdx];
              const mid = initBoxes[item.origIdx]._mid;
              const curY = (item.tr.y || []).map(v => mid + (Number(v) - mid) * ease);
              Plotly.restyle(gd, { y: [curY] }, [item.origIdx]);

              if (step >= stepsPerBox) {
                step = 0;
                orderIdx++;
                setTimeout(animateBoxes, 45);
              } else {
                setTimeout(animateBoxes, 18);
              }
            }
            setTimeout(animateBoxes, 80);
          }

          runBoxCycle();
        });
      } else if (mode === "scatter_seq") {
        const orderedTraces = fullData.map((tr, origIdx) => {
          const pairs = (tr.x || []).map((xv, i) => ({
            x: xv,
            y: tr.y[i],
            yNum: Number(tr.y[i])
          }));
          pairs.sort((a, b) => (a.yNum - b.yNum) || (Number(a.x) - Number(b.x)));
          return {
            origIdx,
            orig: tr,
            meanY: getMeanValue(tr.y),
            xs: pairs.map(p => p.x),
            ys: pairs.map(p => p.y)
          };
        }).sort((a, b) => a.meanY - b.meanY);

        const initScatter = fullData.map(tr => {
          const c = Object.assign({}, tr);
          c.x = [];
          c.y = [];
          return c;
        });

        Plotly.newPlot(gd, initScatter, layout, config).then(() => {
          attachInteractions();

          function runScatterCycle() {
            fullData.forEach((_, idx) => {
              Plotly.restyle(gd, { x: [[]], y: [[]] }, [idx]);
            });

            let tOrderIdx = 0;
            let pct = 0;

            function stepScatter() {
              if (tOrderIdx >= orderedTraces.length) {
                scheduleNextLoop(runScatterCycle, 3500);
                return;
              }

              const item = orderedTraces[tOrderIdx];
              pct += 0.14;
              const frac = Math.min(1, pct);
              const count = Math.max(1, Math.floor(item.xs.length * frac));

              Plotly.restyle(gd, {
                x: [item.xs.slice(0, count)],
                y: [item.ys.slice(0, count)]
              }, [item.origIdx]);

              if (pct >= 1) {
                pct = 0;
                tOrderIdx++;
                setTimeout(stepScatter, 75);
              } else {
                setTimeout(stepScatter, 20);
              }
            }
            setTimeout(stepScatter, 80);
          }

          runScatterCycle();
        });
      } else if (mode === "perspective_seq") {
        const ordered3D = fullData.map((tr, origIdx) => {
          const zs = tr.z || tr.y || [];
          return {
            origIdx,
            tr,
            meanZ: getMeanValue(zs)
          };
        }).sort((a, b) => a.meanZ - b.meanZ);

        const init3D = fullData.map(tr => {
          const c = Object.assign({}, tr);
          if (c.type === "scatter3d") {
            c.x = [];
            c.y = [];
            c.z = [];
          }
          return c;
        });

        Plotly.newPlot(gd, init3D, layout, config).then(() => {
          attachInteractions();
          let angle = 1.25;

          setInterval(() => {
            if (isHovered) return;
            angle += 0.018;
            const eyeX = 1.55 * Math.cos(angle);
            const eyeY = 1.55 * Math.sin(angle);
            Plotly.relayout(gd, {
              "scene.camera.eye": { x: eyeX, y: eyeY, z: 1.15 }
            });
          }, 65);

          function run3DCycle() {
            fullData.forEach((tr, idx) => {
              if (tr.type === "scatter3d") {
                Plotly.restyle(gd, { x: [[]], y: [[]], z: [[]] }, [idx]);
              }
            });

            let idx3 = 0;
            let pct = 0;

            function step3D() {
              if (idx3 >= ordered3D.length) {
                scheduleNextLoop(run3DCycle, 4000);
                return;
              }
              const item = ordered3D[idx3];
              const tr = item.tr;
              if (tr.type !== "scatter3d") {
                idx3++;
                step3D();
                return;
              }

              const pairs = (tr.x || []).map((xv, i) => ({
                x: xv,
                y: tr.y[i],
                z: tr.z[i],
                zNum: Number(tr.z[i])
              })).sort((a, b) => a.zNum - b.zNum);

              pct += 0.14;
              const count = Math.max(1, Math.floor(pairs.length * Math.min(1, pct)));
              const subPairs = pairs.slice(0, count);

              Plotly.restyle(gd, {
                x: [subPairs.map(p => p.x)],
                y: [subPairs.map(p => p.y)],
                z: [subPairs.map(p => p.z)]
              }, [item.origIdx]);

              if (pct >= 1) {
                pct = 0;
                idx3++;
                setTimeout(step3D, 80);
              } else {
                setTimeout(step3D, 22);
              }
            }
            setTimeout(step3D, 80);
          }

          run3DCycle();
        });
      } else {
        Plotly.newPlot(gd, fullData, layout, config).then(() => {
          attachInteractions();
        });
      }
    })();
  </script>
</body>
</html>"""
    html_code = (
        html_code
        .replace("__DIV_ID__", div_id)
        .replace("__PAYLOAD__", payload_json)
        .replace("__MODE__", chart_mode)
    )
    components.html(html_code, height=475, scrolling=False)


def _render_hover_currency_picker(label: str, opt_list: List[str], index: int = 0, key: Optional[str] = None) -> str:
    safe_key = re.sub(r"[^a-zA-Z0-9_]", "_", str(key or label))
    state_key = f"__cur_pick_{safe_key}"
    if state_key not in st.session_state or st.session_state[state_key] not in opt_list:
        safe_idx = index if 0 <= index < len(opt_list) else 0
        st.session_state[state_key] = opt_list[safe_idx]

    selected = st.session_state[state_key]
    sel_code = extract_currency_code(selected)
    sel_flag = CURRENCY_SVGS.get(sel_code, "")

    # key هنا بيدّي الـ container class اسمه st-key-curpick_xxx
    with st.container(key=f"curpick_{safe_key}"):
        st.markdown(
            f"""
            <div class="cur-hover-label">{html.escape(str(label))}</div>
            <div class="cur-hover-selected">
              {sel_flag}
              <span>{html.escape(str(selected))}</span>
              <span class="cur-caret">▾</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        for opt in opt_list:
            code = extract_currency_code(opt)
            # key فيه كود العملة -> class اسمه st-key-curbtn_USD مثلا
            if st.button(str(opt), key=f"curbtn_{safe_key}_{code}", use_container_width=True):
                st.session_state[state_key] = opt
                st.rerun()

    return st.session_state[state_key]


def _install_global_patches() -> None:
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True

    if not hasattr(st, "_green_ran_originals"):
        st._green_ran_originals = {
            "plotly_chart": st.plotly_chart,
            "dataframe": st.dataframe,
            "table": st.table,
            "title": st.title,
            "header": st.header,
            "subheader": st.subheader,
            "selectbox": st.selectbox,
        }
    _orig = st._green_ran_originals

    orig_plotly_chart = _orig["plotly_chart"]
    orig_dataframe = _orig["dataframe"]
    orig_table = _orig["table"]
    orig_title = _orig["title"]
    orig_header = _orig["header"]
    orig_subheader = _orig["subheader"]
    orig_selectbox = _orig["selectbox"]

    def patched_selectbox(label: str, options: Any, index: int = 0, *args: Any, **kwargs: Any) -> Any:
        try:
            opt_list = list(options)
        except Exception:
            return orig_selectbox(label, options, index=index, *args, **kwargs)

        is_currency_widget = (
            "currency" in str(label).lower()
            and "economic" in str(st.session_state.get("__cur_section", "")).lower()
            and 0 < len(opt_list) <= 10
            and all(
                isinstance(o, str)
                and len(o.strip()) <= 6
                and any(tok in CURRENCY_SVGS for tok in o.split())
                for o in opt_list
            )
        )
        if is_currency_widget:
            return _render_hover_currency_picker(
                label=label,
                opt_list=opt_list,
                index=index if isinstance(index, int) else 0,
                key=kwargs.get("key"),
            )

        return orig_selectbox(label, opt_list, index=index, *args, **kwargs)

    def patched_plotly_chart(figure_or_data: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(figure_or_data, go.Figure):
            _render_animated_plotly(figure_or_data, key=kwargs.get("key"))
            return None
        return orig_plotly_chart(figure_or_data, *args, **kwargs)

    def patched_dataframe(data: Any = None, *args: Any, **kwargs: Any) -> Any:
        if isinstance(data, pd.DataFrame) and len(data) <= 60:
            render_styled_table(data)
            return None
        kwargs.setdefault("hide_index", True)
        kwargs.setdefault("use_container_width", True)
        return orig_dataframe(data, *args, **kwargs)

    def patched_table(data: Any = None) -> Any:
        if isinstance(data, pd.DataFrame):
            render_styled_table(data)
            return None
        return orig_table(data)

    def patched_title(body: str, *args: Any, **kwargs: Any) -> Any:
        render_hero_banner(str(body))
        return None

    def patched_header(body: str, *args: Any, **kwargs: Any) -> Any:
        st.session_state["__cur_section"] = str(body)
        render_section_header(str(body), kind="chart")
        return None

    def patched_subheader(body: str, *args: Any, **kwargs: Any) -> Any:
        txt = str(body)
        st.session_state["__cur_section"] = txt
        kind = "registry" if "registry" in txt.lower() else ("table" if "table" in txt.lower() or "directory" in txt.lower() else "chart")
        render_section_header(txt, kind=kind)
        return None

    st.selectbox = patched_selectbox
    st.plotly_chart = patched_plotly_chart
    st.dataframe = patched_dataframe
    st.table = patched_table
    st.title = patched_title
    st.header = patched_header
    st.subheader = patched_subheader


def apply_theme(page_title: Optional[str] = None, page_subtitle: str = "") -> None:
    _install_global_patches()
    st.session_state["__cur_section"] = ""

    try:
        st.logo(_build_logo_data_uri(), size="large")
    except Exception:
        pass

    flag_btn_css = "\n".join(
        f"""
    [class*="st-key-curbtn_"][class*="_{code}"] button::before {{
        content: "";
        display: inline-block;
        width: 22px;
        height: 15px;
        margin-right: 10px;
        border-radius: 2px;
        box-shadow: 0 0 0 1px rgba(15, 23, 42, 0.22);
        background-image: url("{CURRENCY_DATA_URIS[code]}");
        background-size: cover;
        background-position: center;
        flex-shrink: 0;
    }}
    """
        for code in CURRENCY_OPTIONS
    )

    st.markdown(
        f"""
        <style>
        [data-testid="stToolbarActions"],
        [data-testid="stMainMenu"],
        [data-testid="stAppDeployButton"],
        [data-testid="stStatusWidget"],
        footer {{
            visibility: hidden !important;
            display: none !important;
        }}

        header[data-testid="stHeader"] {{
            background: transparent !important;
        }}

        [data-testid="stSidebarNav"] ul li:first-child a span {{
            visibility: hidden;
            position: relative;
        }}
        [data-testid="stSidebarNav"] ul li:first-child a span::after {{
            content: "Home Overview";
            visibility: visible;
            position: absolute;
            left: 0;
            top: 0;
            font-weight: 700;
        }}

        [data-testid="stSidebarNav"] ul li a {{
            border-radius: 10px !important;
            margin: 3px 8px !important;
            padding: 8px 12px !important;
            transition: transform 0.24s cubic-bezier(0.22, 1, 0.36, 1),
                        background-color 0.24s ease,
                        box-shadow 0.24s ease,
                        border-left 0.2s ease !important;
            border-left: 3px solid transparent;
        }}
        [data-testid="stSidebarNav"] ul li a:hover {{
            transform: translateX(6px) scale(1.015) !important;
            background-color: rgba(2, 132, 199, 0.12) !important;
            border-left: 3px solid #0284c7 !important;
            box-shadow: 0 4px 12px rgba(2, 132, 199, 0.12) !important;
        }}

        .green-hero-banner {{
            position: relative;
            overflow: hidden;
            border-radius: 18px;
            padding: 32px 34px;
            margin-bottom: 24px;
            background: linear-gradient(125deg, #061826 0%, #064e56 48%, #0284c7 100%);
            box-shadow: 0 14px 32px rgba(6, 78, 86, 0.22);
            border: 1px solid rgba(255, 255, 255, 0.14);
        }}
        .hero-bg-svg {{
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
            pointer-events: none;
            z-index: 1;
        }}
        .green-hero-content {{
            position: relative;
            z-index: 2;
            display: flex;
            align-items: center;
            gap: 22px;
        }}
        .green-hero-icon-wrap {{
            width: 68px;
            height: 68px;
            flex-shrink: 0;
            transition: transform 0.28s ease;
        }}
        .green-hero-icon-wrap:hover {{
            transform: scale(1.1);
        }}
        .hero-anim-svg {{
            width: 100%;
            height: 100%;
        }}
        .green-hero-title {{
            color: #ffffff;
            font-size: 1.75rem;
            font-weight: 800;
            line-height: 1.25;
            letter-spacing: -0.01em;
        }}
        .green-hero-sub {{
            color: rgba(224, 242, 254, 0.92);
            font-size: 0.98rem;
            font-weight: 500;
            margin-top: 8px;
            line-height: 1.45;
        }}

        @keyframes pulseGlow {{
            0%, 100% {{ opacity: 0.45; transform: scale(0.97); }}
            50% {{ opacity: 1; transform: scale(1.04); }}
        }}
        @keyframes floatSlow {{
            0%, 100% {{ transform: translateY(0px); }}
            50% {{ transform: translateY(-7px); }}
        }}
        @keyframes radarExpand {{
            0% {{ transform: scale(0.85); opacity: 0.85; }}
            100% {{ transform: scale(1.32); opacity: 0.1; }}
        }}
        @keyframes spinSlow {{
            0% {{ transform: rotate(0deg); }}
            100% {{ transform: rotate(360deg); }}
        }}
        @keyframes scaleTilt {{
            0%, 100% {{ transform: rotate(-5deg); }}
            50% {{ transform: rotate(5deg); }}
        }}
        @keyframes uploadBounce {{
            0%, 100% {{ transform: translateY(2px); }}
            50% {{ transform: translateY(-4px); }}
        }}
        .anim-wave-inner, .anim-node, .anim-bolt, .anim-charge {{
            animation: pulseGlow 2.2s infinite ease-in-out;
            transform-origin: center;
        }}
        .anim-wave-outer, .anim-node-delay, .anim-star-delay {{
            animation: pulseGlow 2.2s infinite ease-in-out 0.7s;
            transform-origin: center;
        }}
        .anim-radar-ring, .bg-radar-1 {{
            animation: radarExpand 2.8s infinite ease-out;
            transform-origin: center;
        }}
        .bg-radar-2 {{
            animation: radarExpand 2.8s infinite ease-out 0.9s;
            transform-origin: center;
        }}
        .bg-radar-3 {{
            animation: radarExpand 2.8s infinite ease-out 1.8s;
            transform-origin: center;
        }}
        .bg-float-1 {{ animation: floatSlow 3.6s infinite ease-in-out; }}
        .bg-float-2 {{ animation: floatSlow 3.6s infinite ease-in-out 0.8s; }}
        .bg-float-3 {{ animation: floatSlow 3.6s infinite ease-in-out 1.6s; }}
        .anim-spin-slow {{
            animation: spinSlow 7s linear infinite;
            transform-origin: 32px 32px;
        }}
        .anim-scale-beam {{
            animation: scaleTilt 3s ease-in-out infinite;
            transform-origin: 32px 24px;
        }}
        .anim-upload-arrow {{
            animation: uploadBounce 1.8s ease-in-out infinite;
        }}
        .anim-bar-1 {{ animation: pulseGlow 2s infinite ease-in-out; }}
        .anim-bar-2 {{ animation: pulseGlow 2s infinite ease-in-out 0.4s; }}
        .anim-bar-3 {{ animation: pulseGlow 2s infinite ease-in-out 0.8s; }}

        .sec-header-row {{
            display: flex;
            align-items: center;
            gap: 12px;
            min-height: 54px;
            margin: 14px 0 10px 0;
        }}
        .sec-header-text {{
            margin: 0 !important;
            padding: 0 !important;
            font-size: 1.32rem !important;
            font-weight: 800 !important;
            color: #0f172a !important;
            line-height: 1.25 !important;
        }}
        .sec-icon-box {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 34px;
            height: 34px;
            flex-shrink: 0;
        }}
        .sec-anim-icon {{
            width: 30px;
            height: 30px;
        }}
        .sec-pulse {{ animation: pulseGlow 2.2s infinite ease-in-out; }}
        .sec-scan {{ animation: floatSlow 2.4s infinite ease-in-out; }}
        .sec-scan-delay {{ animation: floatSlow 2.4s infinite ease-in-out 0.6s; }}

        [data-testid="stHeaderActionElements"] a {{
            position: relative !important;
            display: inline-flex !important;
            align-items: center !important;
            transition: transform 0.22s ease !important;
        }}
        [data-testid="stHeaderActionElements"] a:hover {{
            transform: scale(1.22) !important;
        }}
        [data-testid="stHeaderActionElements"] a::after {{
            content: "Copy section link";
            position: absolute;
            top: 125%;
            left: 50%;
            transform: translateX(-50%);
            background: #0f172a;
            color: #ffffff;
            font-size: 11px;
            font-weight: 600;
            padding: 3px 8px;
            border-radius: 6px;
            white-space: nowrap;
            opacity: 0;
            pointer-events: none;
            transition: opacity 0.2s ease;
            z-index: 9999;
        }}
        [data-testid="stHeaderActionElements"] a:hover::after {{
            opacity: 1;
        }}

        [data-testid="stHorizontalBlock"] {{
            align-items: stretch !important;
        }}
        [data-testid="stHorizontalBlock"] > [data-testid="column"] {{
            display: flex !important;
            flex-direction: column !important;
        }}
        [data-testid="stMetric"] {{
            background: linear-gradient(180deg, #ffffff 0%, #f8fcff 100%) !important;
            border: 1px solid #cbd5e1 !important;
            border-left: 5px solid #0d9488 !important;
            border-radius: 14px !important;
            padding: 18px 20px !important;
            min-height: 146px !important;
            height: 100% !important;
            display: flex !important;
            flex-direction: column !important;
            justify-content: center !important;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05) !important;
            transition: transform 0.26s cubic-bezier(0.22, 1, 0.36, 1),
                        box-shadow 0.26s ease,
                        border-color 0.26s ease !important;
        }}
        [data-testid="stMetric"]:hover {{
            transform: translateY(-4px) scale(1.03) !important;
            box-shadow: 0 14px 28px rgba(2, 132, 199, 0.16) !important;
            border-color: #0284c7 !important;
        }}

        .custom-tbl-wrap {{
            width: 100%;
            border-radius: 14px;
            overflow: hidden;
            border: 1px solid #cbd5e1;
            box-shadow: 0 8px 22px rgba(15, 23, 42, 0.06);
            background: #ffffff;
            margin-bottom: 18px;
        }}
        .custom-pro-tbl {{
            width: 100%;
            border-collapse: collapse;
            table-layout: auto;
            font-size: 0.9rem;
        }}
        .custom-pro-tbl thead tr {{
            background: linear-gradient(90deg, #061826 0%, #065f63 55%, #0284c7 100%);
            color: #ffffff;
        }}
        .custom-pro-tbl th {{
            padding: 13px 14px;
            font-weight: 700;
            letter-spacing: 0.02em;
            border-bottom: 2px solid #0284c7;
            white-space: nowrap;
        }}
        .custom-pro-tbl td:first-child {{
            white-space: nowrap;
            font-weight: 700;
            color: #065f63;
            width: 30%;
        }}
        .custom-pro-tbl td {{
            padding: 11px 14px;
            color: #0f172a;
            border-bottom: 1px solid #e2e8f0;
            white-space: normal;
            word-break: normal;
            overflow-wrap: break-word;
            line-height: 1.45;
            transition: background-color 0.18s ease;
        }}
        .tbl-center {{
            text-align: center !important;
        }}
        .custom-pro-tbl tbody tr:nth-child(even) {{
            background-color: #f8fafc;
        }}
        .custom-pro-tbl tbody tr:hover {{
            background-color: #e0f2fe !important;
        }}
        .custom-pro-tbl tbody tr:last-child td {{
            border-bottom: none;
        }}
        .tbl-pill {{
            display: inline-block;
            padding: 3px 11px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
        }}
        .tbl-pill-yes {{
            background: #dcfce7;
            color: #15803d;
            border: 1px solid #86efac;
        }}
        .tbl-pill-no {{
            background: #f1f5f9;
            color: #475569;
            border: 1px solid #cbd5e1;
        }}
        .tbl-pill-warn {{
            background: #fef3c7;
            color: #b45309;
            border: 1px solid #fcd34d;
        }}
        .tbl-pos-val {{
            color: #059669;
            font-weight: 700;
        }}
        .tbl-zero-val {{
            color: #64748b;
        }}

        [data-testid="stNumberInput"] button {{
            border-radius: 8px !important;
            transition: transform 0.2s cubic-bezier(0.22, 1, 0.36, 1),
                        background-color 0.2s ease,
                        color 0.2s ease !important;
        }}
        [data-testid="stNumberInput"] button:first-of-type:hover {{
            background-color: #16a34a !important;
            color: #ffffff !important;
            transform: scale(1.18) !important;
        }}
        [data-testid="stNumberInput"] button:first-of-type:hover svg {{
            fill: #ffffff !important;
            stroke: #ffffff !important;
        }}
        [data-testid="stNumberInput"] button:last-of-type:hover {{
            background-color: #dc2626 !important;
            color: #ffffff !important;
            transform: scale(1.18) !important;
        }}
        [data-testid="stNumberInput"] button:last-of-type:hover svg {{
            fill: #ffffff !important;
            stroke: #ffffff !important;
        }}

        .cur-hover-label {{
            font-size: 0.875rem;
            font-weight: 500;
            color: #0f172a;
            margin-bottom: 6px;
        }}
        .cur-hover-selected {{
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 9px 14px;
            background: #ffffff;
            border: 1px solid #cbd5e1;
            border-radius: 10px;
            font-size: 0.95rem;
            font-weight: 600;
            color: #0f172a;
            cursor: pointer;
            transition: border-color 0.2s ease, box-shadow 0.2s ease;
        }}
        .cur-caret {{
            margin-left: auto;
            color: #64748b;
            font-size: 0.8rem;
        }}

        [class*="st-key-curpick_"] {{
            gap: 0 !important;
            position: relative;
        }}
        [class*="st-key-curpick_"]:hover .cur-hover-selected {{
            border-color: #0284c7;
            border-bottom-left-radius: 0;
            border-bottom-right-radius: 0;
            box-shadow: 0 4px 12px rgba(2, 132, 199, 0.12);
        }}

        [class*="st-key-curbtn_"] {{
            max-height: 0 !important;
            opacity: 0 !important;
            overflow: hidden !important;
            margin: 0 !important;
            padding: 0 !important;
            pointer-events: none !important;
            transition: max-height 0.22s ease, opacity 0.18s ease !important;
        }}
        [class*="st-key-curpick_"]:hover [class*="st-key-curbtn_"] {{
            max-height: 44px !important;
            opacity: 1 !important;
            pointer-events: auto !important;
        }}
        [class*="st-key-curbtn_"] button {{
            border-radius: 0 !important;
            border: 1px solid #e2e8f0 !important;
            border-top: none !important;
            background: #ffffff !important;
            color: #0f172a !important;
            font-weight: 600 !important;
            justify-content: flex-start !important;
            padding: 6px 14px !important;
            min-height: 36px !important;
            box-shadow: none !important;
        }}
        [class*="st-key-curbtn_"] button:hover {{
            background: #e0f2fe !important;
            color: #0284c7 !important;
        }}
        [class*="st-key-curbtn_"]:last-child button {{
            border-bottom-left-radius: 10px !important;
            border-bottom-right-radius: 10px !important;
        }}
        {flag_btn_css}
        </style>
        """,
        unsafe_allow_html=True,
    )

    if page_title:
        render_hero_banner(page_title, page_subtitle)


def apply_brand_theme(*args: Any, page_title: Optional[str] = None, page_subtitle: str = "", **kwargs: Any) -> None:
    apply_theme(page_title=page_title, page_subtitle=page_subtitle)


def render_hero_header(title: str, subtitle: str = "", *args: Any, **kwargs: Any) -> None:
    render_hero_banner(title=title, subtitle=subtitle)