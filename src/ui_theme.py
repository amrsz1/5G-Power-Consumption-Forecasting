import streamlit as st
import plotly.io as pio

BRAND_SVG_LOGO = """
<svg width="54" height="54" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="ranGrad" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#0F766E"/>
      <stop offset="100%" stop-color="#0284C7"/>
    </linearGradient>
  </defs>
  <rect x="2" y="2" width="60" height="60" rx="14" fill="url(#ranGrad)"/>
  <path d="M18 38C18 28 24 20 32 20C40 20 46 28 46 38" stroke="#CCFBF1" stroke-width="3" stroke-linecap="round"/>
  <path d="M23 38C23 31 27 26 32 26C37 26 41 31 41 38" stroke="#FFFFFF" stroke-width="3" stroke-linecap="round"/>
  <circle cx="32" cy="38" r="3.5" fill="#FACC15"/>
  <path d="M32 41.5V51M26 51H38" stroke="#FFFFFF" stroke-width="3" stroke-linecap="round"/>
  <path d="M34 11L27 23H33L30 33L39 20H33L34 11Z" fill="#FACC15"/>
</svg>
"""

CUSTOM_CSS = """
<style>
    /* Clean page spacing and typography */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }

    /* Styled KPI Metric Cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #FFFFFF 0%, #F0FDFA 100%);
        border: 1px solid #CCFBF1;
        border-left: 4px solid #0F766E;
        border-radius: 10px;
        padding: 14px 16px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }

    div[data-testid="stMetricLabel"] {
        font-weight: 600;
        color: #334155;
        font-size: 0.88rem;
    }

    div[data-testid="stMetricValue"] {
        color: #0F172A;
        font-weight: 700;
    }

    /* Hero Header Banner */
    .hero-banner {
        background: linear-gradient(120deg, #0F172A 0%, #0F766E 60%, #0284C7 100%);
        color: #FFFFFF;
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
        box-shadow: 0 6px 18px rgba(15, 118, 110, 0.18);
    }
    .hero-banner h1 {
        color: #FFFFFF !important;
        margin: 0 0 0.35rem 0;
        font-size: 1.65rem;
    }
    .hero-banner p {
        color: #E2E8F0;
        margin: 0;
        font-size: 0.96rem;
    }

    /* Sidebar Brand Box */
    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 10px 12px;
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 12px;
        margin-bottom: 14px;
    }
    .sidebar-brand-title {
        font-weight: 700;
        font-size: 0.98rem;
        color: #0F172A;
        line-height: 1.2;
    }
    .sidebar-brand-sub {
        font-size: 0.78rem;
        color: #0F766E;
        font-weight: 600;
    }
</style>
"""


def apply_brand_theme(page_tip: str = "") -> None:
    """
    Inject unified CSS styling, Plotly color palette, sidebar logo badge,
    and concise contextual usage instructions for the active dashboard page.
    """
    pio.templates.default = "plotly_white"
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown(
            f"""
            <div class="sidebar-brand">
                <div>{BRAND_SVG_LOGO}</div>
                <div>
                    <div class="sidebar-brand-title">5G Green-RAN AI</div>
                    <div class="sidebar-brand-sub">Energy & O-RAN Suite</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if page_tip:
            with st.expander("ℹ️ Page Usage Guide", expanded=False):
                st.markdown(page_tip)


def render_hero_header(title: str, subtitle: str) -> None:
    """Render the branded gradient header banner with embedded SVG emblem."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <div style="display:flex; align-items:center; gap:16px;">
                <div>{BRAND_SVG_LOGO}</div>
                <div>
                    <h1>{title}</h1>
                    <p>{subtitle}</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )