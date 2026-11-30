"""Dark academic SaaS design tokens and CSS injection for ML Compass."""

from __future__ import annotations

import streamlit as st

PALETTE: dict[str, str] = {
    "bg_main": "#0B0F19",
    "bg_secondary": "#111827",
    "bg_card": "#172033",
    "bg_interactive": "#1E293B",
    "accent_primary": "#8B7CFF",
    "accent_secondary": "#39C6B8",
    "accent_gold": "#F0B86E",
    "text_primary": "#F8FAFC",
    "text_secondary": "#94A3B8",
    "border": "#293449",
}


def inject_theme_css() -> None:
    """Inject reusable dark academic SaaS CSS variables and component styles."""
    p = PALETTE
    css = f"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

      :root {{
        --mlc-bg: {p["bg_main"]};
        --mlc-bg-sec: {p["bg_secondary"]};
        --mlc-card: {p["bg_card"]};
        --mlc-interactive: {p["bg_interactive"]};
        --mlc-purple: {p["accent_primary"]};
        --mlc-teal: {p["accent_secondary"]};
        --mlc-gold: {p["accent_gold"]};
        --mlc-text: {p["text_primary"]};
        --mlc-muted: {p["text_secondary"]};
        --mlc-border: {p["border"]};
        --mlc-font-display: 'Cormorant Garamond', Georgia, 'Times New Roman', serif;
        --mlc-font-body: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      }}

      html, body, [class*="stApp"] {{
        font-family: var(--mlc-font-body);
        color: var(--mlc-text);
        background: radial-gradient(circle at 15% 0%, rgba(139, 124, 255, 0.08), transparent 42%),
                    radial-gradient(circle at 85% 10%, rgba(57, 198, 184, 0.07), transparent 40%),
                    var(--mlc-bg);
      }}

      .block-container {{
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1160px;
      }}

      h1, h2, h3, .mlc-display {{
        font-family: var(--mlc-font-display);
        color: var(--mlc-text);
        letter-spacing: -0.01em;
      }}

      /* Sidebar */
      section[data-testid="stSidebar"] {{
        background-color: var(--mlc-bg-sec);
        border-right: 1px solid var(--mlc-border);
      }}

      /* Buttons & focus accessibility */
      .stButton > button {{
        border-radius: 10px;
        border: 1px solid var(--mlc-border);
        background-color: var(--mlc-interactive);
        color: var(--mlc-text);
        font-weight: 500;
        padding: 0.48rem 0.95rem;
        transition: border-color 0.18s ease, background-color 0.18s ease, transform 0.15s ease;
      }}

      .stButton > button:hover {{
        border-color: var(--mlc-purple);
        background-color: #253249;
        color: var(--mlc-text);
      }}

      .stButton > button:focus-visible {{
        outline: 2px solid var(--mlc-teal);
        outline-offset: 2px;
      }}

      .stButton > button[kind="primary"] {{
        background: linear-gradient(135deg, #7C6CFF 0%, #5F54D9 100%);
        border-color: #8B7CFF;
        color: #FFFFFF;
        font-weight: 600;
      }}

      .stButton > button[kind="primary"]:hover {{
        background: linear-gradient(135deg, #988BFF 0%, #6D62E5 100%);
        border-color: #A79CFF;
      }}

      /* Top bar */
      .mlc-topbar {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
        padding: 0.65rem 1.1rem;
        margin-bottom: 1.1rem;
        background: rgba(17, 24, 39, 0.85);
        border: 1px solid var(--mlc-border);
        border-radius: 12px;
        backdrop-filter: blur(8px);
      }}

      .mlc-topbar-left {{
        display: flex;
        align-items: center;
        gap: 0.55rem;
        font-size: 0.9rem;
        font-weight: 600;
        color: var(--mlc-text);
      }}

      .mlc-topbar-pills {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
      }}

      .mlc-pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.24rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 500;
        background: var(--mlc-card);
        border: 1px solid var(--mlc-border);
        color: var(--mlc-muted);
      }}

      .mlc-pill-teal {{
        border-color: rgba(57, 198, 184, 0.4);
        color: var(--mlc-teal);
      }}

      .mlc-pill-purple {{
        border-color: rgba(139, 124, 255, 0.4);
        color: var(--mlc-purple);
      }}

      .mlc-pill-gold {{
        border-color: rgba(240, 184, 110, 0.45);
        color: var(--mlc-gold);
      }}

      /* Hero */
      .mlc-hero {{
        display: grid;
        grid-template-columns: 1.35fr 1fr;
        gap: 1.5rem;
        align-items: center;
        padding: 1.75rem 2rem;
        margin-bottom: 1.35rem;
        border-radius: 16px;
        background: linear-gradient(135deg, rgba(23, 32, 51, 0.96) 0%, rgba(17, 24, 39, 0.96) 100%);
        border: 1px solid var(--mlc-border);
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
      }}

      @media (max-width: 768px) {{
        .mlc-hero {{
          grid-template-columns: 1fr;
          padding: 1.25rem;
        }}
      }}

      .mlc-hero-title {{
        font-family: var(--mlc-font-display);
        font-size: 2.35rem;
        font-weight: 700;
        line-height: 1.12;
        color: var(--mlc-text);
        margin: 0.25rem 0 0.5rem 0;
      }}

      .mlc-hero-sub {{
        font-size: 0.98rem;
        color: var(--mlc-muted);
        line-height: 1.55;
        margin: 0 0 1rem 0;
      }}

      /* Cards */
      .mlc-card {{
        background: var(--mlc-card);
        border: 1px solid var(--mlc-border);
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.22);
      }}

      .mlc-qa-card {{
        background: var(--mlc-card);
        border: 1px solid var(--mlc-border);
        border-radius: 14px;
        padding: 1.1rem 1.2rem;
        min-height: 132px;
        transition: border-color 0.18s ease, transform 0.16s ease;
      }}

      .mlc-qa-card:hover {{
        border-color: var(--mlc-purple);
        transform: translateY(-2px);
      }}

      .mlc-metric-card {{
        background: var(--mlc-card);
        border: 1px solid var(--mlc-border);
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
      }}

      .mlc-metric-val {{
        font-family: var(--mlc-font-display);
        font-size: 1.85rem;
        font-weight: 700;
        color: var(--mlc-text);
        line-height: 1.1;
      }}

      .mlc-metric-lbl {{
        font-size: 0.78rem;
        color: var(--mlc-muted);
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-top: 0.25rem;
      }}

      .mlc-question-card {{
        background: var(--mlc-card);
        border: 1px solid var(--mlc-border);
        border-left: 4px solid var(--mlc-purple);
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 0.9rem;
      }}

      .mlc-citation-chip {{
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.22rem 0.65rem;
        margin: 0.2rem 0.3rem 0.2rem 0;
        border-radius: 8px;
        font-size: 0.78rem;
        background: var(--mlc-interactive);
        border: 1px solid var(--mlc-border);
        color: var(--mlc-teal);
      }}

      .mlc-review-correct {{
        background: rgba(57, 198, 184, 0.08);
        border: 1px solid rgba(57, 198, 184, 0.35);
        border-left: 4px solid var(--mlc-teal);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
      }}

      .mlc-review-needs {{
        background: rgba(240, 184, 110, 0.08);
        border: 1px solid rgba(240, 184, 110, 0.35);
        border-left: 4px solid var(--mlc-gold);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
      }}

      /* Radio answer cards */
      div[data-testid="stRadio"] > div[role="radiogroup"] > label {{
        background: var(--mlc-card);
        border: 1px solid var(--mlc-border);
        border-radius: 10px;
        padding: 0.7rem 1rem;
        margin-bottom: 0.5rem;
        transition: border-color 0.16s ease, background-color 0.16s ease;
      }}

      div[data-testid="stRadio"] > div[role="radiogroup"] > label:hover {{
        border-color: var(--mlc-purple);
        background: var(--mlc-interactive);
      }}

      /* Dialog surface */
      div[data-testid="stDialog"] div[role="dialog"] {{
        background-color: var(--mlc-bg-sec);
        border: 1px solid var(--mlc-border);
        border-radius: 18px;
        box-shadow: 0 24px 60px rgba(0, 0, 0, 0.65);
      }}

      @media (prefers-reduced-motion: reduce) {{
        *, *::before, *::after {{
          transition: none !important;
          animation: none !important;
        }}
      }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
