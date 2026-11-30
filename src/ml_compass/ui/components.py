"""Reusable dark academic UI components for ML Compass."""

from __future__ import annotations

from collections.abc import Sequence
import html
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from src.ml_compass.ui.icons import abstract_wave_svg, svg_icon
from src.ml_compass.ui.theme import PALETTE


def render_top_bar(
    *,
    active_nav: str,
    doc_count: int,
    chunk_count: int,
    model_name: str,
) -> None:
    """Render a restrained top status bar without fake profiles or fake online badges."""
    compass = svg_icon("compass", size=17, color=PALETTE["accent_primary"])
    safe_nav = html.escape(active_nav)
    safe_model = html.escape(model_name)
    st.markdown(
        f"""
        <div class="mlc-topbar">
          <div class="mlc-topbar-left">
            {compass}
            <span>ML Compass</span>
            <span style="color:{PALETTE['text_secondary']};font-weight:400;">/ {safe_nav}</span>
          </div>
          <div class="mlc-topbar-pills">
            <span class="mlc-pill mlc-pill-teal">{doc_count} Docs · {chunk_count} Chunks</span>
            <span class="mlc-pill mlc-pill-purple">Model: {safe_model}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(
    *,
    doc_count: int,
    chunk_count: int,
    model_name: str,
) -> None:
    """Render the Dashboard hero with abstract purple/teal waves (no book artwork)."""
    sparkles = svg_icon("sparkles", size=14, color=PALETTE["accent_secondary"])
    safe_model = html.escape(model_name)
    wave_art = abstract_wave_svg()

    st.markdown(
        f"""
        <div class="mlc-hero">
          <div>
            <div class="mlc-pill mlc-pill-teal" style="margin-bottom:0.65rem;">
              {sparkles} AI Learning Workspace
            </div>
            <h1 class="mlc-hero-title">Welcome to ML Compass</h1>
            <p class="mlc-hero-sub">
              Your AI-powered learning companion for smarter exploration and assessment.
            </p>
            <div class="mlc-topbar-pills">
              <span class="mlc-pill">{doc_count} Indexed Document(s)</span>
              <span class="mlc-pill">{chunk_count} Indexed Chunk(s)</span>
              <span class="mlc-pill mlc-pill-gold">{safe_model}</span>
            </div>
          </div>
          <div>{wave_art}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(
    *,
    label: str,
    value: str,
    accent: str = "purple",
) -> None:
    """Render a dark elevated metric card."""
    color_map = {
        "purple": PALETTE["accent_primary"],
        "teal": PALETTE["accent_secondary"],
        "gold": PALETTE["accent_gold"],
    }
    accent_color = color_map.get(accent, PALETTE["accent_primary"])
    st.markdown(
        f"""
        <div class="mlc-metric-card" style="border-top:2px solid {accent_color};">
          <div class="mlc-metric-val">{html.escape(value)}</div>
          <div class="mlc-metric-lbl">{html.escape(label)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_quick_access_card(
    *,
    title: str,
    description: str,
    icon_name: str,
    accent: str,
) -> None:
    """Render a Quick Access action card with subtle purple, teal, or amber accent."""
    color_map = {
        "purple": PALETTE["accent_primary"],
        "teal": PALETTE["accent_secondary"],
        "gold": PALETTE["accent_gold"],
    }
    accent_color = color_map.get(accent, PALETTE["accent_primary"])
    icon = svg_icon(icon_name, size=20, color=accent_color)
    st.markdown(
        f"""
        <div class="mlc-qa-card" style="border-top:2px solid {accent_color};">
          <div style="display:flex;align-items:center;gap:0.55rem;margin-bottom:0.45rem;">
            {icon}
            <span style="font-family:'Cormorant Garamond',serif;font-size:1.3rem;font-weight:700;color:{PALETTE['text_primary']};">
              {html.escape(title)}
            </span>
          </div>
          <div style="font-size:0.88rem;color:{PALETTE['text_secondary']};line-height:1.45;">
            {html.escape(description)}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_document_card(
    *,
    source: str,
    short_id: str,
    page_count: int | None,
    chunk_count: int,
    is_legacy: bool,
    selected: bool = False,
) -> None:
    """Render a dark elevated document card with identity and counts."""
    icon = svg_icon("file", size=16, color=PALETTE["accent_secondary"])
    border_style = (
        f"border-color:{PALETTE['accent_primary']};box-shadow:0 0 0 1px {PALETTE['accent_primary']};"
        if selected
        else ""
    )
    pages_txt = f"{page_count} page(s) · " if page_count is not None else ""
    legacy_badge = (
        f'<span class="mlc-pill mlc-pill-gold" style="margin-left:0.4rem;">Legacy</span>'
        if is_legacy
        else ""
    )
    st.markdown(
        f"""
        <div class="mlc-card" style="padding:0.85rem 1rem;margin-bottom:0.45rem;{border_style}">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:0.5rem;">
            <div style="font-weight:600;color:{PALETTE['text_primary']};font-size:0.94rem;">
              {icon} {html.escape(source)} {legacy_badge}
            </div>
            <span class="mlc-pill">{html.escape(short_id)}</span>
          </div>
          <div style="font-size:0.8rem;color:{PALETTE['text_secondary']};margin-top:0.35rem;">
            {pages_txt}{chunk_count} chunk(s)
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_citation_chips(citations: Sequence[dict[str, Any]]) -> None:
    """Render grounded citation chips showing marker, source filename, and page."""
    if not citations:
        st.caption("No citations returned.")
        return

    chips = "".join(
        f'<span class="mlc-citation-chip">'
        f'<strong>{html.escape(str(c["marker"]))}</strong> '
        f'{html.escape(str(c["source"]))} · p.{int(c["page_number"])} (c.{int(c["chunk_index"])})'
        f"</span>"
        for c in citations
    )
    st.markdown(f"<div>{chips}</div>", unsafe_allow_html=True)


def render_quiz_question_card(
    *,
    index: int,
    total: int,
    question_type: str,
    difficulty: str,
    prompt: str,
) -> None:
    """Render a styled Quiz Studio question card."""
    st.markdown(
        f"""
        <div class="mlc-question-card">
          <div style="display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.55rem;">
            <span style="font-family:'Cormorant Garamond',serif;font-size:1.15rem;font-weight:700;color:{PALETTE['accent_primary']};">
              Question {index} of {total}
            </span>
            <span class="mlc-pill mlc-pill-teal">{html.escape(question_type)}</span>
            <span class="mlc-pill mlc-pill-gold">{html.escape(difficulty)}</span>
          </div>
          <div style="font-size:1.03rem;font-weight:600;color:{PALETTE['text_primary']};line-height:1.5;">
            {html.escape(prompt)}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_score_modal_visualization(
    *,
    score: int,
    total: int,
    percentage: float,
    correct_count: int,
    incorrect_count: int,
) -> None:
    """Render the animated SVG score ring, count-up %, and score-tiered effect."""
    if percentage >= 90.0:
        tier = "celebrate"
        heading = "Outstanding Mastery!"
        sub = "Exceptional recall and grounded conceptual precision."
        ring_color = PALETTE["accent_gold"]
    elif percentage >= 75.0:
        tier = "strong"
        heading = "Strong Performance"
        sub = "Solid command of the selected material with minor gaps."
        ring_color = PALETTE["accent_secondary"]
    elif percentage >= 50.0:
        tier = "progress"
        heading = "Steady Learning Progress"
        sub = "You are building momentum—review the explanations below to lock in key concepts."
        ring_color = PALETTE["accent_primary"]
    else:
        tier = "supportive"
        heading = "Keep Exploring"
        sub = "Every assessment highlights where to focus next—review the cited passages below."
        ring_color = PALETTE["accent_primary"]

    radius = 52
    circumference = 2 * 3.14159265 * radius
    target_offset = circumference * (1.0 - max(0.0, min(100.0, percentage)) / 100.0)

    html_doc = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8" />
      <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
          background: transparent;
          color: {PALETTE["text_primary"]};
          font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
          overflow: hidden;
        }}
        .wrap {{
          position: relative;
          display: flex;
          align-items: center;
          gap: 1.75rem;
          padding: 1.35rem 1.5rem;
          border-radius: 16px;
          background: linear-gradient(135deg, #172033 0%, #111827 100%);
          border: 1px solid #293449;
          animation: popIn 0.35s ease-out both;
        }}
        canvas#fx {{
          position: absolute;
          inset: 0;
          width: 100%;
          height: 100%;
          pointer-events: none;
          border-radius: 16px;
        }}
        .ring-box {{ position: relative; z-index: 1; flex-shrink: 0; }}
        .info {{ position: relative; z-index: 1; }}
        .heading {{
          font-family: Georgia, serif;
          font-size: 1.55rem;
          font-weight: 700;
          margin-bottom: 0.35rem;
        }}
        .sub {{
          font-size: 0.9rem;
          color: {PALETTE["text_secondary"]};
          line-height: 1.45;
          margin-bottom: 0.85rem;
        }}
        .stats {{ display: flex; gap: 0.6rem; flex-wrap: wrap; }}
        .badge {{
          padding: 0.28rem 0.75rem;
          border-radius: 999px;
          font-size: 0.8rem;
          font-weight: 600;
          border: 1px solid #293449;
          background: #1E293B;
        }}
        .badge-ok {{ border-color: rgba(57, 198, 184, 0.5); color: #39C6B8; }}
        .badge-rev {{ border-color: rgba(240, 184, 110, 0.5); color: #F0B86E; }}
        circle.progress {{
          transition: stroke-dashoffset 0.95s cubic-bezier(0.22, 1, 0.36, 1);
        }}
        @keyframes popIn {{
          from {{ opacity: 0; transform: scale(0.97); }}
          to {{ opacity: 1; transform: scale(1); }}
        }}
        @media (prefers-reduced-motion: reduce) {{
          .wrap, circle.progress {{ animation: none !important; transition: none !important; }}
        }}
      </style>
    </head>
    <body>
      <div class="wrap">
        <canvas id="fx"></canvas>
        <div class="ring-box">
          <svg width="136" height="136" viewBox="0 0 136 136">
            <circle cx="68" cy="68" r="{radius}" fill="none" stroke="#293449" stroke-width="11" />
            <circle id="ringProg" class="progress" cx="68" cy="68" r="{radius}" fill="none"
                    stroke="{ring_color}" stroke-width="11" stroke-linecap="round"
                    stroke-dasharray="{circumference:.2f}"
                    stroke-dashoffset="{circumference:.2f}"
                    transform="rotate(-90 68 68)" />
            <text id="pctText" x="68" y="65" text-anchor="middle"
                  style="font-family:Georgia,serif;font-size:27px;font-weight:700;fill:#F8FAFC;">0%</text>
            <text x="68" y="86" text-anchor="middle"
                  style="font-size:12px;fill:#94A3B8;">{score} / {total}</text>
          </svg>
        </div>
        <div class="info">
          <div class="heading">{html.escape(heading)}</div>
          <div class="sub">{html.escape(sub)}</div>
          <div class="stats">
            <span class="badge badge-ok">Correct: {correct_count}</span>
            <span class="badge badge-rev">Needs Review: {incorrect_count}</span>
          </div>
        </div>
      </div>
      <script>
        (function() {{
          const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
          const targetPct = {percentage:.1f};
          const ring = document.getElementById('ringProg');
          const pctEl = document.getElementById('pctText');
          const targetOffset = {target_offset:.2f};

          if (reduced) {{
            ring.style.strokeDashoffset = targetOffset;
            pctEl.textContent = Math.round(targetPct) + '%';
            return;
          }}

          requestAnimationFrame(() => {{
            ring.style.strokeDashoffset = targetOffset;
          }});

          const start = performance.now();
          const duration = 850;
          function tick(now) {{
            const t = Math.min(1, (now - start) / duration);
            const eased = 1 - Math.pow(1 - t, 3);
            pctEl.textContent = Math.round(targetPct * eased) + '%';
            if (t < 1) requestAnimationFrame(tick);
            else pctEl.textContent = Math.round(targetPct) + '%';
          }}
          requestAnimationFrame(tick);

          const tier = "{tier}";
          if (tier === "celebrate" || tier === "strong") {{
            const canvas = document.getElementById('fx');
            const ctx = canvas.getContext('2d');
            canvas.width = canvas.offsetWidth || 620;
            canvas.height = canvas.offsetHeight || 200;
            const colors = tier === "celebrate"
              ? ['#F0B86E', '#39C6B8', '#8B7CFF']
              : ['#39C6B8', '#8B7CFF'];
            const count = tier === "celebrate" ? 34 : 16;
            const particles = Array.from({{length: count}}, () => ({{
              x: Math.random() * canvas.width,
              y: Math.random() * canvas.height * 0.4,
              vx: (Math.random() - 0.5) * 1.4,
              vy: 0.7 + Math.random() * 1.5,
              r: 2 + Math.random() * 2.5,
              c: colors[Math.floor(Math.random() * colors.length)],
              a: 0.85
            }}));
            let frames = 0;
            function draw() {{
              ctx.clearRect(0, 0, canvas.width, canvas.height);
              particles.forEach(p => {{
                p.x += p.vx;
                p.y += p.vy;
                p.a = Math.max(0, p.a - 0.008);
                ctx.globalAlpha = p.a;
                ctx.fillStyle = p.c;
                ctx.beginPath();
                ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
                ctx.fill();
              }});
              frames++;
              if (frames < 110) requestAnimationFrame(draw);
            }}
            requestAnimationFrame(draw);
          }}
        }})();
      </script>
    </body>
    </html>
    """
    components.html(html_doc, height=210)
