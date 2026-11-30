"""Reusable dark academic UI theme, icons, and components for ML Compass."""

from src.ml_compass.ui.components import (
    render_citation_chips,
    render_document_card,
    render_hero,
    render_metric_card,
    render_quick_access_card,
    render_quiz_question_card,
    render_score_modal_visualization,
    render_top_bar,
)
from src.ml_compass.ui.icons import abstract_wave_svg, svg_icon
from src.ml_compass.ui.theme import PALETTE, inject_theme_css

__all__ = [
    "PALETTE",
    "abstract_wave_svg",
    "inject_theme_css",
    "render_citation_chips",
    "render_document_card",
    "render_hero",
    "render_metric_card",
    "render_quick_access_card",
    "render_quiz_question_card",
    "render_score_modal_visualization",
    "render_top_bar",
    "svg_icon",
]
