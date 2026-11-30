"""Custom inline SVG icons and abstract wave artwork for ML Compass."""

from __future__ import annotations

_SVG_PATHS: dict[str, str] = {
    "compass": (
        '<circle cx="12" cy="12" r="9" />'
        '<polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76" />'
    ),
    "dashboard": (
        '<rect x="3" y="3" width="7" height="9" rx="1.5" />'
        '<rect x="14" y="3" width="7" height="5" rx="1.5" />'
        '<rect x="14" y="12" width="7" height="9" rx="1.5" />'
        '<rect x="3" y="16" width="7" height="5" rx="1.5" />'
    ),
    "database": (
        '<ellipse cx="12" cy="5" rx="9" ry="3" />'
        '<path d="M3 5v14c0 1.66 4.03 3 9 3s9-1.34 9-3V5" />'
        '<path d="M3 12c0 1.66 4.03 3 9 3s9-1.34 9-3" />'
    ),
    "upload": (
        '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />'
        '<polyline points="17 8 12 3 7 8" />'
        '<line x1="12" y1="3" x2="12" y2="15" />'
    ),
    "chat": (
        '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />'
    ),
    "quiz": (
        '<path d="M9 11l3 3L22 4" />'
        '<path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11" />'
    ),
    "check": '<polyline points="20 6 9 17 4 12" />',
    "layers": (
        '<polygon points="12 2 2 7 12 12 22 7 12 2" />'
        '<polyline points="2 17 12 22 22 17" />'
        '<polyline points="2 12 12 17 22 12" />'
    ),
    "file": (
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />'
        '<polyline points="14 2 14 8 20 8" />'
    ),
    "lock": (
        '<rect x="3" y="11" width="18" height="11" rx="2" ry="2" />'
        '<path d="M7 11V7a5 5 0 0 1 10 0v4" />'
    ),
    "sparkles": (
        '<path d="M12 3l1.8 4.2L18 9l-4.2 1.8L12 15l-1.8-4.2L6 9l4.2-1.8L12 3z" />'
        '<path d="M5 17l.9 2.1L8 20l-2.1.9L5 23l-.9-2.1L2 20l2.1-.9L5 17z" />'
    ),
}


def svg_icon(
    name: str,
    *,
    size: int = 18,
    color: str = "currentColor",
) -> str:
    """Return a clean inline SVG stroke icon."""
    paths = _SVG_PATHS.get(name, _SVG_PATHS["compass"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8" '
        f'stroke-linecap="round" stroke-linejoin="round" '
        f'style="vertical-align:-0.18em;flex-shrink:0;">{paths}</svg>'
    )


def abstract_wave_svg() -> str:
    """Return abstract purple and teal flowing wave SVG artwork (no book illustration)."""
    return """
    <svg viewBox="0 0 420 180" fill="none" xmlns="http://www.w3.org/2000/svg"
         aria-hidden="true" style="width:100%;height:auto;max-height:175px;display:block;">
      <defs>
        <linearGradient id="mlcWavePurple" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stop-color="#8B7CFF" stop-opacity="0.55" />
          <stop offset="100%" stop-color="#39C6B8" stop-opacity="0.15" />
        </linearGradient>
        <linearGradient id="mlcWaveTeal" x1="100%" y1="0%" x2="0%" y2="100%">
          <stop offset="0%" stop-color="#39C6B8" stop-opacity="0.50" />
          <stop offset="100%" stop-color="#8B7CFF" stop-opacity="0.10" />
        </linearGradient>
      </defs>
      <path d="M10 130 C 90 40, 170 165, 255 85 C 315 28, 365 65, 410 30 L 410 175 L 10 175 Z"
            fill="url(#mlcWavePurple)" />
      <path d="M10 148 C 110 85, 195 170, 290 105 C 345 68, 380 95, 410 72"
            stroke="#8B7CFF" stroke-width="2.2" stroke-opacity="0.75" fill="none" />
      <path d="M10 108 C 85 150, 185 35, 275 110 C 330 155, 375 95, 410 112"
            stroke="#39C6B8" stroke-width="2.0" stroke-opacity="0.70" fill="none" />
      <path d="M10 162 C 130 120, 220 175, 315 128 C 360 105, 390 120, 410 108 L 410 175 L 10 175 Z"
            fill="url(#mlcWaveTeal)" />
      <circle cx="255" cy="85" r="4" fill="#F0B86E" fill-opacity="0.85" />
      <circle cx="145" cy="108" r="3" fill="#39C6B8" fill-opacity="0.85" />
      <circle cx="342" cy="88" r="3" fill="#8B7CFF" fill-opacity="0.90" />
    </svg>
    """
