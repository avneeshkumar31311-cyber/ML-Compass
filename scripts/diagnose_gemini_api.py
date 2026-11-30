"""Safe one-shot Gemini API diagnostic for isolating 504 DEADLINE_EXCEEDED issues."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import sys
import time

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml_compass.generation.gemini_generator import (  # noqa: E402
    DEFAULT_REQUEST_TIMEOUT_MS,
    extract_error_metadata,
    sanitize_error_text,
)

DEFAULT_DIAGNOSTIC_MODEL = "gemini-3.6-flash"
DIAGNOSTIC_PROMPT = "Reply with exactly OK"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("ml_compass.diagnostic")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a single non-retried Gemini API diagnostic request."
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_DIAGNOSTIC_MODEL,
        help=f"Gemini model ID to test (default: {DEFAULT_DIAGNOSTIC_MODEL}).",
    )
    return parser.parse_args(argv)


def run_diagnostic(model_name: str = DEFAULT_DIAGNOSTIC_MODEL) -> int:
    """Execute one minimal, non-retried Gemini API call and log sanitized results."""
    load_dotenv(override=False)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        logger.error(
            "GEMINI_DIAGNOSTIC_FAILED model=%s elapsed_ms=0.00 error_type=MissingConfigurationError "
            "http_code=None status=None message=%s",
            model_name,
            "GEMINI_API_KEY is missing or blank.",
        )
        return 1

    from google import genai
    from google.genai import types

    http_options = types.HttpOptions(
        timeout=DEFAULT_REQUEST_TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(attempts=1),
    )

    thinking_config = None
    thinking_cls = getattr(types, "ThinkingConfig", None)
    thinking_level_enum = getattr(types, "ThinkingLevel", None)
    if thinking_cls is not None and thinking_level_enum is not None:
        normalized_model = model_name.strip().lower()
        level = (
            thinking_level_enum.MINIMAL
            if normalized_model.startswith("gemini-3.6")
            else thinking_level_enum.LOW
        )
        thinking_config = thinking_cls(thinking_level=level)

    config = types.GenerateContentConfig(
        temperature=0.0,
        max_output_tokens=16,
        thinking_config=thinking_config,
    )

    client = genai.Client(api_key=api_key, http_options=http_options)

    logger.info(
        "GEMINI_DIAGNOSTIC_STARTED model=%s timeout_ms=%d attempts=1",
        model_name,
        DEFAULT_REQUEST_TIMEOUT_MS,
    )
    started = time.perf_counter()
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=DIAGNOSTIC_PROMPT,
            config=config,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        raw_text = getattr(response, "text", None) or ""
        safe_text = sanitize_error_text(raw_text, api_key=api_key)
        logger.info(
            "GEMINI_DIAGNOSTIC_OK model=%s elapsed_ms=%.2f http_code=200 response=%r",
            model_name,
            elapsed_ms,
            safe_text,
        )
        return 0
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        code, status, safe_detail = extract_error_metadata(exc, api_key=api_key)
        logger.error(
            "GEMINI_DIAGNOSTIC_FAILED model=%s elapsed_ms=%.2f error_type=%s "
            "http_code=%s status=%s message=%s",
            model_name,
            elapsed_ms,
            type(exc).__name__,
            code,
            status,
            safe_detail,
        )
        return 1


if __name__ == "__main__":
    args = _parse_args()
    raise SystemExit(run_diagnostic(model_name=args.model))
