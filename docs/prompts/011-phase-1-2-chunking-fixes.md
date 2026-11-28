# Prompt 011 — Phase 1.2 Targeted Split-Window & Overlap-Alignment Fixes

**Prompt ID:** `FIX-013`
**Date:** 2026-11-28
**Category:** Bug Fix / Development
**Status:** Completed

## Purpose
Fix two defects in `src/ml_compass/chunking/text_chunker.py`:
1. Search strictly within `window = text[start:end]` in `_split_text()` and guard against zero-index leading delimiters in `_find_split_position()`.
2. Add `_align_overlap_start()` so `chunk_overlap > 0` aligns `next_start` to a complete word boundary when available, while strictly enforcing `chunk_size` and forward progress.

## Outcome
Completed — only `src/ml_compass/chunking/text_chunker.py` modified.
