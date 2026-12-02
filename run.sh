#!/bin/bash
# ephemeral env, own worktree (never the shared footy venv)
cd "$(dirname "$0")"
PYTHONPATH=src:. exec nice uv run --no-project --with numpy --with opencv-python-headless --with fastapi --with scipy --with pyarrow --with duckdb --with httpx python -m "$@"
