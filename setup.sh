#!/usr/bin/env bash
# Set up the virtual environment and download the dataset (Linux / macOS).
# Usage: ./setup.sh [--skip-download]
set -euo pipefail

cd "$(dirname "$0")"

VENV_DIR=".venv"
SKIP_DOWNLOAD=0
for arg in "$@"; do
    case "$arg" in
        --skip-download) SKIP_DOWNLOAD=1 ;;
        -h|--help) echo "Usage: $0 [--skip-download]"; exit 0 ;;
        *) echo "Unknown option: $arg" >&2; exit 1 ;;
    esac
done

PYTHON="${PYTHON:-}"
if [ -z "$PYTHON" ]; then
    for candidate in python3 python; do
        if command -v "$candidate" >/dev/null 2>&1; then
            PYTHON="$candidate"
            break
        fi
    done
fi
if [ -z "$PYTHON" ]; then
    echo "Python 3 not found. Install it first (e.g. sudo apt install python3 python3-venv)." >&2
    exit 1
fi
echo "Using $("$PYTHON" --version) ($(command -v "$PYTHON"))"

if [ ! -x "$VENV_DIR/bin/python" ]; then
    echo "Creating virtual environment in $VENV_DIR ..."
    if ! "$PYTHON" -m venv "$VENV_DIR"; then
        echo "Failed to create venv. On Debian/Ubuntu: sudo apt install python3-venv" >&2
        exit 1
    fi
else
    echo "Virtual environment already exists: $VENV_DIR"
fi

VENV_PY="$VENV_DIR/bin/python"
"$VENV_PY" -m pip install --upgrade pip
"$VENV_PY" -m pip install -r requirements.txt

if [ "$SKIP_DOWNLOAD" -eq 0 ]; then
    echo "Downloading dataset ..."
    "$VENV_PY" main.py
else
    echo "Skipping dataset download."
fi

echo
echo "Done. Activate the environment with:"
echo "  source $VENV_DIR/bin/activate"
