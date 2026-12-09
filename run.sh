#!/usr/bin/env bash
# Start the GUI (default) or another command of src/main.py with the project venv.
#   ./run.sh                          GUI (needs X11, e.g. MobaXterm)
#   ./run.sh train --game MsPacman    train without GUI (./run.sh train --help)
#   ./run.sh games | thumbnails
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${VENV:-$ROOT_DIR/.venv}"
if [ ! -x "$VENV/bin/python" ]; then
    echo "virtual environment not found ($VENV). Run $ROOT_DIR/install.sh first." >&2
    exit 1
fi
# small matrix products are not faster with many BLAS threads, they only burn CPU
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
exec "$VENV/bin/python" "$ROOT_DIR/src/main.py" "$@"
