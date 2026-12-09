#!/usr/bin/env bash
# Set up everything needed to run the episodic control experiments on Ubuntu:
#   - system packages: python3-venv, python3-tk (GUI), fonts-nanum (Korean text), xauth (X11 forwarding)
#   - a Python virtual environment in .venv (next to this script) with gymnasium + ale-py (Atari ROMs included)
#   - screenshots of every Atari game for the GUI
#
# Usage: ./install.sh [options]
#   --no-sudo          do not use sudo/apt; use uv's Python (bundled Tk) and a user font folder instead
#   --venv DIR         virtual environment folder (default: .venv next to this script)
#   --recreate         delete and recreate the virtual environment
#   --skip-thumbnails  do not create the game screenshots now (the GUI creates them on first start)
#   --no-torch         do not install PyTorch (needed only by NEC; MFEC works without it)
#   --torch-cpu        install the CPU build of PyTorch even if there is an NVIDIA GPU (~0.2 GB instead of ~3 GB)
#   --test             run the test suite at the end
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$ROOT_DIR/src"
VENV_DIR="$ROOT_DIR/.venv"
USE_SUDO=auto
RECREATE=0
THUMBNAILS=1
RUN_TESTS=0
TORCH=auto
APT_PACKAGES=(python3 python3-venv python3-pip python3-tk python3-dev build-essential fonts-nanum fontconfig xauth)

while [ $# -gt 0 ]; do
    case "$1" in
        --no-sudo) USE_SUDO=no ;;
        --venv) VENV_DIR="$(realpath -m "$2")"; shift ;;
        --recreate) RECREATE=1 ;;
        --skip-thumbnails) THUMBNAILS=0 ;;
        --test) RUN_TESTS=1 ;;
        --no-torch) TORCH=no ;;
        --torch-cpu) TORCH=cpu ;;
        -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

info()  { printf '\033[1;36m==>\033[0m %s\n' "$*"; }
warn()  { printf '\033[1;33m[warn]\033[0m %s\n' "$*" >&2; }
fail()  { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; exit 1; }

# ------------------------------------------------------------ system packages
missing_packages() {
    local p
    for p in "${APT_PACKAGES[@]}"; do
        dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q "install ok installed" || echo "$p"
    done
}

APT_OK=0
if command -v dpkg-query >/dev/null 2>&1; then
    mapfile -t MISSING < <(missing_packages)
    if [ ${#MISSING[@]} -eq 0 ]; then
        info "system packages already installed"
        APT_OK=1
    elif [ "$USE_SUDO" = no ]; then
        warn "missing system packages (not installed because of --no-sudo): ${MISSING[*]}"
    else
        info "installing system packages: ${MISSING[*]}"
        SUDO=""
        [ "$(id -u)" -ne 0 ] && SUDO="sudo"
        if [ -n "$SUDO" ] && ! command -v sudo >/dev/null 2>&1; then
            warn "sudo not found; continuing without system packages"
        elif $SUDO apt-get update && $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y "${MISSING[@]}"; then
            APT_OK=1
        else
            warn "apt-get failed; continuing with the no-sudo fallbacks"
        fi
    fi
else
    warn "not a Debian/Ubuntu system (no dpkg); install python3-tk and a Korean font yourself"
fi

# ------------------------------------------------------------ python with Tk
PYTHON="${PYTHON:-python3}"
USE_UV=0
if ! "$PYTHON" -c "import tkinter" >/dev/null 2>&1 || ! "$PYTHON" -c "import ensurepip, venv" >/dev/null 2>&1; then
    if command -v uv >/dev/null 2>&1; then
        info "system Python has no tkinter/venv; using a uv-managed Python (Tk bundled)"
        uv python install 3.12
        PYTHON="$(uv python find --managed-python 3.12 2>/dev/null || uv python find 3.12)"
        USE_UV=1
        warn "uv's Tk draws text with X server fonts; Korean may not render, then the GUI switches to English."
        warn "For the Korean GUI run: sudo apt-get install python3-tk fonts-nanum && ./install.sh --recreate"
    else
        fail "Python needs tkinter and venv: sudo apt-get install python3-tk python3-venv
       (without sudo: install uv, https://docs.astral.sh/uv/, and rerun ./install.sh --no-sudo)"
    fi
fi
"$PYTHON" -c "import sys; assert sys.version_info >= (3, 9)" || fail "Python >= 3.9 required ($("$PYTHON" -V))"

# --------------------------------------------------------- Korean font (user)
if command -v fc-list >/dev/null 2>&1 && [ -z "$(fc-list :lang=ko 2>/dev/null | head -1)" ]; then
    FONT_DIR="${EPISODIC_FONT_DIR:-$HOME/.local/share/fonts/nanum}"
    info "no Korean font found; installing NanumGothic for this user into $FONT_DIR"
    TMP="$(mktemp -d)"
    if (cd "$TMP" && apt-get download fonts-nanum >/dev/null 2>&1) && dpkg -x "$TMP"/fonts-nanum_*.deb "$TMP/x"; then
        mkdir -p "$FONT_DIR"
        cp "$TMP"/x/usr/share/fonts/truetype/nanum/*.ttf "$FONT_DIR"/
        fc-cache -f "$FONT_DIR" >/dev/null 2>&1 || true
    else
        warn "could not download fonts-nanum; the GUI will be shown in English"
    fi
    rm -rf "$TMP"
fi

# ------------------------------------------------------------------ the venv
if [ "$RECREATE" = 1 ] && [ -d "$VENV_DIR" ]; then
    info "removing $VENV_DIR"
    rm -rf "$VENV_DIR"
fi
if [ ! -x "$VENV_DIR/bin/python" ]; then
    info "creating virtual environment $VENV_DIR"
    if [ "$USE_UV" = 1 ]; then
        uv venv --seed --python "$PYTHON" "$VENV_DIR"
    else
        "$PYTHON" -m venv "$VENV_DIR"
    fi
fi
VPY="$VENV_DIR/bin/python"
"$VPY" -c "import tkinter" >/dev/null 2>&1 || fail "$VENV_DIR has no tkinter; rerun with --recreate"

info "installing Python packages (requirements.txt)"
"$VPY" -m pip install --upgrade pip >/dev/null
"$VPY" -m pip install -r "$ROOT_DIR/requirements.txt"
info "installing hnswlib (fast approximate kNN; compiled, needs g++ and python3-dev)"
if ! "$VPY" -m pip install "hnswlib>=0.8"; then
    warn "hnswlib could not be built; MFEC will use the exact kNN index (slower as the memory grows)"
fi
# PyTorch: only NEC needs it (its convolutional network). The PyPI build supports NVIDIA GPUs (large);
# without a GPU the CPU build is enough.
if [ "$TORCH" = no ]; then
    info "skipping PyTorch (--no-torch): NEC will not be available"
elif "$VPY" -c "import torch" >/dev/null 2>&1; then
    info "PyTorch already installed"
else
    if [ "$TORCH" = auto ] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
        info "installing PyTorch with GPU support (NVIDIA GPU found; about 3 GB)"
        TORCH_ARGS=("torch>=2.2")
    else
        info "installing PyTorch, CPU build (no NVIDIA GPU or --torch-cpu)"
        TORCH_ARGS=("torch>=2.2" --index-url https://download.pytorch.org/whl/cpu)
    fi
    if ! "$VPY" -m pip install "${TORCH_ARGS[@]}"; then
        warn "PyTorch could not be installed; NEC will not be available (MFEC works without it)"
    fi
fi

info "checking the installation"
"$VPY" - <<'EOF'
import tkinter, numpy, PIL, gymnasium, ale_py
from ale_py import roms
try:
    import hnswlib
    knn = 'hnswlib %s (knn_index=approx available)' % getattr(hnswlib, '__version__', 'ok')
except ImportError:
    knn = 'not installed (knn_index=approx falls back to exact)'
print('  python     ', __import__('sys').version.split()[0])
print('  numpy      ', numpy.__version__)
print('  hnswlib    ', knn)
print('  gymnasium  ', gymnasium.__version__)
print('  ale-py     ', ale_py.__version__, '(%d ROMs)' % len(roms.get_all_rom_ids()))
try:
    import torch
    gpu = ('GPU: ' + torch.cuda.get_device_name(0)) if torch.cuda.is_available() else 'CPU only'
    print('  torch      ', torch.__version__, '(NEC available, %s)' % gpu)
except ImportError:
    print('  torch       not installed (NEC not available)')
print('  Tk         ', tkinter.TkVersion)
EOF

if [ "$THUMBNAILS" = 1 ]; then
    info "creating game screenshots for the GUI"
    (cd "$SRC_DIR" && OMP_NUM_THREADS=1 "$VPY" main.py thumbnails)
fi

if [ "$RUN_TESTS" = 1 ]; then
    info "running tests"
    (cd "$SRC_DIR" && OMP_NUM_THREADS=1 "$VPY" -m pytest -q tests)
fi

chmod +x "$ROOT_DIR/run.sh" 2>/dev/null || true

# ----------------------------------------------------------------- summary
echo
info "done."
cat <<EOF
  GUI (MobaXterm):   $ROOT_DIR/run.sh
  without GUI:       $ROOT_DIR/run.sh train --game MsPacman
  list of games:     $ROOT_DIR/run.sh games
EOF
if [ "$VENV_DIR" != "$ROOT_DIR/.venv" ]; then
    echo "  (venv: $VENV_DIR, start with VENV=$VENV_DIR ./run.sh)"
fi
if [ -z "${DISPLAY:-}" ]; then
    cat <<'EOF'

  DISPLAY is not set in this shell, so the GUI cannot open yet.
  MobaXterm: Session settings > SSH > Advanced SSH settings > tick "X11-Forwarding",
  reconnect, check that `echo $DISPLAY` prints e.g. localhost:10.0, then run ./run.sh
EOF
else
    echo "  DISPLAY=$DISPLAY (X11 ok)"
fi
if [ "$APT_OK" = 0 ] && ! command -v xauth >/dev/null 2>&1; then
    warn "xauth is not installed; MobaXterm X11 forwarding needs it on this server (sudo apt-get install xauth)"
fi
