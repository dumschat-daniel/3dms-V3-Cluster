#!/bin/bash
# Installiert .venv und tools/ in diesen Ordner. Läuft IM Container (siehe 2_install.sbatch).
set -euo pipefail
cd "$(dirname "$0")"

# Code der Werkzeuge, die keine installierbaren Pakete sind, an festem Commit nach tools/ klonen
klone() {  # klone <url> <ordner> <commit>
    [ -d "$2" ] || git clone "$1" "$2"
    git -C "$2" fetch --quiet origin
    git -C "$2" checkout --quiet "$3"
    git -C "$2" submodule update --init --recursive --quiet
}
klone https://github.com/naver/mast3r              tools/mast3r   f5209afc300cec36239a7ac992263f36847bbba0
klone https://github.com/microsoft/TRELLIS         tools/TRELLIS  193e0502b5cb3eb5997ec457d5340e95d09b158e
klone https://github.com/VAST-AI-Research/TripoSR  tools/TripoSR  107cefdc244c39106fa830359024f6a2f1c78871

# torchmcubes, nvdiffrast, diff-gaussian-rasterization und curope werden als
# CUDA-Erweiterungen kompiliert (RTX 4090 = sm_89, bei anderer GPU anpassen)
export CUDA_HOME=/usr/local/cuda
export TORCH_CUDA_ARCH_LIST="8.9"
export MAX_JOBS=8

# Eigener uv-Cache nur für diese Installation (wird am Ende gelöscht, siehe unten)
export UV_CACHE_DIR="$PWD/.uv-cache"

# Python-Pakete exakt nach uv.lock installieren
uv python install
uv sync --locked

# MASt3R: schneller RoPE-Kernel (optional, sonst langsamer PyTorch-Fallback)
(cd tools/mast3r/dust3r/croco/models/curope && uv run --with setuptools python setup.py build_ext --inplace)

# Test: Imports, Versionen, CUDA-Erweiterungen
source activate.sh
python check_env.py

# uv-Cache löschen: Auf dem NAS kopiert uv die Pakete nach .venv, statt sie zu verlinken.
# Der Cache wäre sonst eine zweite Kopie des Envs (~10 GB).
uv cache clean
