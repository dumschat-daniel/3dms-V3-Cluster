#!/bin/bash
# Schritt 1: Container-Image bauen (einmalig, ~2 min).
# Inhalt: CUDA 12.6 Toolkit, Compiler, Systembibliotheken, uv. KEINE Python-Pakete,
# die installiert Schritt 2 als uv-Env (.venv) in diesen Ordner.
# Aufruf:  sbatch 1_build_container.sbatch
#SBATCH --job-name=3dms-build-container
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
set -euo pipefail

# Ordner dieses Repos (sbatch führt eine Kopie aus, Originalpfad steht in den Job-Infos)
INSTALL_DIR="$(dirname "$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')")"
source "$INSTALL_DIR/config.sh"
mkdir -p "$(dirname "$CONTAINER")"

srun --container-image="$BASE_IMAGE" \
     --container-save="$CONTAINER" \
     --container-remap-root \
     bash -c '
set -euo pipefail
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    git curl ca-certificates build-essential \
    libgl1 libegl1 libx11-6 libxrender1 libxext6 libsm6 libice6 libglib2.0-0 libgomp1 libusb-1.0-0 libtbb12
rm -rf /var/lib/apt/lists/*
curl -LsSf https://astral.sh/uv/0.11.23/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
uv --version
nvcc --version | tail -1
'
echo "Image gespeichert: $CONTAINER"
