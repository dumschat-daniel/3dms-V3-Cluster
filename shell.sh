#!/bin/bash
# Interaktive Shell im Container auf einem GPU-Knoten, Env ist aktiv.
# Aufruf aus eurem Projektordner:  bash <pfad-zu>/3dms-V3-Cluster/shell.sh
set -euo pipefail
INSTALL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$INSTALL_DIR/config.sh"

srun --gpus=1 --cpus-per-task=8 --mem=48G --time=02:00:00 --job-name=3dms-shell --pty \
     "${CONTAINER_OPTS[@]}" bash --rcfile <(echo "source '$INSTALL_DIR/activate.sh'")
