#!/bin/bash
# Schritt 2: Python-Env (.venv) und Werkzeug-Code (tools/) installieren und testen (~10 min).
# Aufruf:  sbatch 2_install.sbatch
#SBATCH --job-name=3dms-install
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

srun "${CONTAINER_OPTS[@]}" bash "$INSTALL_DIR/install.sh"
