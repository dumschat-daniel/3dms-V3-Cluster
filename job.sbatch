#!/bin/bash
# Beliebigen Befehl im Container mit aktiviertem Env auf einer GPU ausführen.
# Aufruf aus eurem Projektordner:
#     sbatch <pfad-zu>/3dms-V3-Cluster/job.sbatch python mein_skript.py --arg
# Ressourcen bei Bedarf überschreiben, z. B.:  sbatch --time=02:00:00 .../job.sbatch ...
#SBATCH --job-name=3dms-job
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
set -euo pipefail

# Ordner dieses Repos (sbatch führt eine Kopie aus, Originalpfad steht in den Job-Infos)
INSTALL_DIR="$(dirname "$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')")"
source "$INSTALL_DIR/config.sh"

srun "${CONTAINER_OPTS[@]}" bash -c 'source "$1/activate.sh" && shift && "$@"' _ "$INSTALL_DIR" "$@"
