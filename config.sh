# Gemeinsame Einstellungen, wird von allen Skripten per `source` geladen.
# Erwartet: INSTALL_DIR (Ordner dieses Repos) ist gesetzt.

# Basis-Image (Docker Hub): Ubuntu 22.04 + CUDA 12.6 Toolkit inkl. nvcc
BASE_IMAGE="nvidia/cuda:12.6.3-devel-ubuntu22.04"

# Fertiges Image (wird von 1_build_container.sbatch erzeugt)
CONTAINER="$HOME/containers/3dms-v3-cuda12.6.sqsh"

# Jobs laufen im Container; gemountet werden dieses Repo und das Verzeichnis,
# aus dem der Job gestartet wurde (z. B. euer Projekt)
ARBEITSVERZEICHNIS="${SLURM_SUBMIT_DIR:-$PWD}"
CONTAINER_OPTS=(
  --container-image="$CONTAINER"
  --container-mounts="$INSTALL_DIR:$INSTALL_DIR,$ARBEITSVERZEICHNIS:$ARBEITSVERZEICHNIS"
  --container-workdir="$ARBEITSVERZEICHNIS"
  --container-mount-home
  --no-container-remap-root
)
