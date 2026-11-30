# Aktiviert das Env und macht alle Werkzeuge importierbar.
# Aufruf:  source <pfad-zu>/3dms-V3-Cluster/activate.sh
_INSTALL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "$_INSTALL_DIR/.venv/bin/activate"

# MASt3R (inkl. dust3r), TRELLIS und TripoSR sind keine Pakete, sondern Code in tools/
export PYTHONPATH="$_INSTALL_DIR/tools/mast3r:$_INSTALL_DIR/tools/mast3r/dust3r:$_INSTALL_DIR/tools/TRELLIS:$_INSTALL_DIR/tools/TripoSR${PYTHONPATH:+:$PYTHONPATH}"

# TRELLIS: xformers statt flash-attn, kein Benchmark von spconv beim Start
export ATTN_BACKEND=xformers
export SPCONV_ALGO=native

unset _INSTALL_DIR
