# 3dms-V3-Cluster

Installation aller Werkzeuge für **Versuch V3 (KI-Rekonstruktion aus Handyfotos)** auf dem
SLURM-Cluster: **ein Container + ein Python-Env** für

| Zweck | Werkzeug | Version |
|---|---|---|
| Viele Fotos → Posen + Punktwolke | [VGGT](https://github.com/facebookresearch/vggt) (`facebook/VGGT-1B`) | git `a288dd0` |
| Viele Fotos → Posen + Punktwolke | [MASt3R](https://github.com/naver/mast3r) (`naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric`) | git `f5209af` |
| Ein Foto → Mesh | [TRELLIS](https://github.com/microsoft/TRELLIS) (`microsoft/TRELLIS-image-large`) | git `193e050` |
| Ein Foto → Mesh | [TripoSR](https://github.com/VAST-AI-Research/TripoSR) (`stabilityai/TripoSR`) | git `107cefd` |
| Punktwolke → Mesh (Poisson) | [Open3D](https://www.open3d.org) | 0.20.0 |
| Auswertung im Notebook | numpy, scipy, matplotlib, ipympl, jupyterlab | siehe `uv.lock` |

Basis: Python 3.11, torch 2.7.1, CUDA 12.6, RTX 4090.

## Installation (einmalig, ~15 min)

```bash
git clone <repo-url> 3dms-V3-Cluster
cd 3dms-V3-Cluster
sbatch --dependency=afterok:$(sbatch --parsable 1_build_container.sbatch) 2_install.sbatch
```

Das startet zwei Jobs nacheinander:

| Schritt | Ergebnis | Dauer |
|---|---|---|
| `1_build_container.sbatch` | Image `~/containers/3dms-v3-cuda12.6.sqsh`: Ubuntu 22.04, CUDA 12.6 mit `nvcc`, Compiler, Systembibliotheken, uv | ~2 min |
| `2_install.sbatch` | `.venv/` (alle Python-Pakete exakt nach `uv.lock`) und `tools/` (Code von MASt3R, TRELLIS, TripoSR) in diesem Ordner; kompiliert die CUDA-Erweiterungen; Schnelltest | ~10 min |

Fertig, wenn am Ende von `slurm-3dms-install-<jobid>.out` **`Umgebung ok`** steht.
Fortschritt: `squeue --me`, danach `sacct -j <jobid>` bzw. `seff <jobid>`.

Empfohlen: einmal alle Werkzeuge echt rechnen lassen (~5 min, lädt ~11 GB Modellgewichte):

```bash
sbatch job.sbatch python test_tools.py      # Ergebnis: slurm-3dms-job-<jobid>.out
```

## Benutzen

Aus eurem **Projektordner** (z. B. dem Praktikums-Repo), `<cluster>` = Pfad zu diesem Ordner:

```bash
# Skript als Job auf einer GPU (Container + Env sind aktiv, Projektordner ist Arbeitsverzeichnis)
sbatch <cluster>/job.sbatch python mein_skript.py --arg
sbatch --time=02:00:00 <cluster>/job.sbatch python ...    # Ressourcen überschreiben

# Interaktive Shell im Container auf einem GPU-Knoten
bash <cluster>/shell.sh

# Notebook auf dem Login-Node (ohne GPU, ohne Container)
source <cluster>/activate.sh
jupyter lab --no-browser
```

`activate.sh` aktiviert das Env und macht alle Werkzeuge direkt importierbar:

```python
from vggt.models.vggt import VGGT                        # viele Fotos
from mast3r.model import AsymmetricMASt3R                # viele Fotos (dust3r ebenfalls importierbar)
from trellis.pipelines import TrellisImageTo3DPipeline   # ein Foto
from tsr.system import TSR                               # ein Foto
import open3d                                            # nur in Jobs, siehe unten
```

Lauffähige Minimalbeispiele für alle vier Werkzeuge: `test_tools.py`.

| Werkzeug | Testlauf (RTX 4090) | GPU-Speicher |
|---|---|---|
| VGGT | Fotos → Posen + Tiefenkarten | 8 GB (4 Fotos), ~11 GB (50 Fotos) |
| MASt3R | Fotos → Sparse Global Alignment | 3 GB |
| TRELLIS | 1 Foto → Mesh + texturiertes GLB | 12 GB |
| TripoSR | 1 Foto → Mesh | 5 GB |

## Aufbau

Das **Image** liefert nur das System (CUDA-Toolkit zum Kompilieren, Systembibliotheken, uv) und
ändert sich praktisch nie. Das **Env** (`.venv`) liefert alle Python-Pakete, exakt festgelegt
durch `uv.lock`. Ändert sich ein Paket in `pyproject.toml`: `uv lock`, dann erneut
`sbatch 2_install.sbatch`; das Image muss nicht neu gebaut werden.

```
1_build_container.sbatch   Schritt 1: Image bauen
2_install.sbatch           Schritt 2: install.sh im Container starten
install.sh                 tools/ klonen, uv sync, CUDA-Erweiterungen, Schnelltest, Cache löschen
config.sh                  Image-Pfad und Container-Optionen
activate.sh                Env aktivieren + Werkzeuge importierbar machen
job.sbatch                 beliebigen Befehl im Container ausführen
shell.sh                   interaktive Shell im Container
check_env.py               Schnelltest: Imports, Versionen, CUDA-Erweiterungen
test_tools.py              End-to-End-Test aller Werkzeuge
pyproject.toml, uv.lock    Python-Abhängigkeiten
```

Nicht im Git: `.venv/`, `tools/`, `slurm-*.out/err`, `test_ausgabe/`.

## Stolpersteine

- **Andere GPU als RTX 4090?** In `install.sh` `TORCH_CUDA_ARCH_LIST` anpassen
  (z. B. `8.6` für RTX 30xx/A6000, `8.0` für A100) und `sbatch 2_install.sbatch` erneut starten.
- **Ordner verschoben?** `.venv` enthält absolute Pfade: nach dem Verschieben
  `rm -rf .venv` und `sbatch 2_install.sbatch`.
- **Open3D stürzt auf dem Login-Node ab** (`Illegal instruction`): Dessen CPU unterstützt nicht
  alle Befehle des Open3D-Pakets. Open3D nur in Jobs benutzen; das Notebook braucht es nicht.
- **Rote `onnxruntime`-Meldungen** (`pthread_setaffinity_np failed`) beim Freistellen mit rembg
  sind harmlos.
- **Speicherplatz:** `.venv` ~9 GB, Image ~7 GB, Modellgewichte ~11 GB (in `~/.cache/huggingface`
  und `~/.cache/torch`). `install.sh` löscht seinen uv-Cache am Ende selbst (auf dem NAS wäre er
  eine zweite Kopie des Envs). Bei Platzmangel `HF_HOME` auf ein anderes Laufwerk legen.
- **Lizenzen:** VGGT-1B und MASt3R sind nur für nicht-kommerzielle Nutzung freigegeben.
